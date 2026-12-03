"""Training, evaluation and inference share one model and one native-depth protocol."""

from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import NYUDepthDataset
from .models import MetricDepthModel
from .losses import depth_loss
from .metrics import DepthMetricAccumulator
from .utils import (
    set_seed,
    save_json,
    save_history,
    plot_history,
    save_depth_visualization,
    depth_to_pointcloud,
)

FORMAT = "nyu-metric-v2"


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the active venv and host GPU access.")
    return torch.device(name)


def precision_for(name, device):
    if name == "auto":
        return "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "none"
    if name != "none" and device.type != "cuda":
        raise ValueError("Mixed precision requires CUDA; use --precision none on CPU")
    if name == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This device does not support BF16")
    return name


def autocast(device, precision):
    return (
        nullcontext()
        if precision == "none"
        else torch.autocast(
            device.type, dtype={"bf16": torch.bfloat16, "fp16": torch.float16}[precision]
        )
    )


def restore_size(prediction, shape):
    return F.interpolate(prediction.float(), size=shape, mode="bilinear", align_corners=False)


def load_model(args):
    device = device_for(args.device)
    state = None
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if state.get("format") != FORMAT:
            raise ValueError(
                "Unsupported legacy checkpoint; use the new pretrained model or a v2 fine-tune checkpoint"
            )
    size = state["model_spec"]["input_size"] if state else args.input_size
    mode = getattr(args, "train_mode", "head")
    model = MetricDepthModel(args.model_dir, train_mode=mode, input_size=size)
    if state:
        for key in ("model_id", "revision", "model_max_depth"):
            if model.model_spec[key] != state["model_spec"][key]:
                raise ValueError(f"Checkpoint/model mismatch: {key}")
        model.load_state_dict(state["model"], strict=True)
    return model.to(device), device, state


def loader_for(args, model, split, training=False):
    ds = NYUDepthDataset(args.data, split, processor=model.processor, augment=training)
    generator = torch.Generator().manual_seed(getattr(args, "seed", 42))
    return DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=training,
        num_workers=args.workers,
        pin_memory=args.device != "cpu",
        persistent_workers=args.workers > 0,
        generator=generator,
    )


def new_output(path):
    out = Path(path)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            f"Output is nonempty: {out}. Choose a new --out; nothing was overwritten."
        )
    out.mkdir(parents=True, exist_ok=True)
    return out


def protocol(args, precision):
    return {
        "name": "nyu-native-eigen-per-image-v1",
        "ground_truth_resolution": "native (NYU 480x640)",
        "prediction_resize": "bilinear, align_corners=False",
        "crop": "Eigen y=[45,471),x=[41,601) at 480x640",
        "valid_depth_m": "0.1 < GT <= 10",
        "prediction_clip_m": [0.1, 10.0],
        "aggregation": "per-image mean; global_rmse additionally reported",
        "scale_alignment": False,
        "test_time_augmentation": False,
        "precision": precision,
        "preprocessing": "Transformers/Pillow checkpoint processor; RGB, aspect preserved, patch multiple 14",
        "split_sha256": hashlib.sha256((Path(args.data) / "splits.json").read_bytes()).hexdigest(),
    }


@torch.inference_mode()
def evaluate_loader(model, loader, device, precision, out=None, max_samples=0):
    model.eval()
    meter = DepthMetricAccumulator()
    loss_sum = 0.0
    count = 0
    rows = []
    saved = 0
    start = time.perf_counter()
    for batch in loader:
        inputs = batch["pixel_values"].to(device, non_blocking=True)
        target = batch["depth"].to(device)
        valid = batch["valid"].to(device)
        with autocast(device, precision):
            prediction = restore_size(model(inputs), target.shape[-2:])
        loss, _ = depth_loss(prediction, target, valid)
        loss_sum += loss.item() * len(inputs)
        count += len(inputs)
        meter.update(prediction, target, valid)
        for i, name in enumerate(batch["name"]):
            single = DepthMetricAccumulator()
            single.update(prediction[i : i + 1], target[i : i + 1], valid[i : i + 1])
            rows.append({"name": name} | single.compute())
            if out is not None and saved < max_samples:
                sample_dir = out / f"sample_{saved:02d}"
                rgb = batch["rgb"][i].numpy()
                gt = target[i, 0].cpu().numpy()
                pred = prediction[i, 0].cpu().numpy()
                save_depth_visualization(rgb, gt, pred, sample_dir / "comparison.png", 10)
                np.save(sample_dir / "depth_m.npy", pred)
                save_json({"name": name, "metrics": rows[-1]}, sample_dir / "sample.json")
                if saved == 0:
                    depth_to_pointcloud(rgb, pred, sample_dir / "pointcloud.ply", 10)
                saved += 1
    if out is not None:
        save_history(rows, out / "per_image.csv")
    return meter.compute() | {
        "loss": loss_sum / max(count, 1),
        "elapsed_seconds": time.perf_counter() - start,
    }


def evaluate(args):
    model, device, state = load_model(args)
    precision = precision_for(args.precision, device)
    loader = loader_for(args, model, args.split)
    out = new_output(args.out)
    metrics = evaluate_loader(model, loader, device, precision, out, args.max_samples)
    result = {
        "metrics": metrics,
        "split": args.split,
        "model": model.model_spec,
        "checkpoint_epoch": state["epoch"] if state else 0,
        "checkpoint": str(Path(args.checkpoint).resolve()) if state else None,
        "protocol": protocol(args, precision),
    }
    save_json(result, out / "metrics.json")
    print(json.dumps(result, indent=2), flush=True)
    return result


def atomic_checkpoint(state, path):
    path = Path(path)
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def training_batch(model, batch, device, precision):
    inputs = batch["pixel_values"].to(device, non_blocking=True)
    gt = batch["depth"].to(device)
    valid = batch["valid"].to(device)
    with autocast(device, precision):
        prediction = restore_size(model(inputs), gt.shape[-2:])
        loss, parts = depth_loss(prediction, gt, valid)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite training loss; refusing to save invalid model")
    return loss, parts


def accumulation_weight(index, batch_samples, dataset_samples, batch_size, accumulation):
    """Sample weighting makes accumulated batch-mean gradients a true group mean."""
    group_start = (index // accumulation) * accumulation
    group_samples = min(accumulation * batch_size, dataset_samples - group_start * batch_size)
    return batch_samples / group_samples


def train(args):
    set_seed(args.seed)
    if args.resume:
        args.checkpoint = args.resume
    model, device, state = load_model(args)
    precision = precision_for(args.precision, device)
    train_loader = loader_for(args, model, "train", True)
    val_loader = loader_for(args, model, "val")
    out = Path(args.out)
    config = vars(args).copy() | {
        "resolved_precision": precision,
        "protocol": protocol(args, "none"),
        "model_spec": model.model_spec,
    }
    optimizer = torch.optim.AdamW(
        model.optimizer_groups(args.backbone_lr, args.head_lr, args.weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=2, factor=0.5, min_lr=1e-7
    )
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    start_epoch = 1
    history = []
    best = float("inf")
    patience_rmse = float("inf")
    bad_epochs = 0
    updates = 0
    if args.resume:
        if Path(args.resume).resolve().parent != out.resolve() or not (out / "best.pt").is_file():
            raise ValueError("--resume must be last.pt in --out, with best.pt preserved beside it")
        if state.get("kind") != "resume":
            raise ValueError("Resume requires last.pt, not inference-only best.pt")
        for key in (
            "data",
            "train_mode",
            "batch_size",
            "accumulation",
            "head_lr",
            "backbone_lr",
            "weight_decay",
            "seed",
            "patience",
            "min_delta",
            "resolved_precision",
            "protocol",
        ):
            if config[key] != state["config"][key]:
                raise ValueError(f"Resume configuration mismatch: {key}")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        best = state["best_rmse"]
        patience_rmse = state["patience_rmse"]
        bad_epochs = state["bad_epochs"]
        updates = state["optimizer_updates"]
        start_epoch = state["epoch"] + 1
        if args.epochs < start_epoch:
            raise ValueError("--epochs is the total target and must exceed saved epoch")
        if bad_epochs >= args.patience:
            raise ValueError(
                "This run already reached early stopping; start a new experiment for a new schedule"
            )
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        train_loader.generator.set_state(state["loader_rng"])
        if device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    else:
        new_output(out)
        baseline = evaluate_loader(model, val_loader, device, "none")
        best = baseline["rmse"]
        patience_rmse = best
        save_json(
            {"metrics": baseline, "protocol": protocol(args, "none"), "model": model.model_spec},
            out / "baseline_val.json",
        )
        atomic_checkpoint(
            {
                "format": FORMAT,
                "kind": "inference",
                "model": model.state_dict(),
                "model_spec": model.model_spec,
                "epoch": 0,
                "best_rmse": best,
            },
            out / "best.pt",
        )
        print(
            f"Pretrained epoch 0 validation RMSE={best:.6f}; preserved as best candidate",
            flush=True,
        )
    save_json(config, out / "config.json")
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total = 0.0
        examples = 0
        epoch_updates = 0
        optimizer.zero_grad(set_to_none=True)
        for index, batch in enumerate(train_loader):
            # Weight microbatches by samples, including an undersized last batch.
            loss, _ = training_batch(model, batch, device, precision)
            weight = accumulation_weight(
                index,
                len(batch["name"]),
                len(train_loader.dataset),
                args.batch_size,
                args.accumulation,
            )
            scaler.scale(loss * weight).backward()
            total += loss.item() * len(batch["name"])
            examples += len(batch["name"])
            if (index + 1) % args.accumulation == 0 or index + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                if precision != "fp16" and not torch.isfinite(norm):
                    raise ValueError("Non-finite gradients")
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                stepped = scaler.get_scale() >= old_scale
                updates += int(stepped)
                epoch_updates += int(stepped)
                optimizer.zero_grad(set_to_none=True)
        if not epoch_updates:
            raise RuntimeError("No optimizer update succeeded this epoch")
        val = evaluate_loader(model, val_loader, device, "none")
        scheduler.step(val["rmse"])
        improved = val["rmse"] < best
        significant = val["rmse"] < patience_rmse - args.min_delta
        bad_epochs = 0 if significant else bad_epochs + 1
        if significant:
            patience_rmse = val["rmse"]
        if improved:
            best = val["rmse"]
        row = {
            "epoch": epoch,
            "train_loss": total / examples,
            "val_loss": val["loss"],
            "val_rmse": val["rmse"],
            "val_abs_rel": val["abs_rel"],
            "val_delta1": val["delta1"],
            "lr": max(g["lr"] for g in optimizer.param_groups),
            "optimizer_updates": epoch_updates,
            "seconds": time.perf_counter() - t0,
        }
        history.append(row)
        weights = {
            "format": FORMAT,
            "kind": "inference",
            "model": model.state_dict(),
            "model_spec": model.model_spec,
            "epoch": epoch,
            "best_rmse": best,
        }
        if improved:
            atomic_checkpoint(weights, out / "best.pt")
        resume = weights | {
            "kind": "resume",
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "config": config,
            "history": history,
            "bad_epochs": bad_epochs,
            "patience_rmse": patience_rmse,
            "optimizer_updates": updates,
            "torch_rng": torch.get_rng_state(),
            "python_rng": random.getstate(),
            "loader_rng": train_loader.generator.get_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        }
        atomic_checkpoint(resume, out / "last.pt")
        save_history(history, out / "history.csv")
        plot_history(out / "history.csv", out / "history.png")
        print(
            f"epoch={epoch} train_loss={row['train_loss']:.5f} val_rmse={val['rmse']:.5f} val_delta1={val['delta1']:.5f} lr={row['lr']:.3e} updates={epoch_updates} patience={bad_epochs}/{args.patience}",
            flush=True,
        )
        if bad_epochs >= args.patience:
            print("Early stopping; best checkpoint retained", flush=True)
            break
    save_json(
        {
            "best_val_rmse": best,
            "last_epoch": history[-1]["epoch"],
            "optimizer_updates": updates,
            "early_stopped": bad_epochs >= args.patience,
            "model": model.model_spec,
        },
        out / "summary.json",
    )


@torch.inference_mode()
def predict(args):
    model, device, state = load_model(args)
    model.eval()
    precision = precision_for(args.precision, device)
    with Image.open(args.image) as image:
        image = image.convert("RGB")
        rgb = np.asarray(image, dtype=np.float32) / 255
        inputs = model.prepare_image(image).unsqueeze(0).to(device)
    with autocast(device, precision):
        depth = restore_size(model(inputs), rgb.shape[:2])[0, 0].cpu().numpy()
    if not np.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError("Invalid predicted metric depth")
    out = new_output(args.out)
    np.save(out / "depth_m.npy", depth)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    axes[0].imshow(rgb)
    axes[0].set_title("RGB")
    im = axes[1].imshow(depth, cmap="magma", vmin=0.1, vmax=10)
    axes[1].set_title("Metric depth (m)")
    for ax in axes:
        ax.axis("off")
    fig.colorbar(im, ax=axes[1], extend="max")
    fig.savefig(out / "prediction.png", dpi=160)
    plt.close(fig)
    depth_to_pointcloud(rgb.transpose(2, 0, 1), depth, out / "pointcloud.ply", 10)
    save_json(
        {
            "model": model.model_spec,
            "precision": precision,
            "image": str(Path(args.image).resolve()),
            "shape": list(depth.shape),
            "units": "metres",
            "pointcloud_intrinsics": "NYU Kinect v1 scaled to image size; only valid for that camera",
        },
        out / "prediction.json",
    )
    print(out.resolve())


def benchmark(args):
    model, device, _ = load_model(args)
    model.eval()
    precision = precision_for(args.precision, device)
    ds = NYUDepthDataset(args.data, "train", processor=model.processor)
    samples = [ds[i] for i in range(max(args.batches))]
    report = {
        "model": model.model_spec,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "precision": precision,
        "scope": "model forward + native resize; excludes disk and preprocessing",
        "batches": [],
    }

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    for n in args.batches:
        inputs = torch.stack([s["pixel_values"] for s in samples[:n]]).to(device)
        try:
            with torch.inference_mode():
                for _ in range(2):
                    with autocast(device, precision):
                        pred = restore_size(model(inputs), samples[0]["depth"].shape[-2:])
                sync()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                times = []
                for _ in range(args.steps):
                    t = time.perf_counter()
                    with autocast(device, precision):
                        pred = restore_size(model(inputs), samples[0]["depth"].shape[-2:])
                    sync()
                    times.append(time.perf_counter() - t)
                assert torch.isfinite(pred).all()
            report["batches"].append(
                {
                    "batch_size": n,
                    "input_hw": list(inputs.shape[-2:]),
                    "median_ms": 1000 * float(np.median(times)),
                    "images_per_second": n / float(np.median(times)),
                    "peak_allocated_gib": (
                        torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
                    ),
                }
            )
            del pred
        except torch.cuda.OutOfMemoryError:
            report["batches"].append({"batch_size": n, "status": "CUDA OOM"})
            torch.cuda.empty_cache()
        del inputs
    if args.train_step:
        n = min(2, len(samples))
        batch = {
            key: torch.stack([s[key] for s in samples[:n]])
            for key in ("pixel_values", "depth", "valid")
        }
        model.train()
        optimizer = torch.optim.AdamW(model.optimizer_groups(1e-6, 1e-5, 1e-4))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        parameter = next(p for p in model.parameters() if p.requires_grad)
        before = parameter.detach().clone()
        scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
        for attempt in range(10):
            optimizer.zero_grad(set_to_none=True)
            loss, _ = training_batch(model, batch, device, precision)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            finite = bool(grads) and all(torch.isfinite(g).all() for g in grads)
            old = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if finite:
                break
            if precision != "fp16" or scaler.get_scale() >= old:
                raise RuntimeError("Invalid gradients")
        sync()
        if not finite or torch.equal(before, parameter.detach()):
            raise RuntimeError("No finite parameter update")
        report["training_step"] = {
            "batch_size": n,
            "mode": model.train_mode,
            "loss": loss.item(),
            "finite_gradients": True,
            "parameter_updated": True,
            "peak_allocated_gib": (
                torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
            ),
        }
    out = new_output(args.out)
    save_json(report, out / "benchmark.json")
    print(json.dumps(report, indent=2), flush=True)
    return report
