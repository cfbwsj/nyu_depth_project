#!/usr/bin/env python3
import argparse
import json
import sys
import time
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader
from src.data import NYUDepthDataset
from src.models import build_model
from src.losses import depth_loss
from src.metrics import DepthMetricAccumulator
from src.utils import set_seed, save_history, save_json, plot_history


def run_epoch(model, loader, device, optimizer=None, loss_mode="full", scaler=None,
              use_amp=False):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    batches = 0
    metrics = DepthMetricAccumulator()

    for rgb, depth, valid, _ in loader:
        rgb = rgb.to(device, non_blocking=True)
        depth = depth.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.cuda.amp.autocast(enabled=use_amp):
                pred = model(rgb)
                loss, _ = depth_loss(pred, depth, valid, rgb, loss_mode)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss; inspect data and reduce learning rate")
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()

        loss_sum += float(loss.detach().item())
        batches += 1
        metrics.update(pred.detach(), depth, valid, use_eigen_crop=True)

    result = metrics.compute()
    result["loss"] = loss_sum / max(batches, 1)
    return result


def main():
    parser = argparse.ArgumentParser(description="Train monocular depth estimation on NYU Depth V2")
    parser.add_argument("--data", required=True, help="NYU dataset root containing splits.json")
    parser.add_argument("--out", default="runs/nyu_resunet_full")
    parser.add_argument("--model", choices=["unet", "resunet"], default="resunet")
    parser.add_argument("--loss", choices=["silog", "full"], default="full")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--max-depth", type=float, default=10.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision")
    parser.add_argument("--resume", help="Resume from last.pt in the same output directory")
    args = parser.parse_args()

    if min(args.height, args.width) < 32 or args.height % 16 or args.width % 16:
        parser.error("height and width must be >=32 and divisible by 16")
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.max_depth <= 0.1 or args.lr <= 0:
        parser.error("Invalid epochs, batch-size, workers, max-depth or lr")
    torch.set_num_threads(4)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and any((out / name).exists() for name in ("config.json", "best.pt", "last.pt")):
        parser.error("Output contains a previous run; choose a new --out or use --resume")

    train_set = NYUDepthDataset(args.data, "train", (args.height, args.width),
                                args.max_depth, augment=True)
    val_set = NYUDepthDataset(args.data, "val", (args.height, args.width), args.max_depth)
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=pin_memory,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=pin_memory,
                            persistent_workers=args.workers > 0)

    model = build_model(args.model, max_depth=args.max_depth).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-6
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    config = vars(args) | {
        "device": str(device), "amp": use_amp,
        "train_samples": len(train_set), "val_samples": len(val_set),
        "depth_scale": 1000, "metric_crop": "Eigen crop",
        "split_sha256": hashlib.sha256((Path(args.data) / "splits.json").read_bytes()).hexdigest(),
    }
    print(f"Device: {device} | AMP: {use_amp}")
    print(f"Samples: train={len(train_set)}, val={len(val_set)}")

    best_rmse = float("inf")
    history = []
    start_epoch = 1
    elapsed_before = 0.0
    if args.resume:
        if Path(args.resume).resolve().parent != out.resolve():
            parser.error("--resume must be last.pt in the same --out directory")
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if not all(key in state for key in ("optimizer", "scheduler", "scaler", "config", "history")):
            parser.error("Use last.pt for resume; best.pt only contains inference weights")
        for key in ("model", "loss", "height", "width", "max_depth", "seed", "batch_size", "lr", "weight_decay", "split_sha256"):
            if config[key] != state["config"][key]:
                parser.error(f"Resume configuration mismatch: {key}")
        if not (out / "best.pt").is_file():
            parser.error("Keep best.pt alongside last.pt when resuming")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
        best_rmse = state["best_val_rmse"]
        start_epoch = state["epoch"] + 1
        elapsed_before = state.get("elapsed_seconds", 0.0)
        if args.epochs < start_epoch:
            parser.error("--epochs is the total target and must exceed the saved epoch")
    save_json(config, out / "config.json")
    start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        train_result = run_epoch(model, train_loader, device, optimizer,
                                 args.loss, scaler, use_amp)
        val_result = run_epoch(model, val_loader, device, None, args.loss, scaler, False)
        scheduler.step(val_result["rmse"])
        row = {
            "epoch": epoch,
            "train_loss": train_result["loss"],
            "val_loss": val_result["loss"],
            "val_rmse": val_result["rmse"],
            "val_abs_rel": val_result["abs_rel"],
            "val_delta1": val_result["delta1"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(" | ".join(f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in row.items()), flush=True)
        improved = val_result["rmse"] < best_rmse
        if improved:
            best_rmse = val_result["rmse"]
        weights = {
                "model": model.state_dict(),
                "model_name": args.model,
                "loss_name": args.loss,
                "min_depth": 0.1,
                "max_depth": args.max_depth,
                "height": args.height,
                "width": args.width,
                "epoch": epoch,
                "best_val_rmse": best_rmse,
            }
        if improved:
            torch.save(weights, out / "best.pt.tmp")
            (out / "best.pt.tmp").replace(out / "best.pt")
        state = weights | {"optimizer": optimizer.state_dict(),
                           "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                           "config": config, "history": history,
                           "elapsed_seconds": elapsed_before + time.time() - start}
        torch.save(state, out / "last.pt.tmp")
        (out / "last.pt.tmp").replace(out / "last.pt")
        save_history(history, out / "history.csv")

    save_history(history, out / "history.csv")
    plot_history(out / "history.csv", out / "history.png")
    save_json({"best_val_rmse": best_rmse, "epochs": args.epochs,
               "elapsed_seconds": elapsed_before + time.time() - start, "device": str(device)},
              out / "summary.json")
    print(f"Best validation RMSE: {best_rmse:.4f} m")
    print(f"Checkpoint: {(out / 'best.pt').resolve()}")


if __name__ == "__main__":
    main()
