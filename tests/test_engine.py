"""Real tiny Transformers lifecycle; fixtures test plumbing, not NYU quality."""

import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from src.engine import train, evaluate, predict


def options(model_dir, data, out, **kwargs):
    base = dict(
        model_dir=str(model_dir),
        data=str(data),
        out=str(out),
        checkpoint=None,
        device="cpu",
        precision="none",
        input_size=28,
        batch_size=2,
        workers=0,
        train_mode="head",
        epochs=1,
        head_lr=1e-4,
        backbone_lr=1e-6,
        weight_decay=1e-4,
        accumulation=3,
        patience=5,
        min_delta=1e-4,
        seed=42,
        resume=None,
    )
    base.update(kwargs)
    return SimpleNamespace(**base)


def test_train_resume_evaluate_and_predict(tiny_model_dir, tiny_data_root, tmp_path):
    out = tmp_path / "run"
    args = options(tiny_model_dir, tiny_data_root, out)
    train(args)
    assert (out / "best.pt").is_file() and (out / "last.pt").is_file()
    initial = json.loads((out / "baseline_val.json").read_text())["metrics"]["rmse"]
    best = torch.load(out / "best.pt", weights_only=True, map_location="cpu")
    assert best["best_rmse"] <= initial
    last = torch.load(out / "last.pt", weights_only=True, map_location="cpu")
    assert last["optimizer_updates"] == 1
    args = options(tiny_model_dir, tiny_data_root, out, epochs=2, resume=str(out / "last.pt"))
    train(args)
    last = torch.load(out / "last.pt", weights_only=True, map_location="cpu")
    assert last["epoch"] == 2 and last["optimizer_updates"] == 2
    evaluation = options(
        tiny_model_dir,
        tiny_data_root,
        tmp_path / "evaluation",
        checkpoint=str(out / "best.pt"),
        split="test",
        max_samples=1,
    )
    result = evaluate(evaluation)
    assert result["metrics"]["samples"] == 2
    assert result["protocol"]["aggregation"].startswith("per-image")
    sample = json.loads((tiny_data_root / "splits.json").read_text())["test"][0]["image"]
    inference = options(
        tiny_model_dir,
        tiny_data_root,
        tmp_path / "prediction",
        checkpoint=str(out / "best.pt"),
        image=str(tiny_data_root / sample),
    )
    predict(inference)
    import numpy as np

    prediction = np.load(tmp_path / "prediction/depth_m.npy")
    assert prediction.shape == (48, 64) and np.isfinite(prediction).all()
    assert (tmp_path / "prediction/pointcloud.ply").is_file()
    with pytest.raises(FileExistsError):
        train(options(tiny_model_dir, tiny_data_root, out))
    with pytest.raises(ValueError, match="Resume configuration mismatch"):
        train(
            options(
                tiny_model_dir,
                tiny_data_root,
                out,
                epochs=3,
                resume=str(out / "last.pt"),
                batch_size=1,
            )
        )


def test_accumulated_uneven_microbatches_match_full_batch_gradient():
    from src.engine import accumulation_weight

    x = torch.arange(1.0, 8.0)
    expected = torch.tensor(1.7, requires_grad=True)
    ((expected * x - 2).square().mean()).backward()
    actual = torch.tensor(1.7, requires_grad=True)
    for i, microbatch in enumerate(x.split(2)):
        loss = (actual * microbatch - 2).square().mean()
        (loss * accumulation_weight(i, len(microbatch), len(x), 2, 4)).backward()
    assert torch.allclose(actual.grad, expected.grad)


def test_small_new_minimum_is_saved_without_resetting_patience(
    tiny_model_dir, tiny_data_root, tmp_path, monkeypatch
):
    import src.engine as engine

    evaluations = iter([1.0, 0.99995])

    def validation(*args, **kwargs):
        return dict(rmse=next(evaluations), loss=1.0, abs_rel=0.1, delta1=0.9)

    monkeypatch.setattr(engine, "evaluate_loader", validation)
    out = tmp_path / "small_improvement"
    train(options(tiny_model_dir, tiny_data_root, out, min_delta=0.001))
    best = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    last = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    assert best["epoch"] == 1 and best["best_rmse"] == 0.99995
    assert last["bad_epochs"] == 1 and last["patience_rmse"] == 1.0
