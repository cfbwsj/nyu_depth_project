"""Offline tests cross the actual Transformers adapter, never a mock backbone."""

import json
from pathlib import Path
import sys

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import MetricDepthModel

torch.set_num_threads(2)


@pytest.fixture
def tiny_checkpoint(tiny_model_dir):
    return tiny_model_dir


def test_head_mode_keeps_backbone_frozen_and_updates_decoder(tiny_checkpoint):
    model = MetricDepthModel(tiny_checkpoint, input_size=56).train()
    assert not model.network.backbone.training
    assert all(not p.requires_grad for p in model.network.backbone.parameters())
    image = model.prepare_image(Image.new("RGB", (80, 60), (90, 120, 160)))
    assert image.shape == (3, 56, 70)
    depth = model(image.unsqueeze(0))
    assert depth.shape[:2] == (1, 1)
    assert torch.isfinite(depth).all() and (depth > 0).all() and (depth <= 20).all()
    depth.mean().backward()
    assert all(p.grad is None for p in model.network.backbone.parameters())
    assert any(
        p.grad is not None and torch.count_nonzero(p.grad) for p in model.network.head.parameters()
    )
    model.set_train_mode("full").train()
    assert model.network.backbone.training
    assert all(p.requires_grad for p in model.network.backbone.parameters())


def test_optimizer_groups_cover_trainable_parameters_once(tiny_checkpoint):
    model = MetricDepthModel(tiny_checkpoint, input_size=56, train_mode="full")
    groups = model.optimizer_groups(1e-6, 1e-5, 0.01)
    ids = [id(p) for group in groups for p in group["params"]]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in model.parameters() if p.requires_grad}
    assert {g["lr"] for g in groups} == {1e-6, 1e-5}
    for group in groups:
        if group["weight_decay"]:
            assert all(p.ndim > 1 for p in group["params"])
        else:
            assert all(p.ndim <= 1 for p in group["params"])
    model.set_train_mode("head")
    assert all(g["lr"] == 1e-5 for g in model.optimizer_groups(1e-6, 1e-5, 0.01))


def test_adapter_matches_raw_transformers_output_and_preserves_metric_scale(tiny_checkpoint):
    model = MetricDepthModel(tiny_checkpoint, input_size=56).eval()
    x = model.prepare_image(Image.new("RGB", (80, 60))).unsqueeze(0)
    with torch.inference_mode():
        wrapped = model(x)
        raw = model.network(pixel_values=x).predicted_depth.unsqueeze(1)
    assert torch.equal(wrapped, raw)
    assert model.model_spec["model_max_depth"] == 20


def test_rejects_relative_checkpoint(tiny_checkpoint):
    path = tiny_checkpoint / "config.json"
    config = json.loads(path.read_text())
    config["depth_estimation_type"] = "relative"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="relative-depth"):
        MetricDepthModel(tiny_checkpoint)


def test_rejects_modified_metric_range(tiny_checkpoint):
    path = tiny_checkpoint / "config.json"
    config = json.loads(path.read_text())
    config["max_depth"] = 10
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="max_depth=20"):
        MetricDepthModel(tiny_checkpoint)


def test_missing_weights_never_trigger_remote_fallback(tmp_path):
    with pytest.raises(FileNotFoundError, match="never downloads"):
        MetricDepthModel(tmp_path)
