"""Small offline fixtures exercise the real metric model, never benchmark quality."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(2)


def build_tiny_model(directory):
    from transformers import (
        DepthAnythingConfig,
        DepthAnythingForDepthEstimation,
        Dinov2Config,
        DPTImageProcessor,
    )

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    backbone = Dinov2Config(
        image_size=56,
        patch_size=14,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        out_features=["stage1", "stage2", "stage3", "stage4"],
        reshape_hidden_states=False,
    )
    config = DepthAnythingConfig(
        backbone_config=backbone,
        reassemble_hidden_size=32,
        neck_hidden_sizes=[4, 8, 16, 32],
        fusion_hidden_size=16,
        head_hidden_size=8,
        depth_estimation_type="metric",
        max_depth=20,
    )
    DepthAnythingForDepthEstimation(config).save_pretrained(directory, safe_serialization=True)
    DPTImageProcessor(
        size={"height": 56, "width": 56}, keep_aspect_ratio=True, ensure_multiple_of=14
    ).save_pretrained(directory)
    (directory / "provenance.json").write_text(
        json.dumps(
            {
                "model_id": "test-only/tiny-random-fixture",
                "revision": "0" * 40,
                "license": "test-only",
            }
        )
    )
    return directory


def build_tiny_data(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    splits = {"metadata": {"dataset": "TEST FIXTURE ONLY", "depth_scale": 1000}}
    for split, count in (("train", 4), ("val", 2), ("test", 2)):
        splits[split] = []
        for kind in ("images", "depth"):
            (directory / kind / split).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            name = f"{split}_{i}.png"
            rgb = np.full((48, 64, 3), 70 + 20 * i, dtype=np.uint8)
            rgb[:, :32, 0] = 180
            depth = np.full((48, 64), 1500 + 200 * i, dtype=np.uint16)
            depth[:, 32:] += 500
            rgb_path, depth_path = f"images/{split}/{name}", f"depth/{split}/{name}"
            Image.fromarray(rgb).save(directory / rgb_path)
            Image.fromarray(depth).save(directory / depth_path)
            splits[split].append({"image": rgb_path, "depth": depth_path})
    (directory / "splits.json").write_text(json.dumps(splits, indent=2))
    return directory


@pytest.fixture
def tiny_model_dir(tmp_path):
    return build_tiny_model(tmp_path / "tiny-model")


@pytest.fixture
def tiny_data_root(tmp_path):
    return build_tiny_data(tmp_path / "tiny-data")
