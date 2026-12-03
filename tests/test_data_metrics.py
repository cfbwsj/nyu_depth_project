"""Offline behavioral checks for native-depth data, published metrics and losses."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import NYUDepthDataset
from src.losses import depth_loss, gradient_matching_loss, masked_l1, silog_loss
from src.metrics import DepthMetricAccumulator, eigen_crop_mask

torch.set_num_threads(2)


def paired_fixture(root, depth=None):
    rgb = np.zeros((8, 12, 3), dtype=np.uint8)
    rgb[:, :6, 0] = 255
    if depth is None:
        depth = np.full((8, 12), 2000, dtype=np.uint16)
    Image.fromarray(rgb).save(root / "rgb.png")
    Image.fromarray(depth).save(root / "depth.png")
    pair = {"image": "rgb.png", "depth": "depth.png"}
    (root / "splits.json").write_text(
        json.dumps(
            {"train": [pair], "val": [pair], "test": [pair], "metadata": {"depth_scale": 1000}}
        )
    )
    return rgb


def test_processor_changes_only_input_not_ground_truth(tmp_path):
    raw = np.full((8, 12), 2000, dtype=np.uint16)
    raw[0, :4] = [0, 100, 10000, 10001]
    paired_fixture(tmp_path, raw)
    calls = []

    def processor(*, images, return_tensors):
        calls.append((images.size, return_tensors))
        return {"pixel_values": torch.full((1, 3, 14, 28), 0.5)}

    sample = NYUDepthDataset(tmp_path, processor=processor)[0]
    assert calls == [((12, 8), "pt")]
    assert sample["pixel_values"].shape == (3, 14, 28)
    assert sample["depth"].shape == sample["valid"].shape == (1, 8, 12)
    assert sample["rgb"].shape == (3, 8, 12)
    assert sample["valid"][0, 0, :4].tolist() == [False, False, True, False]
    assert sample["depth"][0, 0, :4].tolist() == [0.0, 0.0, 10.0, 0.0]
    assert sample["depth"][0, 2, 2] == 2.0
    assert sample["rgb"][0, 2, 2] == 1.0
    assert sample["name"] == "rgb.png"


def test_augmentation_keeps_rgb_and_depth_aligned(tmp_path, monkeypatch):
    depth = np.full((8, 12), 2000, dtype=np.uint16)
    depth[:, :6] = 1000
    paired_fixture(tmp_path, depth)
    values = iter([0.0, 1.0])  # Flip, do not brighten.
    monkeypatch.setattr("src.data.random.random", lambda: next(values))
    sample = NYUDepthDataset(tmp_path, augment=True)[0]
    assert sample["depth"][0, 3, 1] == 2.0 and sample["depth"][0, 3, 9] == 1.0
    assert sample["rgb"][0, 3, 1] == 0 and sample["rgb"][0, 3, 9] == 1
    assert torch.equal(sample["pixel_values"], sample["rgb"])


def test_bad_depth_format_and_pair_size_rejected(tmp_path):
    paired_fixture(tmp_path, np.full((8, 12), 2, dtype=np.uint8))
    with pytest.raises(ValueError, match="uint16"):
        NYUDepthDataset(tmp_path)[0]
    Image.fromarray(np.full((4, 12), 2000, dtype=np.uint16)).save(tmp_path / "depth.png")
    with pytest.raises(ValueError, match="dimensions differ"):
        NYUDepthDataset(tmp_path)[0]


def test_manifest_depth_scale_and_split_validation(tmp_path):
    paired_fixture(tmp_path)
    with pytest.raises(ValueError, match="Unknown split"):
        NYUDepthDataset(tmp_path, split="heldout")
    manifest = json.loads((tmp_path / "splits.json").read_text())
    manifest["metadata"]["depth_scale"] = 1
    (tmp_path / "splits.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="depth_scale"):
        NYUDepthDataset(tmp_path)


@pytest.mark.parametrize("escape", ["../outside.png", "/tmp/nyu-outside.png"])
def test_path_escape_rejected_before_reading(tmp_path, escape):
    paired_fixture(tmp_path)
    (tmp_path / "splits.json").write_text(
        json.dumps({"train": [{"image": escape, "depth": "depth.png"}]})
    )
    with pytest.raises(ValueError, match="escapes"):
        NYUDepthDataset(tmp_path)


def test_symlink_escape_rejected(tmp_path):
    paired_fixture(tmp_path)
    (tmp_path / "linked.png").symlink_to(tmp_path.parent / "outside.png")
    (tmp_path / "splits.json").write_text(
        json.dumps({"train": [{"image": "linked.png", "depth": "depth.png"}]})
    )
    with pytest.raises(ValueError, match="escapes"):
        NYUDepthDataset(tmp_path)


def test_native_eigen_crop_coordinates():
    mask = eigen_crop_mask(480, 640, "cpu")
    assert mask.shape == (1, 1, 480, 640)
    assert mask.sum() == 426 * 560
    assert mask[0, 0, 45, 41] and mask[0, 0, 470, 600]
    assert not mask[0, 0, 44, 41] and not mask[0, 0, 471, 600]
    assert not mask[0, 0, 45, 40] and not mask[0, 0, 45, 601]


def test_metrics_are_image_averages_not_pixel_weighted():
    target = torch.ones(2, 1, 1, 2)
    pred = torch.tensor([[[[1.0, 1.0]]], [[[3.0, 3.0]]]])
    valid = torch.tensor([[[[True, False]]], [[[True, True]]]])
    meter = DepthMetricAccumulator()
    meter.update(pred, target, valid, use_eigen_crop=False)
    result = meter.compute()
    assert result["rmse"] == pytest.approx(1.0)
    assert result["global_rmse"] == pytest.approx(math.sqrt(8 / 3))
    assert result["mae"] == result["abs_rel"] == pytest.approx(1.0)
    assert result["sq_rel"] == pytest.approx(2.0)
    assert result["rmse_log"] == pytest.approx(math.log(3) / 2)
    assert result["log10"] == pytest.approx(math.log10(3) / 2)
    assert result["delta1"] == result["delta2"] == result["delta3"] == 0.5
    assert result["samples"] == 2 and result["valid_pixels"] == 3
    individually = DepthMetricAccumulator()
    for i in range(2):
        individually.update(
            pred[i : i + 1], target[i : i + 1], valid[i : i + 1], use_eigen_crop=False
        )
    assert individually.compute() == result


def test_prediction_clipping_and_invalid_gt():
    target = torch.tensor([[[[1.0, 2.0, float("nan"), 11.0]]]])
    pred = torch.tensor([[[[-2.0, 20.0, float("nan"), float("inf")]]]])
    meter = DepthMetricAccumulator()
    meter.update(pred, target, torch.ones_like(target, dtype=torch.bool), use_eigen_crop=False)
    result = meter.compute()
    assert result["valid_pixels"] == 2
    assert result["mae"] == pytest.approx((0.9 + 8) / 2)
    assert result["rmse"] == pytest.approx(math.sqrt((0.9**2 + 8**2) / 2))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_valid_predictions_rejected(value):
    target = torch.ones(1, 1, 8, 12)
    with pytest.raises(ValueError, match="Non-finite"):
        DepthMetricAccumulator().update(
            target * value, target, torch.ones_like(target, dtype=torch.bool)
        )


def test_empty_metrics_fail_and_shape_mismatch_rejected():
    meter = DepthMetricAccumulator()
    target = torch.ones(1, 1, 8, 12)
    meter.update(target, target, torch.zeros_like(target, dtype=torch.bool))
    with pytest.raises(ValueError, match="No valid"):
        meter.compute()
    with pytest.raises(ValueError, match="share shape"):
        meter.update(target[..., :-1], target, torch.ones_like(target, dtype=torch.bool))


def test_losses_have_finite_gradients_and_ignore_invalid_pixels():
    pred = torch.full((2, 1, 8, 12), 2.2, requires_grad=True)
    target = torch.full_like(pred, 2.0)
    valid = torch.ones_like(pred, dtype=torch.bool)
    valid[:, :, :, :2] = False
    target[:, :, :, :2] = float("nan")
    total, parts = depth_loss(pred, target, valid)
    assert set(parts) == {"silog", "l1", "gradient"}
    assert torch.isfinite(total) and total > 0
    total.backward()
    assert torch.isfinite(pred.grad).all()
    assert pred.grad[:, :, :, :2].eq(0).all()
    assert torch.count_nonzero(pred.grad[:, :, :, 2:]) > 0


def test_per_image_loss_and_exact_match_and_empty_masks():
    pred = torch.tensor([[[[1.0, 7.0]]], [[[3.0, 3.0]]]], requires_grad=True)
    target = torch.ones_like(pred)
    valid = torch.tensor([[[[True, False]]], [[[True, True]]]])
    assert masked_l1(pred, target, valid).item() == pytest.approx(1.0)
    expected = (
        sum(silog_loss(pred[i : i + 1], target[i : i + 1], valid[i : i + 1]) for i in range(2)) / 2
    )
    assert torch.allclose(silog_loss(pred, target, valid), expected)
    same = torch.ones(1, 1, 4, 4, requires_grad=True)
    loss, _ = depth_loss(same, same.detach(), torch.ones_like(same, dtype=torch.bool))
    assert loss == 0
    loss.backward()
    assert torch.isfinite(same.grad).all()
    empty = torch.full((1, 1, 4, 4), float("nan"), requires_grad=True)
    loss, _ = depth_loss(empty, empty.detach(), torch.zeros_like(empty, dtype=torch.bool))
    assert loss == 0
    loss.backward()
    assert torch.isfinite(empty.grad).all() and empty.grad.eq(0).all()


def test_gradient_matching_preserves_true_edges_and_masks_holes():
    target = torch.ones(1, 1, 8, 12)
    target[:, :, :, 6:] = 3.0
    valid = torch.ones_like(target, dtype=torch.bool)
    assert gradient_matching_loss(target, target, valid) == 0
    assert gradient_matching_loss(torch.ones_like(target), target, valid) > 0
    pred = torch.tensor([[[[2.0, float("nan"), 4.0]]]], requires_grad=True)
    truth = torch.tensor([[[[1.0, float("nan"), 3.0]]]])
    mask = torch.tensor([[[[True, False, True]]]])
    loss = gradient_matching_loss(pred, truth, mask)
    assert loss == 0
    loss.backward()
    assert torch.isfinite(pred.grad).all()


def test_half_precision_silog_backward_is_finite():
    pred = torch.full((1, 1, 32, 32), 9.9, dtype=torch.float16, requires_grad=True)
    target = torch.full_like(pred, 0.11)
    loss = silog_loss(pred, target, torch.ones_like(pred, dtype=torch.bool))
    loss.backward()
    assert loss.dtype == torch.float32 and torch.isfinite(pred.grad).all()
