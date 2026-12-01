import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import pytest
from src.models import build_model
from src.losses import depth_loss
from src.metrics import DepthMetricAccumulator, eigen_crop_mask
from src.utils import depth_to_pointcloud

torch.set_num_threads(2)


def test_models_return_metric_depth_shape():
    x = torch.rand(2, 3, 64, 80)
    for name in ("unet", "resunet"):
        model = build_model(name, max_depth=10.0)
        pred = model(x)
        assert pred.shape == (2, 1, 64, 80)
        assert torch.all(pred >= 0.1)
        assert torch.all(pred <= 10.0)


def test_loss_is_finite_and_masked():
    rgb = torch.rand(2, 3, 32, 32)
    target = torch.full((2, 1, 32, 32), 2.0)
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[:, :, :4, :] = False
    pred = torch.full_like(target, 2.2, requires_grad=True)
    loss, _ = depth_loss(pred, target, valid, rgb, "full")
    assert torch.isfinite(loss)
    loss.backward()
    assert pred.grad is not None


def test_metrics_and_eigen_crop():
    pred = torch.full((1, 1, 64, 80), 2.0)
    target = torch.full_like(pred, 2.0)
    valid = torch.ones_like(pred, dtype=torch.bool)
    meter = DepthMetricAccumulator()
    meter.update(pred, target, valid, use_eigen_crop=True)
    result = meter.compute()
    assert result["rmse"] == 0.0
    assert result["delta1"] == 1.0
    crop = eigen_crop_mask(64, 80, torch.device("cpu"))
    assert crop.shape == (1, 1, 64, 80)
    assert crop.sum() < crop.numel()


def test_pointcloud_export(tmp_path):
    rgb = np.ones((3, 8, 10), dtype=np.float32) * 0.5
    depth = np.ones((8, 10), dtype=np.float32) * 2.0
    points, colors = depth_to_pointcloud(rgb, depth, tmp_path / "sample.ply")
    assert points.shape == (80, 3)
    assert colors.shape == (80, 3)
    assert (tmp_path / "sample.ply").is_file()


def test_empty_metrics_fail_instead_of_reporting_perfect_error():
    with pytest.raises(ValueError, match="No valid"):
        DepthMetricAccumulator().compute()


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_prediction_fails(bad_value):
    target = torch.ones(1, 1, 32, 32)
    with pytest.raises(ValueError, match="Non-finite"):
        DepthMetricAccumulator().update(target * bad_value, target,
                                       torch.ones_like(target, dtype=torch.bool))


def test_half_precision_silog_has_finite_gradient():
    from src.losses import silog_loss
    target = torch.full((1, 1, 240, 320), 0.11)
    pred = torch.full_like(target, 9.9, dtype=torch.float16, requires_grad=True)
    loss = silog_loss(pred, target, torch.ones_like(target, dtype=torch.bool))
    loss.backward()
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss) and torch.isfinite(pred.grad).all()


def test_data_units_and_invalid_depth_format(tmp_path):
    import json
    from PIL import Image
    from src.data import NYUDepthDataset
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(tmp_path / "rgb.png")
    depth = np.full((32, 32), 2000, dtype=np.uint16)
    depth[0, 0] = 0
    Image.fromarray(depth).save(tmp_path / "depth.png")
    (tmp_path / "splits.json").write_text(json.dumps({"train": [{"image": "rgb.png", "depth": "depth.png"}]}))
    dataset = NYUDepthDataset(tmp_path, size=(32, 32))
    _, target, valid, _ = dataset[0]
    assert target[0, 1, 1] == 2.0 and not valid[0, 0, 0]
    Image.fromarray(np.ones((32, 32), dtype=np.uint8)).save(tmp_path / "depth.png")
    with pytest.raises(ValueError, match="uint16"):
        dataset[0]
