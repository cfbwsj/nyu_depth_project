"""Export and runtime invariants not tied to the removed scratch CNNs."""

import numpy as np
import pytest
import torch
from src.engine import new_output, restore_size
from src.utils import depth_to_pointcloud


def test_prediction_returns_native_shape_and_preserves_constant_depth():
    prediction = torch.full((2, 1, 28, 42), 2.5, requires_grad=True)
    restored = restore_size(prediction, (48, 64))
    assert restored.shape == (2, 1, 48, 64)
    assert torch.allclose(restored, torch.full_like(restored, 2.5))
    restored.mean().backward()
    assert torch.isfinite(prediction.grad).all()


def test_output_refuses_to_overwrite_existing_artifact(tmp_path):
    (tmp_path / "best.pt").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        new_output(tmp_path)
    assert (tmp_path / "best.pt").read_bytes() == b"keep"


def test_pointcloud_units_and_camera_axis(tmp_path):
    depth = np.full((480, 640), 2.0, dtype=np.float32)
    rgb = np.ones((3, 480, 640), dtype=np.float32)
    points, colors = depth_to_pointcloud(rgb, depth, tmp_path / "cloud.ply")
    assert points.shape == (480 * 640, 3)
    assert np.all(points[:, 2] == 2)
    assert points[0, 0] < 0 and points[0, 1] > 0
    assert np.all(colors == 255)
