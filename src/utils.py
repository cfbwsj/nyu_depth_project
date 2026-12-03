import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# NYU Kinect v1 intrinsics at 640x480. Scaled to the current output resolution.
NYU_FX, NYU_FY = 518.8579, 519.4696
NYU_CX, NYU_CY = 325.5824, 253.7362


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_history(rows, path):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_history(csv_path, out_path):
    with Path(csv_path).open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    epochs = [int(row["epoch"]) for row in rows]
    train_loss = [float(row["train_loss"]) for row in rows]
    val_loss = [float(row["val_loss"]) for row in rows]
    val_rmse = [float(row["val_rmse"]) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_loss, label="train")
    axes[0].plot(epochs, val_loss, label="validation")
    axes[0].set_title("Training loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, val_rmse, label="validation RMSE")
    axes[1].set_title("Validation RMSE")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_depth_visualization(rgb, target, pred, out_path, max_depth=10.0):
    rgb = np.clip(rgb.transpose(1, 2, 0), 0, 1)
    target = target.squeeze()
    pred = pred.squeeze()
    valid = np.isfinite(target) & (target > 0.1) & (target <= max_depth)
    error = np.where(valid, np.abs(pred - target), np.nan)
    fig = plt.figure(figsize=(15, 4.3), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=(1, 0.055))
    axes = [fig.add_subplot(grid[0, column]) for column in range(4)]
    axes[0].imshow(rgb)
    axes[0].set_title("RGB")
    axes[1].imshow(np.where(valid, target, np.nan), cmap="magma", vmin=0.1, vmax=max_depth)
    axes[1].set_title("Ground truth (m)")
    depth_im = axes[2].imshow(pred, cmap="magma", vmin=0.1, vmax=max_depth)
    axes[2].set_title("Prediction (m)")
    im = axes[3].imshow(error, cmap="inferno", vmin=0, vmax=2)
    axes[3].set_title("Absolute error (m)")
    fig.colorbar(
        depth_im,
        cax=fig.add_subplot(grid[1, 1:3]),
        orientation="horizontal",
        label="Depth (m), shared scale",
        extend="max",
    )
    fig.colorbar(
        im,
        cax=fig.add_subplot(grid[1, 3]),
        orientation="horizontal",
        label="Absolute error (m)",
        extend="max",
    )
    for ax in axes:
        ax.axis("off")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def depth_to_pointcloud(rgb_chw, depth, out_path, max_depth=10.0):
    h, w = depth.shape
    scale_x, scale_y = w / 640.0, h / 480.0
    fx, fy = NYU_FX * scale_x, NYU_FY * scale_y
    cx, cy = NYU_CX * scale_x, NYU_CY * scale_y
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth.astype(np.float32)
    valid = np.isfinite(z) & (z > 0.1) & (z <= max_depth)
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    points = np.stack((x[valid], -y[valid], z[valid]), axis=1)
    colors = np.clip(rgb_chw.transpose(1, 2, 0)[valid] * 255, 0, 255).astype(np.uint8)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for point, color in zip(points, colors):
            f.write(
                f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} "
                f"{color[0]} {color[1]} {color[2]}\n"
            )
    return points, colors
