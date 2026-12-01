#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.models import build_model
from src.utils import depth_to_pointcloud


def main():
    parser = argparse.ArgumentParser(description="Predict a metric depth map from one RGB image")
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="outputs/single_image")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_model(ckpt["model_name"], min_depth=ckpt.get("min_depth", 0.1),
                        max_depth=ckpt["max_depth"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    height, width = ckpt["height"], ckpt["width"]
    image = Image.open(args.image).convert("RGB").resize(
        (width, height), Image.Resampling.BILINEAR)
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
    with torch.no_grad():
        depth = model(tensor)[0, 0].cpu().numpy()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "depth_m.npy", depth)
    plt.imsave(out / "depth.png", depth, cmap="magma", vmin=0.1,
               vmax=ckpt["max_depth"])
    depth_to_pointcloud(rgb.transpose(2, 0, 1), depth,
                        out / "pointcloud.ply", ckpt["max_depth"])
    print(f"Saved depth map and point cloud to {out.resolve()}")


if __name__ == "__main__":
    main()
