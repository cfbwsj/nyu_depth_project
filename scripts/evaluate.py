#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader
from src.data import NYUDepthDataset
from src.models import build_model
from src.metrics import DepthMetricAccumulator
from src.utils import save_json, save_depth_visualization, depth_to_pointcloud


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained model on the NYU held-out test split")
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="outputs/nyu_test")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=8,
                        help="Number of qualitative examples to save; metrics use the full split")
    parser.add_argument("--no-eigen-crop", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.batch_size < 1 or args.workers < 0 or args.max_samples < 0:
        parser.error("batch-size must be positive; workers and max-samples must be nonnegative")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["model_name"],
                        min_depth=checkpoint.get("min_depth", 0.1),
                        max_depth=checkpoint["max_depth"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    dataset = NYUDepthDataset(args.data, "test",
                              (checkpoint["height"], checkpoint["width"]),
                              checkpoint["max_depth"])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")

    metrics = DepthMetricAccumulator()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    saved = 0
    with torch.no_grad():
        for rgb, depth, valid, names in loader:
            pred = model(rgb.to(device)).cpu()
            metrics.update(pred, depth, valid, use_eigen_crop=not args.no_eigen_crop)
            for i in range(rgb.shape[0]):
                if saved >= args.max_samples:
                    break
                rgb_np = rgb[i].numpy()
                gt_np = depth[i, 0].numpy()
                pred_np = pred[i, 0].numpy()
                sample_dir = out / f"sample_{saved:02d}"
                sample_dir.mkdir(parents=True, exist_ok=True)
                save_depth_visualization(rgb_np, gt_np, pred_np,
                                         sample_dir / "depth_comparison.png",
                                         checkpoint["max_depth"])
                np.save(sample_dir / "pred_depth_m.npy", pred_np)
                if saved == 0:
                    depth_to_pointcloud(rgb_np, pred_np,
                                        sample_dir / "pred_pointcloud.ply",
                                        checkpoint["max_depth"])
                saved += 1

    result = metrics.compute() | {
        "split": "test",
        "samples": len(dataset),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "model": checkpoint["model_name"],
        "loss": checkpoint.get("loss_name", "unknown"),
        "evaluation_crop": "none" if args.no_eigen_crop else "Eigen crop",
        "scale_alignment": "none",
        "height": checkpoint["height"], "width": checkpoint["width"],
        "min_depth_exclusive": 0.1, "max_depth_inclusive": checkpoint["max_depth"],
        "aggregation": "global valid-pixel weighting (not per-image averaging)",
    }
    save_json(result, out / "metrics.json")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Visual examples: {saved} | Results: {out.resolve()}")


if __name__ == "__main__":
    main()
