#!/usr/bin/env python3
"""CPU integration check using tiny temporary fixtures, never benchmark data."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")

    def run(script, *args):
        subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                       check=True, cwd=ROOT, env=env)

    with tempfile.TemporaryDirectory(prefix="nyu_smoke_") as temp:
        base = Path(temp)
        data = base / "data"
        for split, count in (("train", 10), ("val", 2)):
            for kind in ("images", "depth"):
                (data / kind / split).mkdir(parents=True)
            for i in range(count):
                rgb = np.full((48, 64, 3), 40 + i * 12, dtype=np.uint8)
                depth = np.full((48, 64), 1500 + i * 100, dtype=np.uint16)
                Image.fromarray(rgb).save(data / "images" / split / f"{i:03d}.png")
                Image.fromarray(depth).save(data / "depth" / split / f"{i:03d}.png")
        run("prepare_nyu.py", "--source", data)
        run("check_data.py", "--data", data)
        for model, loss in (("unet", "silog"), ("resunet", "full")):
            out = base / model
            common = ["--data", data, "--out", out, "--model", model, "--loss", loss,
                      "--height", 32, "--width", 48, "--batch-size", 2, "--workers", 0]
            run("train.py", *common, "--epochs", 1)
            run("train.py", *common, "--epochs", 2, "--resume", out / "last.pt")
            run("evaluate.py", "--data", data, "--checkpoint", out / "best.pt",
                "--out", out / "evaluation", "--batch-size", 2, "--workers", 0,
                "--max-samples", 1)
            run("predict.py", "--image", data / "images/val/000.png", "--checkpoint",
                out / "best.pt", "--out", out / "prediction")
            metrics = json.loads((out / "evaluation/metrics.json").read_text())
            assert metrics["samples"] == 2 and metrics["valid_pixels"] > 0
            assert len((out / "history.csv").read_text().splitlines()) == 3
            assert np.isfinite(np.load(out / "prediction/depth_m.npy")).all()
            assert (out / "prediction/pointcloud.ply").is_file()
        print("SMOKE TEST PASSED: prepare/check/train/resume/evaluate/predict for both models.")
        print("Temporary fixtures removed on exit. These are NOT NYU benchmark results.")


if __name__ == "__main__":
    main()
