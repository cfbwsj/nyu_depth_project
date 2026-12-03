#!/usr/bin/env python3
"""Create reproducible train/validation/test lists for the NYU Depth V2 PNG export.

Expected source layout (the archive may contain one extra top-level directory):
  images/train, images/val, depth/train, depth/val
The source train split (795 images) is divided into train/validation. The source
val split (654 images) is preserved as the held-out Eigen test split.
"""
import argparse
import json
import random
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
DEPTH_EXTS = (".png",)


def locate_root(source: Path) -> Path:
    candidates = [source] + [p.parent for p in source.rglob("images") if p.is_dir()]
    for candidate in candidates:
        if all(
            (candidate / p).is_dir()
            for p in ("images/train", "images/val", "depth/train", "depth/val")
        ):
            return candidate
    raise FileNotFoundError(
        "Could not find images/{train,val} and depth/{train,val} under " + str(source)
    )


def pair_split(root: Path, source_split: str):
    image_dir = root / "images" / source_split
    depth_dir = root / "depth" / source_split
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    pairs = []
    missing = []
    for image in images:
        depth = next(
            (
                depth_dir / (image.stem + ext)
                for ext in DEPTH_EXTS
                if (depth_dir / (image.stem + ext)).is_file()
            ),
            None,
        )
        if depth is None:
            missing.append(image.name)
        else:
            pairs.append(
                {
                    "image": image.relative_to(root).as_posix(),
                    "depth": depth.relative_to(root).as_posix(),
                }
            )
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} RGB files have no matching depth map; first missing: {missing[:5]}"
        )
    if not pairs:
        raise RuntimeError(f"No paired images found in {image_dir}")
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Extracted NYU PNG archive directory")
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction of the 795-image training split reserved for validation",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0.05 <= args.val_ratio <= 0.3:
        parser.error("--val-ratio should be between 0.05 and 0.30")

    root = locate_root(Path(args.source).expanduser().resolve())
    source_train = pair_split(root, "train")
    source_test = pair_split(root, "val")
    rng = random.Random(args.seed)
    rng.shuffle(source_train)
    n_val = max(1, round(len(source_train) * args.val_ratio))
    splits = {
        "train": source_train[n_val:],
        "val": source_train[:n_val],
        "test": source_test,
        "metadata": {
            "dataset": "NYU Depth V2 labeled PNG export",
            "source_root": str(root),
            "seed": args.seed,
            "val_ratio": args.val_ratio,
            "depth_scale": 1000,
            "test_split": "source val / Eigen held-out test split",
        },
    }
    out_file = root / "splits.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(splits, f, ensure_ascii=False, indent=2)

    print(f"Dataset root : {root}")
    print(f"Train        : {len(splits['train'])}")
    print(f"Validation   : {len(splits['val'])}")
    print(f"Test         : {len(splits['test'])}")
    print(f"Split file   : {out_file}")
    if len(source_train) != 795 or len(source_test) != 654:
        print(
            "WARNING: expected 795 source-train and 654 source-test pairs. "
            "Check that the downloaded archive is the labeled NYU Depth V2 PNG export."
        )


if __name__ == "__main__":
    main()
