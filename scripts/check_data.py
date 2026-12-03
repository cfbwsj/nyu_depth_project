#!/usr/bin/env python3
"""Validate pairing, split isolation, PNG units and effective depth coverage."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import NYUDepthDataset


def check_dataset(root, expect_official_counts=False):
    root = Path(root).resolve()
    splits = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    if splits.get("metadata", {}).get("depth_scale") != 1000:
        raise ValueError("Expected depth_scale=1000 (millimetre PNG)")
    seen_images, seen_depths = set(), set()
    result = {}
    for split in ("train", "val", "test"):
        dataset = NYUDepthDataset(root, split)
        pixels = 0
        for index, item in enumerate(dataset.samples):
            paths = [(root / item[key]).resolve() for key in ("image", "depth")]
            for path, seen in zip(paths, (seen_images, seen_depths)):
                if not path.is_relative_to(root):
                    raise ValueError(f"Path outside dataset: {path}")
                if path in seen:
                    raise ValueError(f"Duplicate or overlapping split entry: {path}")
                seen.add(path)
            sample = dataset[index]
            count = int(sample["valid"].sum())
            if count == 0:
                raise ValueError(
                    f"No valid depth in {split}/{sample['name']}; expected millimetres"
                )
            pixels += count
        result[split] = {"samples": len(dataset), "valid_pixels_at_native_resolution": pixels}
    if expect_official_counts:
        if (
            result["train"]["samples"] + result["val"]["samples"] != 795
            or result["test"]["samples"] != 654
        ):
            raise ValueError("Official export must have 795 train+val and 654 test pairs")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--expect-official-counts", action="store_true")
    args = parser.parse_args()
    print(json.dumps(check_dataset(args.data, args.expect_official_counts), indent=2))
    print("Dataset check passed. Values alone cannot certify source provenance or scene isolation.")
