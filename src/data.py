"""Native-resolution NYU RGB / metric-depth pairs and model-owned RGB processing."""

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset


class NYUDepthDataset(Dataset):
    """Read native ground truth; only ``processor`` resizes the network input.

    A processor must accept ``images=PIL.Image, return_tensors='pt'`` and return
    ``pixel_values`` with shape (1, 3, H, W). It should contain CPU preprocessing,
    not the model itself, so data-loader workers never initialize a GPU model.
    PNG depth is stored in millimetres; returned depth is in metres.
    """

    def __init__(self, root, split="train", processor=None, augment=False, max_depth=10.0):
        self.root = Path(root).expanduser().resolve()
        self.max_depth = float(max_depth)
        if not math.isfinite(self.max_depth) or self.max_depth <= 0.1:
            raise ValueError("max_depth must be finite and greater than 0.1 metres")
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split!r}")
        split_file = self.root / "splits.json"
        if not split_file.is_file():
            raise FileNotFoundError(f"Missing {split_file}; run scripts/prepare_nyu.py first")
        manifest = json.loads(split_file.read_text(encoding="utf-8"))
        if manifest.get("metadata", {}).get("depth_scale", 1000) != 1000:
            raise ValueError("NYU PNG depth must have depth_scale=1000 (millimetres)")
        samples = manifest.get(split)
        if not isinstance(samples, list) or not samples:
            raise ValueError(f"Split {split!r} must contain a non-empty list of pairs")
        self.samples = samples
        self.processor = processor
        self.augment = bool(augment)
        for item in self.samples:
            if not isinstance(item, dict) or not all(
                isinstance(item.get(k), str) for k in ("image", "depth")
            ):
                raise ValueError("Each split entry must contain image and depth path strings")
            self._path(item["image"])
            self._path(item["depth"])

    def _path(self, value):
        path = (self.root / value).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Dataset path escapes data root: {value}")
        return path

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        item = self.samples[index]
        image_path, depth_path = self._path(item["image"]), self._path(item["depth"])
        with Image.open(image_path) as image:
            rgb_image = image.convert("RGB")
        with Image.open(depth_path) as image:
            raw = np.asarray(image)
            # Pillow versions can expose 16-bit PNGs as uint16 or int32 mode I.
            if (
                image.format != "PNG"
                or image.mode not in ("I;16", "I;16L", "I;16B", "I")
                or raw.ndim != 2
                or raw.dtype.kind not in "ui"
                or raw.dtype.itemsize < 2
                or np.any(raw < 0)
                or np.any(raw > 65535)
            ):
                raise ValueError(f"Expected single-channel uint16 millimetre PNG: {depth_path}")
            if image.size != rgb_image.size:
                raise ValueError(f"RGB/depth dimensions differ: {image_path}")
            depth = raw.astype(np.float32) / 1000.0

        if self.augment:
            if random.random() < 0.5:
                rgb_image = rgb_image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                depth = np.ascontiguousarray(depth[:, ::-1])
            if random.random() < 0.5:
                rgb_image = ImageEnhance.Brightness(rgb_image).enhance(random.uniform(0.85, 1.15))

        rgb = np.asarray(rgb_image, dtype=np.float32) / 255.0
        rgb_tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        valid = np.isfinite(depth) & (depth > 0.1) & (depth <= self.max_depth)
        depth = np.where(valid, depth, 0.0).astype(np.float32)
        if self.processor is None:
            pixel_values = rgb_tensor.clone()
        else:
            values = self.processor(images=rgb_image, return_tensors="pt")["pixel_values"]
            if (
                not isinstance(values, torch.Tensor)
                or values.ndim != 4
                or values.shape[:2] != (1, 3)
            ):
                raise ValueError("Processor must return pixel_values with shape (1, 3, H, W)")
            pixel_values = values[0]
        if not torch.isfinite(pixel_values).all():
            raise ValueError(f"Non-finite processed RGB: {image_path}")
        return {
            "pixel_values": pixel_values,
            "depth": torch.from_numpy(np.ascontiguousarray(depth[None])),
            "valid": torch.from_numpy(np.ascontiguousarray(valid[None])),
            "rgb": rgb_tensor,
            "name": image_path.name,
        }
