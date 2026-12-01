from pathlib import Path
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageEnhance


class NYUDepthDataset(Dataset):
    """Paired NYU RGB and uint16 depth PNGs described by splits.json.

    Expected image values: RGB uint8.
    Expected depth values: uint16 millimetres (converted to metres).
    """

    def __init__(self, root, split="train", size=(240, 320), max_depth=10.0,
                 augment=False, depth_scale=1000.0):
        self.root = Path(root).expanduser().resolve()
        split_file = self.root / "splits.json"
        if not split_file.is_file():
            raise FileNotFoundError(
                f"Missing {split_file}. Run: python scripts/prepare_nyu.py --source <NYU-PNG-root>"
            )
        with split_file.open("r", encoding="utf-8") as f:
            split_data = json.load(f)
        if split not in ("train", "val", "test") or split not in split_data:
            raise ValueError(f"Unknown split '{split}'. Available: {list(split_data)}")
        self.samples = split_data[split]
        if not self.samples:
            raise RuntimeError(f"Split '{split}' is empty in {split_file}")
        self.height, self.width = map(int, size)
        self.max_depth = float(max_depth)
        self.augment = augment
        self.depth_scale = float(depth_scale)
        if min(self.height, self.width) < 1 or self.max_depth <= 0.1 or self.depth_scale <= 0:
            raise ValueError("Invalid size, max_depth or depth_scale")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        item = self.samples[index]
        image_path = self.root / item["image"]
        depth_path = self.root / item["depth"]

        with Image.open(image_path) as image:
            rgb_image = image.convert("RGB")
        with Image.open(depth_path) as image:
            raw = np.asarray(image)
            if image.format != "PNG" or raw.ndim != 2 or raw.dtype.kind not in "ui" or raw.dtype.itemsize < 2:
                raise ValueError(f"Expected single-channel uint16 millimetre PNG: {depth_path}")
            if image.size != rgb_image.size:
                raise ValueError(f"RGB/depth dimensions differ: {image_path}")
            depth_image = image.copy()
        rgb_image = rgb_image.resize((self.width, self.height), Image.Resampling.BILINEAR)
        depth_image = depth_image.resize((self.width, self.height), Image.Resampling.NEAREST)

        rgb = np.asarray(rgb_image, dtype=np.float32) / 255.0
        depth_raw = np.asarray(depth_image)
        depth = depth_raw.astype(np.float32) / self.depth_scale

        if self.augment:
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
                depth = np.ascontiguousarray(depth[:, ::-1])
            if random.random() < 0.5:
                rgb = np.asarray(ImageEnhance.Brightness(Image.fromarray((rgb * 255).astype(np.uint8)))
                                 .enhance(random.uniform(0.85, 1.15)), dtype=np.float32) / 255.0

        valid = np.isfinite(depth) & (depth > 0.1) & (depth <= self.max_depth)
        depth = np.where(valid, depth, 0.0).astype(np.float32)

        rgb_tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()
        depth_tensor = torch.from_numpy(depth[None]).float()
        valid_tensor = torch.from_numpy(valid[None])
        return rgb_tensor, depth_tensor, valid_tensor, image_path.name
