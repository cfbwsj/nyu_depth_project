"""A local, pretrained metric-depth model shared by training and inference.

Image preprocessing belongs to the pretrained checkpoint. Predictions are metres;
resizing predictions and choosing an evaluation depth range belong to the caller.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from PIL import Image
from torch import nn


class MetricDepthModel(nn.Module):
    """Depth Anything V2 indoor metric checkpoint, loaded entirely offline.

    ``head`` trains the DPT neck/head while keeping the pretrained backbone frozen
    and in evaluation mode. ``full`` also fine-tunes the backbone. ``forward``
    accepts normalized BCHW pixels from ``processor`` and returns B1HW metres at
    the model's working resolution; it never clips to the NYU evaluation limit.
    """

    def __init__(self, model_dir, train_mode="head", input_size=518):
        super().__init__()
        if (
            not isinstance(input_size, int)
            or isinstance(input_size, bool)
            or input_size < 28
            or input_size % 14
        ):
            raise ValueError(
                "input_size must be an integer >=28 and divisible by the backbone patch size 14"
            )
        directory = Path(model_dir).expanduser().resolve()
        required = ("config.json", "preprocessor_config.json", "provenance.json")
        missing = [name for name in required if not (directory / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Incomplete local metric checkpoint at {directory}: missing {', '.join(missing)}. "
                "Run scripts/download_model.py first. Runtime loading never downloads weights."
            )
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
        if (
            config.get("model_type") != "depth_anything"
            or config.get("depth_estimation_type") != "metric"
        ):
            raise ValueError(
                "Expected a Depth Anything metric checkpoint; relative-depth weights cannot produce metres"
            )
        if config.get("max_depth") != 20:
            raise ValueError(
                "Expected the indoor checkpoint's max_depth=20; do not replace it with NYU's 10 m evaluation cap"
            )
        if not provenance.get("model_id") or not provenance.get("revision"):
            raise ValueError(
                "provenance.json must identify the source model and immutable revision"
            )
        if not list(directory.glob("*.safetensors")):
            raise FileNotFoundError(
                f"No safetensors weights in {directory}; run scripts/download_model.py"
            )
        # Lazy import allows data validation and lightweight tests without loading
        # the Transformers vision stack or touching a model cache.
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.processor = AutoImageProcessor.from_pretrained(
            str(directory),
            local_files_only=True,
            trust_remote_code=False,
            use_fast=False,
            size={"height": input_size, "width": input_size},
            keep_aspect_ratio=True,
            ensure_multiple_of=14,
        )
        self.network = AutoModelForDepthEstimation.from_pretrained(
            str(directory),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        )
        if not hasattr(self.network, "backbone"):
            raise ValueError("This checkpoint does not expose the expected DINOv2 backbone")
        self.model_spec = {
            "architecture": "DepthAnythingV2MetricIndoor",
            "model_dir": str(directory),
            "model_id": provenance["model_id"],
            "revision": provenance["revision"],
            "license": provenance.get("license", "unknown"),
            "input_size": input_size,
            "patch_size": 14,
            "output_units": "metres",
            "model_max_depth": float(self.network.config.max_depth),
            "parameters": sum(p.numel() for p in self.network.parameters()),
        }
        self.set_train_mode(train_mode)

    def prepare_image(self, image: Image.Image) -> torch.Tensor:
        """Return a CPU CHW tensor using the checkpoint's RGB normalization."""
        if not isinstance(image, Image.Image):
            raise TypeError("prepare_image expects a PIL.Image")
        return self.processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"][0]

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if pixel_values.ndim != 4 or pixel_values.shape[1] != 3:
            raise ValueError("Expected normalized RGB tensor with shape [batch,3,height,width]")
        if any(size % 14 for size in pixel_values.shape[-2:]):
            raise ValueError(
                "Input height and width must be divisible by 14; use the checkpoint processor"
            )
        depth = self.network(pixel_values=pixel_values).predicted_depth
        return depth.unsqueeze(1)

    def set_train_mode(self, mode: str):
        if mode not in ("head", "full"):
            raise ValueError("train_mode must be 'head' or 'full'")
        self.train_mode = mode
        self.network.requires_grad_(True)
        if mode == "head":
            self.network.backbone.requires_grad_(False)
        self.model_spec["train_mode"] = mode
        self.model_spec["trainable_parameters"] = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )
        self.train(self.training)
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        if getattr(self, "train_mode", None) == "head":
            self.network.backbone.eval()
        return self

    def optimizer_groups(self, backbone_lr: float, head_lr: float, weight_decay: float):
        """Disjoint trainable groups, with no decay on biases or norm vectors."""
        if not all(math.isfinite(x) for x in (backbone_lr, head_lr, weight_decay)):
            raise ValueError("Optimizer settings must be finite")
        if backbone_lr <= 0 or head_lr <= 0 or weight_decay < 0:
            raise ValueError("Learning rates must be positive and weight_decay nonnegative")
        groups = {}
        for name, parameter in self.network.named_parameters():
            if not parameter.requires_grad:
                continue
            part = "backbone" if name.startswith("backbone.") else "head"
            decay = parameter.ndim > 1 and not name.endswith(".bias")
            key = (part, decay)
            if key not in groups:
                groups[key] = {
                    "params": [],
                    "lr": backbone_lr if part == "backbone" else head_lr,
                    "weight_decay": weight_decay if decay else 0.0,
                    "name": f"{part}_{'decay' if decay else 'no_decay'}",
                }
            groups[key]["params"].append(parameter)
        if not groups:
            raise ValueError("Model has no trainable parameters")
        return list(groups.values())
