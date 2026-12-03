"""NYU metrics: image-wise averages, plus explicitly named global RMSE."""

import math

import torch


def eigen_crop_mask(height, width, device):
    """NYU Eigen crop [45:471, 41:601] at native 480×640 resolution."""
    y1, y2 = int(round(45 / 480 * height)), int(round(471 / 480 * height))
    x1, x2 = int(round(41 / 640 * width)), int(round(601 / 640 * width))
    mask = torch.zeros((1, 1, height, width), dtype=torch.bool, device=device)
    mask[:, :, y1:y2, x1:x2] = True
    return mask


class DepthMetricAccumulator:
    """Accumulate one vote per valid image, independent of batch boundaries.

    Ground truth uses ``min_depth < gt <= max_depth``. Predictions are clipped
    to [min_depth, max_depth] after rejecting nonfinite values on valid pixels.
    Empty images are skipped; ``samples`` counts images with valid pixels.
    ``global_rmse`` is a separate pixel-weighted diagnostic, not ``rmse``.
    """

    NAMES = ("rmse", "mae", "abs_rel", "sq_rel", "rmse_log", "log10", "delta1", "delta2", "delta3")

    def __init__(self, min_depth=0.1, max_depth=10.0):
        self.min_depth, self.max_depth = float(min_depth), float(max_depth)
        if not (
            math.isfinite(self.min_depth)
            and math.isfinite(self.max_depth)
            and 0 < self.min_depth < self.max_depth
        ):
            raise ValueError("Depth bounds must be finite and 0 < min_depth < max_depth")
        self.totals = dict.fromkeys(self.NAMES, 0.0)
        self.squared_error = 0.0
        self.count = 0
        self.samples = 0

    @torch.no_grad()
    def update(self, pred, target, valid, use_eigen_crop=True):
        if (
            pred.shape != target.shape
            or valid.shape != target.shape
            or target.ndim != 4
            or target.shape[1] != 1
        ):
            raise ValueError("pred, target and valid must share shape (B, 1, H, W)")
        mask = (
            valid.bool()
            & torch.isfinite(target)
            & (target > self.min_depth)
            & (target <= self.max_depth)
        )
        if use_eigen_crop:
            mask = mask & eigen_crop_mask(target.shape[-2], target.shape[-1], target.device)
        for prediction, truth, image_mask in zip(pred, target, mask):
            p, t = prediction[image_mask], truth[image_mask]
            if p.numel() == 0:
                continue
            if not torch.isfinite(p).all():
                raise ValueError("Non-finite predicted depth on valid evaluation pixels")
            p = p.double().clamp(self.min_depth, self.max_depth)
            t = t.double()
            error = p - t
            squared = error.square()
            ratio = torch.maximum(p / t, t / p)
            values = {
                "rmse": squared.mean().sqrt(),
                "mae": error.abs().mean(),
                "abs_rel": (error.abs() / t).mean(),
                "sq_rel": (squared / t).mean(),
                "rmse_log": (p.log() - t.log()).square().mean().sqrt(),
                "log10": (p.log10() - t.log10()).abs().mean(),
                "delta1": (ratio < 1.25).double().mean(),
                "delta2": (ratio < 1.25**2).double().mean(),
                "delta3": (ratio < 1.25**3).double().mean(),
            }
            for name, value in values.items():
                self.totals[name] += value.item()
            self.squared_error += squared.sum().item()
            self.count += p.numel()
            self.samples += 1

    def compute(self):
        if not self.samples:
            raise ValueError("No valid depth pixels; check depth units, masks and crop")
        return {name: total / self.samples for name, total in self.totals.items()} | {
            "global_rmse": math.sqrt(self.squared_error / self.count),
            "samples": self.samples,
            "valid_pixels": self.count,
        }
