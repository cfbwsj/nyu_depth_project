import torch


def eigen_crop_mask(height, width, device):
    """Standard NYU/Eigen crop scaled from the 480x640 image coordinates."""
    y1, y2 = int(round(45 / 480 * height)), int(round(471 / 480 * height))
    x1, x2 = int(round(41 / 640 * width)), int(round(601 / 640 * width))
    mask = torch.zeros((1, 1, height, width), dtype=torch.bool, device=device)
    mask[:, :, y1:y2, x1:x2] = True
    return mask


class DepthMetricAccumulator:
    def __init__(self):
        self.squared_error = 0.0
        self.absolute_error = 0.0
        self.absolute_relative = 0.0
        self.delta1 = 0.0
        self.count = 0

    @torch.no_grad()
    def update(self, pred, target, valid, use_eigen_crop=True):
        mask = valid.bool() & torch.isfinite(target) & (target > 0.1)
        if use_eigen_crop:
            mask = mask & eigen_crop_mask(target.shape[-2], target.shape[-1], target.device)
        p = pred[mask]
        t = target[mask].clamp_min(1e-3)
        if p.numel() == 0:
            return
        if not torch.isfinite(p).all():
            raise ValueError("Non-finite predicted depth on valid evaluation pixels")
        p = p.clamp_min(1e-3)
        error = p - t
        ratio = torch.maximum(p / t, t / p)
        self.squared_error += error.square().sum().item()
        self.absolute_error += error.abs().sum().item()
        self.absolute_relative += (error.abs() / t).sum().item()
        self.delta1 += (ratio < 1.25).sum().item()
        self.count += p.numel()

    def compute(self):
        if self.count == 0:
            raise ValueError("No valid depth pixels; check depth units, masks and crop")
        n = self.count
        return {
            "rmse": (self.squared_error / n) ** 0.5,
            "mae": self.absolute_error / n,
            "abs_rel": self.absolute_relative / n,
            "delta1": self.delta1 / n,
            "valid_pixels": self.count,
        }
