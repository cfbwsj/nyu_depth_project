"""Metric supervision with masked per-image SILog and depth-gradient matching."""

import math

import torch


def _inputs(pred, target, valid):
    if (
        pred.shape != target.shape
        or valid.shape != target.shape
        or pred.ndim != 4
        or pred.shape[1] != 1
    ):
        raise ValueError("pred, target and valid must share shape (B, 1, H, W)")
    p, t = pred.float(), target.float()
    mask = valid.bool() & torch.isfinite(t) & (t > 0)
    if not torch.isfinite(p[mask]).all():
        raise ValueError("Non-finite predicted depth on valid supervision pixels")
    # Invalid pixels may contain NaN/Inf; sanitizing before arithmetic avoids
    # undefined backward expressions even when the corresponding loss is masked.
    p = torch.where(mask, p, torch.zeros_like(p))
    t = torch.where(mask, t, torch.zeros_like(t))
    return p, t, mask


def _average_or_zero(losses, pred):
    return torch.stack(losses).mean() if losses else pred.sum() * 0.0


def masked_l1(pred, target, valid):
    p, t, mask = _inputs(pred, target, valid)
    losses = [(a[m] - b[m]).abs().mean() for a, b, m in zip(p, t, mask) if m.any()]
    return _average_or_zero(losses, p)


def silog_loss(pred, target, valid, variance_focus=0.85):
    """Mean image-wise SILog; safe, zero-valued square root at exact agreement."""
    if not 0 <= variance_focus <= 1:
        raise ValueError("variance_focus must lie in [0, 1]")
    p, t, mask = _inputs(pred, target, valid)
    losses = []
    epsilon = 1e-6
    for a, b, m in zip(p, t, mask):
        if not m.any():
            continue
        difference = a[m].clamp_min(1e-3).log() - b[m].clamp_min(1e-3).log()
        value = (
            difference.square().mean() - variance_focus * difference.mean().square()
        ).clamp_min(0)
        losses.append(10.0 * (torch.sqrt(value + epsilon) - math.sqrt(epsilon)))
    return _average_or_zero(losses, p)


def gradient_matching_loss(pred, target, valid, scales=(1, 2, 4)):
    """Match GT metric-depth differences; both endpoints must be valid.

    Strided scales preserve holes without interpolating invalid depth. Each
    image and usable scale receives equal weight. Unlike smoothness, a genuine
    target discontinuity is encouraged rather than penalized.
    """
    if not scales or any(not isinstance(s, int) or s < 1 for s in scales):
        raise ValueError("scales must contain positive integer strides")
    p, t, mask = _inputs(pred, target, valid)
    image_losses = []
    for a, b, m in zip(p, t, mask):
        scale_losses = []
        for stride in scales:
            error = (a - b)[:, ::stride, ::stride]
            valid_scale = m[:, ::stride, ::stride]
            dx_mask = valid_scale[:, :, 1:] & valid_scale[:, :, :-1]
            dy_mask = valid_scale[:, 1:, :] & valid_scale[:, :-1, :]
            dx = (error[:, :, 1:] - error[:, :, :-1]).abs()[dx_mask]
            dy = (error[:, 1:, :] - error[:, :-1, :]).abs()[dy_mask]
            count = dx.numel() + dy.numel()
            if count:
                scale_losses.append((dx.sum() + dy.sum()) / count)
        if scale_losses:
            image_losses.append(torch.stack(scale_losses).mean())
    return _average_or_zero(image_losses, p)


def depth_loss(pred, target, valid, rgb=None, mode="full"):
    """Composite loss; ``rgb`` is accepted for callers but not used as a target."""
    if mode not in ("silog", "full"):
        raise ValueError(f"Unsupported loss mode: {mode}")
    silog = silog_loss(pred, target, valid)
    if mode == "silog":
        zero = silog.detach() * 0
        return silog, {"silog": silog.detach(), "l1": zero, "gradient": zero}
    l1 = masked_l1(pred, target, valid)
    gradient = gradient_matching_loss(pred, target, valid)
    total = silog + 0.1 * l1 + 0.5 * gradient
    return total, {"silog": silog.detach(), "l1": l1.detach(), "gradient": gradient.detach()}
