import torch


def masked_l1(pred, target, valid):
    error = (pred.float() - target.float()).abs()
    mask = valid.float()
    return (error * mask).sum() / mask.sum().clamp_min(1.0)


def silog_loss(pred, target, valid, variance_focus=0.85):
    mask = valid.bool()
    p = pred.float()[mask].clamp_min(1e-3)
    t = target.float()[mask].clamp_min(1e-3)
    if p.numel() == 0:
        return pred.float().sum() * 0.0
    diff = torch.log(p) - torch.log(t)
    value = (diff.square().mean() - variance_focus * diff.mean().square()).clamp_min(1e-6)
    return torch.sqrt(value) * 10.0


def edge_aware_smoothness(pred, rgb):
    # Normalize depth so the smoothness term is not dominated by its metric scale.
    depth = pred.float() / 10.0
    dx_depth = (depth[:, :, :, 1:] - depth[:, :, :, :-1]).abs()
    dy_depth = (depth[:, :, 1:, :] - depth[:, :, :-1, :]).abs()
    dx_rgb = (rgb[:, :, :, 1:] - rgb[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
    dy_rgb = (rgb[:, :, 1:, :] - rgb[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
    return (dx_depth * torch.exp(-dx_rgb)).mean() + (dy_depth * torch.exp(-dy_rgb)).mean()


def depth_loss(pred, target, valid, rgb, mode="full"):
    silog = silog_loss(pred, target, valid)
    if mode == "silog":
        return silog, {"silog": silog.detach(), "l1": silog.detach() * 0,
                       "smooth": silog.detach() * 0}
    l1 = masked_l1(pred, target, valid)
    smooth = edge_aware_smoothness(pred, rgb)
    total = silog + 0.1 * l1 + 0.05 * smooth
    return total, {"silog": silog.detach(), "l1": l1.detach(), "smooth": smooth.detach()}
