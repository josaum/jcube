"""A candidate sequence-change loss for fixed-length latent windows."""

from torch.nn import functional as F


def sequence_change_loss(predicted, target, delta_weight=1.0):
    """Match states and consecutive changes, using the target only in training.

    Inputs have shape (batch, time, features). A one-step window has no
    consecutive differences, so its change term is zero.
    """
    if predicted.ndim != 3 or target.shape != predicted.shape:
        raise ValueError("expected equal (batch, time, features) shapes")
    if not predicted.shape[0] or not predicted.shape[1] or not predicted.shape[2]:
        raise ValueError("windows must have nonzero dimensions")
    if delta_weight < 0:
        raise ValueError("delta_weight must be non-negative")
    base = F.mse_loss(predicted, target)
    if predicted.shape[1] == 1:
        return base
    pred_change = predicted[:, 1:] - predicted[:, :-1]
    target_change = target[:, 1:] - target[:, :-1]
    return base + delta_weight * F.mse_loss(pred_change, target_change)


def normalized_pair_change(predicted_now, predicted_next, target_now, target_next):
    """Per-token pair error on the same scale as the relative state loss."""
    tensors = (predicted_now, predicted_next, target_now, target_next)
    if any(t.shape != predicted_now.shape for t in tensors) or predicted_now.ndim != 2:
        raise ValueError("expected four equal (batch, features) tensors")
    delta = (predicted_next - predicted_now) - (target_next - target_now)
    return delta.square().sum(-1) / target_next.square().sum(-1).clamp_min(1e-12)
