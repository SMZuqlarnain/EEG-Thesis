"""Loss terms for E1_v2.

The contrastive and variance formulas match the E1 reference implementation.
Class-weight modes and the contrastive reduction are the ablation switches.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def class_weights(counts, mode: str) -> torch.Tensor:
    """Return a length-C weight vector that sums to the number of positive classes.

    inv_sqrt matches E1: mass per class stays proportional to sqrt(count).
    inv_freq gives every observed class the same total mass.
    uniform gives every class weight 1.
    """
    counts = torch.as_tensor(counts, dtype=torch.float64)
    if mode == "inv_sqrt":
        weight = 1.0 / torch.sqrt(torch.clamp(counts, min=1.0))
    elif mode == "inv_freq":
        weight = 1.0 / torch.clamp(counts, min=1.0)
    elif mode == "uniform":
        weight = torch.ones_like(counts)
    else:
        raise ValueError(f"Unknown class-weight mode: {mode}")
    weight = weight.clone()
    weight[counts <= 0] = 0.0
    positive = weight > 0
    weight[positive] *= positive.sum() / weight[positive].sum()
    return weight.to(dtype=torch.float32)


def contrastive_loss(embedding: torch.Tensor, y: torch.Tensor, temperature: float, reduction: str) -> torch.Tensor:
    """Same-word InfoNCE. The diagonal is removed.

    sample: average trials that have another trial of the same word. This is E1.
            Frequent words contribute more trials and more positives.
    class: average one mean log-probability per class present with a positive,
           so a frequent class cannot occupy the mean more than once.
    """
    if reduction not in {"sample", "class"}:
        raise ValueError(reduction)
    logits = embedding @ embedding.T / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    eye = torch.eye(logits.size(0), device=logits.device, dtype=torch.bool)
    logits = logits.masked_fill(eye, -1e4)
    match = (y[:, None] == y[None, :]) & ~eye
    positive = match.sum(dim=1)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    keep = positive > 0
    if not torch.any(keep):
        return embedding.sum() * 0.0
    per_trial = (log_prob * match).sum(dim=1) / positive.clamp(min=1)
    if reduction == "sample":
        return -per_trial[keep].mean()
    kept_y = y[keep]
    kept_loss = -per_trial[keep]
    classes = torch.unique(kept_y)
    class_losses = [kept_loss[kept_y == c].mean() for c in classes]
    return torch.stack(class_losses).mean()


def variance_loss(embedding: torch.Tensor) -> torch.Tensor:
    """Hinge on per-dimension batch standard deviation. Target is 1/sqrt(dim)."""
    target = embedding.shape[1] ** -0.5
    return torch.relu(target - embedding.std(dim=0)).mean()


def total_loss(logits, embedding, y, class_weight, temperature, contrastive_weight, variance_weight, contrastive_reduction):
    loss_ce = F.cross_entropy(logits, y, weight=class_weight)
    if contrastive_weight == 0.0:
        loss_con = logits.sum() * 0.0
    else:
        loss_con = contrastive_loss(embedding, y, temperature, contrastive_reduction)
    if variance_weight == 0.0:
        loss_var = logits.sum() * 0.0
    else:
        loss_var = variance_loss(embedding)
    loss = loss_ce + contrastive_weight * loss_con + variance_weight * loss_var
    return loss, loss_ce, loss_con, loss_var
