"""E1 reference objective, augmentation, and learning-rate schedule.

The formulas are the ones used by
``experiments/E1_checkpoint_selection_comparison/train_compare.py``, which
reproduced the original E1 run ``E1_broadband_20261207_110759``.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def learning_rate(epoch: int, total: int, warmup: int, base: float) -> float:
    if epoch < warmup:
        return base * float(epoch + 1) / float(max(warmup, 1))
    progress = (epoch - warmup) / max(1, total - warmup)
    return base * 0.5 * (1.0 + math.cos(math.pi * progress))


def augment(x: torch.Tensor) -> torch.Tensor:
    """Training augmentation on ``(batch, time, channel)`` epochs."""
    shift = int(torch.randint(-4, 5, (1,), device=x.device))
    if shift:
        x = torch.roll(x, shifts=shift, dims=1)
    width = 12
    start = int(torch.randint(0, x.shape[1] - width, (1,), device=x.device))
    x = x.clone()
    x[:, start : start + width] = 0
    channel_keep = torch.rand(x.shape[0], 1, x.shape[2], device=x.device) > 0.05
    scale = 0.9 + 0.2 * torch.rand(x.shape[0], 1, 1, device=x.device)
    return x * channel_keep * scale + torch.randn_like(x) * 0.02


def contrastive_loss(embedding: torch.Tensor, y: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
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
    mean_log_prob = (log_prob * match).sum(dim=1) / positive.clamp(min=1)
    return -mean_log_prob[keep].mean()


def variance_loss(embedding: torch.Tensor) -> torch.Tensor:
    target = embedding.shape[1] ** -0.5
    return torch.relu(target - embedding.std(dim=0)).mean()


def batch_loss(
    logits: torch.Tensor,
    embedding: torch.Tensor,
    y: torch.Tensor,
    class_weight: torch.Tensor,
    temperature: float,
    contrastive_weight: float,
    variance_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = logits.float()
    embedding = embedding.float()
    loss_ce = F.cross_entropy(logits, y, weight=class_weight)
    loss_con = contrastive_loss(embedding, y, temperature=temperature)
    loss_var = variance_loss(embedding)
    total = loss_ce + contrastive_weight * loss_con + variance_weight * loss_var
    return total, loss_ce, loss_con, loss_var


def class_weights(counts: np.ndarray) -> np.ndarray:
    weight = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    weight = weight.astype(np.float64)
    weight[counts == 0] = 0.0
    positive = weight > 0
    weight[positive] *= positive.sum() / weight[positive].sum()
    return weight


def prepare_prototypes(raw: np.ndarray) -> np.ndarray:
    vectors = raw.astype(np.float32).copy()
    vectors -= vectors.mean(axis=0, keepdims=True)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    return vectors
