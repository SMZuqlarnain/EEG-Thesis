"""E3 adaptive fusion with a gradient-reversal subject classifier."""

from __future__ import annotations

import torch
import torch.nn as nn

from model_e3 import AdaptiveNormalizedFrequencyModel


class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features: torch.Tensor, strength: float) -> torch.Tensor:
        ctx.strength = float(strength)
        return features.view_as(features)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.strength * grad_output, None


def reverse_gradient(features: torch.Tensor, strength: float) -> torch.Tensor:
    return _GradientReversal.apply(features, strength)


class SubjectInvariantAdaptiveModel(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
        prototypes: torch.Tensor,
        n_train_subjects: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.15,
        temperature: float = 0.1,
        subject_hidden: int = 64,
    ):
        super().__init__()
        self.base = AdaptiveNormalizedFrequencyModel(
            n_channels=n_channels,
            n_times=n_times,
            n_classes=n_classes,
            prototypes=prototypes,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            temperature=temperature,
        )
        self.subject_head = nn.Sequential(
            nn.Linear(d_model, subject_hidden),
            nn.GELU(),
            nn.Linear(subject_hidden, n_train_subjects),
        )

    def forward(self, x: torch.Tensor, reversal_strength: float = 0.0):
        fused, embedding, weights = self.base.encode(x)
        logits = embedding @ self.base.prototypes.T / self.base.temperature
        subject_logits = self.subject_head(reverse_gradient(fused, reversal_strength))
        return logits, embedding, subject_logits, weights
