"""Proposed E2–E5 modules.

Canonical theta, alpha, beta, and gamma filters are intentionally absent.
The sampling rate of the 250-point epochs is not in the HDF5 file, so a
Hertz cut-off would be an assumption rather than a measurement.

What is here:
- E3: concatenate several learned temporal branches
- E4: gate those branches per trial
- E5: gradient reversal for a subject classifier

None of these are trained by scripts/06 until the signal checks are closed.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TemporalBranch(nn.Module):
    def __init__(self, n_channels: int, d_model: int, kernel: int, dropout: float):
        super().__init__()
        self.kernel = kernel
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, d_model, kernel, stride=4, padding=kernel // 2, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).transpose(1, 2)


class ConcatFrequencyEncoder(nn.Module):
    """E3: simple concatenation of learned temporal branches."""

    def __init__(self, n_channels: int, d_model: int = 128, dropout: float = 0.2):
        super().__init__()
        kernels = (7, 15, 31, 63)
        branch_dim = d_model // len(kernels)
        self.branches = nn.ModuleList(
            TemporalBranch(n_channels, branch_dim, k, dropout) for k in kernels
        )
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = [branch(x) for branch in self.branches]
        length = min(part.shape[1] for part in parts)
        fused = torch.cat([part[:, :length] for part in parts], dim=-1)
        return self.proj(fused)


class AdaptiveFusionEncoder(nn.Module):
    """E4: trial-dependent fusion of learned temporal branches."""

    def __init__(self, n_channels: int, d_model: int = 128, dropout: float = 0.2):
        super().__init__()
        kernels = (7, 15, 31, 63)
        self.branches = nn.ModuleList(
            TemporalBranch(n_channels, d_model, k, dropout) for k in kernels
        )
        self.gate = nn.Sequential(
            nn.Linear(d_model * len(kernels), d_model),
            nn.GELU(),
            nn.Linear(d_model, len(kernels)),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        parts = [branch(x) for branch in self.branches]
        length = min(part.shape[1] for part in parts)
        parts = [part[:, :length] for part in parts]
        summary = torch.cat([part.mean(dim=1) for part in parts], dim=-1)
        weights = torch.softmax(self.gate(summary), dim=-1)
        fused = torch.stack(parts, dim=1)
        fused = (fused * weights[:, :, None, None]).sum(dim=1)
        return fused, weights


class GradientReversal(torch.autograd.Function):
    """E5 building block. Reverses the subject-classifier gradient."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


class SubjectAdversary(nn.Module):
    def __init__(self, d_model: int, n_subjects: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_subjects),
        )

    def forward(self, hidden: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
        reversed_hidden = GradientReversal.apply(hidden, lambd)
        return self.net(reversed_hidden)


def refuse_named_band_filter(band_name: str) -> None:
    raise RuntimeError(
        f"Refusing to apply a {band_name} filter. The HDF5 epochs have 250 "
        "time points and no sampling-rate or preprocessing attributes. "
        "Named band filters stay disabled until that metadata is verified."
    )
