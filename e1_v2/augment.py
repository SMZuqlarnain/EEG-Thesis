"""Training augmentation copied from the E1 reference.

One circular shift and one zero span are drawn for the whole batch.
Channel dropout, gain, and noise are per trial.
"""

from __future__ import annotations

import torch


def augment(x: torch.Tensor) -> torch.Tensor:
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
