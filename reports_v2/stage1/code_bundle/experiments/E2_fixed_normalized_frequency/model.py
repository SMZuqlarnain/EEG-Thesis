"""E2 encoder: shared E1 broadband trunk on each fixed frequency region.

The stem, positional tokens, pre-norm Transformer, temporal bypass, and
300-dimensional embedding match ``models.broadband.BroadbandEEGTransformer``.
The trunk is applied once to each region's inverse-FFT time series with the
same weights. A linear layer then mixes the four 128-dimensional states.
That linear layer is the only added trainable block.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from preprocessing import N_REGIONS, N_TIMES, decompose_regions, region_mask_tensor


class _Stem(nn.Module):
    """Copied from models.broadband._Stem. Keep the two definitions aligned."""

    def __init__(self, n_channels: int, d_model: int, dropout: float):
        super().__init__()
        self.temporal = nn.Conv2d(1, 16, (1, 25), stride=(1, 2), padding=(0, 12), bias=False)
        self.spatial = nn.Conv2d(16, 16, (n_channels, 1), groups=16, bias=False)
        self.norm1 = nn.GroupNorm(4, 16)
        self.pool = nn.AvgPool2d((1, 4))
        self.mix = nn.Conv2d(16, d_model, (1, 1), bias=False)
        self.norm2 = nn.GroupNorm(8, d_model)
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.drop(self.pool(self.act(self.norm1(x))))
        x = self.act(self.norm2(self.mix(x)))
        return x.squeeze(2).transpose(1, 2)


class SharedBroadbandEncoder(nn.Module):
    """E1 trunk through the word-embedding layer.

    The embedding layer is constructed before the bypass weights are drawn.
    That is the order in ``BroadbandEEGTransformer``, and changing it changes
    the seed-42 initialisation even when every formula is the same.
    """

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        dropout: float,
        embedding_dim: int,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.stem = _Stem(n_channels, d_model, dropout)
        with torch.no_grad():
            n_tokens = self.stem(torch.zeros(1, n_channels, n_times)).shape[1]
        self.n_tokens = int(n_tokens)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        block = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            4 * d_model,
            dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(block, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.bypass = nn.Linear(n_channels * 3, d_model)
        self.emb = nn.Linear(d_model, embedding_dim)
        nn.init.normal_(self.bypass.weight, std=0.02)
        nn.init.zeros_(self.bypass.bias)
        nn.init.trunc_normal_(self.emb.weight, std=0.02)
        nn.init.zeros_(self.emb.bias)

    def forward(self, x_channel_time: torch.Tensor) -> torch.Tensor:
        z = self.stem(x_channel_time)
        z = self.encoder(z + self.pos[:, : z.size(1)])
        hidden = self.norm(z.mean(dim=1))
        windows = torch.cat(
            [
                x_channel_time[..., 0:80].mean(dim=-1),
                x_channel_time[..., 80:170].mean(dim=-1),
                x_channel_time[..., 170:250].mean(dim=-1),
            ],
            dim=-1,
        )
        return hidden + self.bypass(windows)


class FixedNormalizedFrequencyModel(nn.Module):
    """Four fixed normalized-frequency inputs, one shared E1 trunk, one fusion layer."""

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
        prototypes: torch.Tensor,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.15,
        temperature: float = 0.1,
    ):
        super().__init__()
        if n_times != N_TIMES:
            raise ValueError(f"E2 requires {N_TIMES} samples, received {n_times}.")
        if prototypes.ndim != 2 or prototypes.shape[0] != n_classes:
            raise ValueError("Prototype matrix must be (n_classes, embedding_dim).")
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        self.n_channels = n_channels
        self.n_times = n_times
        self.temperature = float(temperature)
        self.d_model = d_model
        # The trunk, including ``emb``, is constructed before the fusion layer
        # so seed 42 reproduces the E1 initialisation. Fusion is the E2 addition.
        self.encoder = SharedBroadbandEncoder(
            n_channels,
            n_times,
            d_model,
            n_heads,
            n_layers,
            dropout,
            embedding_dim=int(prototypes.shape[1]),
        )
        self.fuse = nn.Linear(N_REGIONS * d_model, d_model)
        nn.init.trunc_normal_(self.fuse.weight, std=0.02)
        nn.init.zeros_(self.fuse.bias)
        normalized = F.normalize(prototypes.float(), dim=-1)
        self.register_buffer("prototypes", normalized)
        self.register_buffer("window", torch.ones(n_times, dtype=torch.float32))
        self.register_buffer("region_mask", region_mask_tensor(n_times))

    def decompose(self, x: torch.Tensor) -> torch.Tensor:
        return decompose_regions(x, self.n_channels, self.window, self.region_mask)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.training:
            # Checkpointing requires an input that asks for gradients. Data
            # tensors do not. Detach keeps the parameter gradient equal to an
            # ordinary forward while allowing each region to be recomputed.
            x = x.detach().requires_grad_(True)
        regions = self.decompose(x)
        hiddens = []
        for index in range(N_REGIONS):
            region = regions[:, index]
            if self.training:
                hidden = checkpoint(self.encoder, region, use_reentrant=False)
            else:
                hidden = self.encoder(region)
            hiddens.append(hidden)
        fused = self.fuse(torch.cat(hiddens, dim=-1))
        embedding = F.normalize(self.encoder.emb(fused), dim=-1)
        return fused, embedding

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _hidden, embedding = self.encode(x)
        logits = embedding @ self.prototypes.T / self.temperature
        return logits, embedding


@torch.no_grad()
def collect_outputs(model, x: torch.Tensor, device: torch.device, batch_size: int):
    """Return float32 logits and float32 embeddings for a full split."""
    import numpy as np

    model.eval()
    logit_chunks = []
    embedding_chunks = []
    for start in range(0, x.shape[0], batch_size):
        batch = x[start : start + batch_size].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logit, embedding = model(batch)
        logit_chunks.append(logit.float().cpu())
        embedding_chunks.append(embedding.float().cpu())
    logits = torch.cat(logit_chunks).numpy()
    embeddings = torch.cat(embedding_chunks).numpy()
    if logits.dtype != np.float32 or embeddings.dtype != np.float32:
        raise RuntimeError(f"Expected float32 outputs, received {logits.dtype} and {embeddings.dtype}.")
    return logits, embeddings
