"""E1 broadband EEG Transformer.

One temporal stream. No frequency-band split and no Hertz cut-offs.
The stem is a spatial-temporal convolution; a short Transformer then
mixes the resulting time tokens.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Stem(nn.Module):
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
        # x: (B, channels, time) -> (B, tokens, d_model)
        x = x.unsqueeze(1)
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.drop(self.pool(self.act(self.norm1(x))))
        x = self.act(self.norm2(self.mix(x)))
        return x.squeeze(2).transpose(1, 2)


class BroadbandEEGTransformer(nn.Module):
    """Broadband encoder scored against frozen word vectors.

    There is no free class-bias head. A bias head can match the majority
    word without using the EEG. Logits are cosine similarities to the
    training vocabulary.
    """

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
        prototypes: torch.Tensor,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.2,
        temperature: float = 0.1,
    ):
        super().__init__()
        if prototypes.ndim != 2 or prototypes.shape[0] != n_classes:
            raise ValueError("Prototype matrix must be (n_classes, embedding_dim).")
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        self.n_channels = n_channels
        self.temperature = float(temperature)
        self.stem = _Stem(n_channels, d_model, dropout)
        with torch.no_grad():
            n_tokens = self.stem(torch.zeros(1, n_channels, n_times)).shape[1]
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
        self.emb = nn.Linear(d_model, prototypes.shape[1])
        nn.init.normal_(self.bypass.weight, std=0.02)
        nn.init.zeros_(self.bypass.bias)
        nn.init.trunc_normal_(self.emb.weight, std=0.02)
        nn.init.zeros_(self.emb.bias)
        normalized = F.normalize(prototypes.float(), dim=-1)
        self.register_buffer("prototypes", normalized)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Accept (batch, time, channel) or (batch, channel, time).
        if x.shape[1] != self.n_channels:
            x = x.transpose(1, 2).contiguous()
        z = self.stem(x)
        z = self.encoder(z + self.pos[:, : z.size(1)])
        hidden = self.norm(z.mean(dim=1))
        # Windows for the 250-sample epochs. Relative means survive per-trial z-scoring.
        windows = torch.cat(
            [x[..., 0:80].mean(dim=-1), x[..., 80:170].mean(dim=-1), x[..., 170:250].mean(dim=-1)],
            dim=-1,
        )
        hidden = hidden + self.bypass(windows)
        embedding = F.normalize(self.emb(hidden), dim=-1)
        return hidden, embedding

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _hidden, embedding = self.encode(x)
        # Cosine to frozen word vectors. No class bias, so a constant prediction
        # cannot match the training word frequencies on its own.
        logits = embedding @ self.prototypes.T / self.temperature
        return logits, embedding
