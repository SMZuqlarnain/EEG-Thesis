"""E3 encoder: shared E2 trunk plus a trial-wise region gate.

The stem, positional tokens, pre-norm Transformer, temporal bypass, and
300-dimensional projection are ``SharedBroadbandEncoder`` from the E2
experiment. That class is imported, not copied, so the trunk cannot drift.
E3 does not edit the E2 file.

E2 maps the concatenated 512-dimensional state through a linear layer.
E3 instead forms four scores from that same concatenation, applies a
softmax, and returns the weighted sum of the four 128-dimensional states.
The projection to 300 dimensions is the trunk's existing linear layer,
followed by L2 normalisation. Prototypes stay frozen.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
E2_DIR = OUT.parent / "E2_fixed_normalized_frequency"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(E2_DIR) not in sys.path:
    sys.path.insert(0, str(E2_DIR))

from model import SharedBroadbandEncoder  # noqa: E402

from frequency_partition import N_REGIONS, N_TIMES, decompose_regions, region_mask_tensor  # noqa: E402


class AdaptiveRegionGate(nn.Module):
    """One linear map from the concatenated regional states to four scores.

    The scores depend on the trial. A bias-only map would be four global
    scalars; this layer is not that map. Softmax is taken over the four
    scores so the weights are positive and sum to one.
    """

    def __init__(self, d_model: int, n_regions: int = N_REGIONS):
        super().__init__()
        self.n_regions = n_regions
        self.d_model = d_model
        self.score = nn.Linear(n_regions * d_model, n_regions)
        nn.init.trunc_normal_(self.score.weight, std=0.02)
        nn.init.zeros_(self.score.bias)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if states.ndim != 3 or states.shape[1] != self.n_regions or states.shape[2] != self.d_model:
            raise ValueError(f"Expected regional states (batch, {self.n_regions}, {self.d_model}), received {tuple(states.shape)}.")
        flat = states.reshape(states.shape[0], self.n_regions * self.d_model)
        # Softmax in float32 keeps the weights on the simplex under autocast.
        weights = torch.softmax(self.score(flat).float(), dim=-1)
        fused = (weights.to(dtype=states.dtype).unsqueeze(-1) * states).sum(dim=1)
        return fused, weights


class AdaptiveNormalizedFrequencyModel(nn.Module):
    """Four fixed normalized-frequency inputs, one shared trunk, one trial-wise gate."""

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
            raise ValueError(f"E3 requires {N_TIMES} samples, received {n_times}.")
        if prototypes.ndim != 2 or prototypes.shape[0] != n_classes:
            raise ValueError("Prototype matrix must be (n_classes, embedding_dim).")
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        self.n_channels = n_channels
        self.n_times = n_times
        self.temperature = float(temperature)
        self.d_model = d_model
        # Construct the trunk, including the 300-dimensional projection,
        # before the gate. That is E2's construction order, so seed 42
        # reproduces the E1/E2 trunk initialisation. The gate is the E3 addition.
        self.encoder = SharedBroadbandEncoder(
            n_channels,
            n_times,
            d_model,
            n_heads,
            n_layers,
            dropout,
            embedding_dim=int(prototypes.shape[1]),
        )
        self.gate = AdaptiveRegionGate(d_model, N_REGIONS)
        normalized = F.normalize(prototypes.float(), dim=-1)
        self.register_buffer("prototypes", normalized)
        self.register_buffer("window", torch.ones(n_times, dtype=torch.float32))
        self.register_buffer("region_mask", region_mask_tensor(n_times))

    def decompose(self, x: torch.Tensor) -> torch.Tensor:
        return decompose_regions(x, self.n_channels, self.window, self.region_mask)

    def regional_states(self, regions: torch.Tensor) -> torch.Tensor:
        """Encode each region with the same module. Returns (batch, 4, 128)."""
        if regions.shape[1] != N_REGIONS:
            raise ValueError(f"Expected {N_REGIONS} regions, received {regions.shape[1]}.")
        states = []
        for index in range(N_REGIONS):
            region = regions[:, index]
            if self.training:
                # Same checkpoint pattern as E2. The detached input below
                # makes the recomputation valid without changing parameter gradients.
                state = checkpoint(self.encoder, region, use_reentrant=False)
            else:
                state = self.encoder(region)
            states.append(state)
        return torch.stack(states, dim=1)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.training:
            x = x.detach().requires_grad_(True)
        regions = self.decompose(x)
        states = self.regional_states(regions)
        fused, weights = self.gate(states)
        embedding = F.normalize(self.encoder.emb(fused), dim=-1)
        return fused, embedding, weights

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        _fused, embedding, weights = self.encode(x)
        logits = embedding @ self.prototypes.T / self.temperature
        if return_weights:
            return logits, embedding, weights
        return logits, embedding


def parameter_groups(model: nn.Module) -> dict:
    """Split trainable parameters into the trunk, the projection, and the gate."""
    counts = {"regional_encoder": 0, "projection": 0, "gating": 0}
    names = {"regional_encoder": [], "projection": [], "gating": []}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("gate."):
            key = "gating"
        elif name.startswith("encoder.emb."):
            key = "projection"
        elif name.startswith("encoder."):
            key = "regional_encoder"
        else:
            raise KeyError(f"Unclassified parameter {name}.")
        counts[key] += int(parameter.numel())
        names[key].append(name)
    counts["total"] = counts["regional_encoder"] + counts["projection"] + counts["gating"]
    counts["names"] = names
    return counts


@torch.no_grad()
def collect_outputs(model, x: torch.Tensor, device: torch.device, batch_size: int):
    """Return float32 logits, embeddings, and region weights for a full split."""
    import numpy as np

    model.eval()
    logit_chunks = []
    embedding_chunks = []
    weight_chunks = []
    for start in range(0, x.shape[0], batch_size):
        batch = x[start : start + batch_size].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logit, embedding, weights = model(batch, return_weights=True)
        logit_chunks.append(logit.float().cpu())
        embedding_chunks.append(embedding.float().cpu())
        weight_chunks.append(weights.float().cpu())
    logits = torch.cat(logit_chunks).numpy()
    embeddings = torch.cat(embedding_chunks).numpy()
    region_weights = torch.cat(weight_chunks).numpy()
    if logits.dtype != np.float32 or embeddings.dtype != np.float32 or region_weights.dtype != np.float32:
        raise RuntimeError(
            f"Expected float32 outputs, received {logits.dtype}, {embeddings.dtype}, {region_weights.dtype}."
        )
    return logits, embeddings, region_weights
