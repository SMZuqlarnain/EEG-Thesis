"""Neural model constructors shared by the fold runner."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[2]
E2_DIR = ROOT / "experiments" / "E2_fixed_normalized_frequency"
E3_DIR = ROOT / "experiments" / "E3_adaptive_normalized_frequency"
E5_DIR = ROOT / "experiments" / "E5_subject_invariant_adaptive"
for path in (E2_DIR, E3_DIR, E5_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from model import FixedNormalizedFrequencyModel, SharedBroadbandEncoder
from frequency_partition import N_REGIONS, decompose_regions, region_mask_tensor
from model_e3 import AdaptiveNormalizedFrequencyModel
from model_e5 import SubjectInvariantAdaptiveModel


class SingleRegionModel(nn.Module):
    def __init__(self, region_id, n_channels, n_times, prototypes, d_model=128, n_heads=4, n_layers=3, dropout=0.2, temperature=0.05):
        super().__init__()
        self.region_id = int(region_id)
        self.n_channels = n_channels
        self.temperature = float(temperature)
        self.encoder = SharedBroadbandEncoder(n_channels, n_times, d_model, n_heads, n_layers, dropout, int(prototypes.shape[1]))
        self.register_buffer("window", torch.ones(n_times, dtype=torch.float32))
        self.register_buffer("region_mask", region_mask_tensor(n_times))
        self.register_buffer("prototypes", F.normalize(prototypes.float(), dim=-1))

    def forward(self, x):
        regions = decompose_regions(x, self.n_channels, self.window, self.region_mask)
        hidden = self.encoder(regions[:, self.region_id])
        embedding = F.normalize(self.encoder.emb(hidden), dim=-1)
        return embedding @ self.prototypes.T / self.temperature, embedding


def build_model(model_name, n_channels, n_times, prototypes, n_train_subjects=13):
    n_classes = int(prototypes.shape[0])
    common = dict(n_channels=n_channels, n_times=n_times, n_classes=n_classes, prototypes=prototypes,
                  d_model=128, n_heads=4, n_layers=3, dropout=0.2, temperature=0.05)
    if model_name == "E1":
        from models.broadband import BroadbandEEGTransformer
        return BroadbandEEGTransformer(**common)
    if model_name == "E2":
        model = FixedNormalizedFrequencyModel(**common)
        # The Phase 3 GPU has ample headroom for retaining activations. Avoid
        # recomputing each region's shared trunk during backward.
        model._phase3_checkpoint_regions = False
        return model
    if model_name in {"R0", "R1", "R2", "R3"}:
        return SingleRegionModel(int(model_name[1]), n_channels, n_times, prototypes, 128, 4, 3, 0.2, 0.05)
    if model_name == "E3":
        return AdaptiveNormalizedFrequencyModel(**common)
    if model_name == "E5":
        return SubjectInvariantAdaptiveModel(**common, n_train_subjects=n_train_subjects, subject_hidden=64)
    raise ValueError(f"Unknown model {model_name}")


def model_forward(model, model_name, x, reversal_strength=0.0):
    if model_name == "E2":
        # E2 applies the same encoder to four independent normalized-DFT
        # regions. Folding the region axis into the batch axis is equivalent:
        # the encoder has no cross-example operations, so this removes three
        # sequential encoder launches without changing its parameters.
        if model.training:
            x = x.detach().requires_grad_(True)
        regions = model.decompose(x)
        batch, n_regions, channels, n_times = regions.shape
        grouped = regions.reshape(batch * n_regions, channels, n_times)
        use_checkpoint = model.training and getattr(model, "_phase3_checkpoint_regions", True)
        hidden = checkpoint(model.encoder, grouped, use_reentrant=False) if use_checkpoint else model.encoder(grouped)
        hidden = hidden.reshape(batch, n_regions * hidden.shape[-1])
        fused = model.fuse(hidden)
        embedding = F.normalize(model.encoder.emb(fused), dim=-1)
        logits = embedding @ model.prototypes.T / model.temperature
        return logits, embedding, None, None
    if model_name == "E5":
        logits, embedding, subject_logits, weights = model(x, reversal_strength=reversal_strength)
        return logits, embedding, subject_logits, weights
    logits, embedding = model(x)
    return logits, embedding, None, None
