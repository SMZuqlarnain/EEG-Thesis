"""Numerically compare the legacy and region-batched E2 forward paths."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments_v2" / "phase3")]
from cv_models import build_model, model_forward
from train_cv_model import load_fold


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, prototypes, tables, _ = load_fold("fold_01")
    model = build_model("E2", tables["n_channels"], tables["n_times"], torch.from_numpy(prototypes)).to(device).eval()
    x = torch.randn(512, tables["n_channels"], tables["n_times"], device=device)
    with torch.no_grad():
        torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
        t0 = time.perf_counter()
        old_logits, old_embedding = model(x)
        if device.type == "cuda": torch.cuda.synchronize()
        old_seconds = time.perf_counter() - t0
        old_peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
        t0 = time.perf_counter()
        new_logits, new_embedding, _, _ = model_forward(model, "E2", x)
        if device.type == "cuda": torch.cuda.synchronize()
        new_seconds = time.perf_counter() - t0
        new_peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    out_diff = (old_logits - new_logits).abs()
    emb_diff = (old_embedding - new_embedding).abs()
    assert torch.allclose(old_logits, new_logits, atol=2e-5, rtol=2e-5)
    assert torch.allclose(old_embedding, new_embedding, atol=2e-5, rtol=2e-5)

    # The training paths use activation checkpointing. Disable stochastic
    # dropout, then compare their outputs and parameter gradients directly.
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
        if isinstance(module, torch.nn.MultiheadAttention):
            module.dropout = 0.0
    grad_x = torch.randn(4, tables["n_channels"], tables["n_times"], device=device)
    weights = torch.randn(4, len(prototypes), device=device)
    params = [p for p in model.parameters() if p.requires_grad]
    grad_logits_old = model(grad_x)[0]
    loss_old = (grad_logits_old * weights).sum()
    grads_old = torch.autograd.grad(loss_old, params, retain_graph=False)
    grad_logits_new = model_forward(model, "E2", grad_x)[0]
    loss_new = (grad_logits_new * weights).sum()
    grads_new = torch.autograd.grad(loss_new, params, retain_graph=False)
    grad_max_diff = max(float((a - b).abs().max().detach().cpu()) for a, b in zip(grads_old, grads_new))
    grad_mean_diff = float(torch.stack([(a - b).abs().mean() for a, b in zip(grads_old, grads_new)]).mean().cpu())
    grad_diff_norm = torch.sqrt(sum((a - b).square().sum() for a, b in zip(grads_old, grads_new)))
    grad_old_norm = torch.sqrt(sum(a.square().sum() for a in grads_old))
    grad_relative_l2 = float((grad_diff_norm / grad_old_norm.clamp_min(1e-8)).cpu())
    train_logits_diff = (grad_logits_old - grad_logits_new).abs()

    result = {
        "seed": 42, "device": str(device), "batch_size": len(x), "shape": list(x.shape),
        "logits_max_abs_diff": float(out_diff.max().cpu()), "logits_mean_abs_diff": float(out_diff.mean().cpu()),
        "embedding_max_abs_diff": float(emb_diff.max().cpu()), "embedding_mean_abs_diff": float(emb_diff.mean().cpu()),
        "gradient_max_abs_diff_training_dropout_disabled": grad_max_diff,
        "gradient_mean_abs_diff_training_dropout_disabled": grad_mean_diff,
        "gradient_relative_l2_diff_training_dropout_disabled": grad_relative_l2,
        "training_logits_max_abs_diff_dropout_disabled": float(train_logits_diff.max().detach().cpu()),
        "legacy_forward_seconds": old_seconds, "vectorized_forward_seconds": new_seconds,
        "speedup": old_seconds / new_seconds,
        "legacy_peak_cuda_gb": old_peak / 1024**3 if old_peak is not None else None,
        "vectorized_peak_cuda_gb": new_peak / 1024**3 if new_peak is not None else None,
        "training_mode_dropout": "distribution preserved; masks differ due to batched draw ordering",
    }
    out = HERE / "diagnostics" / "e2_vectorized_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
