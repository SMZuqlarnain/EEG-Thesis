"""Measure E2 checkpoint versus retained-activation training on the same weights."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments_v2" / "phase3")]
from cv_models import build_model, model_forward
from train_cv_model import load_fold


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, prototypes, tables, _ = load_fold("fold_01")
    init = build_model("E2", tables["n_channels"], tables["n_times"], torch.from_numpy(prototypes)).to(device)
    state = {k: v.detach().cpu().clone() for k, v in init.state_dict().items()}
    x = torch.randn(256, tables["n_channels"], tables["n_times"], device=device)
    y = torch.randint(0, len(prototypes), (len(x),), device=device)
    results = {}
    for checkpointing in (True, False):
        model = build_model("E2", tables["n_channels"], tables["n_times"], torch.from_numpy(prototypes)).to(device).train()
        model.load_state_dict(state)
        model._phase3_checkpoint_regions = checkpointing
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        def step():
            optimizer.zero_grad(set_to_none=True)
            logits = model_forward(model, "E2", x)[0]
            loss = F.cross_entropy(logits.float(), y)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            return float(loss.detach().cpu()), bool(torch.isfinite(norm)), bool(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        step()
        if device.type == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        vals = [step() for _ in range(2)]
        if device.type == "cuda": torch.cuda.synchronize()
        results["checkpointed" if checkpointing else "retained_activations"] = {
            "seconds_per_step": (time.perf_counter() - t0) / 2,
            "losses": [v[0] for v in vals],
            "finite_norms": all(v[1] for v in vals), "finite_gradients": all(v[2] for v in vals),
            "peak_cuda_gb": torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None,
        }
    results["speedup_without_checkpointing"] = results["checkpointed"]["seconds_per_step"] / results["retained_activations"]["seconds_per_step"]
    out = HERE / "diagnostics" / "checkpointing_benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
