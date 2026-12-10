"""Benchmark float32 vs bfloat16 training steps on a synthetic Phase 3 batch."""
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
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for this benchmark.")
    torch.manual_seed(42)
    device = torch.device("cuda")
    _, _, prototypes, tables, _ = load_fold("fold_01")
    model = build_model("E2", tables["n_channels"], tables["n_times"], torch.from_numpy(prototypes)).to(device).train()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout): module.p = 0.0
        if isinstance(module, torch.nn.MultiheadAttention): module.dropout = 0.0
    x = torch.randn(256, tables["n_channels"], tables["n_times"], device=device)
    y = torch.randint(0, len(prototypes), (len(x),), device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    def step(amp):
        optimizer.zero_grad(set_to_none=True)
        if amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model_forward(model, "E2", x)[0]
                loss = F.cross_entropy(logits.float(), y)
        else:
            logits = model_forward(model, "E2", x)[0]
            loss = F.cross_entropy(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        return float(loss.detach().cpu()), bool(torch.isfinite(loss)), bool(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))

    results = {}
    for amp in (False, True):
        # Warm-up and two timed training steps.
        step(amp)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        values = [step(amp) for _ in range(2)]
        torch.cuda.synchronize()
        results["bfloat16_autocast" if amp else "float32"] = {
            "seconds_per_step": (time.perf_counter() - t0) / 2,
            "losses": [v[0] for v in values],
            "all_losses_finite": all(v[1] for v in values),
            "all_gradients_finite": all(v[2] for v in values),
            "peak_cuda_gb": torch.cuda.max_memory_allocated(device) / 1024**3,
        }
    results["speedup"] = results["float32"]["seconds_per_step"] / results["bfloat16_autocast"]["seconds_per_step"]
    out = HERE / "diagnostics" / "amp_benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
