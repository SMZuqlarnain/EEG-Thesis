"""Compare CUDA precision modes with matched weights and fresh optimizers."""
from __future__ import annotations

import json
import sys
import time
from contextlib import nullcontext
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
        raise RuntimeError("CUDA is unavailable.")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    _, _, prototypes, tables, _ = load_fold("fold_01")
    base = build_model("E2", tables["n_channels"], tables["n_times"], torch.from_numpy(prototypes)).to(device)
    base_state = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
    x = torch.randn(256, tables["n_channels"], tables["n_times"], device=device)
    y = torch.randint(0, len(prototypes), (len(x),), device=device)
    for module in base.modules():
        if isinstance(module, torch.nn.Dropout): module.p = 0.0
        if isinstance(module, torch.nn.MultiheadAttention): module.dropout = 0.0
    base.eval()
    with torch.no_grad():
        reference = model_forward(base, "E2", x[:64])[0].float()

    modes = ["float32", "tf32", "fp16", "bf16"]
    results = {}
    for mode in modes:
        torch.backends.cuda.matmul.allow_tf32 = mode == "tf32"
        torch.backends.cudnn.allow_tf32 = mode == "tf32"
        model = build_model("E2", tables["n_channels"], tables["n_times"], torch.from_numpy(prototypes)).to(device)
        model.load_state_dict(base_state)
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout): module.p = 0.0
            if isinstance(module, torch.nn.MultiheadAttention): module.dropout = 0.0
        model.eval()
        amp_dtype = torch.float16 if mode == "fp16" else torch.bfloat16
        with torch.no_grad():
            ctx = torch.autocast("cuda", dtype=amp_dtype) if mode in {"fp16", "bf16"} else nullcontext()
            with ctx:
                outputs = model_forward(model, "E2", x[:64])[0].float()
        results[mode] = {"evaluation_logits_max_abs_diff": float((outputs - reference).abs().max().cpu())}

        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=mode == "fp16")

        def step():
            optimizer.zero_grad(set_to_none=True)
            ctx = torch.autocast("cuda", dtype=amp_dtype) if mode in {"fp16", "bf16"} else nullcontext()
            with ctx:
                logits = model_forward(model, "E2", x)[0]
                loss = F.cross_entropy(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            finite_grads = all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            return float(loss.detach().cpu()), bool(torch.isfinite(grad_norm)), bool(finite_grads)

        step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        vals = [step() for _ in range(2)]
        torch.cuda.synchronize()
        results[mode].update({
            "seconds_per_training_step": (time.perf_counter() - t0) / 2,
            "losses_after_warmup": [v[0] for v in vals],
            "finite_grad_norms": all(v[1] for v in vals),
            "finite_gradients": all(v[2] for v in vals),
            "peak_cuda_gb": torch.cuda.max_memory_allocated(device) / 1024**3,
        })
    baseline = results["float32"]["seconds_per_training_step"]
    for mode in modes:
        results[mode]["speedup_vs_float32"] = baseline / results[mode]["seconds_per_training_step"]
    out = HERE / "diagnostics" / "precision_modes_benchmark_v2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
