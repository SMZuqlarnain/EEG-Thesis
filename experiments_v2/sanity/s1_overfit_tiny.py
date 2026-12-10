"""S1: require E1 to memorize 256 training epochs from 24 words."""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from common import ARTIFACTS, OUT, classification_metrics, load_context, normalize_epochs, open_cache, partition_indices, seed_all, write_result
from models.broadband import BroadbandEEGTransformer


def main() -> None:
    seed = 42
    seed_all(seed)
    started = time.time()
    ctx = load_context()
    idx, y = partition_indices(ctx, "train")
    class_counts = np.bincount(y, minlength=len(ctx["vocabulary"]))
    classes = np.argsort(-class_counts, kind="mergesort")[:24]
    rng = np.random.default_rng(seed)
    selected, selected_y = [], []
    quotas = np.full(len(classes), 256 // len(classes), dtype=int)
    quotas[: 256 % len(classes)] += 1
    for class_id, quota in zip(classes, quotas):
        candidates = idx[y == class_id]
        chosen = rng.choice(candidates, int(quota), replace=False)
        selected.extend(chosen.tolist())
        selected_y.extend([int(class_id)] * int(quota))
    selected = np.asarray(selected, dtype=np.int64)
    selected_y = np.asarray(selected_y, dtype=np.int64)
    perm = rng.permutation(len(selected))
    selected, selected_y = selected[perm], selected_y[perm]
    cache = open_cache(ctx)
    x = torch.from_numpy(normalize_epochs(cache[selected]))
    y_t = torch.from_numpy(selected_y)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BroadbandEEGTransformer(
        n_channels=ctx["tables"]["n_channels"], n_times=ctx["tables"]["n_times"],
        n_classes=len(ctx["vocabulary"]), prototypes=torch.from_numpy(ctx["prototypes"]),
        d_model=128, n_heads=4, n_layers=3, dropout=0.0, temperature=0.1,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    loader = DataLoader(TensorDataset(x, y_t), batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed))
    history = []
    threshold_epoch = None
    for epoch in range(1, 101):
        model.train()
        losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            train_logits = torch.cat([model(x[b:b + 64].to(device))[0].cpu() for b in range(0, len(x), 64)]).numpy()
        metrics = classification_metrics(selected_y, train_logits, len(ctx["vocabulary"]))
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "train_top1": metrics["top1"], "train_unique_predictions": metrics["unique_predictions"]}
        history.append(row)
        if epoch == 1 or epoch % 10 == 0 or metrics["top1"] >= 0.98:
            print(f"epoch {epoch:03d} loss={row['loss']:.4f} train_top1={row['train_top1']:.4f} unique={row['train_unique_predictions']}", flush=True)
        if metrics["top1"] >= 0.98:
            threshold_epoch = epoch
            break
    pass_gate = threshold_epoch is not None
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.cpu().state_dict(), "seed": seed, "selected_rows": selected, "selected_labels": selected_y}, ARTIFACTS / "S1_e1_overfit.pt")
    config = {
        "seed": seed, "n_trials": int(len(selected)), "n_distinct_words": int(len(np.unique(selected_y))),
        "epochs_max": 100, "batch_size": 32, "learning_rate": 1e-3, "optimizer": "AdamW",
        "loss": "cross_entropy", "weight_decay": 0.0, "dropout": 0.0, "clip_grad_norm": 1.0,
        "candidate_count": len(ctx["vocabulary"]), "data_normalization": "existing per-trial/per-channel training-free z-score",
        "device": str(device), "training_subset_selection": "top 24 training classes, class-balanced 256 trials, deterministic RNG",
    }
    (OUT / "configs").mkdir(parents=True, exist_ok=True)
    (OUT / "configs" / "S1_overfit_tiny.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_result("S1_overfit_tiny", {
        "check": "S1", "criterion": "training top-1 >= 0.98", "pass": pass_gate,
        "threshold_epoch": threshold_epoch, "final_epoch": history[-1]["epoch"],
        "final_train_metrics": metrics, "distinct_training_words": [ctx["vocabulary"][i] for i in classes],
        "config": config, "history": history, "runtime_seconds": time.time() - started,
    })


if __name__ == "__main__":
    main()
