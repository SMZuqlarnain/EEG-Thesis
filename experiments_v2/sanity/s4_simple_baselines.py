"""S4: ridge-to-fastText retrieval and multinomial logistic EEG baselines."""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import ARTIFACTS, OUT, classification_metrics, load_context, normalize_epochs, open_cache, partition_indices, seed_all, write_result


def make_features(cache, indices, batch_size=256):
    n_channels = 105
    region_edges = (0.0, 0.125, 0.25, 0.375, 0.5)
    n_summary = n_channels * 6
    n_flat = 25 * n_channels
    summary = np.empty((len(indices), n_summary), dtype=np.float32)
    composite = np.empty((len(indices), n_summary + n_flat), dtype=np.float32)
    freqs = np.fft.rfftfreq(250, d=1.0)
    region_bins = [np.flatnonzero((freqs > lo) & (freqs <= hi)) for lo, hi in zip(region_edges[:-1], region_edges[1:])]
    for start in range(0, len(indices), batch_size):
        stop = min(len(indices), start + batch_size)
        x = normalize_epochs(cache[indices[start:stop]])  # (batch, time, channel)
        mean = x.mean(axis=1)
        variance = x.var(axis=1)
        power = np.abs(np.fft.rfft(x, axis=1)) ** 2
        region_power = [np.log1p(power[:, bins, :].mean(axis=1)) for bins in region_bins]
        features = np.concatenate([mean, variance, *region_power], axis=1)
        downsampled = x[:, ::10, :].reshape(len(x), -1)
        summary[start:stop] = features
        composite[start:stop] = np.concatenate([features, downsampled], axis=1)
    return summary, composite


def standardize(train, other):
    mean = train.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = train.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    return (train - mean) / scale, (other - mean) / scale, {"mean": mean, "scale": scale}


def ridge_retrieval(x_train, y_train, x_val, prototypes, device, alpha=1.0):
    xt = torch.from_numpy(x_train).to(device)
    xv = torch.from_numpy(x_val).to(device)
    targets = torch.from_numpy(prototypes[y_train]).to(device)
    target_mean = targets.mean(dim=0, keepdim=True)
    centered_y = targets - target_mean
    # Standardized predictors already have training-only centering. Solve a
    # ridge normal equation and keep the target intercept separate.
    gram = xt.T @ xt
    gram.diagonal().add_(alpha)
    coef = torch.linalg.solve(gram, xt.T @ centered_y)
    predicted = xv @ coef + target_mean
    predicted = F.normalize(predicted, dim=-1)
    scores = predicted @ torch.from_numpy(prototypes).to(device).T
    return scores.float().cpu().numpy()


def logistic_fit(x_train, y_train, x_val, y_val, n_classes, device, seed=42, epochs=10, batch_size=512):
    torch.manual_seed(seed)
    model = nn.Linear(x_train.shape[1], n_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    xt = torch.from_numpy(x_train).to(device)
    yt = torch.from_numpy(y_train.astype(np.int64)).to(device)
    xv = torch.from_numpy(x_val).to(device)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(yt), generator=rng)
        losses = []
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xt[rows])
            loss = F.cross_entropy(logits, yt[rows])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            val_logits = model(xv).float().cpu().numpy()
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "validation": classification_metrics(y_val, val_logits, n_classes)})
        print(f"logistic epoch {epoch} loss={np.mean(losses):.4f} val_top1={history[-1]['validation']['top1']:.4f}", flush=True)
    return history[-1]["validation"], history


def main():
    started = time.time()
    seed = 42
    seed_all(seed)
    ctx = load_context()
    train_idx, y_train = partition_indices(ctx, "train")
    val_idx, y_val = partition_indices(ctx, "validation")
    cache = open_cache(ctx)
    train_summary, train_composite = make_features(cache, train_idx)
    val_summary, val_composite = make_features(cache, val_idx)
    summary_train, summary_val, summary_scaler = standardize(train_summary, val_summary)
    composite_train, composite_val, composite_scaler = standardize(train_composite, val_composite)
    del train_summary, train_composite, val_summary, val_composite
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ridge_scores = ridge_retrieval(composite_train, y_train, composite_val, ctx["prototypes"], device, alpha=1.0)
    ridge_metrics = classification_metrics(y_val, ridge_scores, len(ctx["vocabulary"]))
    logistic_metrics, logistic_history = logistic_fit(summary_train, y_train, summary_val, y_val, len(ctx["vocabulary"]), device, seed)
    payload = {
        "check": "S4",
        "evaluation_split": "validation participants only; global test participants were not loaded",
        "vocabulary_size": len(ctx["vocabulary"]),
        "ridge_regression_to_frozen_fasttext_prototypes": {
            "metrics": ridge_metrics,
            "features": "per-channel mean, variance, four normalized-DFT interval powers, plus flattened every-10th-sample epoch",
            "ridge_alpha": 1.0,
        },
        "multinomial_logistic_regression": {
            "metrics": logistic_metrics,
            "features": "per-channel mean, variance, and four normalized-DFT interval powers",
            "optimizer": "AdamW on linear softmax classifier",
            "history": logistic_history,
        },
        "scaler_fit_scope": "training participants only",
        "config": {"seed": seed, "logistic_epochs": 10, "batch_size": 512, "logistic_lr": 3e-3, "logistic_weight_decay": 1e-4, "device": str(device)},
        "runtime_seconds": time.time() - started,
    }
    (OUT / "configs").mkdir(parents=True, exist_ok=True)
    (OUT / "configs" / "S4_simple_baselines.json").write_text(json.dumps(payload["config"], indent=2), encoding="utf-8")
    write_result("S4_simple_baselines", payload)


if __name__ == "__main__":
    main()
