"""Run one validation-only E1 recipe for Phase 2 collapse diagnosis."""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments_v2" / "sanity"))
from common import classification_metrics, load_context, normalize_epochs, open_cache, partition_indices, seed_all
from models.broadband import BroadbandEEGTransformer


RECIPES = {
    "plain_ce": {"loss": "ce", "class_weight": "none", "lr": 3e-4, "weight_decay": 0.01, "temperature": 0.1, "normalization": "per_trial_channel", "sampling": "natural", "augmentation": True},
    "inverse_sqrt_weighted_ce": {"loss": "ce", "class_weight": "inverse_sqrt", "lr": 3e-4, "weight_decay": 0.01, "temperature": 0.1, "normalization": "per_trial_channel", "sampling": "natural", "augmentation": True},
    "inverse_frequency_ce": {"loss": "ce", "class_weight": "inverse_frequency", "lr": 3e-4, "weight_decay": 0.01, "temperature": 0.1, "normalization": "per_trial_channel", "sampling": "natural", "augmentation": True},
    "label_smoothing_0p1": {"loss": "label_smoothing", "class_weight": "none", "smoothing": 0.1, "lr": 3e-4, "weight_decay": 0.01, "temperature": 0.1, "normalization": "per_trial_channel", "sampling": "natural", "augmentation": True},
    "prototype_infonce_t0p05": {"loss": "ce", "class_weight": "none", "lr": 3e-4, "weight_decay": 0.01, "temperature": 0.05, "normalization": "per_trial_channel", "sampling": "natural", "augmentation": True},
    "prototype_infonce_t0p2": {"loss": "ce", "class_weight": "none", "lr": 3e-4, "weight_decay": 0.01, "temperature": 0.2, "normalization": "per_trial_channel", "sampling": "natural", "augmentation": True},
    "mse_to_prototype": {"loss": "mse", "class_weight": "none", "lr": 3e-4, "weight_decay": 0.01, "temperature": 0.1, "normalization": "per_trial_channel", "sampling": "natural", "augmentation": True},
    "sqrt_frequency_sampling": {"loss": "ce", "class_weight": "none", "lr": 3e-4, "weight_decay": 0.01, "temperature": 0.1, "normalization": "per_trial_channel", "sampling": "sqrt_frequency", "augmentation": True},
    "lr_1e5": {"loss": "ce", "class_weight": "none", "lr": 1e-5, "weight_decay": 0.01, "temperature": 0.1, "normalization": "per_trial_channel", "sampling": "natural", "augmentation": True},
    "lr_1e3": {"loss": "ce", "class_weight": "none", "lr": 1e-3, "weight_decay": 0.01, "temperature": 0.1, "normalization": "per_trial_channel", "sampling": "natural", "augmentation": True},
    "weight_decay_0": {"loss": "ce", "class_weight": "none", "lr": 3e-4, "weight_decay": 0.0, "temperature": 0.1, "normalization": "per_trial_channel", "sampling": "natural", "augmentation": True},
    "global_channel_zscore": {"loss": "ce", "class_weight": "none", "lr": 3e-4, "weight_decay": 0.01, "temperature": 0.1, "normalization": "global_train_channel", "sampling": "natural", "augmentation": True},
    "current_combined": {"loss": "combined", "class_weight": "inverse_sqrt", "lr": 3e-4, "weight_decay": 0.01, "temperature": 0.1, "normalization": "per_trial_channel", "sampling": "natural", "augmentation": True, "contrastive_weight": 1.0, "variance_weight": 0.1},
}


class TrialDataset(Dataset):
    def __init__(self, cache, indices, labels, normalization, global_stats=None):
        self.cache = cache
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.normalization = normalization
        self.global_stats = global_stats

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        values = np.asarray(self.cache[int(self.indices[i])], dtype=np.float32)[None, ...]
        if self.normalization == "per_trial_channel":
            values = normalize_epochs(values)
        else:
            mean, std = self.global_stats
            values = np.clip((values - mean[None, None, :]) / std[None, None, :], -8.0, 8.0)
        return torch.from_numpy(values[0]), int(self.labels[i])


def train_channel_stats(cache, train_indices, batch_size=512):
    total = np.zeros(105, dtype=np.float64)
    squares = np.zeros(105, dtype=np.float64)
    count = 0
    for start in range(0, len(train_indices), batch_size):
        x = np.asarray(cache[train_indices[start:start + batch_size]], dtype=np.float32)
        total += x.sum(axis=(0, 1), dtype=np.float64)
        squares += (x.astype(np.float64) ** 2).sum(axis=(0, 1))
        count += x.shape[0] * x.shape[1]
    mean = total / count
    var = np.maximum(squares / count - mean**2, 1e-8)
    std = np.sqrt(var)
    return mean.astype(np.float32), std.astype(np.float32), {
        "fit_scope": "training participants only",
        "n_epochs": int(len(train_indices)),
        "n_samples_per_channel": int(count),
        "mean_min": float(mean.min()), "mean_max": float(mean.max()),
        "std_min": float(std.min()), "std_max": float(std.max()),
        "std_channels_below_1e-3": int(np.sum(std < 1e-3)),
    }


def augment(x):
    # x is (batch, time, channel); all random values are seeded per run.
    shift = int(torch.randint(-4, 5, (1,), device=x.device))
    if shift:
        x = torch.roll(x, shifts=shift, dims=1)
    width = 12
    start = int(torch.randint(0, x.shape[1] - width + 1, (1,), device=x.device))
    x = x.clone()
    x[:, start:start + width] = 0
    keep = torch.rand(x.shape[0], 1, x.shape[2], device=x.device) > 0.05
    scale = 0.9 + 0.2 * torch.rand(x.shape[0], 1, 1, device=x.device)
    return x * keep * scale + torch.randn_like(x) * 0.02


def same_word_infonce(embedding, labels, temperature=0.1):
    logits = embedding @ embedding.T / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    eye = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    logits = logits.masked_fill(eye, -1e4)
    match = (labels[:, None] == labels[None, :]) & ~eye
    positive = match.sum(dim=1)
    keep = positive > 0
    if not torch.any(keep):
        return embedding.sum() * 0.0
    log_probability = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    mean_positive = (log_probability * match).sum(dim=1) / positive.clamp(min=1)
    return -mean_positive[keep].mean()


def variance_hinge(embedding):
    return torch.relu(embedding.shape[1] ** -0.5 - embedding.std(dim=0)).mean()


@torch.no_grad()
def evaluate(model, loader, device, n_classes):
    model.eval()
    logits_parts, y_parts = [], []
    for x, y in loader:
        logits_parts.append(model(x.to(device))[0].float().cpu().numpy())
        y_parts.append(y.numpy())
    logits, y = np.concatenate(logits_parts), np.concatenate(y_parts)
    return classification_metrics(y, logits, n_classes), logits


def get_git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def run_recipe(recipe_name: str, seed: int = 42, epochs: int = 8, batch_size: int = 256):
    if recipe_name not in RECIPES:
        raise KeyError(f"Unknown recipe {recipe_name}; options: {list(RECIPES)}")
    cfg = dict(RECIPES[recipe_name])
    seed_all(seed)
    started = time.time()
    ctx = load_context()
    train_idx, train_y = partition_indices(ctx, "train")
    val_idx, val_y = partition_indices(ctx, "validation")
    n_classes = len(ctx["vocabulary"])
    counts = np.bincount(train_y, minlength=n_classes).astype(np.float64)
    weight = None
    if cfg["class_weight"] == "inverse_sqrt":
        weight = np.divide(1.0, np.sqrt(counts), out=np.zeros_like(counts), where=counts > 0)
        weight *= n_classes / weight.sum()
    elif cfg["class_weight"] == "inverse_frequency":
        weight = np.divide(1.0, counts, out=np.zeros_like(counts), where=counts > 0)
        weight *= n_classes / weight.sum()
    weight_t = torch.from_numpy(weight.astype(np.float32)) if weight is not None else None

    cache = open_cache(ctx)
    global_stats = None
    stats_summary = None
    if cfg["normalization"] == "global_train_channel":
        mean, std, stats_summary = train_channel_stats(cache, train_idx)
        global_stats = (mean, std)
    train_ds = TrialDataset(cache, train_idx, train_y, cfg["normalization"], global_stats)
    val_ds = TrialDataset(cache, val_idx, val_y, cfg["normalization"], global_stats)
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    if cfg["sampling"] == "sqrt_frequency":
        sample_weights = 1.0 / np.sqrt(counts[train_y])
        sampler = WeightedRandomSampler(torch.as_tensor(sample_weights, dtype=torch.double), num_samples=len(train_y), replacement=True, generator=generator)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=(sampler is None), sampler=sampler, generator=generator, num_workers=0, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BroadbandEEGTransformer(
        ctx["tables"]["n_channels"], ctx["tables"]["n_times"], n_classes,
        torch.from_numpy(ctx["prototypes"]), d_model=128, n_heads=4, n_layers=3,
        dropout=0.2, temperature=cfg["temperature"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    history = []
    best_mrr = -1.0
    best_epoch = None
    best_metrics = None
    best_state = None
    for epoch in range(1, epochs + 1):
        if epoch <= 2:
            lr = cfg["lr"] * epoch / 2.0
        else:
            progress = (epoch - 2) / max(1, epochs - 2)
            lr = cfg["lr"] * 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        losses = []
        grad_norms = []
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if cfg["augmentation"]:
                x = augment(x)
            if not torch.isfinite(x).all():
                raise FloatingPointError("Non-finite EEG values entered the model.")
            optimizer.zero_grad(set_to_none=True)
            logits, embedding = model(x)
            if not torch.isfinite(logits).all() or not torch.isfinite(embedding).all():
                raise FloatingPointError("Non-finite model outputs.")
            if cfg["loss"] == "mse":
                loss = F.mse_loss(embedding, model.prototypes[y])
            elif cfg["loss"] == "label_smoothing":
                loss = F.cross_entropy(logits, y, label_smoothing=cfg["smoothing"])
            elif cfg["loss"] == "combined":
                ce = F.cross_entropy(logits, y, weight=weight_t.to(device))
                contrastive = same_word_infonce(embedding, y, temperature=0.1)
                loss = ce + cfg["contrastive_weight"] * contrastive + cfg["variance_weight"] * variance_hinge(embedding)
            else:
                loss = F.cross_entropy(logits, y, weight=weight_t.to(device) if weight_t is not None else None)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss.")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            grad_norms.append(float(grad_norm.detach().cpu()))
            if not np.isfinite(grad_norms[-1]):
                raise FloatingPointError("Non-finite gradient norm.")
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_metrics, val_logits = evaluate(model, val_loader, device, n_classes)
        the_id = ctx["vocabulary"].index("the") if "the" in ctx["vocabulary"] else -1
        predicted = np.argmax(val_logits, axis=1)
        epoch_metrics = {
            **val_metrics,
            "validation_fraction_predicted_the": float(np.mean(predicted == the_id)) if the_id >= 0 else None,
            "is_collapse_unique_predictions_below_20": val_metrics["unique_predictions"] < 20,
        }
        row = {
            "epoch": epoch, "learning_rate": lr, "train_loss_mean": float(np.mean(losses)),
            "gradient_norm_preclip_mean": float(np.mean(grad_norms)),
            "gradient_norm_preclip_max": float(np.max(grad_norms)),
            "gradient_norm_preclip_min": float(np.min(grad_norms)),
            "fraction_gradient_norms_above_clip": float(np.mean(np.asarray(grad_norms) > 1.0)),
            "fraction_gradient_norms_below_1e-6": float(np.mean(np.asarray(grad_norms) < 1e-6)),
            "validation": epoch_metrics,
        }
        history.append(row)
        if val_metrics["mrr"] > best_mrr:
            best_mrr = val_metrics["mrr"]
            best_epoch = epoch
            best_metrics = epoch_metrics
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(f"{recipe_name} seed={seed} epoch={epoch}/{epochs} loss={row['train_loss_mean']:.4f} val_top1={val_metrics['top1']:.4f} mrr={val_metrics['mrr']:.4f} unique={val_metrics['unique_predictions']} the={epoch_metrics['validation_fraction_predicted_the']:.3f}", flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = ROOT / "experiments_v2" / "phase2" / f"{recipe_name}_seed{seed}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "experiment": f"phase2_{recipe_name}", "recipe": recipe_name, "seed": seed,
        "git_commit": get_git_commit(), "epochs": epochs, "batch_size": batch_size,
        "eval_batch_size": 512, "model": "E1 BroadbandEEGTransformer",
        "d_model": 128, "n_heads": 4, "n_layers": 3, "dropout": 0.2,
        "optimizer": "AdamW", "grad_clip_norm": 1.0,
        "schedule": "2-epoch linear warmup then cosine decay",
        "candidate_count": n_classes, "split": ctx["split"],
        "class_weight": cfg["class_weight"], "sampling": cfg["sampling"],
        "loss": cfg["loss"], "temperature": cfg["temperature"],
        "normalization": cfg["normalization"], "normalization_stats": stats_summary,
        "augmentation": "time shift +/-4, shared 12-sample zero span, 5% channel dropout, gain 0.9-1.1, Gaussian noise sd 0.02" if cfg["augmentation"] else "none",
        "checkpoint_selection": "highest validation MRR; global test partition not loaded",
        "runtime_device": str(device), "runtime_seconds": time.time() - started,
    }
    metrics = {
        "experiment": config["experiment"], "config": config,
        "best_validation_mrr": best_mrr, "best_epoch": best_epoch,
        "best_validation_metrics": best_metrics, "per_epoch": history,
        "collapse_diagnosis": "collapse" if best_metrics["unique_predictions"] < 20 else "not_collapsed_by_unique_prediction_rule",
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    torch.save({"model": best_state, "epoch": best_epoch, "validation_mrr": best_mrr, "seed": seed, "recipe": recipe_name}, run_dir / "best_validation_mrr.pt")
    print("run_dir", run_dir, flush=True)
    return {"recipe": recipe_name, "seed": seed, "best_epoch": best_epoch, "best_validation_mrr": best_mrr, "validation_top1": best_metrics["top1"], "validation_top5": best_metrics["top5"], "validation_macro_f1": best_metrics["macro_f1"], "validation_balanced_accuracy": best_metrics["balanced_accuracy"], "unique_predictions": best_metrics["unique_predictions"], "fraction_the": best_metrics["validation_fraction_predicted_the"], "collapse": best_metrics["is_collapse_unique_predictions_below_20"], "run_dir": str(run_dir.relative_to(ROOT))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", choices=sorted(RECIPES), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    try:
        result = run_recipe(args.recipe, args.seed, args.epochs, args.batch_size)
    except Exception as exc:
        fail = ROOT / "experiments_v2" / "phase2" / "failed_runs.jsonl"
        fail.parent.mkdir(parents=True, exist_ok=True)
        with fail.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"recipe": args.recipe, "seed": args.seed, "epochs": args.epochs, "git_commit": get_git_commit(), "error": repr(exc), "time_utc": datetime.now(timezone.utc).isoformat()}) + "\n")
        raise
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
