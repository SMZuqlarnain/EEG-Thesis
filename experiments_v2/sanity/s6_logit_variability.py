"""S6: measure saved E1/E3 checkpoint logits on validation participants only."""
from __future__ import annotations

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from common import load_context, normalize_epochs, open_cache, partition_indices, write_result
from models.broadband import BroadbandEEGTransformer

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
E1_CHECKPOINT = ROOT / "checkpoints" / "E1_broadband_20261207_110759.pt"
E3_DIR = ROOT / "experiments" / "E3_adaptive_normalized_frequency"
sys.path.insert(0, str(E3_DIR.parent / "E2_fixed_normalized_frequency"))
sys.path.insert(0, str(E3_DIR))
from model_e3 import AdaptiveNormalizedFrequencyModel


@torch.no_grad()
def get_logits(model, cache, indices, device, batch_size=256):
    model.eval()
    chunks = []
    for start in range(0, len(indices), batch_size):
        x = torch.from_numpy(normalize_epochs(cache[indices[start:start + batch_size]])).to(device)
        chunks.append(model(x)[0].float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def summarize(logits):
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)
    per_trial_entropy = -(probs * np.log(np.clip(probs, 1e-15, 1.0))).sum(axis=1)
    marginal = probs.mean(axis=0)
    marginal_entropy = float(-(marginal * np.log(np.clip(marginal, 1e-15, 1.0))).sum())
    pred = probs.argmax(axis=1)
    counts = np.bincount(pred, minlength=probs.shape[1])
    predicted_frequency = counts / len(pred)
    argmax_entropy = float(-(predicted_frequency[predicted_frequency > 0] * np.log(predicted_frequency[predicted_frequency > 0])).sum())
    return {
        "n_trials": int(len(logits)),
        "n_classes": int(logits.shape[1]),
        "mean_logit_sd_across_trials_per_class": float(logits.std(axis=0).mean()),
        "median_logit_sd_across_trials_per_class": float(np.median(logits.std(axis=0))),
        "mean_within_trial_logit_sd": float(logits.std(axis=1).mean()),
        "mean_trial_distribution_entropy_nats": float(per_trial_entropy.mean()),
        "mean_trial_distribution_entropy_bits": float((per_trial_entropy / np.log(2)).mean()),
        "marginal_prediction_entropy_nats": marginal_entropy,
        "argmax_label_distribution_entropy_nats": argmax_entropy,
        "argmax_label_distribution_entropy_fraction_of_uniform": argmax_entropy / float(np.log(logits.shape[1])),
        "uniform_entropy_nats": float(np.log(logits.shape[1])),
        "unique_predicted_words": int(np.count_nonzero(counts)),
        "most_common_prediction_index": int(np.argmax(counts)),
        "most_common_prediction_share": float(counts.max() / len(pred)),
        "mean_pairwise_l2_logit_distance_from_trial_mean": float(np.sqrt(np.mean(np.sum((logits - logits.mean(axis=0, keepdims=True)) ** 2, axis=1)))),
    }


def main():
    ctx = load_context()
    val_idx, _ = partition_indices(ctx, "validation")
    cache = open_cache(ctx)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_channels, n_times, n_classes = ctx["tables"]["n_channels"], ctx["tables"]["n_times"], len(ctx["vocabulary"])
    e1_ckpt = torch.load(E1_CHECKPOINT, map_location="cpu", weights_only=False)
    e1 = BroadbandEEGTransformer(n_channels, n_times, n_classes, torch.from_numpy(ctx["prototypes"]), d_model=128, n_heads=4, n_layers=3, dropout=0.15, temperature=0.1).to(device)
    e1.load_state_dict(e1_ckpt["model"])
    e1_logits = get_logits(e1, cache, val_idx, device)

    config = json.loads((E3_DIR / "config.json").read_text(encoding="utf-8"))
    e3_ckpt = torch.load(E3_DIR / "checkpoints" / "best_validation_mrr.pt", map_location="cpu", weights_only=False)
    e3 = AdaptiveNormalizedFrequencyModel(n_channels, n_times, n_classes, torch.from_numpy(ctx["prototypes"]), d_model=config["d_model"], n_heads=config["n_heads"], n_layers=config["n_layers"], dropout=config["dropout"], temperature=config["temperature"]).to(device)
    e3.load_state_dict(e3_ckpt["model"])
    e3_logits = get_logits(e3, cache, val_idx, device)
    e1_summary, e3_summary = summarize(e1_logits), summarize(e3_logits)
    write_result("S6_logit_variability", {
        "check": "S6",
        "checkpoint_seed": 42,
        "evaluation_split": "validation participants YRP and YSD; global test participants were not read",
        "E1": {"checkpoint": str(E1_CHECKPOINT.relative_to(ROOT)), "logit_diagnostics": e1_summary},
        "E3": {"checkpoint": str((E3_DIR / "checkpoints" / "best_validation_mrr.pt").relative_to(ROOT)), "selected_epoch": e3_ckpt.get("epoch"), "selection_metric": "validation MRR", "logit_diagnostics": e3_summary},
        "interpretation": "Very small across-trial logit dispersion together with low marginal entropy and one dominant predicted class indicates trial-independent or near-trial-independent predictions.",
    })
    print("E1", json.dumps(e1_summary))
    print("E3", json.dumps(e3_summary))


if __name__ == "__main__":
    main()
