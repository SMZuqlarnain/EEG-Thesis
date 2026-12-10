"""Paired trial comparisons of E1 and E1_v2. Reads saved predictions. Reloads E1 once."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.broadband import BroadbandEEGTransformer  # noqa: E402
from models.data import encode_targets, indices_for, in_vocabulary, load_split, materialize, read_tables  # noqa: E402
from models.paths import RESULTS_DIR, SEMANTIC_PATH, VOCAB_PATH  # noqa: E402

PREDS = RESULTS_DIR / "predictions"
OUT = ROOT / "reports" / "e1_v2_comparison_stats.json"


def e1_predictions():
    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))["vocabulary"]
    raw = np.load(SEMANTIC_PATH, allow_pickle=True)["vectors"].astype(np.float32)
    prototypes = raw.copy()
    prototypes -= prototypes.mean(axis=0, keepdims=True)
    prototypes /= np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-8)
    tables = read_tables()
    split = load_split()
    idx = indices_for(tables["subject"], split["test"], tables["word"])
    y = encode_targets(tables["word"], idx, vocab)
    idx, y = in_vocabulary(idx, y)
    ckpt = torch.load(ROOT / "checkpoints" / "E1_broadband_20261207_110759.pt", map_location="cpu", weights_only=False)
    model = BroadbandEEGTransformer(
        105, 250, len(vocab), torch.from_numpy(prototypes), d_model=128, n_heads=4, n_layers=3, dropout=0.15, temperature=0.1
    )
    model.load_state_dict(ckpt["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    x, _ = materialize(idx)
    preds = []
    with torch.no_grad():
        for start in range(0, len(y), 512):
            logits, _ = model(x[start : start + 512].to(device))
            preds.append(torch.argmax(logits, dim=1).cpu().numpy())
    return y, np.concatenate(preds), tables["subject"][idx], vocab


def mcnemar_and_bootstrap(y, pred_a, pred_b, subjects, rng, n=10000):
    out = {}
    for subject in sorted(set(subjects.tolist())):
        mask = subjects == subject
        correct_a = pred_a[mask] == y[mask]
        correct_b = pred_b[mask] == y[mask]
        both = int(np.sum(correct_a & correct_b))
        only_a = int(np.sum(correct_a & ~correct_b))
        only_b = int(np.sum(~correct_a & correct_b))
        neither = int(np.sum(~correct_a & ~correct_b))
        discordant = only_a + only_b
        if discordant == 0:
            p_value = 1.0
        else:
            # Exact two-sided sign flip of discordant trials. b is the newer model.
            flips = rng.binomial(discordant, 0.5, size=n)
            stat = abs(only_b - only_a)
            perm = np.abs(2 * flips - discordant)
            p_value = float((np.sum(perm >= stat) + 1) / (n + 1))
        diff = correct_b.astype(np.float64) - correct_a.astype(np.float64)
        boots = np.empty(n)
        n_trials = len(diff)
        for i in range(n):
            take = rng.integers(0, n_trials, n_trials)
            boots[i] = diff[take].mean()
        out[str(subject)] = {
            "n": int(n_trials),
            "accuracy_reference": float(correct_a.mean()),
            "accuracy_candidate": float(correct_b.mean()),
            "accuracy_difference": float(diff.mean()),
            "trial_bootstrap_95ci": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "discordant_reference_only": only_a,
            "discordant_candidate_only": only_b,
            "both_correct": both,
            "neither_correct": neither,
            "paired_signflip_p": p_value,
            "note": (
                "The interval resamples trials inside one participant. "
                "Trials are not independent, and two participants do not support a population interval."
            ),
        }
    return out


def summarize(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    history = payload["validation_history"]
    gap = np.array([row["val_cosine_gap"] for row in history])
    mrr = np.array([row["val_mrr"] for row in history])
    top1 = np.array([row["val_top1"] for row in history])
    ba = np.array([row["val_balanced_accuracy"] for row in history])

    def corr(a, b):
        if a.std() < 1e-12 or b.std() < 1e-12:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    test = payload["test"]
    return {
        "file": path.name,
        "ablation": payload["ablation"],
        "question": payload["question"],
        "seconds": payload["seconds"],
        "n_trainable": payload["n_trainable"],
        "seed": payload["seed"],
        "selection": payload["selection"],
        "spec": payload.get("spec"),
        "final_train": {k: history[-1][k] for k in ("train_loss", "train_ce", "train_contrastive", "train_variance")},
        "val_corr_gap_mrr": corr(gap, mrr),
        "val_corr_gap_top1": corr(gap, top1),
        "val_corr_gap_ba": corr(gap, ba),
        "best_val_mrr": float(mrr.max()),
        "best_val_mrr_epoch": int(mrr.argmax() + 1),
        "classification": test["classification"],
        "semantic": test["semantic"],
        "predictions": {
            k: test["predictions"][k]
            for k in (
                "unique_predicted",
                "majority_prediction_pct",
                "prediction_entropy_nats",
                "n_classes_with_recall_gt_0",
            )
        },
        "embeddings": test["embeddings"],
        "by_subject": test["by_subject"],
        "baselines": test["baselines"],
    }


def main():
    y_e1, pred_e1, subjects, vocab = e1_predictions()
    the = vocab.index("the")
    majority = np.full_like(y_e1, the)
    files = sorted(PREDS.glob("E1v2_*.npz"))
    rng = np.random.default_rng(0)
    rows = []
    for pred_path in files:
        stem = pred_path.stem
        matches = list(RESULTS_DIR.glob(stem + ".json"))
        if len(matches) != 1:
            raise RuntimeError(f"Expected one JSON for {stem}, found {matches}")
        summary = summarize(matches[0])
        loaded = np.load(pred_path, allow_pickle=False)
        y = loaded["y_true"]
        pred = loaded["y_pred"]
        sub = loaded["subject"]
        if not np.array_equal(y, y_e1) or not np.array_equal(sub, subjects):
            raise RuntimeError(f"Trial alignment failed for {stem}")
        summary["versus_e1"] = mcnemar_and_bootstrap(y, pred_e1, pred, sub, rng)
        summary["versus_majority"] = mcnemar_and_bootstrap(y, majority, pred, sub, rng)
        rows.append(summary)
        print(
            summary["ablation"],
            "top1",
            round(summary["classification"]["top1"], 4),
            "top5",
            round(summary["classification"]["top5"], 4),
            "ba",
            round(summary["classification"]["balanced_accuracy"], 5),
            "mrr",
            round(summary["semantic"]["semantic_mrr"], 4),
            "gap",
            round(summary["semantic"]["cosine_gap_roll1"], 5),
            "pct_the",
            round(summary["predictions"]["majority_prediction_pct"], 3),
            "unique",
            summary["predictions"]["unique_predicted"],
            "epoch",
            summary["selection"]["checkpoint_epoch"],
            "pair_cos",
            round(summary["embeddings"]["mean_pairwise_cosine"], 3),
        )
    OUT.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
