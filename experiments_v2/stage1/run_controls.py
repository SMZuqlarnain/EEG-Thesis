"""Fast Stage 1 controls for cached ZuCo EEG epochs.

Controls are invoked separately so the subject-identity gate and the C3
alignment gate can be reviewed before proceeding to later controls. All fitting
and scaling use training rows only. Outputs are written to reports_v2/stage1/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments_v2" / "sanity"))

from common import classification_metrics, seed_all  # noqa: E402
from models.data import read_tables  # noqa: E402
from models.paths import CACHE_META_PATH, CACHE_PATH, SPLIT_PATH  # noqa: E402
from s4_simple_baselines import make_features  # noqa: E402

SEED = 42
BOOTSTRAP_REPLICATES = 1000
RIDGE_ALPHA = 1.0
C3_ALPHA_GRID = (0.1, 1.0, 10.0, 100.0)
C3_OFFSETS = (-2, -1, 0, 1, 2)


def load_cache() -> np.memmap:
    meta = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
    return np.memmap(
        CACHE_PATH,
        dtype=np.float16,
        mode="r",
        shape=(meta["n"], meta["n_times"], meta["n_channels"]),
    )


def standardize(train: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    mean = train.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = train.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    return (train - mean) / scale, (other - mean) / scale, {"mean": mean, "scale": scale}


def ridge_fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray,
                      n_classes: int, alpha: float = RIDGE_ALPHA) -> np.ndarray:
    """Multiclass ridge with a centered intercept, solved on CPU or CUDA."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    xe = torch.as_tensor(x_eval, dtype=torch.float32, device=device)
    y = torch.nn.functional.one_hot(torch.as_tensor(y_train, device=device), n_classes).float()
    x_mean = x.mean(dim=0, keepdim=True)
    y_mean = y.mean(dim=0, keepdim=True)
    xc = x - x_mean
    yc = y - y_mean
    gram = xc.T @ xc
    gram.diagonal().add_(alpha)
    coef = torch.linalg.solve(gram, xc.T @ yc)
    scores = (xe - x_mean) @ coef + y_mean
    return scores.float().cpu().numpy()


def ridge_regress_predict(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray,
                          alpha: float) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    xe = torch.as_tensor(x_eval, dtype=torch.float32, device=device)
    y = torch.as_tensor(y_train, dtype=torch.float32, device=device).reshape(-1, 1)
    x_mean = x.mean(dim=0, keepdim=True)
    y_mean = y.mean(dim=0, keepdim=True)
    xc, yc = x - x_mean, y - y_mean
    gram = xc.T @ xc
    gram.diagonal().add_(alpha)
    coef = torch.linalg.solve(gram, xc.T @ yc)
    return (((xe - x_mean) @ coef) + y_mean).squeeze(1).cpu().numpy()


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    denominator = np.square(y_true - y_true.mean()).sum()
    if denominator <= 0:
        return 0.0
    return float(1.0 - np.square(y_true - y_pred).sum() / denominator)


def bootstrap_r2_interval(y_true: np.ndarray, y_pred: np.ndarray, seed: int) -> list[float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    rng = np.random.default_rng(seed)
    scores = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    for i in range(BOOTSTRAP_REPLICATES):
        take = rng.integers(0, len(y_true), size=len(y_true))
        scores[i] = r2_score(y_true[take], y_pred[take])
    return [float(x) for x in np.quantile(scores, [0.025, 0.975])]


def bootstrap_interval(values: np.ndarray, seed: int) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(BOOTSTRAP_REPLICATES, len(values)))
    means = values[draws].mean(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def run_c1() -> dict:
    started = time.time()
    seed_all(SEED)
    tables = read_tables()
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    train_subjects = list(split["train"])
    assert len(train_subjects) >= 6
    cache = load_cache()

    rng = np.random.default_rng(SEED)
    train_indices: list[int] = []
    eval_indices: list[int] = []
    train_classes: list[int] = []
    eval_classes: list[int] = []
    subject_eval_counts: dict[str, int] = {}
    for class_id, subject in enumerate(train_subjects):
        rows = np.flatnonzero(tables["subject"] == subject)
        rows = rng.permutation(rows)
        n_train = int(round(0.8 * len(rows)))
        train_rows, eval_rows = rows[:n_train], rows[n_train:]
        train_indices.extend(train_rows.tolist())
        eval_indices.extend(eval_rows.tolist())
        train_classes.extend([class_id] * len(train_rows))
        eval_classes.extend([class_id] * len(eval_rows))
        subject_eval_counts[subject] = int(len(eval_rows))

    train_indices_np = np.asarray(train_indices, dtype=np.int64)
    eval_indices_np = np.asarray(eval_indices, dtype=np.int64)
    y_train = np.asarray(train_classes, dtype=np.int64)
    y_eval = np.asarray(eval_classes, dtype=np.int64)
    train_summary, train_composite = make_features(cache, train_indices_np)
    eval_summary, eval_composite = make_features(cache, eval_indices_np)
    results = {}
    for name, train_x, eval_x in (
        ("summary", train_summary, eval_summary),
        ("summary_plus_every_10th_sample", train_composite, eval_composite),
    ):
        x_train, x_eval, _scaler = standardize(train_x, eval_x)
        logits = ridge_fit_predict(x_train, y_train, x_eval, len(train_subjects))
        metrics = classification_metrics(y_eval, logits, len(train_subjects))
        prediction = np.argmax(logits, axis=1)
        correct = prediction == y_eval
        subject_results = {}
        for class_id, subject in enumerate(train_subjects):
            mask = y_eval == class_id
            subject_results[subject] = {
                "n_held_out_trials": int(mask.sum()),
                "accuracy": float(correct[mask].mean()),
            }
        results[name] = {
            "features": (
                "per-channel mean, variance, and four log normalized-DFT interval powers"
                if name == "summary"
                else "summary features plus flattened every-10th-sample epoch"
            ),
            "ridge_alpha": RIDGE_ALPHA,
            "metrics": metrics,
            "accuracy_bootstrap_95ci": bootstrap_interval(correct.astype(np.float64), SEED),
            "per_subject": subject_results,
        }

    n_classes = len(train_subjects)
    chance = 1.0 / n_classes
    primary_acc = results["summary"]["metrics"]["top1"]
    passed = bool(primary_acc >= 0.50 and results["summary"]["accuracy_bootstrap_95ci"][0] > chance)
    payload = {
        "control": "C1_subject_identity",
        "seed": SEED,
        "subject_source": "training participants from results/subject_split.json only",
        "participants": train_subjects,
        "trial_split": "deterministic 80/20 random split within each training participant",
        "n_classes": n_classes,
        "chance_accuracy": chance,
        "gate": "pass iff summary-feature held-out accuracy >= 0.50 and its trial-bootstrap 95% lower bound exceeds chance",
        "gate_passed": passed,
        "train_trials": int(len(y_train)),
        "held_out_trials": int(len(y_eval)),
        "per_subject_held_out_counts": subject_eval_counts,
        "scaler_scope": "training trials only",
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "features": results,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "runtime_seconds": time.time() - started,
    }
    return payload


def run_c3() -> dict:
    started = time.time()
    seed_all(SEED)
    tables = read_tables()
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    subjects = tables["subject"]
    sentence_ids = tables["sentence_id"]
    word_ids = tables["word_id"]
    words = tables["word"]

    lookup: dict[tuple[str, int, int], int] = {}
    max_position: dict[tuple[str, int], int] = {}
    for row, (subject, sentence_id, word_id, word) in enumerate(zip(subjects, sentence_ids, word_ids, words)):
        if not word:
            continue
        key = (str(subject), int(sentence_id), int(word_id))
        if key in lookup:
            raise RuntimeError(f"Duplicate stored word key encountered: {key}")
        lookup[key] = row
        sentence_key = (str(subject), int(sentence_id))
        max_position[sentence_key] = max(max_position.get(sentence_key, int(word_id)), int(word_id))

    def target_for(indices: np.ndarray, offset: int, target_name: str) -> tuple[np.ndarray, np.ndarray]:
        values = np.full(len(indices), np.nan, dtype=np.float32)
        valid = np.zeros(len(indices), dtype=bool)
        for i, row in enumerate(indices):
            source_key = (str(subjects[row]), int(sentence_ids[row]), int(word_ids[row]))
            target_row = lookup.get((source_key[0], source_key[1], source_key[2] + offset))
            if target_row is None:
                continue
            if target_name == "word_length":
                values[i] = float(len(words[target_row]))
            else:
                group_key = (str(subjects[target_row]), int(sentence_ids[target_row]))
                denominator = max(max_position[group_key], 1)
                values[i] = float(word_ids[target_row]) / float(denominator)
            valid[i] = True
        return values, valid

    part_indices = {
        part: np.flatnonzero(np.isin(subjects, split[part]) & np.asarray([bool(w) for w in words]))
        for part in ("train", "validation", "test")
    }
    cache = load_cache()
    feature_parts: dict[str, dict[str, np.ndarray]] = {}
    for part, indices in part_indices.items():
        print(f"C3 extracting features for {part}: {len(indices)} source epochs", flush=True)
        summary, composite = make_features(cache, indices)
        feature_parts[part] = {"summary": summary, "summary_plus_every_10th_sample": composite}

    feature_descriptions = {
        "summary": "per-channel mean, variance, and four log normalized-DFT interval powers",
        "summary_plus_every_10th_sample": "summary features plus flattened every-10th-sample epoch",
    }
    target_descriptions = {
        "word_length": "character count of the normalized stored word at word_id n+k",
        "relative_word_position": "word_id of n+k divided by the maximum stored word_id in its subject/sentence",
    }
    output_rows: list[dict] = []
    test_series: dict[tuple[str, str], list[dict]] = {}

    for feature_name in feature_descriptions:
        x_parts = {part: feature_parts[part][feature_name] for part in feature_parts}
        for target_name in target_descriptions:
            labels = {
                part: {offset: target_for(indices, offset, target_name)
                       for offset in C3_OFFSETS}
                for part, indices in part_indices.items()
            }
            # Alpha is selected at k=0 on validation participants only, once
            # per target/feature family, then held fixed across all offsets.
            train_y0, train_mask0 = labels["train"][0]
            val_y0, val_mask0 = labels["validation"][0]
            x_train0, x_val0, _ = standardize(x_parts["train"][train_mask0], x_parts["validation"][val_mask0])
            alpha_scores = {}
            for alpha in C3_ALPHA_GRID:
                pred = ridge_regress_predict(x_train0, train_y0[train_mask0], x_val0, alpha)
                alpha_scores[str(alpha)] = r2_score(val_y0[val_mask0], pred)
            selected_alpha = max(C3_ALPHA_GRID, key=lambda a: (alpha_scores[str(a)], -a))

            target_series = []
            for offset in C3_OFFSETS:
                train_y, train_mask = labels["train"][offset]
                val_y, val_mask = labels["validation"][offset]
                test_y, test_mask = labels["test"][offset]
                x_train, x_val, _scaler = standardize(x_parts["train"][train_mask], x_parts["validation"][val_mask])
                x_train_test, x_test, _scaler_test = standardize(x_parts["train"][train_mask], x_parts["test"][test_mask])
                val_prediction = ridge_regress_predict(x_train, train_y[train_mask], x_val, selected_alpha)
                test_prediction = ridge_regress_predict(x_train_test, train_y[train_mask], x_test, selected_alpha)
                for part_name, actual, prediction in (
                    ("validation", val_y[val_mask], val_prediction),
                    ("test", test_y[test_mask], test_prediction),
                ):
                    train_mean = float(train_y[train_mask].mean())
                    baseline_prediction = np.full(len(actual), train_mean, dtype=np.float64)
                    record = {
                        "feature_set": feature_name,
                        "target": target_name,
                        "offset_k": offset,
                        "evaluation_participant_partition": part_name,
                        "n_trials": int(len(actual)),
                        "selected_ridge_alpha_validation_k0": float(selected_alpha),
                        "validation_alpha_grid_r2_at_k0": alpha_scores,
                        "r2": r2_score(actual, prediction),
                        "r2_bootstrap_95ci": bootstrap_r2_interval(actual, prediction, SEED + offset + (0 if part_name == "validation" else 100)),
                        "train_mean_baseline_r2": r2_score(actual, baseline_prediction),
                        "baseline_r2_bootstrap_95ci": bootstrap_r2_interval(actual, baseline_prediction, SEED + offset + (200 if part_name == "validation" else 300)),
                    }
                    output_rows.append(record)
                    if part_name == "test":
                        target_series.append(record)
            test_series[(feature_name, target_name)] = target_series

    # One chart, test-partition curves, with trial-bootstrap intervals.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    offsets = np.asarray(C3_OFFSETS)
    feature_labels = {"summary": "Summary", "summary_plus_every_10th_sample": "Summary + every 10th sample"}
    colors = {"summary": "#2271b2", "summary_plus_every_10th_sample": "#d55e00"}
    for ax, target_name in zip(axes, target_descriptions):
        for feature_name in feature_descriptions:
            rows = test_series[(feature_name, target_name)]
            means = np.asarray([r["r2"] for r in rows])
            lower = np.asarray([r["r2_bootstrap_95ci"][0] for r in rows])
            upper = np.asarray([r["r2_bootstrap_95ci"][1] for r in rows])
            ax.errorbar(offsets, means, yerr=[means - lower, upper - means], marker="o", capsize=3,
                        label=feature_labels[feature_name], color=colors[feature_name])
            baseline = np.asarray([r["train_mean_baseline_r2"] for r in rows])
            ax.plot(offsets, baseline, linestyle="--", alpha=0.6, color=colors[feature_name])
        ax.axvline(0, color="black", linestyle=":", linewidth=1)
        ax.set_title(target_name.replace("_", " ").title())
        ax.set_xlabel("Target offset k (word at n+k)")
        ax.set_ylabel("Test R² (dashed: training-mean baseline)")
        ax.set_xticks(offsets)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("C3 cross-subject alignment sweep (95% trial-bootstrap intervals)")
    fig.tight_layout()

    # Define decision diagnostics from validation results only; report test
    # curves as one locked final evaluation after validation alpha selection.
    gate_records = []
    for feature_name in feature_descriptions:
        for target_name in target_descriptions:
            val_rows = [r for r in output_rows if r["feature_set"] == feature_name and r["target"] == target_name and r["evaluation_participant_partition"] == "validation"]
            test_rows = test_series[(feature_name, target_name)]
            val_peak = max(val_rows, key=lambda r: r["r2"][0] if isinstance(r["r2"], list) else r["r2"])
            test_peak = max(test_rows, key=lambda r: r["r2"])
            gate_records.append({
                "feature_set": feature_name,
                "target": target_name,
                "validation_peak_k": int(val_peak["offset_k"]),
                "test_peak_k": int(test_peak["offset_k"]),
                "test_peak_r2": float(test_peak["r2"]),
                "test_peak_baseline_r2": float(test_peak["train_mean_baseline_r2"]),
            })
    payload = {
        "control": "C3_alignment_sweep",
        "seed": SEED,
        "offsets": list(C3_OFFSETS),
        "pair_rule": "exact word_id n+k lookup, same subject and sentence; missing positions and sentence edges are omitted, never bridged",
        "train_subjects": list(split["train"]),
        "validation_subjects": list(split["validation"]),
        "test_subjects": list(split["test"]),
        "features": feature_descriptions,
        "targets": target_descriptions,
        "alpha_grid": list(C3_ALPHA_GRID),
        "selection_rule": "ridge alpha maximizes validation-participant R² at k=0 separately for each target and feature set; alpha is fixed across k; test is used only for final curves",
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "scaler_scope": "training participants only, separately fitted for each offset's available source trials",
        "rows": output_rows,
        "peak_summary": gate_records,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "runtime_seconds": time.time() - started,
    }
    return payload, fig


def save_control(control: str, payload: dict) -> None:
    out_dir = ROOT / "reports_v2" / "stage1" / control
    out_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "control": control,
        "seed": SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "ridge_alpha": RIDGE_ALPHA if control == "C1" else None,
        "ridge_alpha_grid": list(C3_ALPHA_GRID) if control == "C3" else None,
        "offsets": list(C3_OFFSETS) if control == "C3" else None,
        "feature_sets": ["summary", "summary_plus_every_10th_sample"],
        "targets": ["word_length", "relative_word_position"] if control == "C3" else ["subject_identity"],
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", required=True, choices=("C1", "C3"))
    args = parser.parse_args()
    if args.control == "C1":
        payload = run_c1()
        save_control(args.control, payload)
        print(json.dumps(payload, indent=2), flush=True)
        if not payload["gate_passed"]:
            raise SystemExit(3)
    elif args.control == "C3":
        payload, fig = run_c3()
        save_control(args.control, payload)
        out_path = ROOT / "reports_v2" / "stage1" / args.control / "alignment_sweep.png"
        fig.savefig(out_path, dpi=170)
        plt.close(fig)
        print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
