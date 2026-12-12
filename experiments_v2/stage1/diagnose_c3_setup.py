"""Diagnose the original C3 feature scale and alpha selection (no test labels)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments_v2" / "sanity"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "stage1"))

from models.data import read_tables  # noqa: E402
from models.paths import CACHE_META_PATH, CACHE_PATH, SPLIT_PATH  # noqa: E402
from run_controls import make_features, ridge_regress_predict, r2_score, standardize  # noqa: E402

ALPHA_GRID = (1e-1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6)


def main() -> None:
    started = time.time()
    tables = read_tables()
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    meta = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
    cache = np.memmap(CACHE_PATH, dtype=np.float16, mode="r",
                      shape=(meta["n"], meta["n_times"], meta["n_channels"]))
    original = json.loads((ROOT / "reports_v2" / "stage1" / "C3" / "metrics.json").read_text(encoding="utf-8"))
    selected = {}
    for feature_set in original["features"]:
        for target in original["targets"]:
            row = next(r for r in original["rows"] if r["feature_set"] == feature_set and r["target"] == target and r["evaluation_participant_partition"] == "test" and r["offset_k"] == 0)
            selected[f"{feature_set}|{target}"] = {
                "selected_alpha": row["selected_ridge_alpha_validation_k0"],
                "old_grid_max": max(original["alpha_grid"]),
                "at_edge_of_old_grid": row["selected_ridge_alpha_validation_k0"] == max(original["alpha_grid"]),
            }

    # Audit the trial/channel means before and after the Phase 3 feature path.
    subject_rows = {}
    within_feature_variances = []
    subject_feature_means = []
    feature_set_variance_rows = {"summary": [], "summary_plus_every_10th_sample": []}
    for subject in sorted(set(tables["subject"].tolist())):
        indices = np.flatnonzero(tables["subject"] == subject)
        raw_mean_parts = []
        for start in range(0, len(indices), 512):
            block = np.asarray(cache[indices[start:start + 512]], dtype=np.float32)
            raw_mean_parts.append(block.mean(axis=1))
        raw_means = np.concatenate(raw_mean_parts, axis=0)
        summary, composite = make_features(cache, indices)
        post_demean_means = summary[:, :tables["n_channels"]]
        subject_rows[str(subject)] = {
            "n_epochs": int(len(indices)),
            "cached_pre_normalization_channel_time_mean": {
                "mean_absolute_value": float(np.mean(np.abs(raw_means))),
                "max_absolute_value": float(np.max(np.abs(raw_means))),
                "fraction_exactly_zero": float(np.mean(raw_means == 0)),
            },
            "feature_channel_mean_after_normalize_and_clip": {
                "mean_absolute_value": float(np.mean(np.abs(post_demean_means))),
                "max_absolute_value": float(np.max(np.abs(post_demean_means))),
                "fraction_exactly_zero": float(np.mean(post_demean_means == 0)),
                "across_epoch_std_median_over_channels": float(np.median(post_demean_means.std(axis=0))),
            },
            "within_subject_feature_variance_mean": {
                "summary": float(np.mean(summary.var(axis=0, dtype=np.float64))),
                "summary_plus_every_10th_sample": float(np.mean(composite.var(axis=0, dtype=np.float64))),
            },
        }
        subject_feature_means.append({"summary": summary.mean(axis=0, dtype=np.float64),
                                      "summary_plus_every_10th_sample": composite.mean(axis=0, dtype=np.float64)})
        within_feature_variances.append({"summary": summary.var(axis=0, dtype=np.float64),
                                         "summary_plus_every_10th_sample": composite.var(axis=0, dtype=np.float64)})
        for key, features in (("summary", summary), ("summary_plus_every_10th_sample", composite)):
            feature_set_variance_rows[key].append(float(np.mean(features.var(axis=0, dtype=np.float64))))

    variance_comparison = {}
    for feature_set in feature_set_variance_rows:
        stacked_means = np.stack([row[feature_set] for row in subject_feature_means])
        stacked_within = np.stack([row[feature_set] for row in within_feature_variances])
        between = stacked_means.var(axis=0, dtype=np.float64)
        within = stacked_within.mean(axis=0, dtype=np.float64)
        ratio = between / np.maximum(within, 1e-12)
        variance_comparison[feature_set] = {
            "mean_within_subject_variance_across_features": float(np.mean(within)),
            "median_within_subject_variance_across_features": float(np.median(within)),
            "mean_between_subject_variance_of_subject_feature_means": float(np.mean(between)),
            "median_between_subject_variance_of_subject_feature_means": float(np.median(between)),
            "median_between_to_within_variance_ratio_across_features": float(np.median(ratio)),
            "between_to_within_ratio_feature_quantiles_10_50_90": [float(x) for x in np.quantile(ratio, [0.1, 0.5, 0.9])],
            "per_subject_mean_within_feature_variance": {sid: subject_rows[sid]["within_subject_feature_variance_mean"][feature_set]
                                                         for sid in subject_rows},
        }

    # Extended alpha sweep for old cross-subject C3 at k=0. Validation
    # participants only; no test examples or test labels are read here.
    words = tables["word"]
    subject_ids = tables["subject"]
    sentence = tables["sentence_id"]
    word_id = tables["word_id"]
    lookup = {(str(s), int(q), int(w)): i for i, (s, q, w, text) in enumerate(zip(subject_ids, sentence, word_id, words)) if text}
    max_position = {}
    for s, q, w, text in zip(subject_ids, sentence, word_id, words):
        if text:
            key = (str(s), int(q))
            max_position[key] = max(max_position.get(key, int(w)), int(w))
    def targets(indices, name):
        y = np.empty(len(indices), dtype=np.float32)
        valid = np.zeros(len(indices), dtype=bool)
        for i, row in enumerate(indices):
            partner = lookup.get((str(subject_ids[row]), int(sentence[row]), int(word_id[row])))
            if partner is None:
                continue
            if name == "word_length":
                y[i] = len(words[partner])
            else:
                y[i] = int(word_id[partner]) / max(max_position[(str(subject_ids[partner]), int(sentence[partner]))], 1)
            valid[i] = True
        return y, valid

    indices = {part: np.flatnonzero(np.isin(subject_ids, split[part]) & np.asarray([bool(w) for w in words]))
               for part in ("train", "validation")}
    features = {}
    for part in indices:
        features[part] = make_features(cache, indices[part])
    extended = {}
    for feat_index, feature_set in enumerate(("summary", "summary_plus_every_10th_sample")):
        xtr, xval = features["train"][feat_index], features["validation"][feat_index]
        for target in ("word_length", "relative_word_position"):
            ytr, mtr = targets(indices["train"], target)
            yval, mval = targets(indices["validation"], target)
            x_train, x_val, _ = standardize(xtr[mtr], xval[mval])
            rows = []
            for alpha in ALPHA_GRID:
                pred = ridge_regress_predict(x_train, ytr[mtr], x_val, float(alpha))
                rows.append({"alpha": float(alpha), "validation_r2": r2_score(yval[mval], pred)})
            extended[f"{feature_set}|{target}"] = {
                "selected_alpha": max(rows, key=lambda row: (row["validation_r2"], -row["alpha"]))["alpha"],
                "alpha_grid": rows,
                "strongest_alpha_validation_r2": rows[-1]["validation_r2"],
                "validation_train_mean_baseline_r2": r2_score(yval[mval], np.full(len(yval[mval]), ytr[mtr].mean())),
            }

    payload = {
        "diagnostic": "original_C3_setup",
        "python": sys.version,
        "seed": 42,
        "current_loader_processing": meta["processing"],
        "per_channel_mean_feature_interpretation": "cache is per-trial per-channel demeaned before float16 storage; clipping after standardization can make the later feature mean small but nonzero",
        "old_selected_alpha_diagnostic": selected,
        "extended_validation_only_alpha_sweep": {"alpha_grid": list(ALPHA_GRID), "results": extended},
        "feature_variance_diagnostic": {
            "definition": "within = mean variance of epoch features within each subject; between = variance across subjects of their subject-specific feature means",
            "by_feature_set": variance_comparison,
        },
        "per_subject_mean_feature_diagnostic": subject_rows,
        "test_participants_accessed": False,
        "runtime_seconds": time.time() - started,
    }
    out = ROOT / "reports_v2" / "stage1" / "c3_diagnosis"
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps({"python": sys.version, "alpha_grid": list(ALPHA_GRID), "validation_only": True,
                                                   "seed": 42, "features": ["summary", "summary_plus_every_10th_sample"]}, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"old_selected_alpha_diagnostic": selected, "extended_validation_only_alpha_sweep": extended,
                      "feature_variance_diagnostic": variance_comparison,
                      "mean_feature_overall": {
                          "pre_demean_mean_abs": float(np.mean([v["cached_pre_normalization_channel_time_mean"]["mean_absolute_value"] for v in subject_rows.values()])),
                          "pre_demean_max_abs": float(max(v["cached_pre_normalization_channel_time_mean"]["max_absolute_value"] for v in subject_rows.values())),
                          "post_norm_clip_mean_abs": float(np.mean([v["feature_channel_mean_after_normalize_and_clip"]["mean_absolute_value"] for v in subject_rows.values()])),
                      }, "runtime_seconds": payload["runtime_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
