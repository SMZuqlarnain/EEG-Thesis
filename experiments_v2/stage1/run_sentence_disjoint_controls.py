"""Within-subject sentence-disjoint C2/C3/C3b controls plus cross-subject comparison.

Every feature scaler is fitted from that subject's training-sentence epochs
without labels. Subject-level estimates, bootstrap intervals and sign-flip
tests are the inferential summaries. Each control is run separately so C2 and
C3b can be reported at their required gates.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.data import read_tables  # noqa: E402
from models.paths import CACHE_META_PATH, CACHE_PATH, SPLIT_PATH  # noqa: E402

SEED = 20261211
ALPHA_GRID = (1e-1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6)
OFFSETS = (-2, -1, 0, 1, 2)
N_SUBJECT_BOOT = 10000
N_SIGN_FLIP = 10000


def sentence_partitions(sentence_ids: np.ndarray) -> dict[str, list[int]]:
    unique = np.asarray(sorted(set(map(int, sentence_ids))), dtype=np.int64)
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(unique)
    n_train = int(round(0.70 * len(shuffled)))
    n_val = int(round(0.15 * len(shuffled)))
    return {
        "train": sorted(map(int, shuffled[:n_train])),
        "validation": sorted(map(int, shuffled[n_train:n_train + n_val])),
        "test": sorted(map(int, shuffled[n_train + n_val:])),
    }


def feature_sets(cache: np.memmap, rows: np.ndarray, n_channels: int, batch_size: int = 256) -> dict[str, np.ndarray]:
    region_edges = (0.0, 0.125, 0.25, 0.375, 0.5)
    freqs = np.fft.rfftfreq(250, d=1.0)
    region_bins = [np.flatnonzero((freqs > lo) & (freqs <= hi)) for lo, hi in zip(region_edges[:-1], region_edges[1:])]
    n_summary = n_channels * 6
    n_windows = 10 * n_channels
    n_downsampled = 25 * n_channels
    summary = np.empty((len(rows), n_summary), dtype=np.float32)
    windows = np.empty((len(rows), n_windows), dtype=np.float32)
    downsampled = np.empty((len(rows), n_downsampled), dtype=np.float32)
    for start in range(0, len(rows), batch_size):
        stop = min(len(rows), start + batch_size)
        x = np.asarray(cache[rows[start:stop]], dtype=np.float32)
        x /= np.maximum(x.std(axis=1, keepdims=True), 1e-3)
        np.clip(x, -8.0, 8.0, out=x)
        mean = x.mean(axis=1)
        variance = x.var(axis=1)
        power = np.abs(np.fft.rfft(x, axis=1)) ** 2
        region_power = [np.log1p(power[:, bins, :].mean(axis=1)) for bins in region_bins]
        summary[start:stop] = np.concatenate([mean, variance, *region_power], axis=1)
        windows[start:stop] = x.reshape(len(x), 10, 25, n_channels).mean(axis=2).reshape(len(x), -1)
        downsampled[start:stop] = x[:, ::10, :].reshape(len(x), -1)
    return {
        "summary": summary,
        "summary_plus_10_windows": np.concatenate([summary, windows], axis=1),
        "summary_plus_every_10th": np.concatenate([summary, downsampled], axis=1),
    }


def zscore_subject_features(x_train: np.ndarray, x_other: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    mean = x_train.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x_train.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    return (x_train - mean) / scale, (x_other - mean) / scale, {"mean": mean, "scale": scale}


def ridge_regression(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, alpha: float) -> np.ndarray:
    model = Ridge(alpha=float(alpha), solver="lsqr", tol=1e-3, max_iter=500)
    model.fit(x_train, y_train)
    return model.predict(x_eval)


def ridge_classification(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, n_classes: int, alpha: float) -> np.ndarray:
    yi = np.asarray(y_train, dtype=np.int64)
    y = np.eye(n_classes, dtype=np.float32)[yi]
    # Class weighting balances the one-hot ridge objective without using eval labels.
    counts = np.bincount(yi, minlength=n_classes).astype(np.float32)
    weights = 1 / np.maximum(counts, 1)[yi]
    model = Ridge(alpha=float(alpha), solver="lsqr", tol=1e-3, max_iter=500)
    model.fit(x_train, y, sample_weight=weights)
    return model.predict(x_eval)


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    den = np.square(y - y.mean()).sum()
    return float(1 - np.square(y - pred).sum() / den) if den > 0 else 0.0


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float | None:
    y, pred = np.asarray(y, dtype=np.int64), np.asarray(pred, dtype=np.int64)
    classes = np.unique(y)
    if len(classes) < 2:
        return None
    return float(np.mean([np.mean(pred[y == c] == c) for c in classes]))


def subject_bootstrap(values: np.ndarray, seed: int) -> list[float] | None:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    rng = np.random.default_rng(seed)
    take = rng.integers(0, len(values), size=(N_SUBJECT_BOOT, len(values)))
    means = values[take].mean(axis=1)
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]


def sign_flip_p(values: np.ndarray, seed: int) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    observed = abs(float(values.mean()))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(N_SIGN_FLIP, len(values)))
    null = np.abs((signs * values).mean(axis=1))
    return float((1 + np.count_nonzero(null >= observed)) / (N_SIGN_FLIP + 1))


def target_values(tables: dict, rows: np.ndarray, offset: int, target: str, lookup: dict, max_word: dict) -> tuple[np.ndarray, np.ndarray]:
    y = np.zeros(len(rows), dtype=np.float32)
    valid = np.zeros(len(rows), dtype=bool)
    for i, row in enumerate(rows):
        key = (str(tables["subject"][row]), int(tables["sentence_id"][row]), int(tables["word_id"][row]))
        other = lookup.get((key[0], key[1], key[2] + offset))
        if other is None:
            continue
        if target == "word_length":
            y[i] = len(tables["word"][other])
        elif target == "relative_word_position":
            y[i] = int(tables["word_id"][other]) / max(max_word[(key[0], key[1])], 1)
        elif target == "first_word":
            y[i] = float(int(tables["word_id"][other]) == 0)
        elif target == "last_word":
            y[i] = float(int(tables["word_id"][other]) == max_word[(key[0], key[1])])
        else:
            raise ValueError(f"Unknown target: {target}")
        valid[i] = True
    return y, valid


def aggregate_subject_results(rows: list[dict], value_key: str, baseline_key: str | None = None, chance: float | None = None) -> dict:
    usable = [row for row in rows if row.get(value_key) is not None]
    vals = np.asarray([row[value_key] for row in usable], dtype=np.float64)
    summary = {"n_subjects": int(len(vals)), "mean": float(vals.mean()) if len(vals) else None,
               "bootstrap_95ci_over_subjects": subject_bootstrap(vals, SEED + len(value_key))}
    if baseline_key is not None:
        diffs = np.asarray([row[value_key] - row[baseline_key] for row in usable], dtype=np.float64)
        summary["mean_baseline"] = float(np.mean([row[baseline_key] for row in usable])) if usable else None
        summary["mean_difference_vs_baseline"] = float(diffs.mean()) if len(diffs) else None
        summary["difference_bootstrap_95ci_over_subjects"] = subject_bootstrap(diffs, SEED + len(value_key) + 7)
        summary["sign_flip_p_two_sided_10000"] = sign_flip_p(diffs, SEED + len(value_key) + 9)
    if chance is not None:
        diffs = vals - chance
        summary["chance"] = chance
        summary["mean_difference_vs_chance"] = float(diffs.mean()) if len(diffs) else None
        summary["difference_bootstrap_95ci_over_subjects"] = subject_bootstrap(diffs, SEED + len(value_key) + 7)
        summary["sign_flip_p_vs_chance_two_sided_10000"] = sign_flip_p(diffs, SEED + len(value_key) + 9)
    return summary


def binned_labels(y_train: np.ndarray, y_other: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[float]]:
    edges = np.unique(np.quantile(y_train, [0.25, 0.5, 0.75]))
    return np.digitize(y_train, edges).astype(np.int64), np.digitize(y_other, edges).astype(np.int64), [float(v) for v in edges]


def build_context() -> dict:
    tables = read_tables()
    meta = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
    cache = np.memmap(CACHE_PATH, dtype=np.float16, mode="r",
                      shape=(meta["n"], meta["n_times"], meta["n_channels"]))
    sentence_split = sentence_partitions(tables["sentence_id"])
    lookup = {}
    max_word = {}
    for i, (subject, sentence, word_id, word) in enumerate(zip(tables["subject"], tables["sentence_id"], tables["word_id"], tables["word"])):
        if not word:
            continue
        key = (str(subject), int(sentence), int(word_id))
        if key in lookup:
            raise RuntimeError(f"Duplicate key {key}")
        lookup[key] = i
        sent_key = (key[0], key[1])
        max_word[sent_key] = max(max_word.get(sent_key, key[2]), key[2])
    subjects = sorted(set(tables["subject"].tolist()))
    per_subject = {}
    for subject in subjects:
        rows = np.flatnonzero((tables["subject"] == subject) & np.asarray([bool(w) for w in tables["word"]]))
        row_sentences = tables["sentence_id"][rows]
        split_masks = {part: np.isin(row_sentences, sentence_split[part]) for part in sentence_split}
        feats = feature_sets(cache, rows, tables["n_channels"])
        local_index = {int(row): i for i, row in enumerate(rows)}
        per_subject[subject] = {"rows": rows, "local_index": local_index, "masks": split_masks, "features": feats}
    return {"tables": tables, "subjects": subjects, "per_subject": per_subject, "sentence_split": sentence_split,
            "lookup": lookup, "max_word": max_word, "cache_meta": meta}


def row_targets(ctx: dict, subject: str, offset: int, target: str) -> tuple[np.ndarray, np.ndarray]:
    rows = ctx["per_subject"][subject]["rows"]
    return target_values(ctx["tables"], rows, offset, target, ctx["lookup"], ctx["max_word"])


def run_within_regression(ctx: dict, feature_name: str, targets: list[str], offsets: tuple[int, ...], control: str) -> dict:
    within_result = {"feature_set": feature_name, "targets": {}}
    cross_result = {"feature_set": feature_name, "targets": {}}
    participant_split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    for target in targets:
        subject_sweeps = {}
        for subject in ctx["subjects"]:
            sub = ctx["per_subject"][subject]
            raw_x = sub["features"][feature_name]
            train_mask, val_mask, test_mask = (sub["masks"][p] for p in ("train", "validation", "test"))
            x_train, x_val, _ = zscore_subject_features(raw_x[train_mask], raw_x[val_mask])
            _x_train2, x_test, _ = zscore_subject_features(raw_x[train_mask], raw_x[test_mask])
            y0, valid0 = row_targets(ctx, subject, 0, target)
            tr0, va0 = train_mask & valid0, val_mask & valid0
            alpha_scores = []
            for alpha in ALPHA_GRID:
                pred = ridge_regression(x_train[tr0[train_mask]], y0[tr0], x_val[va0[val_mask]], alpha)
                yv = y0[va0]
                alpha_scores.append({"alpha": alpha, "validation_r2": r2(yv, pred)})
            alpha = max(alpha_scores, key=lambda r: (r["validation_r2"], -r["alpha"]))["alpha"]
            sweep = []
            for k in offsets:
                y_all, valid = row_targets(ctx, subject, k, target)
                tr, va, te = train_mask & valid, val_mask & valid, test_mask & valid
                ytr, yv, ye = y_all[tr], y_all[va], y_all[te]
                xt, xv, _ = zscore_subject_features(raw_x[train_mask], raw_x[val_mask])
                _xt2, xe, _ = zscore_subject_features(raw_x[train_mask], raw_x[test_mask])
                val_pred = ridge_regression(xt[tr[train_mask]], ytr, xv[va[val_mask]], alpha)
                test_pred = ridge_regression(xt[tr[train_mask]], ytr, xe[te[test_mask]], alpha)
                train_mean = float(ytr.mean())
                sweep.append({
                    "offset_k": int(k), "n_train": int(len(ytr)), "n_validation": int(len(yv)), "n_test": int(len(ye)),
                    "selected_alpha_from_validation_k0": float(alpha),
                    "validation_r2": r2(yv, val_pred),
                    "test_r2": r2(ye, test_pred),
                    "test_train_mean_baseline_r2": r2(ye, np.full(len(ye), train_mean)),
                    "test_delta_r2_vs_train_mean": r2(ye, test_pred) - r2(ye, np.full(len(ye), train_mean)),
                })
            subject_sweeps[subject] = {"selected_alpha": float(alpha), "validation_alpha_scores_k0": alpha_scores, "offsets": sweep}
            print(f"{control} {feature_name} {target}: completed {subject}", flush=True)
        aggregate = {}
        for k in offsets:
            rs = [{"subject": s, "model_r2": next(r["test_r2"] for r in v["offsets"] if r["offset_k"] == k),
                   "baseline_r2": next(r["test_train_mean_baseline_r2"] for r in v["offsets"] if r["offset_k"] == k),
                   "delta_r2": next(r["test_delta_r2_vs_train_mean"] for r in v["offsets"] if r["offset_k"] == k)}
                  for s, v in subject_sweeps.items()]
            aggregate[str(k)] = {
                "model_r2": aggregate_subject_results(rs, "model_r2"),
                "train_mean_baseline_r2": aggregate_subject_results(rs, "baseline_r2"),
                "delta_r2_vs_baseline": aggregate_subject_results(rs, "delta_r2", baseline_key=None),
                "sign_flip_p_delta_r2": sign_flip_p(np.asarray([r["delta_r2"] for r in rs]), SEED + k + 50),
                "subjects": rs,
            }
            aggregate[str(k)]["delta_r2_vs_baseline"]["sign_flip_p_two_sided_10000"] = aggregate[str(k)]["sign_flip_p_delta_r2"]
        within_result["targets"][target] = {"per_subject": subject_sweeps, "aggregate_by_offset": aggregate}

        # Existing subject-disjoint train/validation/test participants, with
        # sentence-disjoint folds and a train-sentence-only unlabeled scaler
        # for every participant (including held-out participants).
        train_subjects = participant_split["train"]
        val_subjects = participant_split["validation"]
        test_subjects = participant_split["test"]
        def collect(part: str, members: list[str], k: int):
            xs, ys, sids = [], [], []
            for sid in members:
                data = ctx["per_subject"][sid]
                raw = data["features"][feature_name]
                source_train = data["masks"]["train"]
                _, scaled, _ = zscore_subject_features(raw[source_train], raw)
                yall, valid = row_targets(ctx, sid, k, target)
                mask = data["masks"][part] & valid
                xs.append(scaled[mask]); ys.append(yall[mask]); sids.extend([sid] * int(mask.sum()))
            return np.concatenate(xs), np.concatenate(ys), np.asarray(sids)
        trX, trY, _ = collect("train", train_subjects, 0)
        vaX, vaY, _ = collect("validation", val_subjects, 0)
        cross_alpha_scores = []
        for a in ALPHA_GRID:
            p = ridge_regression(trX, trY, vaX, a)
            cross_alpha_scores.append({"alpha": a, "validation_r2": r2(vaY, p)})
        cross_alpha = max(cross_alpha_scores, key=lambda r: (r["validation_r2"], -r["alpha"]))["alpha"]
        cross_offsets = {}
        for k in offsets:
            trXk, trYk, _ = collect("train", train_subjects, k)
            vaXk, vaYk, _ = collect("validation", val_subjects, k)
            teXk, teYk, teSids = collect("test", test_subjects, k)
            vp = ridge_regression(trXk, trYk, vaXk, cross_alpha)
            tp = ridge_regression(trXk, trYk, teXk, cross_alpha)
            cross_subject_rows = []
            for sid in test_subjects:
                mask = teSids == sid
                mean = float(trYk.mean())
                base = r2(teYk[mask], np.full(mask.sum(), mean))
                model_r = r2(teYk[mask], tp[mask])
                cross_subject_rows.append({"subject": sid, "n_test": int(mask.sum()), "model_r2": model_r,
                                           "train_mean_baseline_r2": base, "delta_r2": model_r - base})
            cross_offsets[str(k)] = {
                "n_train": int(len(trYk)), "n_validation": int(len(vaYk)), "n_test": int(len(teYk)),
                "selected_alpha_from_validation_k0": float(cross_alpha),
                "validation_r2": r2(vaYk, vp), "test_r2_pooled": r2(teYk, tp),
                "test_train_mean_baseline_r2_pooled": r2(teYk, np.full(len(teYk), trYk.mean())),
                "per_test_subject": cross_subject_rows,
                "test_subject_bootstrap_ci_over_2": subject_bootstrap(np.asarray([r["delta_r2"] for r in cross_subject_rows]), SEED + k + 150),
                "test_subject_sign_flip_p_over_2": sign_flip_p(np.asarray([r["delta_r2"] for r in cross_subject_rows]), SEED + k + 170),
            }
        cross_result["targets"][target] = {"test_subjects": test_subjects,
                                            "validation_alpha_scores_k0": cross_alpha_scores,
                                            "aggregate_by_offset": cross_offsets,
                                            "scaler_scope": "each participant's own unlabeled train-sentence epochs"}
    return {"within_subject": within_result, "cross_subject": cross_result}


def run_c2(ctx: dict) -> dict:
    results = []
    for feature_name in ("summary", "summary_plus_10_windows", "summary_plus_every_10th"):
        results.append(run_within_regression(ctx, feature_name, ["word_length", "relative_word_position"], (0,), "C2"))
        print(f"C2: completed regression feature set {feature_name}", flush=True)
    # Binned word-length classification, within subject and pooled subject-disjoint.
    binned = run_binned_c2(ctx)
    return {"control": "C2_within_subject_sentence_disjoint", "feature_and_regression_results": results,
            "binned_word_length_classification": binned}


def run_binned_c2(ctx: dict) -> dict:
    participant_split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    within = {}
    for feature_name in ("summary", "summary_plus_10_windows", "summary_plus_every_10th"):
        per_subject = {}
        for subject in ctx["subjects"]:
            sub = ctx["per_subject"][subject]; raw = sub["features"][feature_name]
            train_mask, val_mask, test_mask = (sub["masks"][p] for p in ("train", "validation", "test"))
            xt, xv, _ = zscore_subject_features(raw[train_mask], raw[val_mask]); _xt, xe, _ = zscore_subject_features(raw[train_mask], raw[test_mask])
            yall, valid = row_targets(ctx, subject, 0, "word_length")
            tr, va, te = train_mask & valid, val_mask & valid, test_mask & valid
            ytr, yva, edges = binned_labels(yall[tr], yall[va])
            yte = np.digitize(yall[te], edges).astype(np.int64)
            n_classes = int(max(ytr.max(), yva.max(), yte.max()) + 1)
            scores = []
            for alpha in ALPHA_GRID:
                pred = ridge_classification(xt[tr[train_mask]], ytr, xv[va[val_mask]], n_classes, alpha)
                ba = balanced_accuracy(yva, pred.argmax(axis=1))
                scores.append({"alpha": alpha, "validation_balanced_accuracy": ba})
            alpha = max(scores, key=lambda row: ((row["validation_balanced_accuracy"] or 0), -row["alpha"]))["alpha"]
            pred = ridge_classification(xt[tr[train_mask]], ytr, xe[te[test_mask]], n_classes, alpha).argmax(axis=1)
            counts = np.bincount(ytr, minlength=n_classes)
            majority = int(np.argmax(counts))
            per_subject[subject] = {"n_test": int(len(yte)), "selected_alpha": float(alpha),
                                    "validation_alpha_scores": scores, "test_accuracy": float(np.mean(pred == yte)),
                                    "training_majority_accuracy": float(np.mean(yte == majority)),
                                    "test_balanced_accuracy": balanced_accuracy(yte, pred)}
        subject_rows = [{"subject": sid, **values} for sid, values in per_subject.items()]
        differences = np.asarray([r["test_accuracy"] - r["training_majority_accuracy"] for r in subject_rows])
        within[feature_name] = {"per_subject": per_subject,
                                "aggregate_accuracy": aggregate_subject_results(subject_rows, "test_accuracy"),
                                "aggregate_majority_accuracy": aggregate_subject_results(subject_rows, "training_majority_accuracy"),
                                "accuracy_difference_vs_majority": {"mean": float(differences.mean()),
                                  "bootstrap_95ci_over_subjects": subject_bootstrap(differences, SEED + 220),
                                  "sign_flip_p_two_sided_10000": sign_flip_p(differences, SEED + 230)}}
    return {"within_subject": within, "cross_subject": run_cross_binned(ctx, participant_split)}


def run_cross_binned(ctx: dict, participant_split: dict) -> dict:
    results = {}
    for feature_name in ("summary", "summary_plus_10_windows", "summary_plus_every_10th"):
        def collect(part, subjects):
            xx, yy, ss = [], [], []
            for sid in subjects:
                sub = ctx["per_subject"][sid]; raw = sub["features"][feature_name]
                _, scaled, _ = zscore_subject_features(raw[sub["masks"]["train"]], raw)
                yall, valid = row_targets(ctx, sid, 0, "word_length")
                mask = sub["masks"][part] & valid
                xx.append(scaled[mask]); yy.append(yall[mask]); ss.extend([sid] * int(mask.sum()))
            return np.concatenate(xx), np.concatenate(yy), np.asarray(ss)
        trX, trY, _ = collect("train", participant_split["train"])
        vaX, vaY, _ = collect("validation", participant_split["validation"])
        teX, teY, teS = collect("test", participant_split["test"])
        ytr, yva, _ = binned_labels(trY, vaY)
        edges = np.unique(np.quantile(trY, [0.25, .5, .75]))
        yte = np.digitize(teY, edges).astype(np.int64)
        ytr = np.digitize(trY, edges).astype(np.int64)
        yva = np.digitize(vaY, edges).astype(np.int64)
        n_classes = int(max(ytr.max(), yva.max(), yte.max()) + 1)
        alpha_scores = []
        for alpha in ALPHA_GRID:
            pred = ridge_classification(trX, ytr, vaX, n_classes, alpha).argmax(axis=1)
            alpha_scores.append({"alpha": alpha, "validation_balanced_accuracy": balanced_accuracy(yva, pred)})
        alpha = max(alpha_scores, key=lambda row: ((row["validation_balanced_accuracy"] or 0), -row["alpha"]))["alpha"]
        pred = ridge_classification(trX, ytr, teX, n_classes, alpha).argmax(axis=1)
        counts = np.bincount(ytr, minlength=n_classes); majority = int(np.argmax(counts))
        per_subject = {}
        for sid in participant_split["test"]:
            mask = teS == sid
            per_subject[sid] = {"n_test": int(mask.sum()), "accuracy": float(np.mean(pred[mask] == yte[mask])),
                                "balanced_accuracy": balanced_accuracy(yte[mask], pred[mask]),
                                "majority_accuracy": float(np.mean(yte[mask] == majority))}
        results[feature_name] = {"selected_alpha": float(alpha), "validation_alpha_scores": alpha_scores,
                                 "pooled_test_accuracy": float(np.mean(pred == yte)),
                                 "pooled_test_balanced_accuracy": balanced_accuracy(yte, pred),
                                 "pooled_majority_accuracy": float(np.mean(yte == majority)),
                                 "per_test_subject": per_subject}
    return results


def run_c3(ctx: dict) -> dict:
    results = []
    for feature_name in ("summary", "summary_plus_10_windows", "summary_plus_every_10th"):
        results.append(run_within_regression(ctx, feature_name, ["word_length", "relative_word_position"], OFFSETS, "C3"))
        print(f"C3: completed alignment feature set {feature_name}", flush=True)
    return {"control": "C3_within_subject_sentence_disjoint_alignment_sweep", "feature_and_target_results": results}


def run_c3b(ctx: dict, target: str = "first_word") -> dict:
    results = {}
    for feature_name in ("summary", "summary_plus_10_windows", "summary_plus_every_10th"):
        subject_rows = {}
        for subject in ctx["subjects"]:
            sub = ctx["per_subject"][subject]; raw = sub["features"][feature_name]
            train_mask, val_mask, test_mask = (sub["masks"][p] for p in ("train", "validation", "test"))
            offset_rows = []
            for k in OFFSETS:
                y, valid = row_targets(ctx, subject, k, target)
                tr, va, te = train_mask & valid, val_mask & valid, test_mask & valid
                ytr, yva, yte = y[tr].astype(np.int64), y[va].astype(np.int64), y[te].astype(np.int64)
                positives = {part: int(np.sum(y[mask] == 1)) for part, mask in (("train", tr), ("validation", va), ("test", te))}
                if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
                    offset_rows.append({"offset_k": k, "n_train": int(len(ytr)), "n_validation": int(len(yva)), "n_test": int(len(yte)),
                                        "positive_counts": positives, "selected_alpha_from_validation": None,
                                        "test_balanced_accuracy": None, "not_estimable": "train or test partition lacks one class"})
                    continue
                xt, xv, _ = zscore_subject_features(raw[train_mask], raw[val_mask])
                alpha_scores = []
                for alpha in ALPHA_GRID:
                    vp = ridge_classification(xt[tr[train_mask]], ytr, xv[va[val_mask]], 2, alpha).argmax(axis=1)
                    alpha_scores.append({"alpha": alpha, "validation_balanced_accuracy": balanced_accuracy(yva, vp)})
                alpha = max(alpha_scores, key=lambda row: ((row["validation_balanced_accuracy"] or 0), -row["alpha"]))["alpha"]
                _xt, xe, _ = zscore_subject_features(raw[train_mask], raw[test_mask])
                val_pred = ridge_classification(xt[tr[train_mask]], ytr, xv[va[val_mask]], 2, alpha).argmax(axis=1)
                test_pred = ridge_classification(xt[tr[train_mask]], ytr, xe[te[test_mask]], 2, alpha).argmax(axis=1)
                offset_rows.append({"offset_k": k, "n_train": int(len(ytr)), "n_validation": int(len(yva)), "n_test": int(len(yte)),
                                    "positive_counts": positives, "selected_alpha_from_validation": float(alpha),
                                    "validation_alpha_scores": alpha_scores,
                                    "validation_balanced_accuracy": balanced_accuracy(yva, val_pred),
                                    "test_balanced_accuracy": balanced_accuracy(yte, test_pred),
                                    "test_accuracy": float(np.mean(test_pred == yte)), "chance_balanced_accuracy": 0.5})
            subject_rows[subject] = {"offsets": offset_rows}
        aggregate = {}
        for k in OFFSETS:
            vals = [{"subject": sid, "balanced_accuracy": next((r["test_balanced_accuracy"] for r in data["offsets"] if r["offset_k"] == k), None)}
                    for sid, data in subject_rows.items()]
            valid = [r for r in vals if r["balanced_accuracy"] is not None]
            bacc = np.asarray([r["balanced_accuracy"] for r in valid], dtype=np.float64)
            aggregate[str(k)] = {"n_estimable_subjects": len(valid),
                                 "mean_balanced_accuracy": float(bacc.mean()) if len(bacc) else None,
                                 "bootstrap_95ci_over_subjects": subject_bootstrap(bacc, SEED + k + 300),
                                 "chance": 0.5,
                                 "sign_flip_p_vs_chance_two_sided_10000": sign_flip_p(bacc - 0.5, SEED + k + 320) if len(bacc) else None,
                                 "per_subject": vals}
        results[feature_name] = {"per_subject": subject_rows, "aggregate_by_offset": aggregate}
    return {"control": f"C3b_{target}_within_subject_sentence_disjoint", "target": target, "offsets": list(OFFSETS),
            "target_definition": "word_id == 0" if target == "first_word" else "word_id == maximum word_id in the sentence",
            "positive_support_note": "First-word target: k=+1/+2 generally have no positive source rows. Last-word target: k=-1/-2 generally have no positive source rows. Structurally non-estimable cells are marked when a class is absent.",
            "features": results}


def save(control: str, payload: dict, started: float) -> None:
    name = {"C2": "C2_sentence_disjoint", "C3": "C3_sentence_disjoint", "C3b": "C3b_sentence_disjoint",
            "C3b_lastword": "C3b_lastword_sentence_disjoint"}[control]
    out_dir = ROOT / "reports_v2" / "stage1" / name
    out_dir.mkdir(parents=True, exist_ok=False)
    config = {"control": control, "design": "global sentence-disjoint split applied separately within each subject, 70/15/15",
              "seed": SEED, "alpha_grid": list(ALPHA_GRID), "feature_sets": ["summary", "summary_plus_10_windows", "summary_plus_every_10th"],
              "normalization": "feature-wise z-score fit only on the subject's own training-sentence epochs, without labels",
              "n_subject_bootstrap": N_SUBJECT_BOOT, "n_sign_flip": N_SIGN_FLIP,
              "python": sys.version, "torch": torch.__version__,
              "solver": "scikit-learn Ridge LSQR on CPU; threadpool limited to one thread",
              "cuda_available_but_unused": bool(torch.cuda.is_available())}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    payload["config"] = config
    payload["runtime_seconds"] = time.time() - started
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", required=True, choices=("C2", "C3", "C3b", "C3b_lastword"))
    args = parser.parse_args()
    started = time.time()
    with threadpool_limits(limits=1):
        ctx = build_context()
        print(f"Loaded {len(ctx['subjects'])} subjects; sentence counts: "
              f"train={len(ctx['sentence_split']['train'])}, validation={len(ctx['sentence_split']['validation'])}, test={len(ctx['sentence_split']['test'])}", flush=True)
        if args.control == "C2":
            payload = run_c2(ctx)
        elif args.control == "C3":
            payload = run_c3(ctx)
        elif args.control == "C3b":
            payload = run_c3b(ctx)
        else:
            payload = run_c3b(ctx, target="last_word")
    save(args.control, payload, started)
    print(json.dumps({"control": args.control, "outputs": str((ROOT / "reports_v2" / "stage1" / {"C2": "C2_sentence_disjoint", "C3": "C3_sentence_disjoint", "C3b": "C3b_sentence_disjoint", "C3b_lastword": "C3b_lastword_sentence_disjoint"}[args.control]) / "metrics.json"),
                     "runtime_seconds": time.time() - started}, indent=2), flush=True)


if __name__ == "__main__":
    main()
