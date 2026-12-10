"""Aggregate Phase 3 runs, test paired effects, probe subjects, and write SVG figures."""
from __future__ import annotations

import html
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PHASE3 = ROOT / "experiments_v2" / "phase3"
REPORTS = ROOT / "reports_v2"
FIGURES = REPORTS / "figures"
sys.path.insert(0, str(ROOT))
from models.data import read_tables
from models.paths import CACHE_META_PATH, CACHE_PATH

MODELS = ["E1", "E2", "R0", "R1", "R2", "R3", "E3", "E5", "ridge"]
NEURAL = MODELS[:-1]
FOLDS = [f"fold_{i:02d}" for i in range(1, 7)]
CORE = ["top1", "top5", "mrr"]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def bootstrap_ci(values, seed=42, n_boot=20000):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return None
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]


def sign_flip_pvalue(differences, seed=42, n_perm=10000):
    d = np.asarray(differences, dtype=np.float64)
    if d.size == 0:
        return None
    observed = abs(float(d.mean()))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(n_perm, len(d)))
    permuted = np.abs((signs * d).mean(axis=1))
    return float((1 + np.count_nonzero(permuted >= observed)) / (n_perm + 1))


def holm_adjust(pvalues):
    valid = [(i, p) for i, p in enumerate(pvalues) if p is not None]
    order = sorted(valid, key=lambda pair: pair[1])
    adjusted = [None] * len(pvalues)
    running = 0.0
    m = len(order)
    for rank, (idx, p) in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[idx] = running
    return adjusted


def fold_config(split):
    return read_json(PHASE3 / "folds" / split / "config.json")


def run_files(split, model):
    tuned_ridge = PHASE3 / "ridge_validation_selected" / split / model
    if model == "ridge" and tuned_ridge.exists():
        base = tuned_ridge
    else:
        base = PHASE3 / "runs" / split / model
    if not base.exists():
        return []
    return sorted(base.glob("seed_*/metrics.json"), key=lambda p: int(p.parent.name.split("_")[-1]))


def run_object(metric_path):
    metrics = read_json(metric_path)
    prediction_path = metric_path.parent / metrics["test_outputs"]
    with np.load(prediction_path, allow_pickle=False) as z:
        pred = {key: z[key] for key in z.files}
    return metrics, pred


def baseline_class_order(split):
    config = fold_config(split)
    arrays = np.load(PHASE3 / "folds" / split / "indices_labels.npz")
    counts = np.bincount(arrays["train_y"].astype(np.int64), minlength=len(config["vocabulary"]))
    order = np.argsort(-counts, kind="stable")
    inverse = np.empty(len(order), dtype=np.int64)
    inverse[order] = np.arange(len(order)) + 1
    return config, counts, order, inverse


def content_baseline(split, y_true, true_words, counts):
    stopwords = set((REPORTS / "stopwords_english.txt").read_text(encoding="utf-8").splitlines())
    vocabulary = fold_config(split)["vocabulary"]
    candidates = np.asarray([i for i, word in enumerate(vocabulary) if word not in stopwords], dtype=np.int64)
    candidate_words = [vocabulary[i] for i in candidates]
    candidate_order = candidates[np.argsort(-counts[candidates], kind="stable")]
    rank_by_id = np.full(len(vocabulary), len(candidate_order) + 1, dtype=np.int64)
    rank_by_id[candidate_order] = np.arange(1, len(candidate_order) + 1)
    content_mask = np.asarray([word not in stopwords for word in true_words], dtype=bool)
    y = np.asarray(y_true)[content_mask]
    ranks = rank_by_id[y]
    top5 = min(5, len(candidate_order))
    return {
        "n_content_trials": int(content_mask.sum()),
        "n_content_candidates": int(len(candidate_words)),
        "top1": float(np.mean(ranks == 1)) if len(ranks) else None,
        "top5": float(np.mean(ranks <= top5)) if len(ranks) else None,
        "mrr": float(np.mean(1.0 / ranks)) if len(ranks) else None,
    }


def baseline_frequency_accuracy(split, y_true, counts, majority_id):
    order = np.argsort(counts, kind="stable")
    class_bins = np.empty(len(counts), dtype=np.int64)
    for i, group in enumerate(np.array_split(order, 4)):
        class_bins[group] = i
    trial_bin = class_bins[np.asarray(y_true, dtype=np.int64)]
    return float(np.mean([np.mean(np.asarray(y_true)[trial_bin == q] == majority_id)
                          for q in range(4) if np.any(trial_bin == q)]))


def paired_subject_rows():
    rows = {model: defaultdict(list) for model in MODELS}
    own = defaultdict(list)
    for fold in FOLDS:
        config, counts, order, rank_lookup = baseline_class_order(fold)
        for model in MODELS:
            for path in run_files(fold, model):
                metrics, pred = run_object(path)
                y = pred["y_true"].astype(np.int64)
                sid = pred["subject"].astype(str)
                pred_y = pred["y_pred"].astype(np.int64)
                model_top1 = pred_y == y
                model_top5 = pred["top5_hit"].astype(bool)
                model_mrr = 1.0 / pred["rank"].astype(np.float64)
                baseline_top1 = y == order[0]
                baseline_top5 = rank_lookup[y] <= 5
                baseline_mrr = 1.0 / rank_lookup[y].astype(np.float64)
                for subject in sorted(set(sid.tolist())):
                    mask = sid == subject
                    labels, subject_counts = np.unique(y[mask], return_counts=True)
                    own_rate = float(subject_counts.max() / mask.sum())
                    own[subject].append(own_rate)
                    if model == "ridge" or model in NEURAL:
                        rows[model][subject].append({
                            "top1": float(model_top1[mask].mean()),
                            "top5": float(model_top5[mask].mean()),
                            "mrr": float(model_mrr[mask].mean()),
                            "baseline_top1": float(baseline_top1[mask].mean()),
                            "baseline_top5": float(baseline_top5[mask].mean()),
                            "baseline_mrr": float(baseline_mrr[mask].mean()),
                            "own_test_majority_rate": own_rate,
                            "n": int(mask.sum()),
                        })
    return rows, own


def summarize_paired_subject_tests(subject_rows):
    test_summary = {}
    raw_ps = {metric: [] for metric in CORE}
    for model in MODELS:
        subject_metrics = {}
        for sid, seed_rows in subject_rows[model].items():
            subject_metrics[sid] = {
                key: float(np.mean([r[key] for r in seed_rows]))
                for key in ("top1", "top5", "mrr", "baseline_top1", "baseline_top5", "baseline_mrr", "own_test_majority_rate")
            }
            subject_metrics[sid]["n"] = int(seed_rows[0]["n"])
        diffs = {}
        for metric, baseline_key in (("top1", "baseline_top1"), ("top5", "baseline_top5"), ("mrr", "baseline_mrr")):
            values = [subject_metrics[sid][metric] - subject_metrics[sid][baseline_key] for sid in sorted(subject_metrics)]
            p = sign_flip_pvalue(values, seed=42 + len(metric) + len(model))
            ci = bootstrap_ci(values, seed=72 + len(metric) + len(model))
            diffs[metric] = {
                "n_subjects": len(values), "mean_paired_difference": float(np.mean(values)) if values else None,
                "bootstrap_95_ci_over_subjects": ci, "sign_flip_permutation_p_two_sided_10000": p,
            }
            raw_ps[metric].append(p)
        test_summary[model] = {"per_subject": subject_metrics, "paired_vs_training_majority": diffs}
    for metric in CORE:
        adjusted = holm_adjust(raw_ps[metric])
        for model, p_adj in zip(MODELS, adjusted):
            test_summary[model]["paired_vs_training_majority"][metric]["holm_adjusted_p_within_metric"] = p_adj
    return test_summary


def metric_value(metrics, name):
    test = metrics["test_metrics"]["test"]
    if name in test:
        return float(test[name])
    if name == "frequency_balanced_accuracy":
        return float(metrics["test_metrics"]["frequency_performance"]["frequency_balanced_accuracy"])
    raise KeyError(name)


def stopword_set():
    return {w.strip().lower() for w in (REPORTS / "stopwords_english.txt").read_text(encoding="utf-8").splitlines() if w.strip()}


def content_trial_mask(pred):
    stopwords = stopword_set()
    words = np.char.lower(np.char.strip(pred["word"].astype(str)))
    return np.asarray([word not in stopwords for word in words], dtype=bool)


def content_trial_metrics(pred):
    mask = content_trial_mask(pred)
    if not np.any(mask):
        return {"n": 0, "top1": None, "top5": None, "mrr": None}
    return {
        "n": int(mask.sum()),
        "top1": float(np.mean(pred["y_pred"][mask] == pred["y_true"][mask])),
        "top5": float(np.mean(pred["top5_hit"][mask].astype(bool))),
        "mrr": float(np.mean(1.0 / pred["rank"][mask].astype(np.float64))),
    }


def aggregate_cv():
    result = {"models": {}, "fold_seed_metrics": {}, "seed_counts_by_fold": {}}
    metric_names = ["top1", "top5", "mrr", "macro_f1", "balanced_accuracy", "unique_predictions",
                    "most_common_prediction_share", "frequency_balanced_accuracy", "content_top1", "content_top5", "content_mrr"]
    raw = {}
    for model in MODELS:
        per_fold = {}
        for fold in FOLDS:
            paths = run_files(fold, model)
            if not paths:
                raise FileNotFoundError(f"Missing Phase 3 runs: {fold}/{model}")
            run_data = [run_object(path) for path in paths]
            run_metrics = [item[0] for item in run_data]
            run_predictions = [item[1] for item in run_data]
            per_fold[fold] = {
                "seeds": [int(m["seed"]) for m in run_metrics],
                "metrics_by_seed": {
                    int(m["seed"]): {
                        **{name: metric_value(m, name) for name in metric_names if not name.startswith("content_")},
                        **{f"content_{k}": v for k, v in content_trial_metrics(pred).items() if k in CORE},
                    }
                    for m, pred in zip(run_metrics, run_predictions)
                },
                "mean_over_seeds": {
                    name: float(np.mean([
                        (content_trial_metrics(pred)[name.removeprefix("content_")] if name.startswith("content_") else metric_value(m, name))
                        for m, pred in zip(run_metrics, run_predictions)
                    ]))
                    for name in metric_names
                },
            }
        result["seed_counts_by_fold"][model] = {fold: len(per_fold[fold]["seeds"]) for fold in FOLDS}
        result["fold_seed_metrics"][model] = per_fold
        result["models"][model] = {}
        for name in metric_names:
            fold_means = [per_fold[fold]["mean_over_seeds"][name] for fold in FOLDS]
            result["models"][model][name] = {
                "mean": float(np.mean(fold_means)),
                "bootstrap_95_ci_over_six_fold_means": bootstrap_ci(fold_means, seed=42 + len(name) + len(model)),
            }
    # The baseline is identical for all model runs within a fold; use the first E1 seed.
    baseline = {}
    for fold in FOLDS:
        _, counts, order, rank_lookup = baseline_class_order(fold)
        m = read_json(run_files(fold, "E1")[0])
        base = m["test_metrics"]["training_frequency_ranked_majority_baseline"]
        _, baseline_pred = run_object(run_files(fold, "E1")[0])
        content_mask = content_trial_mask(baseline_pred)
        content_y = baseline_pred["y_true"].astype(np.int64)[content_mask]
        majority_id = int(np.argmax(counts))
        base_values = {name: float(base[name]) for name in ["top1", "top5", "mrr", "macro_f1", "balanced_accuracy", "unique_predictions", "most_common_prediction_share"]}
        base_values["frequency_balanced_accuracy"] = baseline_frequency_accuracy(fold, np.load(PHASE3 / "folds" / fold / "indices_labels.npz")["test_y"], counts, majority_id)
        content_ranks = rank_lookup[content_y]
        base_values.update({
            "content_top1": float(np.mean(content_y == order[0])) if len(content_y) else None,
            "content_top5": float(np.mean(content_ranks <= 5)) if len(content_y) else None,
            "content_mrr": float(np.mean(1.0 / content_ranks)) if len(content_y) else None,
        })
        baseline[fold] = base_values
    result["majority_baseline_by_fold"] = baseline
    result["majority_baseline"] = {}
    for name in metric_names:
        vals = [baseline[fold][name] for fold in FOLDS]
        result["majority_baseline"][name] = {"mean": float(np.mean(vals)), "bootstrap_95_ci_over_six_fold_means": bootstrap_ci(vals, seed=42 + len(name))}
    return result


def summarize_frequency_length_position():
    output = {"frequency_quartiles": {}, "word_length_quartiles": {}, "sentence_position_quartiles": {}}
    field_map = {
        "frequency_performance": ("training_frequency_quartile_low_to_high", "frequency_quartiles"),
        "word_length_quartiles": ("test_word_length_quartile_low_to_high", "word_length_quartiles"),
        "word_position_quartiles": ("relative_sentence_position_quartile", "sentence_position_quartiles"),
    }
    for model in MODELS:
        for metric_key, (quartile_key, out_key) in field_map.items():
            fold_rows = defaultdict(dict)
            for fold in FOLDS:
                seed_rows = []
                for path in run_files(fold, model):
                    test = read_json(path)["test_metrics"]
                    rows = test[metric_key]["quartiles"] if metric_key == "frequency_performance" else test[metric_key]
                    seed_rows.append({int(row[quartile_key]): row for row in rows})
                for q in sorted(set.intersection(*(set(row) for row in seed_rows))):
                    fold_rows[q][fold] = {
                        "top1": float(np.mean([row[q]["top1"] for row in seed_rows])),
                        "n_trials": int(seed_rows[0][q]["n_trials"]),
                    }
            output[out_key][model] = {
                str(q): {
                    "mean_top1": float(np.mean([v["top1"] for v in folds.values()])),
                    "n_trials_sum": int(sum(v["n_trials"] for v in folds.values())),
                    "fold_means": {fold: value["top1"] for fold, value in folds.items()},
                }
                for q, folds in sorted(fold_rows.items()) if folds
            }
    # Derive the same quartile metric for the training-majority reference.
    majority_rows = defaultdict(list)
    for fold in FOLDS:
        _, counts, order, _ = baseline_class_order(fold)
        arrays = np.load(PHASE3 / "folds" / fold / "indices_labels.npz")
        y = arrays["test_y"].astype(np.int64)
        class_order = np.argsort(counts, kind="stable")
        class_bin = np.empty(len(counts), dtype=np.int64)
        for q, group in enumerate(np.array_split(class_order, 4)):
            class_bin[group] = q
        trial_bin = class_bin[y]
        for q in range(4):
            mask = trial_bin == q
            if np.any(mask):
                majority_rows[q + 1].append((fold, float(np.mean(y[mask] == order[0])), int(mask.sum())))
    output["frequency_quartiles"]["majority"] = {
        str(q): {"mean_top1": float(np.mean([v for _, v, _ in vals])),
                 "n_trials_sum": int(sum(n for _, _, n in vals)),
                 "fold_means": {fold: v for fold, v, _ in vals}}
        for q, vals in sorted(majority_rows.items())
    }
    return output


def hierarchical_bootstrap(pred, baseline_order=None, n_boot=10000, seed=42):
    sid = pred["subject"].astype(str)
    y = pred["y_true"].astype(np.int64)
    groups = sorted(set(sid.tolist()))
    if baseline_order is None:
        vals = {"top1": pred["y_pred"].astype(np.int64) == y,
                "top5": pred["top5_hit"].astype(bool), "mrr": 1.0 / pred["rank"].astype(np.float64)}
    else:
        ranks = baseline_order[y]
        vals = {"top1": ranks == 1, "top5": ranks <= 5, "mrr": 1.0 / ranks.astype(np.float64)}
    rng = np.random.default_rng(seed)
    samples = {metric: np.empty(n_boot, dtype=np.float64) for metric in CORE}
    group_rows = {g: np.flatnonzero(sid == g) for g in groups}
    for b in range(n_boot):
        picked = rng.choice(groups, size=len(groups), replace=True)
        chosen = np.concatenate([rng.choice(group_rows[g], size=len(group_rows[g]), replace=True) for g in picked])
        for metric in CORE:
            samples[metric][b] = float(np.mean(vals[metric][chosen]))
    return {metric: [float(np.quantile(samples[metric], .025)), float(np.quantile(samples[metric], .975))] for metric in CORE}


def unseen_results():
    split = "unseen_sentence"
    config = fold_config(split)
    if config["n_test_sentences_found_in_train"] != 0:
        raise AssertionError("Unseen-sentence split overlaps its training sentences.")
    out = {"split": split, "n_test_subjects": len(config["subject_partitions"]["test"]),
           "test_sentence_overlap_with_training": config["n_test_sentences_found_in_train"], "models": {}}
    for model in MODELS:
        paths = run_files(split, model)
        if len(paths) != 1:
            raise FileNotFoundError(f"Expected one seed-42 unseen-sentence result for {model}, found {len(paths)}")
        metrics, pred = run_object(paths[0])
        content_metrics = content_trial_metrics(pred)
        content_pred = {key: value[content_trial_mask(pred)] if len(value) == len(pred["y_true"]) else value for key, value in pred.items()}
        _, counts, order, rank_lookup = baseline_class_order(split)
        base = {"top1": float(np.mean(pred["y_true"] == order[0])),
                "top5": float(np.mean(rank_lookup[pred["y_true"].astype(np.int64)] <= 5)),
                "mrr": float(np.mean(1.0 / rank_lookup[pred["y_true"].astype(np.int64)]))}
        if model == "ridge" or model in NEURAL:
            result_metrics = metrics["test_metrics"]["test"]
            ci = hierarchical_bootstrap(pred, seed=42 + len(model))
            out["models"][model] = {"seed": int(metrics["seed"]), "n_trials": int(result_metrics["n"]),
                                     "point_metrics": {k: result_metrics[k] for k in ("top1", "top5", "mrr", "macro_f1", "balanced_accuracy", "unique_predictions", "most_common_prediction_share")},
                                     "hierarchical_bootstrap_95_ci_by_subject_then_trial": ci,
                                     "content_word_only_same_candidate_set": content_metrics,
                                     "content_word_only_hierarchical_bootstrap_95_ci": hierarchical_bootstrap(content_pred, seed=400 + len(model)),
                                     "frequency_balanced_accuracy": metrics["test_metrics"]["frequency_performance"]["frequency_balanced_accuracy"]}
    content_mask = content_trial_mask(pred)
    content_pred = {key: value[content_mask] if len(value) == len(pred["y_true"]) else value for key, value in pred.items()}
    content_y = pred["y_true"].astype(np.int64)[content_mask]
    content_ranks = rank_lookup[content_y]
    content_base_pred = dict(content_pred)
    content_base_pred["y_pred"] = np.full(len(content_y), order[0], dtype=np.int64)
    content_base_pred["top5_hit"] = content_ranks <= 5
    content_base_pred["rank"] = content_ranks
    out["majority_baseline"] = {"point_metrics": base, "hierarchical_bootstrap_95_ci_by_subject_then_trial": hierarchical_bootstrap(pred, baseline_order=rank_lookup, seed=100),
                                "content_word_only_same_candidate_set": {"n": int(len(content_y)), "top1": float(np.mean(content_y == order[0])), "top5": float(np.mean(content_ranks <= 5)), "mrr": float(np.mean(1.0/content_ranks))},
                                "content_word_only_hierarchical_bootstrap_95_ci": hierarchical_bootstrap(content_base_pred, seed=101)}
    return out


def ridge_subject_probe(x, y, train, test, alpha=1.0):
    xtr, xte = x[train].astype(np.float64), x[test].astype(np.float64)
    mean = xtr.mean(axis=0)
    scale = xtr.std(axis=0).clip(1e-6)
    xtr = (xtr - mean) / scale
    xte = (xte - mean) / scale
    classes = np.unique(y)
    target = np.eye(len(classes), dtype=np.float64)[np.searchsorted(classes, y[train])]
    gram = xtr.T @ xtr
    gram.flat[:: gram.shape[0] + 1] += alpha
    coef = np.linalg.solve(gram, xtr.T @ target)
    pred = classes[np.argmax(xte @ coef, axis=1)]
    return float(np.mean(pred == y[test]))


def identity_probe():
    rng = np.random.default_rng(42)
    scores = {"E3": defaultdict(list), "E5": defaultdict(list)}
    run_rows = []
    for fold in FOLDS:
        for model in ("E3", "E5"):
            for path in run_files(fold, model):
                m, pred = run_object(path)
                x = pred["embedding"].astype(np.float32)
                if x.ndim != 2 or x.shape[1] == 0:
                    continue
                sid = pred["subject"].astype(str)
                classes = sorted(set(sid.tolist()))
                labels = np.asarray([classes.index(v) for v in sid], dtype=np.int64)
                sentences = pred["sentence_id"].astype(np.int64)
                unique_sentences = np.unique(sentences)
                shuffled = unique_sentences.copy()
                rng.shuffle(shuffled)
                assigned = {int(s): i % 5 for i, s in enumerate(shuffled)}
                fold_id = np.asarray([assigned[int(s)] for s in sentences])
                split_scores = []
                for k in range(5):
                    test = fold_id == k
                    train = ~test
                    if len(set(labels[train])) != len(classes) or len(set(labels[test])) != len(classes):
                        continue
                    split_scores.append(ridge_subject_probe(x, labels, train, test))
                if not split_scores:
                    continue
                score = float(np.mean(split_scores))
                scores[model][fold].append(score)
                run_rows.append({"model": model, "split": fold, "seed": int(m["seed"]), "accuracy": score,
                                 "chance": 1.0 / len(classes), "n_sentences": int(len(unique_sentences)),
                                 "subjects": classes, "n_trial_rows": int(len(labels))})
    summary = {"method": "five-fold sentence-grouped ridge linear probe; train-only feature scaling; alpha=1", "run_results": run_rows, "models": {}}
    for model in ("E3", "E5"):
        fold_scores = [float(np.mean(scores[model][fold])) for fold in FOLDS if scores[model][fold]]
        summary["models"][model] = {"mean_accuracy": float(np.mean(fold_scores)),
                                    "bootstrap_95_ci_over_heldout_subject_folds": bootstrap_ci(fold_scores, seed=100 + len(model)),
                                    "n_folds": len(fold_scores), "chance_level": 1.0 / 3,
                                    "fold_mean_accuracy": {fold: float(np.mean(scores[model][fold])) for fold in FOLDS if scores[model][fold]}}
    if scores["E3"] and scores["E5"]:
        paired = [float(np.mean(scores["E5"][fold]) - np.mean(scores["E3"][fold])) for fold in FOLDS if scores["E3"][fold] and scores["E5"][fold]]
        summary["E5_minus_E3_fold_paired_difference"] = {"mean": float(np.mean(paired)), "bootstrap_95_ci_over_folds": bootstrap_ci(paired, seed=222)}
    return summary


def signal_word_correlation():
    # Choose the five most frequent words by mean training count across the six folds.
    training_count_sum = defaultdict(float)
    for fold in FOLDS:
        cfg, _, _, _ = baseline_class_order(fold)
        arrays = np.load(PHASE3 / "folds" / fold / "indices_labels.npz")
        counts = np.bincount(arrays["train_y"].astype(np.int64), minlength=len(cfg["vocabulary"]))
        for word, count in zip(cfg["vocabulary"], counts):
            training_count_sum[word] += float(count) / len(FOLDS)
    words = [word for word, _ in sorted(training_count_sum.items(), key=lambda pair: (-pair[1], pair[0]))[:5]]
    tables = read_tables()
    meta = read_json(CACHE_META_PATH)
    cache = np.memmap(CACHE_PATH, dtype=np.float16, mode="r", shape=(meta["n"], meta["n_times"], meta["n_channels"]))
    rows_by_subject_word = defaultdict(list)
    for fold in FOLDS:
        arrays = np.load(PHASE3 / "folds" / fold / "indices_labels.npz")
        idx = arrays["test_indices"].astype(np.int64)
        sub = tables["subject"][idx].astype(str)
        word = tables["word"][idx].astype(str)
        for row, sid, token in zip(idx, sub, word):
            if token in words:
                rows_by_subject_word[(token, sid)].append(int(row))
    per_word = {}
    for word in words:
        averages = {}
        n_by_subject = {}
        for (token, sid), indices in rows_by_subject_word.items():
            if token != word or len(indices) < 10:
                continue
            signal = np.asarray(cache[np.asarray(indices, dtype=np.int64)], dtype=np.float32)
            averages[sid] = signal.mean(axis=0).reshape(-1)
            n_by_subject[sid] = int(len(indices))
        correlations = []
        subjects = sorted(averages)
        for i, left in enumerate(subjects):
            for right in subjects[i + 1:]:
                a, b = averages[left], averages[right]
                if np.std(a) > 0 and np.std(b) > 0:
                    correlations.append(float(np.corrcoef(a, b)[0, 1]))
        per_word[word] = {"mean_training_count_across_folds": training_count_sum[word],
                          "n_subjects_with_at_least_10_test_examples": len(subjects),
                          "test_examples_by_subject": n_by_subject,
                          "mean_pairwise_cross_subject_correlation": float(np.mean(correlations)) if correlations else None,
                          "median_pairwise_cross_subject_correlation": float(np.median(correlations)) if correlations else None,
                          "n_subject_pairs": len(correlations)}
    return {"source": "cached float16 EEG epochs, held-out test trials pooled across six subject folds; no additional physical frequency labels",
            "words": per_word}


def phase2_curves():
    summary = read_json(ROOT / "experiments_v2" / "phase2" / "suite_summary.json")
    outcomes = sorted(summary["outcomes"], key=lambda row: row["best_validation_mrr"])
    chosen = [outcomes[-1], outcomes[0]]
    curves = []
    for row in chosen:
        metrics = read_json(ROOT / row["run_dir"] / "metrics.json")
        points = []
        for item in metrics.get("per_epoch", []):
            val = item.get("validation", item)
            mrr = val.get("mrr", val.get("validation_mrr"))
            if mrr is not None:
                points.append({"epoch": int(item.get("epoch", len(points) + 1)), "validation_mrr": float(mrr),
                               "top1": val.get("top1", val.get("validation_top1"))})
        curves.append({"recipe": row["recipe"], "best_validation_mrr": row["best_validation_mrr"],
                       "metrics_path": str((ROOT / row["run_dir"] / "metrics.json").relative_to(ROOT)), "points": points})
    return {"best_recipe": curves[0], "worst_recipe": curves[1]}


def svg_escape(value):
    return html.escape(str(value), quote=True)


def svg_start(title, width, height, source, y_label, x_label):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            f'<text x="{width/2:.0f}" y="28" text-anchor="middle" font-family="Arial,sans-serif" font-size="20" font-weight="bold">{svg_escape(title)}</text>',
            f'<text x="{width/2:.0f}" y="{height-12}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" fill="#444">{svg_escape(source)}</text>',
            f'<text x="18" y="{height/2:.0f}" transform="rotate(-90 18 {height/2:.0f})" text-anchor="middle" font-family="Arial,sans-serif" font-size="14">{svg_escape(y_label)}</text>',
            f'<text x="{width/2:.0f}" y="{height-38}" text-anchor="middle" font-family="Arial,sans-serif" font-size="14">{svg_escape(x_label)}</text>']


def draw_line_chart(path, title, source, x_labels, series, y_max, y_label, threshold=None):
    width, height = 1400, 610
    left, right, top, bottom = 90, 30, 80, 100
    plot_w, plot_h = width-left-right, height-top-bottom
    colors = ["#222222", "#777777", "#1769aa", "#cc5500", "#2b7a78", "#7a5195", "#a05195", "#ef5675", "#ffa600", "#4c78a8"]
    parts = svg_start(title, width, height, source, y_label, "Held-out participant" if "subject" in title.lower() else "Category")
    for tick in np.linspace(0, y_max, 6):
        y = top + plot_h * (1 - tick / y_max)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#dddddd"/>')
        parts.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="11">{tick*100:.0f}%</text>')
    if threshold is not None:
        y = top + plot_h * (1 - threshold / y_max)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#cc5500" stroke-dasharray="6,4"/>')
    xstep = plot_w / max(1, len(x_labels)-1)
    for i, label in enumerate(x_labels):
        x = left + i*xstep
        parts.append(f'<text x="{x:.1f}" y="{top+plot_h+20}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10">{svg_escape(label)}</text>')
    for si, (name, values) in enumerate(series.items()):
        color = colors[si % len(colors)]
        points = []
        for i, val in enumerate(values):
            if val is None:
                continue
            x = left + i*xstep
            y = top + plot_h*(1-float(val)/y_max)
            points.append((x, y))
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.1" fill="{color}"/>')
        if len(points) > 1:
            p = " ".join(f"{x:.1f},{y:.1f}" for x,y in points)
            parts.append(f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="2"/>')
    legend_y = 50
    for i, name in enumerate(series):
        color = colors[i % len(colors)]
        x = left + i*160
        parts.append(f'<line x1="{x}" y1="{legend_y}" x2="{x+22}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{x+27}" y="{legend_y+4}" font-family="Arial,sans-serif" font-size="11">{svg_escape(name)}</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def write_figures(cv, subject_tests, freq, curves):
    FIGURES.mkdir(parents=True, exist_ok=True)
    # Per-subject chart: two majority references and four representative models.
    subject_ids = sorted(subject_tests["E1"]["per_subject"])
    lines = {}
    for model, label in (("E1", "E1"), ("E2", "E2"), ("E3", "E3"), ("E5", "E5"), ("ridge", "Ridge")):
        lines[label] = [subject_tests[model]["per_subject"][sid]["top1"] for sid in subject_ids]
    lines["Train-majority prior"] = [subject_tests["E1"]["per_subject"][sid]["baseline_top1"] for sid in subject_ids]
    lines["Own test majority (diagnostic upper bound)"] = [subject_tests["E1"]["per_subject"][sid]["own_test_majority_rate"] for sid in subject_ids]
    max_subject_rate = max(max(values) for values in lines.values() if values) * 1.05
    draw_line_chart(FIGURES / "per_subject_performance.svg", "Per-subject top-1 and majority rates",
                    "Source: six held-out subject folds; seed-averaged within fold; own-test majority uses test labels descriptively.",
                    subject_ids, lines, max(0.10, max_subject_rate), "Top-1 accuracy")

    # Unique predictions: fold means with cluster-bootstrap error bars.
    width, height = 1250, 560
    left, right, top, bottom = 70, 25, 70, 90
    plot_w, plot_h = width-left-right, height-top-bottom
    max_y = max(20, max(cv["models"][m]["unique_predictions"]["mean"] for m in MODELS) * 1.15)
    parts = svg_start("Unique predicted words per model", width, height,
                      "Source: six held-out folds; seed means within fold; error bars are bootstrap 95% CIs over fold means.",
                      "Unique predicted words (count)", "Model")
    for tick in np.linspace(0, max_y, 6):
        y = top + plot_h*(1-tick/max_y)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#dddddd"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="11">{tick:.0f}</text>')
    ycollapse = top + plot_h*(1-20/max_y)
    parts.append(f'<line x1="{left}" y1="{ycollapse:.1f}" x2="{width-right}" y2="{ycollapse:.1f}" stroke="#cc5500" stroke-dasharray="6,4"/>')
    parts.append(f'<text x="{width-right-4}" y="{ycollapse-5:.1f}" text-anchor="end" fill="#994000" font-family="Arial,sans-serif" font-size="11">collapse threshold = 20</text>')
    bw = plot_w / len(MODELS) * .55
    for i, model in enumerate(MODELS):
        x = left + (i+.5)*plot_w/len(MODELS)
        node = cv["models"][model]["unique_predictions"]
        mean = node["mean"]
        ci = node["bootstrap_95_ci_over_six_fold_means"]
        y = top + plot_h*(1-mean/max_y)
        parts.append(f'<rect x="{x-bw/2:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{top+plot_h-y:.1f}" fill="#4c78a8"/>')
        if ci:
            y1, y2 = top+plot_h*(1-ci[0]/max_y), top+plot_h*(1-ci[1]/max_y)
            parts.append(f'<line x1="{x:.1f}" y1="{y2:.1f}" x2="{x:.1f}" y2="{y1:.1f}" stroke="#222" stroke-width="2"/><line x1="{x-6:.1f}" y1="{y1:.1f}" x2="{x+6:.1f}" y2="{y1:.1f}" stroke="#222"/><line x1="{x-6:.1f}" y1="{y2:.1f}" x2="{x+6:.1f}" y2="{y2:.1f}" stroke="#222"/>')
        parts.append(f'<text x="{x:.1f}" y="{top+plot_h+20}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12">{svg_escape(model)}</text>')
    parts.append('</svg>')
    (FIGURES / "unique_predictions_per_model.svg").write_text("\n".join(parts), encoding="utf-8")

    # Top-1 by training frequency quartile for the six principal comparisons.
    freq_models = ["majority", "E1", "E2", "E3", "E5", "ridge"]
    series = {m: [freq[m][str(q)]["mean_top1"] for q in range(1,5)] for m in freq_models}
    draw_line_chart(FIGURES / "top1_vs_word_frequency.svg", "Top-1 accuracy by training-frequency quartile",
                    "Source: Phase 3 tests; seed means within fold; six folds weighted equally; quartiles use training-participant counts.",
                    ["Q1 lowest", "Q2", "Q3", "Q4 highest"], series, 0.20, "Top-1 accuracy")

    # Validation curves for Phase 2 recipes selected by best/worst validation MRR.
    width, height = 1000, 560
    left, right, top, bottom = 80, 30, 90, 80
    plot_w, plot_h = width-left-right, height-top-bottom
    series = {curves["best_recipe"]["recipe"]: [p["validation_mrr"] for p in curves["best_recipe"]["points"]],
              curves["worst_recipe"]["recipe"]: [p["validation_mrr"] for p in curves["worst_recipe"]["points"]]}
    ymin = min(v for vals in series.values() for v in vals) * .95
    ymax = max(v for vals in series.values() for v in vals) * 1.03
    parts = svg_start("Phase 2 validation MRR: best and worst recipes", width, height,
                      "Source: validation only; Phase 2 seed 42; checkpoints selected by validation MRR.", "Validation MRR", "Epoch")
    colors = ["#1769aa", "#cc5500"]
    for tick in np.linspace(ymin, ymax, 6):
        y = top + plot_h*(1-(tick-ymin)/(ymax-ymin))
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#dddddd"/>')
        parts.append(f'<text x="{left-9}" y="{y+4:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="11">{tick:.3f}</text>')
    for si, (name, vals) in enumerate(series.items()):
        points = []
        for i, val in enumerate(vals):
            x = left + i*plot_w/max(1, len(vals)-1)
            y = top + plot_h*(1-(val-ymin)/(ymax-ymin))
            points.append((x,y))
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors[si]}"/>')
            parts.append(f'<text x="{x:.1f}" y="{top+plot_h+20}" text-anchor="middle" font-family="Arial,sans-serif" font-size="11">{i+1}</text>')
        parts.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in points)}" fill="none" stroke="{colors[si]}" stroke-width="2.4"/>')
        parts.append(f'<line x1="{left+si*420}" y1="50" x2="{left+si*420+20}" y2="50" stroke="{colors[si]}" stroke-width="3"/><text x="{left+si*420+26}" y="54" font-family="Arial,sans-serif" font-size="12">{svg_escape(name)}</text>')
    parts.append('</svg>')
    (FIGURES / "phase2_training_curves_best_worst.svg").write_text("\n".join(parts), encoding="utf-8")


def main():
    # Verify the complete, leakage-controlled six-fold schedule before summarizing.
    manifest = read_json(PHASE3 / "folds" / "manifest.json")
    test_seen = []
    checks = {"six_subject_folds": len(manifest["folds"]) == 6, "subject_disjoint_each_fold": True,
              "each_subject_held_out_once": True, "unseen_sentence_overlap_zero": manifest["unseen_sentence_split"]["n_test_sentences_found_in_train"] == 0}
    for fold in FOLDS:
        cfg = fold_config(fold)
        p = cfg["subject_partitions"]
        checks["subject_disjoint_each_fold"] &= set(p["train"]).isdisjoint(p["validation"]) and set(p["train"]).isdisjoint(p["test"]) and set(p["validation"]).isdisjoint(p["test"])
        test_seen.extend(p["test"])
        for model in MODELS:
            seeds = [int(read_json(pth)["seed"]) for pth in run_files(fold, model)]
            expected = [42,43,44] if fold in FOLDS[:3] and model in NEURAL else [42]
            if sorted(seeds) != expected:
                raise AssertionError(f"Unexpected seeds for {fold}/{model}: {seeds}, expected {expected}")
    checks["each_subject_held_out_once"] &= len(test_seen) == len(set(test_seen)) == 18
    if not all(checks.values()):
        raise AssertionError(f"Fold validation failed: {checks}")

    cv = aggregate_cv()
    subject_rows, own = paired_subject_rows()
    paired = summarize_paired_subject_tests(subject_rows)
    diagnostics = summarize_frequency_length_position()
    unseen = unseen_results()
    probe = identity_probe()
    signal = signal_word_correlation()
    curves = phase2_curves()
    payload = {"protocol_checks": checks, "cv": cv, "paired_tests_vs_majority_by_subject": paired,
               "word_frequency_length_position": diagnostics, "unseen_sentence": unseen,
               "subject_identity_probe": probe, "word_averaged_epoch_cross_subject_correlation": signal,
               "phase2_best_worst_curves": curves,
               "statistics": {"cv_ci": "percentile bootstrap over six held-out fold means after averaging available seeds within each fold; 20,000 resamples",
                              "paired_tests": "10,000 two-sided sign-flip permutations over 18 participant-level paired differences, seed-averaged within participant; Holm correction within each metric",
                              "unseen_ci": "hierarchical bootstrap: resample held-out subjects, then trials within selected subjects; 10,000 resamples; one outer test group of three subjects"}}
    write_json(PHASE3 / "analysis_summary.json", payload)
    write_figures(cv, paired, diagnostics["frequency_quartiles"], curves)
    print(json.dumps({"analysis": str((PHASE3 / 'analysis_summary.json').relative_to(ROOT)),
                      "figures": [str(p.relative_to(ROOT)) for p in sorted(FIGURES.glob('*.svg'))],
                      "protocol_checks": checks}, indent=2))


if __name__ == "__main__":
    main()
