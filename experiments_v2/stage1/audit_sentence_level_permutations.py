"""Sentence-level full-pipeline label permutation audit for C3b/C5.

Each replicate assigns one pseudo-first/pseudo-last location uniformly within
each sentence, independently in train/validation/test partitions. The entire
fit and alpha-selection pipeline uses these pseudo labels.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.data import read_tables  # noqa: E402
from models.paths import CACHE_META_PATH, CACHE_PATH  # noqa: E402
from run_sentence_disjoint_controls import (  # noqa: E402
    ALPHA_GRID, SEED, feature_sets, sentence_partitions, zscore_subject_features,
    balanced_accuracy,
)

N_BOOT = 10_000


def boot(values: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    return [float(x) for x in np.quantile(values[ids].mean(axis=1), [.025, .975])]


def permuted_boundary_labels(rows: np.ndarray, sentence_ids: np.ndarray,
                             rng: np.random.Generator) -> np.ndarray:
    """Exactly one positive per sentence, at a uniformly selected word row."""
    y = np.zeros(len(rows), dtype=np.int64)
    local_sentences = sentence_ids[rows]
    for sent in np.unique(local_sentences):
        members = np.flatnonzero(local_sentences == sent)
        y[rng.choice(members)] = 1
    return y


def fit_real_target(x: np.ndarray, rows: np.ndarray, sentence_ids: np.ndarray,
                    word_ids: np.ndarray, split_ids: dict[str, list[int]], target: str) -> dict:
    """Fit the real-label counterpart with exactly the same pipeline/model."""
    sent = sentence_ids[rows]
    words = word_ids[rows]
    masks = {part: np.isin(sent, split_ids[part]) for part in split_ids}
    indices = {part: np.flatnonzero(masks[part]) for part in masks}
    if target == "first_word":
        y = (words == 0).astype(np.int64)
    else:
        maxima = {s: int(words[sent == s].max()) for s in np.unique(sent)}
        y = np.asarray([int(w == maxima[s]) for s, w in zip(sent, words)], dtype=np.int64)
    xtr, xva, _ = zscore_subject_features(x[indices["train"]], x[indices["validation"]])
    _xt, xte, _ = zscore_subject_features(x[indices["train"]], x[indices["test"]])
    yt, yv, ye = y[indices["train"]], y[indices["validation"]], y[indices["test"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xt = torch.as_tensor(xtr, dtype=torch.float32, device=device)
    xv = torch.as_tensor(xva, dtype=torch.float32, device=device)
    xe = torch.as_tensor(xte, dtype=torch.float32, device=device)
    yt_t = torch.as_tensor(yt, dtype=torch.long, device=device)
    onehot = torch.nn.functional.one_hot(yt_t, num_classes=2).to(torch.float32)
    counts = onehot.sum(dim=0).clamp_min(1.0)
    weights = (1.0 / counts[yt_t])
    weights = weights * (len(yt) / weights.sum())
    xmean = torch.sum(xt * weights[:, None], dim=0) / weights.sum()
    ymean = torch.sum(onehot * weights[:, None], dim=0) / weights.sum()
    xw = (xt - xmean) * torch.sqrt(weights[:, None])
    yw = (onehot - ymean) * torch.sqrt(weights[:, None])
    gram = xw.T @ xw
    rhs = xw.T @ yw
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=device)
    val_scores = []
    test_scores = []
    for alpha in ALPHA_GRID:
        coef = torch.linalg.solve(gram + float(alpha) * eye, rhs)
        intercept = ymean - xmean @ coef
        vp = (xv @ coef + intercept).argmax(dim=1).cpu().numpy()
        tp = (xe @ coef + intercept).argmax(dim=1).cpu().numpy()
        val_scores.append(balanced_accuracy(yv, vp) or 0.0)
        test_scores.append(balanced_accuracy(ye, tp) or 0.0)
    # Match C3b's tie-break: for equal validation scores, choose smaller alpha.
    best = max(range(len(ALPHA_GRID)), key=lambda a: (val_scores[a], -ALPHA_GRID[a]))
    return {"test_balanced_accuracy": float(test_scores[best]),
            "selected_alpha": float(ALPHA_GRID[best]),
            "validation_balanced_accuracy": float(val_scores[best])}


def run_subject(x: np.ndarray, rows: np.ndarray, sentence_ids: np.ndarray,
                split_ids: dict[str, list[int]], seed: int,
                permutations: int) -> dict:
    sid_sent = sentence_ids[rows]
    masks = {part: np.isin(sid_sent, split_ids[part]) for part in split_ids}
    ix = {part: np.flatnonzero(masks[part]) for part in masks}
    xtr, xva, _ = zscore_subject_features(x[ix["train"]], x[ix["validation"]])
    _xt, xte, _ = zscore_subject_features(x[ix["train"]], x[ix["test"]])
    results = {"first_word": [], "last_word": []}
    # A separate sentence-level random assignment for each target, replicate,
    # and partition. This mirrors target construction while retaining one
    # positive per sentence and prevents real boundary labels entering tuning.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xt = torch.as_tensor(xtr, dtype=torch.float32, device=device)
    xv = torch.as_tensor(xva, dtype=torch.float32, device=device)
    xe = torch.as_tensor(xte, dtype=torch.float32, device=device)
    sentence_rows = {int(sent): np.flatnonzero(sid_sent == sent) for sent in np.unique(sid_sent)}
    batch_size = (2 if xtr.shape[1] > 2400 else 8) if device.type == "cuda" else 2
    eye = None
    all_labels = []
    for rep in range(permutations):
        rng = np.random.default_rng(seed + rep * 1009)
        y = np.zeros(len(rows), dtype=np.int64)
        for members in sentence_rows.values():
            y[rng.choice(members)] = 1
        all_labels.append(y)
    yall = np.asarray(all_labels, dtype=np.int64)
    task_results = [None] * permutations
    for batch_start in range(0, permutations, batch_size):
        batch_end = min(permutations, batch_start + batch_size)
        yt = torch.as_tensor(yall[batch_start:batch_end, ix["train"]], dtype=torch.long, device=device)
        yv = yall[batch_start:batch_end, ix["validation"]]
        ye = torch.as_tensor(yall[batch_start:batch_end, ix["test"]], dtype=torch.long, device=device)
        bsz, ntr = yt.shape
        onehot = torch.nn.functional.one_hot(yt, num_classes=2).to(torch.float32)
        counts = onehot.sum(dim=1).clamp_min(1.0)
        weights = 1.0 / counts.gather(1, yt)
        weights = weights * (ntr / weights.sum(dim=1, keepdim=True))
        wsum = weights.sum(dim=1, keepdim=True)
        xmean = torch.einsum("bn,bnd->bd", weights, xt.expand(bsz, -1, -1)) / wsum
        ymean = torch.einsum("bn,bnc->bc", weights, onehot) / wsum
        xc = xt[None, :, :] - xmean[:, None, :]
        yc = onehot - ymean[:, None, :]
        sw = torch.sqrt(weights)
        xw = xc * sw[:, :, None]
        yw = yc * sw[:, :, None]
        gram = torch.bmm(xw.transpose(1, 2), xw)
        rhs = torch.bmm(xw.transpose(1, 2), yw)
        eye = torch.eye(gram.shape[-1], dtype=gram.dtype, device=device)
        val_ba = np.zeros((bsz, len(ALPHA_GRID)), dtype=np.float64)
        test_ba = np.zeros((bsz, len(ALPHA_GRID)), dtype=np.float64)
        for ai, alpha in enumerate(ALPHA_GRID):
            coef = torch.linalg.solve(gram + float(alpha) * eye, rhs)
            intercept = ymean - torch.bmm(xmean[:, None, :], coef).squeeze(1)
            vp = torch.bmm(xv.expand(bsz, -1, -1), coef) + intercept[:, None, :]
            tp = torch.bmm(xe.expand(bsz, -1, -1), coef) + intercept[:, None, :]
            vcpu, tcpu = vp.argmax(dim=-1).cpu().numpy(), tp.argmax(dim=-1).cpu().numpy()
            for bi in range(bsz):
                val_ba[bi, ai] = balanced_accuracy(yv[bi], vcpu[bi]) or 0.0
                test_ba[bi, ai] = balanced_accuracy(ye[bi].cpu().numpy(), tcpu[bi]) or 0.0
        for bi in range(bsz):
            # Match C3b's tie-break: for equal scores, choose smaller alpha.
            ai = max(range(len(ALPHA_GRID)), key=lambda a: (val_ba[bi, a], -ALPHA_GRID[a]))
            task_results[batch_start + bi] = {"balanced_accuracy": float(test_ba[bi, ai]),
                "selected_alpha": float(ALPHA_GRID[ai]),
                "validation_balanced_accuracy": float(val_ba[bi, ai])}
    # A pseudo-boundary null is identically distributed for first-word and
    # last-word detection: in both cases it is one randomly selected word per
    # sentence. Reuse the same 200 permuted pipelines for paired real-vs-null
    # percentiles, avoiding an unnecessary second set of fits.
    results["first_word"] = task_results
    results["last_word"] = [dict(row) for row in task_results]
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--permutations", type=int, default=200)
    ap.add_argument("--n-subjects", type=int, default=18,
                    help="fixed-seed subset size; use 8 to stay within the GPU runtime limit")
    ap.add_argument("--smoke-test", action="store_true", help="run 1 replicate for timing/validation only")
    args = ap.parse_args()
    n_perm = 1 if args.smoke_test else args.permutations
    started = time.time()
    tables = read_tables()
    meta = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
    cache = np.memmap(CACHE_PATH, dtype=np.float16, mode="r",
                      shape=(meta["n"], meta["n_times"], meta["n_channels"]))
    split = sentence_partitions(tables["sentence_id"])
    all_subjects = sorted(set(tables["subject"].tolist()))
    if not 1 <= args.n_subjects <= len(all_subjects):
        raise ValueError(f"--n-subjects must be between 1 and {len(all_subjects)}")
    subject_rng = np.random.default_rng(SEED + 777)
    subjects = sorted(subject_rng.choice(all_subjects, size=args.n_subjects, replace=False).tolist())
    outputs: dict[str, dict] = {}
    real_scores: dict[str, dict] = {}
    out = ROOT / "reports_v2" / "stage1" / "C5_permutation_audit"
    out.mkdir(parents=True, exist_ok=True)
    config = {"seed": SEED, "permutations": n_perm, "requested_permutations": args.permutations,
              "smoke_test_only": args.smoke_test, "split": split,
              "design": "within-subject sentence-disjoint train/validation/test; fixed-seed subject sample",
              "all_available_subjects": all_subjects, "analyzed_subjects": subjects,
              "permutation_unit": "sentence; independently select exactly one pseudo-positive word row per sentence and replicate; the same random-boundary null is reused for first- and last-word comparisons",
              "tasks": ["first_word", "last_word"],
              "shared_null_draws_for_first_and_last_word": True,
              "features": ["summary_plus_10_windows", "summary_plus_every_10th"],
              "alpha_grid": list(ALPHA_GRID),
              "selection": "Fit all alpha candidates on permuted training labels; select by balanced accuracy on permuted validation labels (ties choose smaller alpha, matching C3b); evaluate on permuted test labels.",
              "class_balance": "inverse class frequency sample weights normalized to mean one, recomputed from permuted training labels; balanced accuracy for selection and reporting",
              "real_result_usage": "Real labels are fit in a separate counterpart pipeline using the same features, normalization, class weights, alpha grid, and validation-only selection. They do not enter any permutation pipeline.",
              "python": sys.version, "model": "batched float32 weighted Ridge closed-form solve; class-weighted centering and unregularized intercept; CUDA when available, CPU fallback",
              "compute_device": "CUDA" if torch.cuda.is_available() else "CPU",
              "batch_size_policy": "CUDA batch 8 for feature dimension <=2400; CUDA batch 2 for wider features; CPU batch 2",
              "runtime_seconds": None}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for feature_name in ("summary_plus_10_windows", "summary_plus_every_10th"):
        outputs[feature_name] = {"first_word": {}, "last_word": {}}
        real_scores[feature_name] = {"first_word": {}, "last_word": {}}
        for si, sid in enumerate(subjects):
            rows = np.flatnonzero((tables["subject"] == sid) & np.asarray([bool(w) for w in tables["word"]]))
            feats = feature_sets(cache, rows, meta["n_channels"])[feature_name]
            word_ids = tables["word_id"].astype(np.int64)
            for task in ("first_word", "last_word"):
                real_scores[feature_name][task][sid] = fit_real_target(
                    feats, rows, tables["sentence_id"], word_ids, split, task)
            by_task = run_subject(feats, rows, tables["sentence_id"], split,
                                  SEED + si * 100_003, n_perm)
            for task, vals in by_task.items():
                outputs[feature_name][task][sid] = vals
            (out / "partial_metrics.json").write_text(json.dumps({
                "config": config,
                "completed_subjects_by_feature": {
                    feature: sorted(result["first_word"].keys()) for feature, result in outputs.items()},
                "real_subject_scores": real_scores,
                "per_subject_permutation_scores": outputs}, indent=2), encoding="utf-8")
            print(f"permutation audit: {feature_name}, {sid}, {n_perm} reps complete", flush=True)

    # Real results are held out from all fitting/selection in the permutation
    # pipeline. Use the already saved Stage 1 test results only for percentile.
    summary = {}
    for feat in outputs:
        for task in ("first_word", "last_word"):
            ids = subjects
            per_subject_null = np.asarray([
                [outputs[feat][task][s][r]["balanced_accuracy"] for s in ids]
                for r in range(n_perm)], dtype=np.float64)
            real = np.asarray([real_scores[feat][task][s]["test_balanced_accuracy"] for s in ids], dtype=np.float64)
            null_agg = per_subject_null.mean(axis=1)
            real_mean = float(real.mean())
            summary[f"{feat}/{task}"] = {
                "n_permutations": n_perm, "n_subjects": len(ids),
                "null_mean_subject_aggregate": float(null_agg.mean()),
                "null_95_percentile_range": [float(x) for x in np.quantile(null_agg, [.025, .975])],
                "real_mean_subject_balanced_accuracy": real_mean,
                "real_percentile_in_null": float(100 * np.mean(null_agg <= real_mean)),
                "permutation_p_upper": float((1 + np.count_nonzero(null_agg >= real_mean)) / (n_perm + 1)),
                "null_mean_bootstrap_95ci_over_permutations": boot(null_agg, SEED + len(summary)),
                "per_subject_null_mean": {s: float(per_subject_null[:, j].mean()) for j, s in enumerate(ids)},
                "per_subject_real_ba": {s: float(real[j]) for j, s in enumerate(ids)},
                "per_subject_real_model_selection": {s: real_scores[feat][task][s] for s in ids},
                "replicate_subject_scores": per_subject_null.tolist(),
                "selected_alpha_counts": {str(a): int(sum(
                    outputs[feat][task][s][r]["selected_alpha"] == a
                    for s in ids for r in range(n_perm))) for a in ALPHA_GRID}}

    config["runtime_seconds"] = time.time() - started
    payload = {"config": config, "summary": summary, "real_subject_scores": real_scores,
               "per_subject_permutation_scores": outputs}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out / "metrics.json"), "runtime_seconds": config["runtime_seconds"],
                      "n_permutations": n_perm}, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
