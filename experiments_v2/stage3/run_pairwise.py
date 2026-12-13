"""Six-fold, matched-frequency pairwise EEG decoding with full train/validation permutations."""
from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports_v2" / "stage3"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments_v2" / "stage2"))
from models.data import read_tables
from stage2_lib import deref, referenced_array

DESIGN_PATH = OUT / "pairwise_design.json"
METRICS_PATH = OUT / "pairwise_metrics.json"
FEATURE_SEED = 20261213
N_PERM = 200
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
VERIFIED = {"YAC", "YSL", "YTL", "YDR"}
N_BOOT = 10000
Z_MDE = 1.959964 + 0.841621


def norm_stats(v):
    v = np.asarray(v, dtype=np.float64)
    return {"n": int(len(v)), "mean": float(v.mean()) if len(v) else None,
            "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "p025": float(np.quantile(v, .025)) if len(v) else None,
            "median": float(np.median(v)) if len(v) else None,
            "p975": float(np.quantile(v, .975)) if len(v) else None}


def read_exact_source_lengths(tables):
    row_by_key = {}
    for i, (s, sent, wid) in enumerate(zip(tables["subject"], tables["sentence_id"], tables["word_id"])):
        if s in VERIFIED:
            row_by_key[(str(s), int(sent), int(wid))] = i
    exact = {}
    source_counts = {}
    for subject in sorted(VERIFIED):
        path = ROOT / "data" / "source_pilot" / f"results{subject}_NR.mat"
        n_matched = 0
        with h5py.File(path, "r") as h5:
            sd = h5["sentenceData"]
            for si in range(int(sd["content"].shape[0])):
                wg = deref(h5, sd["word"][si, 0])
                if not isinstance(wg, h5py.Group) or "rawEEG" not in wg:
                    continue
                for wi in range(int(wg["content"].shape[0])):
                    row = row_by_key.get((subject, si, wi))
                    if row is None:
                        continue
                    outer = referenced_array(h5, wg["rawEEG"], wi)
                    if outer is None or not isinstance(outer, h5py.Dataset):
                        continue
                    refs = np.asarray(outer).ravel(order="F")
                    first = next((r for r in refs if r), None)
                    if first is None:
                        continue
                    segment = deref(h5, first)
                    if isinstance(segment, h5py.Dataset) and segment.ndim == 2 and segment.shape[1] == 105:
                        exact[row] = int(segment.shape[0])
                        n_matched += 1
        source_counts[subject] = n_matched
        print(f"source lengths {subject}: {n_matched}", flush=True)
    return exact, source_counts


def dft_summary(x):
    # x has only observed samples; each interval is a normalized fraction of Nyquist.
    n = len(x)
    edges = (0.0, .125, .25, .375, .5)
    freq = np.fft.rfftfreq(n, d=1.0)
    power = np.abs(np.fft.rfft(x, axis=0)) ** 2
    regions = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        bins = (freq > lo) & (freq <= hi)
        if not np.any(bins):
            bins[np.argmin(np.abs(freq - (lo + hi) / 2))] = True
        regions.append(np.log1p(power[bins].mean(axis=0)))
    return np.concatenate([x.mean(axis=0), x.var(axis=0), *regions]).astype(np.float32)


def window_means(x):
    return np.concatenate([x[a:b].mean(axis=0) for a, b in zip(
        np.linspace(0, len(x), 11, dtype=int)[:-1], np.linspace(0, len(x), 11, dtype=int)[1:])]).astype(np.float32)


def feature_matrices(rows, tables, lengths, raw_selected, channel_stats, mode="real"):
    rng = np.random.default_rng(FEATURE_SEED + {"real": 0, "gaussian": 11, "time_shuffle": 22, "channel_shuffle": 33}[mode])
    base = np.empty((len(rows), 1680), dtype=np.float32)
    out_lengths = np.empty(len(rows), dtype=np.float32)
    subjects = tables["subject"][rows]
    for j, row in enumerate(rows):
        raw = np.asarray(raw_selected[j], dtype=np.float32).T  # time x 105 channels
        valid = int(min(max(lengths[int(row)], 1), raw.shape[0]))
        x = raw[:valid].copy()
        if mode == "gaussian":
            mu, sd = channel_stats[str(subjects[j])]
            x = rng.normal(mu, sd, size=x.shape).astype(np.float32)
        elif mode == "time_shuffle":
            order = rng.permutation(valid)
            x = x[order]
        elif mode == "channel_shuffle":
            order = rng.permutation(x.shape[1])
            x = x[:, order]
        scale = max(float(x.std()), 1e-3)
        x /= scale
        np.clip(x, -8.0, 8.0, out=x)
        base[j] = np.concatenate([dft_summary(x), window_means(x)])
        out_lengths[j] = np.log1p(float(lengths[int(row)]))
    return base, out_lengths


def subject_zscore(x, subjects, rows):
    z = np.empty_like(x, dtype=np.float32)
    params = {}
    for s in sorted(set(subjects.tolist())):
        mask = subjects == s
        mean = x[mask].mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = x[mask].std(axis=0, dtype=np.float64).astype(np.float32)
        sd[sd < 1e-6] = 1.0
        z[mask] = (x[mask] - mean) / sd
        params[str(s)] = {"n_unlabeled_epochs": int(mask.sum())}
    return z, params


def score_ba(y, pred):
    if len(np.unique(y)) < 2:
        return None
    return float(balanced_accuracy_score(y, pred))


class RidgeSpectrum:
    """Exact ridge least-squares paths for many labels using one Gram eigendecomposition."""
    def __init__(self, x_train, x_val, x_test, alphas=ALPHAS):
        self.alphas = np.asarray(alphas, dtype=np.float64)
        self.mean_x = np.asarray(x_train.mean(axis=0, dtype=np.float64), dtype=np.float64)
        self.xc = np.asarray(x_train, dtype=np.float64) - self.mean_x
        self.xv = np.asarray(x_val, dtype=np.float64) - self.mean_x
        self.xt = np.asarray(x_test, dtype=np.float64) - self.mean_x
        n, d = self.xc.shape
        self.dual = n <= d
        if self.dual:
            gram = self.xc @ self.xc.T
            self.eig, self.vec = np.linalg.eigh(gram)
            self.eig = np.maximum(self.eig, 0.0)
            self.kv = self.xv @ self.xc.T
            self.kt = self.xt @ self.xc.T
        else:
            gram = self.xc.T @ self.xc
            self.eig, self.vec = np.linalg.eigh(gram)
            self.eig = np.maximum(self.eig, 0.0)
            self.xv_vec = self.xv @ self.vec
            self.xt_vec = self.xt @ self.vec
            self.xc_vec = self.xc @ self.vec

    @staticmethod
    def _pm(y):
        y = np.asarray(y)
        return (2.0 * y.astype(np.float64) - 1.0)

    def evaluate(self, y_train, y_val):
        yt = self._pm(y_train)
        yv = np.asarray(y_val, dtype=np.int8)
        if yt.ndim == 1:
            yt = yt[:, None]
        if yv.ndim == 1:
            yv = yv[:, None]
        ybar = yt.mean(axis=0)
        ycenter = yt - ybar[None, :]
        if self.dual:
            projection = self.vec.T @ ycenter
        else:
            projection = self.xc_vec.T @ ycenter
        val_scores, test_scores = [], []
        for alpha in self.alphas:
            coeff = self.vec @ (projection / (self.eig[:, None] + alpha))
            if self.dual:
                val_scores.append(ybar[None, :] + self.kv @ coeff)
                test_scores.append(ybar[None, :] + self.kt @ coeff)
            else:
                val_scores.append(ybar[None, :] + self.xv_vec @ coeff)
                test_scores.append(ybar[None, :] + self.xt_vec @ coeff)
        val_scores = np.stack(val_scores, axis=0)
        test_scores = np.stack(test_scores, axis=0)
        pred_val = val_scores > 0
        is_pos = yv == 1
        is_neg = ~is_pos
        n_pos = np.maximum(is_pos.sum(axis=0), 1)
        n_neg = np.maximum(is_neg.sum(axis=0), 1)
        val_ba = .5 * ((pred_val & is_pos[None, :, :]).sum(axis=1) / n_pos[None, :] +
                       ((~pred_val) & is_neg[None, :, :]).sum(axis=1) / n_neg[None, :])
        choice = np.argmax(val_ba, axis=0)  # fixed alpha order breaks ties toward the first alpha
        cols = np.arange(yv.shape[1])
        test_pred = test_scores[choice, :, cols].T > 0
        selected_val = val_ba[choice, cols]
        selected_alpha = self.alphas[choice]
        return selected_alpha, selected_val, test_pred


def permute_by_subject_matrix(y, subjects, idx, n_perm, rng):
    out = np.repeat(np.asarray(y[idx], dtype=np.int8)[:, None], n_perm, axis=1)
    local_subjects = subjects[idx]
    for s in np.unique(local_subjects):
        where = np.flatnonzero(local_subjects == s)
        base = np.asarray(y[idx[where]], dtype=np.int8)
        for j in range(n_perm):
            out[where, j] = rng.permutation(base)
    return out


def holm(p_values):
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def bootstrap_ci(values, seed):
    x = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = np.mean(x[rng.integers(0, len(x), size=(N_BOOT, len(x)))], axis=1)
    return [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))]


def run():
    design = json.loads(DESIGN_PATH.read_text(encoding="utf-8"))
    tables = read_tables()
    pairs_by_fold = {fold["fold"]: fold["pairs"] for fold in design["folds"]}
    candidate_words = sorted({w for pairs in pairs_by_fold.values() for p in pairs for w in p["words"]})
    rows = np.flatnonzero(np.isin(tables["word"], candidate_words))
    row_to_local = {int(row): j for j, row in enumerate(rows)}
    lengths = {}
    exact, source_counts = read_exact_source_lengths(tables)
    with h5py.File(ROOT / "data" / "zuco_eeg_dataset.h5", "r") as h5:
        eeg = h5["eeg"]
        # Read the selected rows in one monotonically increasing HDF5 operation.
        # The source dataset chunks span 2,485 epochs, so per-row reads repeatedly
        # decompress the same large gzip chunks.
        raw_selected = np.asarray(eeg[rows], dtype=np.float32)
        for local, row in enumerate(rows):
            row = int(row)
            if row in exact:
                lengths[row] = exact[row]
            else:
                arr = raw_selected[local]
                observed = np.any(arr != 0, axis=0)
                lengths[row] = int(np.flatnonzero(observed)[-1] + 1) if np.any(observed) else 1
        # Subject-specific channel marginals for the Gaussian input control.
        sums = defaultdict(lambda: np.zeros(105, dtype=np.float64))
        sums2 = defaultdict(lambda: np.zeros(105, dtype=np.float64))
        counts = defaultdict(int)
        for local, row in enumerate(rows):
            row = int(row)
            s = str(tables["subject"][row])
            raw = raw_selected[local]
            valid = int(min(lengths[row], raw.shape[1]))
            x = raw[:, :valid].astype(np.float64)
            sums[s] += x.sum(axis=1)
            sums2[s] += np.square(x).sum(axis=1)
            counts[s] += valid
        channel_stats = {}
        for s in counts:
            mu = sums[s] / counts[s]
            var = np.maximum(sums2[s] / counts[s] - mu * mu, 1e-8)
            channel_stats[s] = (mu.astype(np.float32), np.sqrt(var).astype(np.float32))
        real_raw, length_log = feature_matrices(rows, tables, lengths, raw_selected, channel_stats, "real")
        # Retain the selected raw tensor for the matched noise/shuffle controls.
    subj_arr = tables["subject"][rows].astype(str)
    base, zstats = subject_zscore(real_raw, subj_arr, rows)
    length_col, length_zstats = subject_zscore(length_log[:, None], subj_arr, rows)
    feature_sets = {"nonpadded_summary_plus_10_windows": base,
                    "nonpadded_summary_plus_10_windows_plus_L": np.concatenate([base, length_col], axis=1),
                    "L_only": length_col}

    # Persist a running record before fits so an interrupted execution is auditable.
    config = {"seed": FEATURE_SEED, "design_file": str(DESIGN_PATH.relative_to(ROOT)),
              "n_permutations": N_PERM, "alphas": list(ALPHAS), "model": "centered linear ridge regression on +/-1 labels; threshold zero; spectral path; no class weights",
              "n_rows_with_pair_words": int(len(rows)), "n_pair_fold_evaluations": int(sum(map(len, pairs_by_fold.values()))),
              "n_rows_with_exact_source_L": int(len(exact)), "source_rows_matched_by_subject": source_counts,
              "length_for_unverified_subjects": "last nonzero time sample capped at 250; censored proxy, not true L",
              "normalization": "within-participant z-score across that participant's unlabeled feature rows; no labels used; transductive for validation/test participants",
              "trial_normalization": "divide raw signal by its standard deviation over observed samples and channels, clip to [-8,8]",
              "dft_feature": "four equal normalized-frequency intervals on the unpadded signal; log1p mean squared FFT magnitude",
              "windows": "10 contiguous equal-sample bins over observed signal, mean per channel",
              "label_permutation": "shuffle binary labels within each participant in training and validation partitions separately; preserve each participant's word counts; rerun alpha selection; untouched test labels score only",
              "controls": ["channel-marginal Gaussian noise", "per-epoch time shuffle", "per-epoch channel permutation"],
              "git_commit": None, "status": "running"}
    (OUT / "pairwise_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    metrics = {"config": config, "per_fold_pair_results": [], "permutation_aggregate": [], "status": "running"}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    index_map = row_to_local
    pair_null = {}
    pair_observed = {}
    subject_feature_results = defaultdict(lambda: defaultdict(list))
    subject_order = sorted(set(tables["subject"].astype(str).tolist()))
    subidx = {s: i for i, s in enumerate(subject_order)}
    per_subject_fold_scores = defaultdict(lambda: defaultdict(list))
    fold_meta = {f["fold"]: f["partitions"] for f in design["folds"]}
    secondary_pairs = []
    start_time = time.time()

    # Current task requires a full pipeline only for the preregistered primary feature set.
    with threadpool_limits(limits=1):
        for fi, (fold, pair_list) in enumerate(pairs_by_fold.items()):
            part = fold_meta[fold]
            train_s, val_s, test_s = [set(part[k]) for k in ("train", "validation", "test")]
            for pi, rec in enumerate(pair_list):
                a, b = rec["words"]
                pair_key = f"{fold}|{a}|{b}"
                y_all = np.isin(tables["word"][rows], [b]).astype(np.int32)
                in_pair = np.isin(tables["word"][rows], [a, b])
                train_mask = in_pair & np.isin(subj_arr, list(train_s))
                val_mask = in_pair & np.isin(subj_arr, list(val_s))
                test_mask = in_pair & np.isin(subj_arr, list(test_s))
                tr = np.flatnonzero(train_mask)
                va = np.flatnonzero(val_mask)
                te = np.flatnonzero(test_mask)
                if len(np.unique(y_all[tr])) < 2 or len(np.unique(y_all[va])) < 2:
                    raise RuntimeError(f"missing class in train/validation: {pair_key}")
                row_result = {"pair_id": pair_key, "fold": fold, "words": [a, b],
                              "train_n": int(len(tr)), "validation_n": int(len(va)), "test_n": int(len(te)),
                              "train_word_counts": [int(np.sum(y_all[tr] == 0)), int(np.sum(y_all[tr] == 1))],
                              "validation_word_counts": [int(np.sum(y_all[va] == 0)), int(np.sum(y_all[va] == 1))],
                              "test_word_counts": [int(np.sum(y_all[te] == 0)), int(np.sum(y_all[te] == 1))],
                              "frequency_ratio": rec["frequency_ratio"], "word_length_difference": rec["word_length_difference"],
                              "test_by_subject": {}, "features": {}}
                primary_spectrum = None
                for feature_name, xmat in feature_sets.items():
                    spectrum = RidgeSpectrum(xmat[tr], xmat[va], xmat[te])
                    alpha, val_ba, pred = spectrum.evaluate(y_all[tr], y_all[va])
                    alpha, val_ba, pred = float(alpha[0]), float(val_ba[0]), pred[:, 0].astype(np.int32)
                    row_result["features"][feature_name] = {"alpha": alpha, "validation_ba": val_ba,
                        "test_pooled_ba": score_ba(y_all[te], pred)}
                    for sid in sorted(test_s):
                        sitest = te[subj_arr[te] == sid]
                        if len(sitest) and len(np.unique(y_all[sitest])) == 2:
                            ba = score_ba(y_all[sitest], pred[subj_arr[te] == sid])
                            if ba is not None:
                                row_result["test_by_subject"].setdefault(sid, {})[feature_name] = ba
                                subject_feature_results[sid][feature_name].append(ba)
                                if feature_name == "nonpadded_summary_plus_10_windows":
                                    per_subject_fold_scores[pair_key][sid] = ba
                    if feature_name == "nonpadded_summary_plus_10_windows":
                        primary_spectrum = spectrum
                # Pair-level primary permutation: train and validation labels are independently permuted within participant.
                rng = np.random.default_rng(FEATURE_SEED + fi * 100000 + pi * 100 + 1)
                null_subject = {sid: [] for sid in sorted(test_s)}
                ytr_perm = permute_by_subject_matrix(y_all, subj_arr, tr, N_PERM, rng)
                yva_perm = permute_by_subject_matrix(y_all, subj_arr, va, N_PERM, rng)
                perm_alpha, perm_val, perm_pred = primary_spectrum.evaluate(ytr_perm, yva_perm)
                subj_scores = []
                for sid in sorted(test_s):
                    sitest_local = np.flatnonzero(subj_arr[te] == sid)
                    yt = y_all[te[sitest_local]]
                    if len(sitest_local) and len(np.unique(yt)) == 2:
                        pp = perm_pred[sitest_local, :].astype(bool)
                        is_pos, is_neg = (yt == 1), (yt == 0)
                        vals = .5 * (pp[is_pos].mean(axis=0) + (~pp[is_neg]).mean(axis=0))
                        null_subject[sid] = vals.tolist()
                        subj_scores.append(vals)
                null_pair = np.mean(np.stack(subj_scores, axis=0), axis=0).tolist() if subj_scores else [.5] * N_PERM
                observed_pair_mean = float(np.mean([x["nonpadded_summary_plus_10_windows"] for x in row_result["test_by_subject"].values()
                                                    if "nonpadded_summary_plus_10_windows" in x]))
                row_result["primary_permutation"] = {"n": N_PERM, "null_values": null_pair,
                    "null_mean": float(np.mean(null_pair)), "null_q025": float(np.quantile(null_pair, .025)),
                    "null_q975": float(np.quantile(null_pair, .975)),
                    "real_subject_mean_ba": observed_pair_mean,
                    "real_percentile": float(100 * np.mean(np.asarray(null_pair) <= observed_pair_mean)),
                    "p_upper_plus1": float((1 + np.sum(np.asarray(null_pair) >= observed_pair_mean)) / (N_PERM + 1))}
                pair_observed[pair_key] = observed_pair_mean
                pair_null[pair_key] = null_pair
                # Content and frequency groups are assigned before test evaluation, from word labels/counts.
                row_result["content_pair"] = bool(a not in STOPWORDS and b not in STOPWORDS)
                row_result["geomean_train_count"] = float(math.sqrt(rec["train_counts"][0] * rec["train_counts"][1]))
                metrics["per_fold_pair_results"].append(row_result)
                if (pi + 1) % 10 == 0 or pi + 1 == len(pair_list):
                    metrics["completed_pairs"] = len(metrics["per_fold_pair_results"])
                    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
                    print(f"{fold}: {pi+1}/{len(pair_list)} pair runs; elapsed {time.time()-start_time:.1f}s", flush=True)

    # Aggregate participant-centered primary result and its paired permutation null.
    participant_scores = {}
    participant_null_scores = np.full((N_PERM, len(subject_order)), np.nan, dtype=np.float64)
    for sid in subject_order:
        vals = subject_feature_results[sid].get("nonpadded_summary_plus_10_windows", [])
        if vals:
            participant_scores[sid] = float(np.mean(vals))
    # Pair null draws are averaged within the held-out participant's fold; each subject is in one fold.
    pair_results = metrics["per_fold_pair_results"]
    for sid in subject_order:
        matching = [r for r in pair_results if sid in r["test_by_subject"] and "nonpadded_summary_plus_10_windows" in r["test_by_subject"][sid]]
        if matching:
            null_mat = np.asarray([r["primary_permutation"]["null_values"] for r in matching], dtype=np.float64)
            participant_null_scores[:, subidx[sid]] = null_mat.mean(axis=0)
    finite_subjects = [s for s in subject_order if s in participant_scores and np.isfinite(participant_null_scores[:, subidx[s]]).all()]
    obs_values = np.asarray([participant_scores[s] for s in finite_subjects], dtype=np.float64)
    real_mean = float(obs_values.mean())
    null_by_draw = np.nanmean(participant_null_scores[:, [subidx[s] for s in finite_subjects]], axis=1)
    null_subject_values = participant_null_scores[:, [subidx[s] for s in finite_subjects]].reshape(-1)
    # This null is already the participant-aggregated statistic, so its empirical
    # replicate spread is the sampling scale for an effect in the same statistic.
    actual_mde = float(100 * Z_MDE * np.nanstd(null_by_draw, ddof=1))
    metrics["primary"] = {"feature_set": "nonpadded_summary_plus_10_windows", "n_subjects": len(finite_subjects),
        "participant_balanced_accuracy": participant_scores, "real_mean_balanced_accuracy": real_mean,
        "subject_bootstrap_95ci": bootstrap_ci(obs_values, FEATURE_SEED + 9001),
        "permutation_null": {"n": N_PERM, **norm_stats(null_by_draw),
            "real_percentile": float(100*np.mean(null_by_draw <= real_mean)),
            "p_upper_plus1": float((1+np.sum(null_by_draw >= real_mean))/(N_PERM+1)),
            "null_values": null_by_draw.tolist()},
        "subject_level_null_sd": float(np.nanstd(null_subject_values, ddof=1)),
        "observed_null_based_mde_80pct_alpha05_BA_points": actual_mde,
        "verified_four_mean": float(np.mean([participant_scores[s] for s in sorted(VERIFIED) if s in participant_scores])),
        "verified_four_subjects": {s: participant_scores.get(s) for s in sorted(VERIFIED)},
        "all_18_results_conditional_on_cache_uniformity_for_other_14": True}

    # Null-based secondary group tests and per-pair Holm correction.
    pair_p = [r["primary_permutation"]["p_upper_plus1"] for r in pair_results]
    pair_adj = holm(pair_p)
    for r, p_adj in zip(pair_results, pair_adj):
        r["primary_permutation"]["holm_p_pair_family"] = p_adj
    med_freq = float(np.median([r["geomean_train_count"] for r in pair_results]))
    secondary = {}
    for group, selected in {
        "both_content_words": [r for r in pair_results if r["content_pair"]],
        "higher_frequency_pairs": [r for r in pair_results if r["geomean_train_count"] >= med_freq],
        "lower_frequency_pairs": [r for r in pair_results if r["geomean_train_count"] < med_freq],
    }.items():
        real = float(np.mean([r["primary_permutation"]["real_subject_mean_ba"] for r in selected])) if selected else None
        null = np.mean(np.asarray([r["primary_permutation"]["null_values"] for r in selected]), axis=0) if selected else np.empty(0)
        secondary[group] = {"n_pair_folds": len(selected), "real_mean_pooled_ba": real,
            "null_mean": float(null.mean()) if len(null) else None,
            "null_95_range": [float(np.quantile(null,.025)),float(np.quantile(null,.975))] if len(null) else None,
            "real_percentile": float(100*np.mean(null <= real)) if len(null) else None,
            "p_upper_plus1": float((1+np.sum(null>=real))/(N_PERM+1)) if len(null) else None}
    pvals = [v["p_upper_plus1"] for v in secondary.values() if v["p_upper_plus1"] is not None]
    adj = holm(pvals)
    for k, p in zip([k for k,v in secondary.items() if v["p_upper_plus1"] is not None], adj):
        secondary[k]["holm_p_secondary_groups"] = p
    metrics["secondary_groups"] = secondary
    metrics["per_pair_family"] = {"n_tests": len(pair_p), "n_holm_p_lt_0_05": int(np.sum(np.asarray(pair_adj)<.05)),
        "min_holm_p": float(min(pair_adj)) if pair_adj else None}

    # Noise and shuffle controls: feature set (i), real train/validation labels, validation alpha only.
    control_results = {}
    for mode, label in (("gaussian", "matched_channel_gaussian"), ("time_shuffle", "time_shuffled"), ("channel_shuffle", "channel_shuffled")):
            xraw, _ = feature_matrices(rows, tables, lengths, raw_selected, channel_stats, mode)
            xctrl, _ = subject_zscore(xraw, subj_arr, rows)
            per_pair = []
            for rec in [p for foldpairs in pairs_by_fold.values() for p in foldpairs]:
                fold = rec["fold"]; part = fold_meta[fold]; a,b=rec["words"]
                y=np.isin(tables["word"][rows],[b]).astype(np.int32); inp=np.isin(tables["word"][rows],[a,b])
                tr=np.flatnonzero(inp & np.isin(subj_arr,part["train"])); va=np.flatnonzero(inp & np.isin(subj_arr,part["validation"])); te=np.flatnonzero(inp & np.isin(subj_arr,part["test"]))
                spectrum=RidgeSpectrum(xctrl[tr],xctrl[va],xctrl[te])
                alpha,valba,pred=spectrum.evaluate(y[tr],y[va]); alpha=float(alpha[0]); valba=float(valba[0]); pred=pred[:,0].astype(np.int32)
                per_pair.append({"fold":fold,"words":[a,b],"alpha":alpha,"validation_ba":valba,"test_pooled_ba":score_ba(y[te],pred),
                                 "test_by_subject":{s:score_ba(y[te[subj_arr[te]==s]],pred[subj_arr[te]==s]) for s in part["test"] if len(np.unique(y[te[subj_arr[te]==s]]))==2}})
            subscore=defaultdict(list)
            for r in per_pair:
                for s,v in r["test_by_subject"].items():
                    if v is not None: subscore[s].append(v)
            means={s:float(np.mean(v)) for s,v in subscore.items()}
            control_results[label]={"n_pair_folds":len(per_pair),"mean_subject_ba":float(np.mean(list(means.values()))),
                "per_subject_ba":means,"chance":.5,"per_pair":per_pair}
            print(f"control {label}: mean subject BA {control_results[label]['mean_subject_ba']:.4f}",flush=True)
    metrics["noise_shuffle_controls"] = control_results
    metrics["features_by_subject"] = {"base": zstats, "length": length_zstats}
    metrics["secondary_per_pair"] = pair_results
    metrics["status"] = "complete"
    metrics["elapsed_seconds"] = float(time.time()-start_time)
    config["status"] = "complete"
    config["elapsed_seconds"] = metrics["elapsed_seconds"]
    (OUT / "pairwise_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    metrics["config"] = config
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"primary_mean_ba": real_mean, "null_mean": metrics["primary"]["permutation_null"]["mean"],
        "null_range": [metrics["primary"]["permutation_null"]["p025"],metrics["primary"]["permutation_null"]["p975"]],
        "p":metrics["primary"]["permutation_null"]["p_upper_plus1"],"mde_pp":actual_mde,
        "verified_four":metrics["primary"]["verified_four_mean"],"elapsed_seconds":metrics["elapsed_seconds"]},indent=2))


def main():
    global STOPWORDS
    STOPWORDS = {x.strip().lower() for x in (ROOT / "reports_v2" / "stopwords_english.txt").read_text(encoding="utf-8").splitlines() if x.strip()}
    try:
        run()
    except Exception as exc:
        failure = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc), "time": time.time()}
        prior = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}
        prior["failure"] = failure
        if isinstance(prior.get("config"), dict):
            prior["config"]["status"] = "failed"
            prior["config"]["failure"] = failure
            (OUT / "pairwise_config.json").write_text(json.dumps(prior["config"], indent=2), encoding="utf-8")
        METRICS_PATH.write_text(json.dumps(prior, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
