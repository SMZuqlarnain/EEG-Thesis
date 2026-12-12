"""C5 noise/shuffle controls for C3b first-word decoding only."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.data import read_tables  # noqa: E402
from models.paths import CACHE_META_PATH, CACHE_PATH  # noqa: E402

SEED = 20261213
ALPHAS = (1e-1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6)
FEATURE_SET = "summary_plus_10_windows"
VARIANTS = ("real_eeg", "matched_gaussian_noise", "temporal_shuffle", "channel_shuffle", "label_permutation")
N_BOOT = 10_000
N_SIGN = 10_000


def sentence_split(sentence_ids: np.ndarray) -> dict[str, list[int]]:
    unique = np.asarray(sorted(set(map(int, sentence_ids))), dtype=np.int64)
    order = np.random.default_rng(SEED).permutation(unique)
    n_train, n_val = int(round(.70 * len(order))), int(round(.15 * len(order)))
    return {"train": sorted(map(int, order[:n_train])),
            "validation": sorted(map(int, order[n_train:n_train+n_val])),
            "test": sorted(map(int, order[n_train+n_val:]))}


def features_for_rows(cache: np.memmap, rows: np.ndarray, train_mask: np.ndarray, mode: str,
                      feature_set: str, n_channels: int, rng: np.random.Generator,
                      batch: int = 128) -> tuple[np.ndarray, dict | None]:
    n = len(rows)
    extra = 10 if feature_set == "summary_plus_10_windows" else 25
    out = np.empty((n, n_channels * (6 + extra)), dtype=np.float32)
    train_raw = np.asarray(cache[rows[train_mask]], dtype=np.float32)
    gaussian = None
    if mode == "matched_gaussian_noise":
        mu = train_raw.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
        sd = train_raw.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
        sd[sd < 1e-8] = 1e-8
        gaussian = {"per_channel_mean": mu.tolist(), "per_channel_sd": sd.tolist()}
    del train_raw
    edges = (0.0, .125, .25, .375, .5)
    freqs = np.fft.rfftfreq(250, d=1.0)
    bins = [np.flatnonzero((freqs > lo) & (freqs <= hi)) for lo, hi in zip(edges[:-1], edges[1:])]
    for start in range(0, n, batch):
        end = min(n, start + batch)
        x = np.asarray(cache[rows[start:end]], dtype=np.float32)
        if mode == "matched_gaussian_noise":
            x = rng.normal(np.asarray(gaussian["per_channel_mean"])[None, None, :],
                           np.asarray(gaussian["per_channel_sd"])[None, None, :], size=x.shape).astype(np.float32)
        elif mode == "temporal_shuffle":
            for j in range(len(x)):
                x[j] = x[j, rng.permutation(x.shape[1]), :]
        elif mode == "channel_shuffle":
            for j in range(len(x)):
                x[j] = x[j][:, rng.permutation(n_channels)]
        # Match the Stage 1 per-epoch normalization and clipping.
        x /= np.maximum(x.std(axis=1, keepdims=True), 1e-3)
        np.clip(x, -8.0, 8.0, out=x)
        mean = x.mean(axis=1); variance = x.var(axis=1)
        power = np.abs(np.fft.rfft(x, axis=1)) ** 2
        region = [np.log1p(power[:, b, :].mean(axis=1)) for b in bins]
        if feature_set == "summary_plus_10_windows":
            extra_features = x.reshape(len(x), 10, 25, n_channels).mean(axis=2).reshape(len(x), -1)
        else:
            extra_features = x[:, ::10, :].reshape(len(x), -1)
        out[start:end] = np.concatenate([mean, variance, *region, extra_features], axis=1)
    return out, gaussian


def standardize(train: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = train.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = train.std(axis=0, dtype=np.float64).astype(np.float32)
    sd[sd < 1e-6] = 1.0
    return (train - mu) / sd, (other - mu) / sd


def fit_scores(xtr: np.ndarray, ytr: np.ndarray, xev: np.ndarray, alpha: float) -> np.ndarray:
    labels = np.asarray(ytr, dtype=np.int64)
    onehot = np.eye(2, dtype=np.float32)[labels]
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    weights = 1.0 / np.maximum(counts, 1)[labels]
    weights *= len(weights) / weights.sum()
    model = Ridge(alpha=float(alpha), solver="lsqr", tol=1e-3, max_iter=500)
    model.fit(xtr, onehot, sample_weight=weights)
    return model.predict(xev)


def bacc(y: np.ndarray, pred: np.ndarray) -> float | None:
    y = np.asarray(y, dtype=np.int64); pred = np.asarray(pred, dtype=np.int64)
    if len(np.unique(y)) < 2:
        return None
    return float(np.mean([np.mean(pred[y == cl] == cl) for cl in np.unique(y)]))


def bootstrap_ci(values: np.ndarray, seed: int) -> list[float]:
    a = np.asarray(values, dtype=np.float64); rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    return [float(x) for x in np.quantile(a[idx].mean(axis=1), [.025, .975])]


def signflip(values: np.ndarray, seed: int) -> float:
    a = np.asarray(values, dtype=np.float64); obs = abs(float(a.mean()))
    signs = np.random.default_rng(seed).choice(np.asarray([-1., 1.]), size=(N_SIGN, len(a)))
    null = np.abs((signs * a).mean(axis=1))
    return float((1 + np.count_nonzero(null >= obs)) / (N_SIGN + 1))


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-set", required=True, choices=("summary_plus_10_windows", "summary_plus_every_10th"))
    args = parser.parse_args()
    feature_set = args.feature_set
    started = time.time()
    tables = read_tables()
    meta = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
    cache = np.memmap(CACHE_PATH, dtype=np.float16, mode="r",
                      shape=(meta["n"], meta["n_times"], meta["n_channels"]))
    split = sentence_split(tables["sentence_id"])
    subjects = sorted(set(tables["subject"].tolist()))
    all_rows = {}
    labels = {}
    masks = {}
    valid_word = np.asarray([bool(w) for w in tables["word"]], dtype=bool)
    for sid in subjects:
        row = np.flatnonzero((tables["subject"] == sid) & valid_word)
        all_rows[sid] = row
        labels[sid] = (tables["word_id"][row].astype(np.int64) == 0).astype(np.int64)
        sent = tables["sentence_id"][row]
        masks[sid] = {part: np.isin(sent, split[part]) for part in split}

    per_variant = {v: {} for v in VARIANTS}
    gaussian_meta = {}
    for si, sid in enumerate(subjects):
        row = all_rows[sid]; train_mask = masks[sid]["train"]
        # Real features are reused for the label-permutation condition.
        real, _ = features_for_rows(cache, row, train_mask, "real_eeg", feature_set,
                                    meta["n_channels"], np.random.default_rng(SEED + si))
        y = labels[sid]
        for variant in VARIANTS:
            if variant == "label_permutation":
                xall = real
            elif variant == "real_eeg":
                xall = real
            else:
                xall, gmeta = features_for_rows(cache, row, train_mask, variant, feature_set, meta["n_channels"],
                                                np.random.default_rng(SEED + 1000 * (si + 1) + VARIANTS.index(variant)))
                if gmeta is not None:
                    gaussian_meta[sid] = gmeta
            tr, va, te = masks[sid]["train"], masks[sid]["validation"], masks[sid]["test"]
            xtr, xva = standardize(xall[tr], xall[va]); _xtr, xte = standardize(xall[tr], xall[te])
            ytr, yva, yte = y[tr], y[va], y[te]
            if variant == "label_permutation":
                ytr = np.random.default_rng(SEED + 9000 + si).permutation(ytr)
            alpha_scores = []
            for alpha in ALPHAS:
                pred = fit_scores(xtr, ytr, xva, alpha).argmax(axis=1)
                alpha_scores.append({"alpha": alpha, "validation_balanced_accuracy": bacc(yva, pred)})
            alpha = max(alpha_scores, key=lambda z: (z["validation_balanced_accuracy"] or 0, -z["alpha"]))["alpha"]
            test_pred = fit_scores(xtr, ytr, xte, alpha).argmax(axis=1)
            score = bacc(yte, test_pred)
            per_variant[variant][sid] = {"n_train": int(len(ytr)), "n_validation": int(len(yva)), "n_test": int(len(yte)),
                                         "test_positive_count": int(yte.sum()), "selected_alpha": float(alpha),
                                         "validation_alpha_scores": alpha_scores,
                                         "test_balanced_accuracy": score}
            if variant not in ("real_eeg", "label_permutation"):
                del xall
        print(f"C5 first-word controls: completed {sid}", flush=True)
        del real

    summaries = {}
    for vi, variant in enumerate(VARIANTS):
        vals = np.asarray([per_variant[variant][s]["test_balanced_accuracy"] for s in subjects], dtype=np.float64)
        summaries[variant] = {"mean_balanced_accuracy": float(vals.mean()),
                              "bootstrap_95ci_over_subjects": bootstrap_ci(vals, SEED + vi),
                              "chance": .5, "sign_flip_p_vs_chance_two_sided_10000": signflip(vals - .5, SEED + 50 + vi),
                              "per_subject": per_variant[variant]}
    real_scores = np.asarray([per_variant["real_eeg"][s]["test_balanced_accuracy"] for s in subjects])
    for vi, variant in enumerate(VARIANTS):
        vals = np.asarray([per_variant[variant][s]["test_balanced_accuracy"] for s in subjects])
        diff = vals - real_scores
        summaries[variant]["paired_difference_vs_real"] = {"mean": float(diff.mean()),
            "bootstrap_95ci_over_subjects": bootstrap_ci(diff, SEED + 100 + vi),
            "sign_flip_p_two_sided_10000": signflip(diff, SEED + 200 + vi)}

    suffix = "windows" if feature_set == "summary_plus_10_windows" else "every_10th"
    out = ROOT / "reports_v2" / "stage1" / f"C5_first_word_noise_controls_{suffix}"
    out.mkdir(parents=True, exist_ok=False)
    config = {"control": "C5_C3b_first_word_only", "seed": SEED, "sentence_split": split,
              "design": "within-subject sentence-disjoint, 70/15/15; all 18 participants",
              "target": "whether word n is the first word in its sentence (k=0)",
              "feature_set": feature_set, "alpha_grid": list(ALPHAS),
              "normalization": "feature-wise z-score from each subject's own train-sentence features; no labels used",
              "class_weighting": "inverse class frequency normalized to mean sample weight one, matching the C3b ridge classifier",
              "conditions": {
                  "real_eeg": "cached EEG",
                  "matched_gaussian_noise": "IID Gaussian per channel; mean and SD estimated from that subject's training-sentence EEG across epochs and time, without labels",
                  "temporal_shuffle": "independent random time permutation per epoch, shared across channels",
                  "channel_shuffle": "independent random channel permutation per epoch, shared across time",
                  "label_permutation": "shuffle training labels within subject; validation/test labels remain fixed"},
              "per_subject_gaussian_parameters": gaussian_meta,
              "n_subject_bootstrap": N_BOOT, "n_sign_flip": N_SIGN,
              "python": sys.version, "solver": "scikit-learn Ridge LSQR on CPU; one thread"}
    payload = {"control": "C5_first_word_noise_input_controls", "target": "word_id == 0 at source position n",
               "offset": 0, "features": feature_set, "summaries": summaries,
               "runtime_seconds": time.time() - started, "config": config}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out / "metrics.json"), "runtime_seconds": payload["runtime_seconds"]}, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
