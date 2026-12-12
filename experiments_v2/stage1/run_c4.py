"""Cross-subject ERP correlations and shuffle/time-shift controls (C4)."""
from __future__ import annotations

import json
import sys
import time
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments_v2" / "sanity"))

from models.data import read_tables  # noqa: E402
from models.paths import CACHE_META_PATH, CACHE_PATH  # noqa: E402

SEED = 42
N_PERMUTATIONS = 1000
CHANNEL_GROUPS = [(i, i + 21) for i in range(0, 105, 21)]


def empirical_upper_p(null: np.ndarray, observed: float) -> float:
    null = np.asarray(null, dtype=np.float64)
    return float((1 + np.count_nonzero(null >= observed)) / (null.size + 1))


def holm_adjust(values: list[float]) -> list[float]:
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = running
    return adjusted.tolist()


def centered_unit(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values - values.mean()
    norm = np.linalg.norm(values)
    return values / norm if norm > 1e-12 else np.zeros_like(values)


def main() -> None:
    started = time.time()
    rng = np.random.default_rng(SEED)
    tables = read_tables()
    meta = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
    cache = np.memmap(CACHE_PATH, dtype=np.float16, mode="r",
                      shape=(meta["n"], meta["n_times"], meta["n_channels"]))
    subjects = sorted(set(tables["subject"].tolist()))
    frequencies: dict[str, int] = {}
    for word in tables["word"]:
        if word:
            frequencies[str(word)] = frequencies.get(str(word), 0) + 1
    top_words = sorted(frequencies, key=lambda w: (-frequencies[w], w))[:5]
    n_sub, n_words, n_times, n_channels = len(subjects), len(top_words), tables["n_times"], tables["n_channels"]
    averages = np.zeros((n_sub, n_words, n_times, n_channels), dtype=np.float32)
    trial_counts = np.zeros((n_sub, n_words), dtype=np.int32)
    word_to_ix = {word: i for i, word in enumerate(top_words)}
    subject_to_ix = {subject: i for i, subject in enumerate(subjects)}

    # The cache is trial-wise channel/time demeaned. Average all available
    # cached epochs within each participant and frequent word, matching the
    # archived Phase 2.5 ERP convention.
    grouped: dict[tuple[str, str], list[int]] = {}
    for row, (subject, word) in enumerate(zip(tables["subject"], tables["word"])):
        if word in word_to_ix:
            grouped.setdefault((str(subject), str(word)), []).append(row)
    for (subject, word), indices in grouped.items():
        s, w = subject_to_ix[subject], word_to_ix[word]
        averages[s, w] = np.asarray(cache[np.asarray(indices, dtype=np.int64)], dtype=np.float32).mean(axis=0)
        trial_counts[s, w] = len(indices)
    if np.any(trial_counts == 0):
        missing = [(subjects[s], top_words[w]) for s, w in zip(*np.where(trial_counts == 0))]
        raise RuntimeError(f"Top-five word missing for subject(s): {missing}")

    pairs = list(combinations(range(n_sub), 2))
    pair_left = np.asarray([pair[0] for pair in pairs], dtype=np.int64)
    pair_right = np.asarray([pair[1] for pair in pairs], dtype=np.int64)
    word_ix = np.arange(n_words, dtype=np.int64)
    label_permutations = np.stack([
        np.stack([rng.permutation(n_words) for _ in subjects])
        for _ in range(N_PERMUTATIONS)
    ])  # permutations × subjects × observed-epoch index for each shuffled label
    time_shifts = rng.integers(0, n_times, size=(N_PERMUTATIONS, n_sub, n_words), dtype=np.int16)

    group_results = []
    for group_index, (channel_start, channel_stop) in enumerate(CHANNEL_GROUPS):
        vectors = np.empty((n_sub, n_words, n_times * (channel_stop - channel_start)), dtype=np.float64)
        for s in range(n_sub):
            for w in range(n_words):
                vectors[s, w] = centered_unit(averages[s, w, :, channel_start:channel_stop])
        # Pair × source-word × target-word correlations for all participant pairs.
        pair_corr = np.empty((len(pairs), n_words, n_words), dtype=np.float64)
        for p, (left, right) in enumerate(pairs):
            pair_corr[p] = vectors[left] @ vectors[right].T
        same_by_word = np.stack([pair_corr[:, w, w].mean() for w in word_ix])
        same_mean = float(same_by_word.mean())
        different_values = pair_corr[:, ~np.eye(n_words, dtype=bool)]
        different_mean = float(different_values.mean())

        label_null = np.empty((N_PERMUTATIONS, n_words), dtype=np.float64)
        for perm_i in range(N_PERMUTATIONS):
            perm = label_permutations[perm_i]
            matched = np.empty((len(pairs), n_words), dtype=np.float64)
            for p, (left, right) in enumerate(pairs):
                matched[p] = pair_corr[p, perm[left], perm[right]]
            label_null[perm_i] = matched.mean(axis=0)
        label_null_overall = label_null.mean(axis=1)

        # Cross-correlation for every relative circular shift of participant
        # word-averaged epochs. Independent epoch shifts yield a uniform
        # relative shift for each cross-participant pair.
        cross_corr_by_lag = np.empty((len(pairs), n_words, n_times), dtype=np.float64)
        for p, (left, right) in enumerate(pairs):
            a = averages[left, :, :, channel_start:channel_stop].astype(np.float64)
            b = averages[right, :, :, channel_start:channel_stop].astype(np.float64)
            a -= a.mean(axis=(1, 2), keepdims=True)
            b -= b.mean(axis=(1, 2), keepdims=True)
            fa = np.fft.rfft(a, axis=1)
            fb = np.fft.rfft(b, axis=1)
            cross = np.fft.irfft(np.sum(fa * np.conj(fb), axis=2), n=n_times, axis=1)
            denom = np.sqrt(np.sum(a * a, axis=(1, 2)) * np.sum(b * b, axis=(1, 2)))
            cross_corr_by_lag[p] = cross / np.maximum(denom[:, None], 1e-12)

        relative_shift = (time_shifts[:, pair_right[:, None], word_ix[None, :]]
                          - time_shifts[:, pair_left[:, None], word_ix[None, :]]) % n_times
        time_null_by_word = np.empty((N_PERMUTATIONS, n_words), dtype=np.float64)
        for word_i in range(n_words):
            pair_index = np.arange(len(pairs))
            time_null_by_word[:, word_i] = np.mean(
                cross_corr_by_lag[pair_index[None, :], word_i, relative_shift[:, :, word_i]], axis=1
            )
        time_null_overall = time_null_by_word.mean(axis=1)

        group_results.append({
            "channel_group": f"Channel indices {channel_start + 1}–{channel_stop}",
            "n_channels": channel_stop - channel_start,
            "n_subject_pairs": len(pairs),
            "same_word_correlation_by_word": {
                word: float(same_by_word[i]) for i, word in enumerate(top_words)
            },
            "same_word_mean_correlation": same_mean,
            "different_word_correlation_mean": different_mean,
            "different_word_correlation_distribution": {
                "n_values": int(different_values.size),
                "mean": different_mean,
                "median": float(np.median(different_values)),
                "fraction_of_mismatched_word_pairwise_correlations_at_or_above_same_word_mean": float(np.mean(different_values >= same_mean)),
                "note": "descriptive proportion only; inferential p-values use the within-subject label-permutation null",
            },
            "label_permutation_null": {
                "permutations": N_PERMUTATIONS,
                "mean": float(label_null_overall.mean()),
                "95_percentile_interval": [float(x) for x in np.quantile(label_null_overall, [0.025, 0.975])],
                "p_same_word_exceeded": empirical_upper_p(label_null_overall, same_mean),
                "per_word_p_same_word_exceeded": {
                    word: empirical_upper_p(label_null[:, i], float(same_by_word[i]))
                    for i, word in enumerate(top_words)
                },
            },
            "circular_time_shift_null": {
                "permutations": N_PERMUTATIONS,
                "mean": float(time_null_overall.mean()),
                "95_percentile_interval": [float(x) for x in np.quantile(time_null_overall, [0.025, 0.975])],
                "p_same_word_exceeded": empirical_upper_p(time_null_overall, same_mean),
                "per_word_p_same_word_exceeded": {
                    word: empirical_upper_p(time_null_by_word[:, i], float(same_by_word[i]))
                    for i, word in enumerate(top_words)
                },
            },
        })

    # Equal-participant grand averages for the frequent-word "the" subset and
    # all epochs, shown only by unlabelled contiguous channel-index groups.
    all_epoch_subject_means = np.zeros((n_sub, n_times, n_channels), dtype=np.float32)
    for s, subject in enumerate(subjects):
        rows = np.flatnonzero(tables["subject"] == subject)
        all_epoch_subject_means[s] = np.asarray(cache[rows], dtype=np.float32).mean(axis=0)
    the_index = word_to_ix.get("the")
    if the_index is None:
        raise RuntimeError("The top-five shared word list did not include 'the'.")
    grand_the = averages[:, the_index].mean(axis=0)
    grand_all = all_epoch_subject_means.mean(axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    colors = plt.get_cmap("tab10").colors
    for ax, data, title in ((axes[0], grand_the, "Most frequent word: the"),
                            (axes[1], grand_all, "All word epochs")):
        for g, (start, stop) in enumerate(CHANNEL_GROUPS):
            ax.plot(np.arange(n_times), data[:, start:stop].mean(axis=1), color=colors[g], label=f"Channels {start + 1}–{stop}")
        ax.set_title(title)
        ax.set_xlabel("Sample index (effective timing unverified)")
        ax.set_ylabel("Cached amplitude (per-trial demeaned units)")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Equal-participant grand-average response by channel-index group")
    fig.tight_layout()

    label_p = [r["label_permutation_null"]["p_same_word_exceeded"] for r in group_results]
    time_p = [r["circular_time_shift_null"]["p_same_word_exceeded"] for r in group_results]
    for i, row in enumerate(group_results):
        row["label_permutation_null"]["holm_adjusted_p_across_5_channel_groups"] = holm_adjust(label_p)[i]
        row["circular_time_shift_null"]["holm_adjusted_p_across_5_channel_groups"] = holm_adjust(time_p)[i]
    payload = {
        "control": "C4_erp_correlation_and_nulls",
        "seed": SEED,
        "permutations": N_PERMUTATIONS,
        "top_words_by_all_subject_row_frequency": top_words,
        "word_counts": {word: frequencies[word] for word in top_words},
        "subjects": subjects,
        "trial_counts_per_subject_word": {
            subject: {word: int(trial_counts[subject_to_ix[subject], word_to_ix[word]]) for word in top_words}
            for subject in subjects
        },
        "averaging": "per-subject mean of all cached trial epochs by word; participant pairs equally weighted; same convention as archived Phase 2.5 ERP; no physical time metadata",
        "label_permutation": "independently permute the top-five word-to-average labels within each participant for each permutation",
        "time_shift": "independently circularly shift each participant-word averaged epoch; relative lags evaluated exactly by FFT cross-correlation",
        "p_value": "one-sided empirical upper-tail with +1 correction; p=(1+null>=observed)/(n_perm+1)",
        "channel_groups_caveat": "105 contiguous index groups of 21 channels; no channel names or anatomical labels are present",
        "cross_subject_correlations": group_results,
        "grand_average_plot": "reports_v2/stage1/C4/grand_average.png",
        "runtime_seconds": time.time() - started,
    }
    # Keep the first, invalid diagnostic output intact; the corrected rerun
    # lives in a new directory rather than overwriting it.
    out_dir = ROOT / "reports_v2" / "stage1" / "C4_final"
    out_dir.mkdir(parents=True, exist_ok=False)
    config = {"control": "C4", "seed": SEED, "permutations": N_PERMUTATIONS,
              "word_selection": "five globally most frequent non-empty normalized labels",
              "python": sys.version, "torch": "not used", "device": "CPU/NumPy FFT",
              "run_note": "final rerun after correcting different-word sample count and marking that distribution descriptive; label/time null p-values Holm-adjusted across channel groups"}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    fig.savefig(out_dir / "grand_average.png", dpi=170)
    plt.close(fig)
    print(json.dumps({"top_words": top_words, "groups": group_results, "runtime_seconds": payload["runtime_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
