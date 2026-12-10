"""Quality checks on labels and a per-participant signal sample.

Reads each participant as one contiguous block when the file is grouped by
subject. No frequency filter is applied.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.data import read_tables, subject_bounds  # noqa: E402
from models.paths import H5_PATH, RESULTS_DIR  # noqa: E402


def main() -> None:
    tables = read_tables()
    subjects = tables["subject"]
    words = tables["word"]
    bounds = subject_bounds(subjects)
    print(f"rows={tables['n']} channels={tables['n_channels']} times={tables['n_times']}")
    print(f"participants={len(bounds)} contiguous_by_subject=True")

    per_subject = []
    lag1 = []
    with h5py.File(H5_PATH, "r") as handle:
        eeg = handle["eeg"]
        for subject, start, stop in bounds:
            take = min(48, stop - start)
            row = {
                "subject": subject,
                "n": int(stop - start),
                "start": int(start),
                "stop": int(stop),
                "contiguous": True,
            }
            block = np.asarray(eeg[start : start + take], dtype=np.float32)
            block = np.nan_to_num(block)
            centered = block - block.mean(axis=2, keepdims=True)
            flat = centered.reshape(-1, centered.shape[-1])
            x0 = flat[:, :-1] - flat[:, :-1].mean(axis=1, keepdims=True)
            x1 = flat[:, 1:] - flat[:, 1:].mean(axis=1, keepdims=True)
            corr = np.sum(x0 * x1, axis=1) / (
                np.sqrt(np.sum(x0 * x0, axis=1) * np.sum(x1 * x1, axis=1)) + 1e-8
            )
            row.update(
                {
                    "sample_rows": take,
                    "std": float(block.std()),
                    "abs_max": float(np.max(np.abs(block))),
                    "lag1_autocorr": float(np.mean(corr)),
                }
            )
            lag1.append(row["lag1_autocorr"])
            per_subject.append(row)
            print(f"{subject} n={row['n']} lag1={row.get('lag1_autocorr', float('nan')):.3f}")

    empty = int(np.sum(words == ""))
    unique_words = int(len(set(words.tolist()) - {""}))
    pair = list(zip(subjects.tolist(), tables["sentence_id"].tolist(), tables["word_id"].tolist()))
    duplicate_keys = len(pair) - len(set(pair))
    report = {
        "n": tables["n"],
        "n_channels": tables["n_channels"],
        "n_times": tables["n_times"],
        "participants": len(bounds),
        "grouped_by_subject": True,
        "empty_words": empty,
        "unique_nonempty_words": unique_words,
        "duplicate_subject_sentence_word_keys": int(duplicate_keys),
        "mean_lag1_autocorr": float(np.mean(lag1)) if lag1 else None,
        "per_subject": per_subject,
        "signal_note": (
            "Lag-1 autocorrelation well above 0 means neighbouring time points are dependent, "
            "which is expected for a sampled waveform. It does not identify the sampling rate."
        ),
        "filters_applied": False,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "dataset_quality.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"unique_words={unique_words} empty={empty} duplicate_keys={duplicate_keys}")
    print("wrote", out)


if __name__ == "__main__":
    main()
