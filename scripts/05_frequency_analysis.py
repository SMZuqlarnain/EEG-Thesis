"""Spectral description in cycles per sample.

This is a diagnostic, not a band-power experiment. Bins are not labelled
theta, alpha, beta, or gamma, and the epochs are not filtered.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.data import read_tables, subject_bounds  # noqa: E402
from models.paths import H5_PATH, RESULTS_DIR  # noqa: E402


def main() -> None:
    tables = read_tables()
    subjects = tables["subject"]
    n_times = tables["n_times"]
    freqs = np.fft.rfftfreq(n_times, d=1.0)
    accumulator = np.zeros(len(freqs), dtype=np.float64)
    counted = 0
    per_subject = {}
    with h5py.File(H5_PATH, "r") as handle:
        eeg = handle["eeg"]
        for subject, start, stop in subject_bounds(subjects):
            take_stop = min(stop, start + 64)
            block = np.asarray(eeg[start:take_stop], dtype=np.float32)
            block = np.nan_to_num(block)
            block -= block.mean(axis=2, keepdims=True)
            power = np.abs(np.fft.rfft(block, axis=2)) ** 2
            mean_power = power.mean(axis=(0, 1))
            n_rows = int(block.shape[0])
            accumulator += mean_power * n_rows
            counted += n_rows
            per_subject[subject] = mean_power
            print(f"{subject} spectrum rows={n_rows}")

    mean_power = accumulator / max(counted, 1)
    mean_power = mean_power / (mean_power.sum() + 1e-12)
    # Compare subjects on the shape of the normalised spectrum.
    matrix = []
    names = sorted(per_subject)
    for name in names:
        curve = per_subject[name]
        curve = curve / (curve.sum() + 1e-12)
        matrix.append(curve)
    matrix = np.stack(matrix)
    corr = np.corrcoef(np.log(matrix + 1e-12))
    off = corr[~np.eye(len(names), dtype=bool)]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    figure_path = RESULTS_DIR / "spectrum_cycles_per_sample.png"
    plt.figure(figsize=(7, 4))
    plt.plot(freqs[1:], mean_power[1:])
    plt.xlabel("Frequency (cycles per sample)")
    plt.ylabel("Normalised power")
    plt.title("Mean EEG spectrum; Hertz scale withheld")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(figure_path, dpi=140)
    plt.close()

    report = {
        "sampling_rate_hz": None,
        "axis": "cycles_per_sample",
        "filters_applied": False,
        "named_bands_used": False,
        "rows_per_subject": 64,
        "frequencies_cycles_per_sample": freqs.tolist(),
        "normalised_mean_power": mean_power.tolist(),
        "lowest_quarter_bin_energy": float(mean_power[: max(1, len(mean_power) // 4)].sum()),
        "between_subject_log_spectrum_correlation_mean": float(off.mean()),
        "between_subject_log_spectrum_correlation_min": float(off.min()),
        "interpretation": (
            "Power is reported against cycles per sample because the sampling rate is unknown. "
            "A non-flat spectrum shows temporal structure. It is not evidence for a named oscillation. "
            "Between-subject correlation describes spectral shape similarity only."
        ),
        "figure": str(figure_path),
    }
    out = RESULTS_DIR / "frequency_diagnostic.json"
    out.write_text(json.dumps(report), encoding="utf-8")
    print(f"lowest-quarter energy={report['lowest_quarter_bin_energy']:.3f}")
    print(f"between-subject spectral correlation mean={off.mean():.3f}")
    print("wrote", out)


if __name__ == "__main__":
    main()
