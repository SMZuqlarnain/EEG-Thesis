"""Inspect ZuCo HDF5 contents without filtering or training.

The file stores 250 time points per word epoch. It does not store a sampling
rate, a resampling flag, or a filter description. This script records that
gap and does not interpret the axis as Hertz.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.paths import H5_PATH, RESULTS_DIR  # noqa: E402


def main() -> None:
    if not H5_PATH.exists():
        raise FileNotFoundError(H5_PATH)
    with h5py.File(H5_PATH, "r") as handle:
        print("path:", H5_PATH)
        print("file_attributes:", dict(handle.attrs))
        print("keys:", list(handle.keys()))
        datasets = {}
        for key in handle.keys():
            dataset = handle[key]
            info = {
                "shape": list(dataset.shape),
                "dtype": str(dataset.dtype),
                "chunks": list(dataset.chunks) if dataset.chunks else None,
                "compression": dataset.compression,
                "attributes": {k: _jsonable(v) for k, v in dataset.attrs.items()},
            }
            datasets[key] = info
            print(f"{key}: shape={dataset.shape} dtype={dataset.dtype} attrs={dict(dataset.attrs)}")

        eeg = handle["eeg"]
        block = np.asarray(eeg[:512], dtype=np.float32)
        finite = float(np.isfinite(block).mean())
        demeaned = block - block.mean(axis=2, keepdims=True)
        spectrum = np.abs(np.fft.rfft(demeaned, axis=2)).mean(axis=(0, 1))
        spectrum = spectrum / (spectrum.sum() + 1e-8)

    report = {
        "path": str(H5_PATH),
        "datasets": datasets,
        "sampling_rate_hz": None,
        "resampled": None,
        "prior_frequency_filter": None,
        "uniform_time_grid": "not verifiable from this file; no time stamps are stored",
        "raw_or_preprocessed": "unknown; values are finite and order-1, which is compatible with scaled or preprocessed EEG",
        "sample_block": {
            "rows": 512,
            "finite_fraction": finite,
            "min": float(block.min()),
            "max": float(block.max()),
            "mean": float(block.mean()),
            "std": float(block.std()),
            "spectral_energy_lowest_quarter_of_bins": float(spectrum[: max(1, len(spectrum) // 4)].sum()),
        },
        "decision": "Do not apply theta, alpha, beta, or gamma filters until sampling rate and preprocessing are verified.",
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "dataset_inspection.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("sampling_rate_hz: unknown")
    print("decision:", report["decision"])
    print("wrote", out)


def _jsonable(value):
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


if __name__ == "__main__":
    main()
