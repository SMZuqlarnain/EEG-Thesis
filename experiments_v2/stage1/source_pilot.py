"""Guarded inventory/matching scaffold for one user-supplied ZuCo 2.0 MAT file.

This script is intentionally not run as part of Stage 1. After the user places
one source file in data/source_pilot/ and confirms it is ready, inspect its
schema and update the field-specific event/word joins before running.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.signal import correlate, resample

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.data import read_tables  # noqa: E402

OUT = ROOT / "reports_v2" / "stage1"
KEYWORDS = re.compile(r"eeg|frp|fix|word|sentence|sample|rate|srate|freq|channel|onset|offset", re.I)


def walk_mat(value: Any, path: str = "root", seen: set[int] | None = None):
    """Yield (path, ndarray shape, dtype) for scipy-loaded MATLAB objects."""
    if seen is None:
        seen = set()
    if id(value) in seen:
        return
    seen.add(id(value))
    if hasattr(value, "_fieldnames"):
        for field in value._fieldnames:
            yield from walk_mat(getattr(value, field), f"{path}.{field}", seen)
    elif isinstance(value, dict):
        for field, child in value.items():
            if not str(field).startswith("__"):
                yield from walk_mat(child, f"{path}.{field}", seen)
    elif isinstance(value, np.ndarray):
        yield path, list(value.shape), str(value.dtype)
        if value.dtype == object or value.dtype.names:
            if value.dtype.names:
                for field in value.dtype.names:
                    yield from walk_mat(value[field], f"{path}.{field}", seen)
            else:
                for i, child in enumerate(value.flat):
                    yield from walk_mat(child, f"{path}[{i}]", seen)


def inventory_hdf5_mat(path: Path) -> list[dict]:
    rows = []
    def visit(name: str, obj: Any):
        if isinstance(obj, h5py.Dataset):
            rows.append({"field": name, "shape": list(obj.shape), "dtype": str(obj.dtype),
                         "attributes": {str(k): str(v) for k, v in obj.attrs.items()}})
    with h5py.File(path, "r") as f:
        f.visititems(visit)
    return rows


def load_inventory(path: Path) -> list[dict]:
    if h5py.is_hdf5(path):
        return inventory_hdf5_mat(path)
    mat = loadmat(path, squeeze_me=False, struct_as_record=False)
    return [{"field": field, "shape": shape, "dtype": dtype, "attributes": {}}
            for field, shape, dtype in walk_mat(mat)]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def demean_and_resample(epoch: np.ndarray, n_samples: int = 250) -> np.ndarray:
    """Convert time×channels data to cache length and remove channel DC offsets."""
    x = np.asarray(epoch, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("Expected a 2D time×channel fixation epoch")
    if x.shape[0] == 105 and x.shape[1] != 105:
        x = x.T
    if x.shape[1] != 105:
        raise ValueError(f"Expected 105 channels after orientation, got {x.shape}")
    if x.shape[0] != n_samples:
        x = resample(x, n_samples, axis=0)
    return x - x.mean(axis=0, keepdims=True)


def normalized_cross_correlation(a: np.ndarray, b: np.ndarray, max_lag: int = 12) -> tuple[float, int]:
    """Maximum demeaned flattened multichannel correlation over nearby sample lags."""
    aa = demean_and_resample(a)
    bb = demean_and_resample(b)
    best = (-np.inf, 0)
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            x, y = aa[-lag:], bb[:lag]
        elif lag > 0:
            x, y = aa[:-lag], bb[lag:]
        else:
            x, y = aa, bb
        x = x - x.mean(axis=0, keepdims=True)
        y = y - y.mean(axis=0, keepdims=True)
        den = np.linalg.norm(x) * np.linalg.norm(y)
        score = float(np.sum(x * y) / den) if den > 0 else 0.0
        if score > best[0]:
            best = (score, lag)
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "source_pilot")
    parser.add_argument("--subject", required=True, help="Cached HDF5 subject ID corresponding to this source file")
    parser.add_argument("--user-confirmed", action="store_true",
                        help="Required explicit confirmation that the placed source file is ready for inspection.")
    args = parser.parse_args()
    if not args.user_confirmed:
        parser.error("Do not run before the user confirms the source MAT file is in place.")
    files = [args.input] if args.input.is_file() else sorted(args.input.glob("*.mat"))
    if len(files) != 1:
        parser.error(f"Expected exactly one .mat file in {args.input}; found {len(files)}")
    source = files[0]
    inventory = load_inventory(source)
    relevant = [row for row in inventory if KEYWORDS.search(row["field"])]
    tables = read_tables()
    cached_subject_rows = int(np.count_nonzero(tables["subject"] == args.subject))
    # This first pass intentionally reports schema candidates. Event joins and
    # row-to-source correlation matching must be keyed to the inspected fields;
    # never assume source order equals cached row order.
    report = {
        "status": "schema_inventory_only_pending_field_review",
        "source_file_name": source.name,
        "source_file_size_bytes": source.stat().st_size,
        "source_sha256": file_sha256(source),
        "subject_id": args.subject,
        "cached_hdf5_row_count_for_subject": cached_subject_rows,
        "all_matlab_fields": inventory,
        "relevant_field_candidates": relevant,
        "sampling_rate_field_candidates": [x for x in inventory if re.search(r"fs|srate|sampling|rate|freq", x["field"], re.I)],
        "fixation_or_word_field_candidates": [x for x in inventory if re.search(r"fix|word|sentence|onset|offset", x["field"], re.I)],
        "raw_eeg_field_candidates": [x for x in inventory if re.search(r"eeg|frp", x["field"], re.I)],
        "matching_note": "After schema review, map source events to cached (subject, sentence, word_id) keys, extract fixation segments, resample/demean both arrays, then use normalized_cross_correlation. No automatic row-order match is assumed.",
        "python": sys.version,
    }
    out = OUT / "source_pilot_inventory"
    out.mkdir(parents=True, exist_ok=False)
    config = {"input": str(source), "subject_id": args.subject, "requires_user_confirmation": True,
              "analysis_scope": "field inventory only; no epoch matching until schema-specific join is verified"}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out / "metrics.json"), "field_count": len(inventory)}, indent=2))


if __name__ == "__main__":
    main()
