"""Write the E2 metadata record and refuse a named-band training run.

The script checks the HDF5 attributes again. It does not filter trials and
it does not train a model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from e2.pipeline import (  # noqa: E402
    PUBLISHED_ZUCO,
    THIS_FILE,
    SamplingRateError,
    cycles_per_sample_split,
    design_bandpass,
)
from models.paths import H5_PATH, RESULTS_DIR  # noqa: E402


def main() -> None:
    with h5py.File(H5_PATH, "r") as handle:
        file_attrs = {k: _jsonable(v) for k, v in handle.attrs.items()}
        eeg_attrs = {k: _jsonable(v) for k, v in handle["eeg"].attrs.items()}
        shape = list(handle["eeg"].shape)
    if shape != [THIS_FILE["epochs"], THIS_FILE["channels"], THIS_FILE["samples"]]:
        raise RuntimeError(f"Unexpected EEG shape {shape}")

    refused = None
    try:
        design_bandpass(8.0, 13.0, None, None, physiological_name="alpha", names_are_physiological=True)
    except SamplingRateError as exc:
        refused = str(exc)

    descriptive = [record.to_dict() for record in cycles_per_sample_split(shape[-1])]
    report = {
        "experiment": "E2",
        "trained": False,
        "reason": (
            "The sampling rate of zuco_eeg_dataset.h5 is not in the file. "
            "The published ZuCo rate of 500 Hz belongs to a 128-channel recording and to "
            "fixation epochs of 800 samples in the ZuCo 1.0 paper. This array is 105 by 250. "
            "Named frequency bands were not applied and no E2 model was trained."
        ),
        "this_file": {**THIS_FILE, "shape": shape, "file_attributes": file_attrs, "eeg_attributes": eeg_attrs},
        "published_sources": PUBLISHED_ZUCO,
        "named_band_request_refused": refused,
        "descriptive_cycles_per_sample_partition_not_used_for_training": descriptive,
        "same_split_and_vocabulary_when_run": True,
        "test_participants_excluded_from_filter_fitting": "No filter was fit.",
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "E2_frequency_metadata.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["reason"])
    print("wrote", out)


def _jsonable(value):
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    return str(value)


if __name__ == "__main__":
    main()
