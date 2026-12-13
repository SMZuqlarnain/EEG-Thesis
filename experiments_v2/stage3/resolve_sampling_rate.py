"""Read-only audit of duration fields, raw segment lengths, and timing metadata."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from collections import Counter

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments_v2" / "stage2"))
from stage2_lib import deref, matlab_fields, numeric_cell, referenced_array, scalar_cell

SUBJECTS = ("YAC", "YSL", "YTL", "YDR")
OUT = ROOT / "reports_v2" / "stage3"
DURATION_FIELDS = ("FFD", "SFD", "GD", "GPT", "TRT")


def array_stats(values):
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"n": 0}
    q = np.quantile(a, [0.05, 0.5, 0.95])
    return {"n": int(len(a)), "min": float(a.min()), "p05": float(q[0]),
            "median": float(q[1]), "p95": float(q[2]), "max": float(a.max()),
            "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0}


def raw_segment_shapes(h5, dataset, wi):
    outer = referenced_array(h5, dataset, wi)
    if outer is None or not isinstance(outer, h5py.Dataset):
        return []
    shapes = []
    for ref in np.asarray(outer).ravel(order="F"):
        if not ref:
            continue
        obj = deref(h5, ref)
        if isinstance(obj, h5py.Dataset) and obj.dtype != h5py.ref_dtype and obj.ndim == 2:
            shapes.append(tuple(map(int, obj.shape)))
    return shapes


def summarize_file(subject):
    path = ROOT / "data" / "source_pilot" / f"results{subject}_NR.mat"
    durations = {name: [] for name in DURATION_FIELDS}
    ratios = {name: [] for name in DURATION_FIELDS}
    lengths = []
    raw_shape_counts = Counter()
    ratio_pairs = {name: [] for name in DURATION_FIELDS}
    exactly_one = 0
    exactly_one_segment = 0
    multi_or_shape_mismatch = 0
    fixation_event_duration_checks = {"n_comparable": 0, "n_exact_matches": 0, "n_mismatches": 0, "examples": []}
    metadata = {"root_keys": [], "root_attributes": {}, "sentence_fields": [],
                "word_fields": [], "sentence_fixation_fields": [], "timing_named_fields": [], "sample_metadata_attributes": [],
                "example_fixPositions": None, "example_rawET_shape": None,
                "example_sentence_wordbounds_shape": None}

    with h5py.File(path, "r") as h5:
        sd = h5["sentenceData"]
        metadata["root_keys"] = list(h5.keys())
        metadata["root_attributes"] = {str(k): str(v) for k, v in h5.attrs.items()}
        metadata["sentence_fields"] = matlab_fields(sd)
        if "allFixations" in sd:
            af = referenced_array(h5, sd["allFixations"], 0)
            if isinstance(af, h5py.Group):
                metadata["sentence_fixation_fields"] = matlab_fields(af)
        firstwg = deref(h5, sd["word"][0, 0])
        metadata["word_fields"] = matlab_fields(firstwg)
        all_fields = metadata["sentence_fields"] + metadata["word_fields"] + metadata["sentence_fixation_fields"]
        field_pattern = re.compile(r"sample.?rate|sampling|sfreq|time.?vector|timestamp|eeg.?start|eeg.?end|event.?time|onset|offset|(^|_)fs($|_)", re.I)
        metadata["timing_named_fields"] = sorted({name for name in all_fields if field_pattern.search(name)})
        for objname, obj in (("root", h5), ("sentenceData", sd), ("first_word", firstwg)):
            for key, val in obj.attrs.items():
                if re.search(r"sample.?rate|sampling|sfreq|time.?vector|timestamp|\bfs\b|unit|filter", str(key), re.I):
                    metadata["sample_metadata_attributes"].append({"object": objname, "key": str(key), "value": str(val)})
        n_sent = int(sd["content"].shape[0])
        for si in range(n_sent):
            wg = deref(h5, sd["word"][si, 0])
            if not isinstance(wg, h5py.Group):
                continue
            af = referenced_array(h5, sd["allFixations"], si) if "allFixations" in sd else None
            event_durations = np.asarray(af["duration"], dtype=np.float64).reshape(-1) if isinstance(af, h5py.Group) and "duration" in af else np.empty(0)
            n_words = int(wg["content"].shape[0])
            if si == 0:
                for fname in ("fixPositions", "rawET"):
                    if fname in wg and n_words:
                        obj = referenced_array(h5, wg[fname], 0)
                        if isinstance(obj, h5py.Dataset):
                            metadata[f"example_{fname}_shape"] = list(obj.shape)
                if "wordbounds" in sd:
                    obj = referenced_array(h5, sd["wordbounds"], 0)
                    if isinstance(obj, h5py.Dataset):
                        metadata["example_sentence_wordbounds_shape"] = list(obj.shape)
            for wi in range(n_words):
                nf = scalar_cell(h5, wg["nFixations"], wi, 0.0) if "nFixations" in wg else 0.0
                if not np.isfinite(nf) or int(round(nf)) != 1:
                    continue
                exactly_one += 1
                pos = numeric_cell(h5, wg["fixPositions"], wi) if "fixPositions" in wg else None
                ffd_value = scalar_cell(h5, wg["FFD"], wi, np.nan) if "FFD" in wg else np.nan
                if pos is not None and np.isfinite(ffd_value) and pos.size == 1:
                    pos_value = float(pos.reshape(-1)[0])
                    # In the inspected MAT records fixPositions is zero-based.
                    idx = int(round(pos_value))
                    if abs(pos_value - idx) < 1e-8 and 0 <= idx < len(event_durations):
                        fixation_event_duration_checks["n_comparable"] += 1
                        if np.isclose(event_durations[idx], ffd_value, rtol=0, atol=1e-8):
                            fixation_event_duration_checks["n_exact_matches"] += 1
                        else:
                            fixation_event_duration_checks["n_mismatches"] += 1
                            if len(fixation_event_duration_checks["examples"]) < 10:
                                fixation_event_duration_checks["examples"].append({"sentence_id": si, "word_id": wi,
                                    "fixPosition_zero_based": idx, "FFD": float(ffd_value),
                                    "allFixations_duration": float(event_durations[idx])})
                shapes = raw_segment_shapes(h5, wg["rawEEG"], wi) if "rawEEG" in wg else []
                for shape in shapes:
                    raw_shape_counts[str(shape)] += 1
                if len(shapes) != 1:
                    multi_or_shape_mismatch += 1
                    continue
                if shapes[0][1] != 105:
                    multi_or_shape_mismatch += 1
                    continue
                # Confirm the source array has the 105-electrode axis; sample count is axis 0.
                n_samples = shapes[0][0]
                exactly_one_segment += 1
                lengths.append(n_samples)
                for name in DURATION_FIELDS:
                    value = scalar_cell(h5, wg[name], wi, np.nan) if name in wg else np.nan
                    if np.isfinite(value) and value > 0:
                        durations[name].append(value)
                        ratio_pairs[name].append((n_samples, value))
                        ratios[name].append(n_samples / value)

    by_duration = {}
    for name in DURATION_FIELDS:
        pairs = np.asarray(ratio_pairs[name], dtype=np.float64).reshape(-1, 2)
        by_duration[name] = {
            "raw_duration_units_distribution": array_stats(durations[name]),
            "segment_samples_per_stored_unit": array_stats(ratios[name]),
            "duration_segment_length_regression": None,
        }
        if len(pairs) >= 2:
            x, y = pairs[:, 1], pairs[:, 0]
            slope, intercept = np.polyfit(x, y, 1)
            pred = slope * x + intercept
            ss_tot = float(np.sum((y - y.mean()) ** 2))
            by_duration[name]["duration_segment_length_regression"] = {
                "slope_samples_per_unit": float(slope), "intercept_samples": float(intercept),
                "r2": float(1 - np.sum((y - pred) ** 2) / ss_tot) if ss_tot > 0 else None,
            }
    return {
        "subject": subject, "file": str(path.relative_to(ROOT)), "n_sentences": n_sent,
        "exactly_one_fixation_words": exactly_one,
        "exactly_one_raw_segment_words": exactly_one_segment,
        "excluded_one_fixation_words_segment_count_not_one": multi_or_shape_mismatch,
        "rawEEG_shape_counts_for_exactly_one_fixation_words": dict(raw_shape_counts),
        "segment_length_samples_distribution": array_stats(lengths),
        "duration_fields_on_exactly_one_fixation_words": by_duration,
        "one_fixation_FFD_vs_allFixations_duration_at_fixPositions": fixation_event_duration_checks,
        "metadata_search": metadata,
        "pairing_rule": "nFixations exactly 1 and exactly one rawEEG segment; pair that segment's sample-axis length with each available positive scalar fixation-duration field for the same word key",
        "caveat": "A ratio of samples per stored duration unit cannot identify physical sampling rate until the duration unit is known.",
    }


def main():
    result = {
        "seed": 20261213,
        "subjects": {s: summarize_file(s) for s in SUBJECTS},
        "interpretation_hypotheses": [
            {"hypothesis": "duration values are milliseconds and EEG samples were resampled to approximately 1 kHz",
             "evidence_for": "segment sample count tracks stored duration with approximately 1 sample per numeric unit",
             "evidence_against": "published source describes 500 Hz acquisition; no explicit resampling metadata was located"},
            {"hypothesis": "duration values are eye-tracker ticks of 2 ms each while EEG remains at 500 Hz",
             "evidence_for": "approximately 1 sample per stored tick is compatible with one EEG sample per 2 ms tick; values can be compared with human fixation duration only after this unit conversion",
             "evidence_against": "the MAT files do not explicitly document the duration unit or synchronization rule"},
            {"hypothesis": "segment boundary convention contributes the extra sample",
             "evidence_for": "Stage 2 found a near one-sample intercept when regressing segment length on FFD",
             "evidence_against": "a boundary convention explains +1 sample but does not distinguish 500 from 1000 Hz"},
        ],
        "conclusion": "Sampling rate remains unresolved unless an explicit in-file or authoritative preprocessing timing source agrees with the duration-unit interpretation.",
    }
    (OUT / "sampling_rate_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({s: {k: v["raw_duration_units_distribution"] for k, v in d["duration_fields_on_exactly_one_fixation_words"].items()} for s, d in result["subjects"].items()}, indent=2))


if __name__ == "__main__":
    main()
