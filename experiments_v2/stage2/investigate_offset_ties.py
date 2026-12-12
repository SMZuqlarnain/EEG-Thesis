"""Explain rows whose offset argmax tied at k=-1 and k=0."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from stage2_lib import (ROOT, SOURCE_DIR, CACHE_PATH, crop_pad, deref,
                        load_cache_subject, matlab_text, raw_segments)


def main():
    out = ROOT / "reports_v2/stage2/offset_tie_diagnostics.json"
    reports = {}
    with h5py.File(CACHE_PATH, "r") as h5:
        for subject in ("YSL", "YTL"):
            saved = json.loads((ROOT / f"reports_v2/stage2/subjects/{subject}/metrics.json").read_text())
            ties = [r for r in saved["crossmatch"]["best_offset_details"] if r["best_offset"] == -1]
            cache = load_cache_subject(subject, read_eeg=True)
            cache_by_key = {(r["sentence_id"], r["word_id"]): r for r in cache}
            source = SOURCE_DIR / f"results{subject}_NR.mat"
            details = []
            with h5py.File(source, "r") as mat:
                sd = mat["sentenceData"]
                for tie in ties:
                    sid, wid = int(tie["sentence_id"]), int(tie["word_id"])
                    wg = deref(mat, sd["word"][sid, 0])
                    prev_wid = wid - 1
                    curr_text = matlab_text(mat, wg["content"][wid, 0])
                    prev_text = matlab_text(mat, wg["content"][prev_wid, 0]) if prev_wid >= 0 else None
                    curr_segments = raw_segments(mat, wg["rawEEG"], wid, values=True)
                    prev_segments = raw_segments(mat, wg["rawEEG"], prev_wid, values=True) if prev_wid >= 0 else []
                    cached = cache_by_key[(sid, wid)]["eeg"]
                    curr_matches = [i for i, seg in enumerate(curr_segments)
                                    if np.array_equal(crop_pad(seg), cached)]
                    prev_matches = [i for i, seg in enumerate(prev_segments)
                                    if np.array_equal(crop_pad(seg), cached)]
                    curr_corrs = []
                    for seg in curr_segments:
                        y = crop_pad(seg); y = y - y.mean(axis=1, keepdims=True)
                        x = cached - cached.mean(axis=1, keepdims=True)
                        sx, sy = x.std(axis=1), y.std(axis=1)
                        valid = (sx > 1e-8) & (sy > 1e-8)
                        curr_corrs.append(float(np.mean(np.sum((x[valid] / sx[valid, None]) *
                            (y[valid] / sy[valid, None]), axis=1) / x.shape[1])) if valid.any() else None)
                    prev_corrs = []
                    for seg in prev_segments:
                        x = cached - cached.mean(axis=1, keepdims=True)
                        y = crop_pad(seg); y = y - y.mean(axis=1, keepdims=True)
                        sx, sy = x.std(axis=1), y.std(axis=1)
                        valid = (sx > 1e-8) & (sy > 1e-8)
                        prev_corrs.append(float(np.mean(np.sum((x[valid] / sx[valid, None]) *
                            (y[valid] / sy[valid, None]), axis=1) / x.shape[1])) if valid.any() else None)
                    def summarize(segs):
                        return [{"shape_samples_channels": list(a.shape),
                                 "all_zero": bool(np.all(a == 0)),
                                 "constant_channel_count": int(np.sum(np.std(a, axis=0) <= 1e-8))}
                                for a in segs]
                    details.append({
                        "sentence_id": sid, "word_id": wid, "previous_word": prev_text,
                        "current_word": curr_text, "offset_r": tie["offset_r"],
                        "current_word_segments": summarize(curr_segments),
                        "previous_word_segments": summarize(prev_segments),
                        "cache_exact_match_segment_indices_current": curr_matches,
                        "cache_exact_match_segment_indices_previous": prev_matches,
                        "cache_to_current_segment_correlations": curr_corrs,
                        "cache_to_previous_segment_correlations": prev_corrs,
                    })
            reports[subject] = details
    out.write_text(json.dumps({"seed": 20261211, "subjects": reports}, indent=2), encoding="utf-8")
    print(out)
    for s, rows in reports.items():
        for r in rows:
            print(s, json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
