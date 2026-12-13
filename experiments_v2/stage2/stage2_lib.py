"""Shared read-only ZuCo v7.3 MAT/cache utilities for Stage 2 scripts."""
from __future__ import annotations

import re
import string
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / "data/source_pilot"
CACHE_PATH = ROOT / "data/zuco_eeg_dataset.h5"
SENTENCE_SEED = 20261211


def norm_word(value) -> str:
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        value = bytes(value).decode("utf-8", errors="replace")
    return str(value).strip().lower().replace("’", "'").replace("‘", "'").strip(string.punctuation + '"`')


def matlab_fields(obj) -> list[str]:
    raw = obj.attrs.get("MATLAB_fields")
    if raw is None:
        return []
    out = []
    for row in raw:
        if isinstance(row, (bytes, np.bytes_)):
            out.append(bytes(row).decode(errors="replace").rstrip("\x00"))
        else:
            out.append(b"".join(np.asarray(row).astype("S").tolist()).decode(errors="replace").rstrip("\x00"))
    return out


def deref(h5: h5py.File, ref):
    return h5[ref] if ref else None


def refs(dataset) -> list:
    return list(np.asarray(dataset).ravel(order="F"))


def matlab_text(h5: h5py.File, ref) -> str:
    obj = deref(h5, ref)
    if obj is None:
        return ""
    arr = np.asarray(obj)
    if arr.dtype.kind in "ui":
        return "".join(chr(int(c)) for c in arr.ravel(order="F") if int(c) != 0)
    if arr.dtype.kind in "SU":
        return "".join(x.decode(errors="replace") if isinstance(x, bytes) else str(x) for x in arr.ravel()).rstrip("\x00")
    return str(arr.squeeze())


def referenced_array(h5: h5py.File, dataset, j: int):
    rr = refs(dataset)
    if j >= len(rr) or not rr[j]:
        return None
    return deref(h5, rr[j])


def scalar_cell(h5: h5py.File, dataset, j: int, default=np.nan) -> float:
    obj = referenced_array(h5, dataset, j)
    if obj is None:
        return default
    try:
        x = np.asarray(obj).squeeze()
        return float(x) if np.ndim(x) == 0 else default
    except (TypeError, ValueError):
        return default


def numeric_cell(h5: h5py.File, dataset, j: int) -> np.ndarray | None:
    obj = referenced_array(h5, dataset, j)
    if obj is None or not isinstance(obj, h5py.Dataset) or obj.dtype == h5py.ref_dtype:
        return None
    # MATLAB v7.3 represents an empty array as a small uint64 shape vector
    # plus the MATLAB_empty attribute; that vector is metadata, not data.
    if "MATLAB_empty" in obj.attrs:
        return None
    return np.asarray(obj)


def raw_segments(h5: h5py.File, dataset, j: int, values: bool = True) -> list[np.ndarray]:
    outer = referenced_array(h5, dataset, j)
    if outer is None or not isinstance(outer, h5py.Dataset):
        return []
    out = []
    for ref in refs(outer):
        if not ref:
            continue
        obj = deref(h5, ref)
        if not isinstance(obj, h5py.Dataset) or obj.dtype == h5py.ref_dtype or obj.ndim != 2:
            continue
        if values:
            out.append(np.asarray(obj, dtype=np.float32))
        else:
            out.append(np.empty(obj.shape, dtype=np.float32))
    return out


def load_source(path: Path, read_raw: bool = True, read_bands: bool = True):
    """Load one v7.3 subject's word records. Raw arrays are samples x channels."""
    subject = path.stem.replace("results", "").replace("_NR", "")
    words: dict[tuple[int, int], dict] = {}
    band_shapes: dict[str, dict] = {}
    with h5py.File(path, "r") as h5:
        sd = h5["sentenceData"]
        n_sent = sd["content"].shape[0]
        word_group0 = deref(h5, sd["word"][0, 0])
        word_fields = matlab_fields(word_group0)
        band_names = [name for name in word_fields if re.fullmatch(r"(?:FFD|SFD|TRT|GD|GPT)_(?:t1|t2|a1|a2|b1|b2|g1|g2)(?:_diff)?", name)]
        top_fields = matlab_fields(sd)
        time_fields = [name for name in top_fields + word_fields if re.search(r"sample.?rate|sampling|\bsfreq\b|time.?vector|timestamp|\bfs\b", name, re.I)]
        metadata_hits = []
        for objname, obj in [("root", h5), ("sentenceData", sd), ("word", word_group0)]:
            for attr, val in obj.attrs.items():
                if re.search(r"sample.?rate|sampling|\bsfreq\b|time.?vector|timestamp|\bfs\b|unit|filter", str(attr), re.I):
                    metadata_hits.append({"object": objname, "attribute": str(attr), "value": str(val)})
        for sid in range(n_sent):
            if sid % 50 == 0:
                print(f"{subject}: reading sentence {sid}/{n_sent}", flush=True)
            wg = deref(h5, sd["word"][sid, 0])
            if not isinstance(wg, h5py.Group):
                continue
            n_words = wg["content"].shape[0]
            for wi in range(n_words):
                text = matlab_text(h5, wg["content"][wi, 0])
                nfix = scalar_cell(h5, wg["nFixations"], wi, 0.0)
                rec = {"sentence_id": sid, "word_id": wi, "word": text, "norm": norm_word(text),
                       "nFixations": nfix, "fixPositions": numeric_cell(h5, wg["fixPositions"], wi),
                       "measures": {}, "raw_segments": [], "band_features": {}}
                for name in ("FFD", "SFD", "GD", "GPT", "TRT"):
                    rec["measures"][name] = scalar_cell(h5, wg[name], wi, np.nan) if name in wg else np.nan
                if "rawEEG" in wg:
                    rec["raw_segments"] = raw_segments(h5, wg["rawEEG"], wi, values=read_raw)
                    if rec["raw_segments"]:
                        # These arrays are converted to float32 in memory; retain original on-disk dtype.
                        rr=refs(referenced_array(h5,wg["rawEEG"],wi))
                        ref=next((x for x in rr if x),None)
                        if ref:
                            first=deref(h5,ref)
                            rec["rawEEG_source_dtype"]=str(first.dtype) if isinstance(first,h5py.Dataset) else None
                if read_bands:
                    for name in band_names:
                        # MATLAB files can expose a field in the struct field
                        # list while a particular sentence's group omits its
                        # backing dataset. Preserve that as missing data.
                        arr = numeric_cell(h5, wg[name], wi) if name in wg else None
                        if arr is not None:
                            rec["band_features"][name] = arr.reshape(-1)
                            if name not in band_shapes:
                                band_shapes[name] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
                        else:
                            rec["band_features"][name] = None
                words[(sid, wi)] = rec
        root_keys = list(h5.keys())
    inv = {"subject": subject, "root_keys": root_keys, "top_level_fields": top_fields,
           "word_level_fields": word_fields, "band_feature_fields": band_names, "n_sentences": n_sent,
           "n_source_words": len(words), "explicit_time_fields_named": time_fields,
           "metadata_hits": metadata_hits, "band_field_first_nonmissing_shape_dtype": band_shapes}
    return subject, words, inv


def load_cache_subject(subject: str, read_eeg: bool = True):
    with h5py.File(CACHE_PATH, "r") as h5:
        all_subs = np.asarray([x.decode(errors="replace") if isinstance(x, bytes) else str(x) for x in h5["subject"][:]])
        idx = np.flatnonzero(np.char.strip(all_subs.astype(str)) == subject)
        eeg_block = np.asarray(h5["eeg"][int(idx[0]):int(idx[-1])+1], dtype=np.float32) if read_eeg and len(idx) else None
        records = []
        for offset, i in enumerate(idx):
            w = h5["word"][i]
            if isinstance(w, bytes): w = w.decode(errors="replace")
            records.append({"row": int(i), "sentence_id": int(h5["sentence_id"][i]), "word_id": int(h5["word_id"][i]),
                            "word": str(w), "norm": norm_word(w), "eeg": eeg_block[offset] if eeg_block is not None else None})
    return records


def sentence_partitions(sentence_ids):
    unique = np.asarray(sorted(set(map(int, sentence_ids))), dtype=np.int64)
    rng = np.random.default_rng(SENTENCE_SEED)
    shuffled = rng.permutation(unique)
    n_train = int(round(.70 * len(shuffled)))
    n_val = int(round(.15 * len(shuffled)))
    return {"train": sorted(map(int, shuffled[:n_train])),
            "validation": sorted(map(int, shuffled[n_train:n_train+n_val])),
            "test": sorted(map(int, shuffled[n_train+n_val:]))}


def crop_pad(samples_channels: np.ndarray, n_times: int = 250) -> np.ndarray:
    a = np.asarray(samples_channels, dtype=np.float32).T
    out = np.zeros((a.shape[0], n_times), dtype=np.float32)
    n = min(n_times, a.shape[1])
    out[:, :n] = a[:, :n]
    return out


def mean_channel_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return float("nan")
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    sa = a.std(axis=1); sb = b.std(axis=1)
    valid = (sa > 1e-8) & (sb > 1e-8)
    if not valid.any(): return float("nan")
    aa = a[valid] / sa[valid, None]
    bb = b[valid] / sb[valid, None]
    return float(np.clip(np.mean(np.sum(aa * bb, axis=1) / a.shape[1]), -1, 1))
