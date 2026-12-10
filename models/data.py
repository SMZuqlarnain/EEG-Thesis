"""HDF5 loading, cache, vocabulary, and semantic prototypes."""

from __future__ import annotations

import json
import time
from collections import Counter

import h5py
import numpy as np
import torch

from models.paths import (
    CACHE_META_PATH,
    CACHE_PATH,
    H5_PATH,
    SEMANTIC_PATH,
    SPLIT_PATH,
    VOCAB_PATH,
    normalize_word,
    resolve_vec_path,
)

MIN_TRAIN_COUNT = 20


def decode_array(values) -> np.ndarray:
    out = []
    for value in values:
        if isinstance(value, (bytes, bytearray, np.bytes_)):
            value = value.decode("utf-8", errors="replace")
        out.append(str(value))
    return np.asarray(out, dtype=object)


def subject_bounds(subjects: np.ndarray) -> list[tuple[str, int, int]]:
    if len(subjects) == 0:
        return []
    change = np.flatnonzero(subjects[1:] != subjects[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(subjects)]))
    bounds = []
    seen = set()
    for start, end in zip(starts, ends):
        name = str(subjects[int(start)])
        if name in seen:
            raise RuntimeError(f"Subject {name} is not stored as one contiguous block.")
        seen.add(name)
        bounds.append((name, int(start), int(end)))
    return bounds


def read_tables(path=H5_PATH) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as handle:
        subjects = np.asarray([str(x).strip() for x in decode_array(handle["subject"][:])])
        words = np.asarray([normalize_word(x) for x in decode_array(handle["word"][:])], dtype=object)
        sentence_id = np.asarray(handle["sentence_id"][:], dtype=np.int32)
        word_id = np.asarray(handle["word_id"][:], dtype=np.int32)
        n, n_channels, n_times = handle["eeg"].shape
    return {
        "subject": subjects,
        "word": words,
        "sentence_id": sentence_id,
        "word_id": word_id,
        "n": int(n),
        "n_channels": int(n_channels),
        "n_times": int(n_times),
    }


def load_split() -> dict:
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Missing {SPLIT_PATH}. Run scripts/03_subject_split.py before training."
        )
    return json.loads(SPLIT_PATH.read_text(encoding="utf-8"))


def indices_for(subjects: np.ndarray, wanted: list[str], words: np.ndarray) -> np.ndarray:
    mask = np.isin(subjects, wanted) & np.array([bool(w) for w in words])
    return np.flatnonzero(mask)


def ensure_eeg_cache(path=H5_PATH) -> dict:
    with h5py.File(path, "r") as handle:
        n, n_channels, n_times = handle["eeg"].shape
    meta = {
        "n": int(n),
        "n_channels": int(n_channels),
        "n_times": int(n_times),
        "layout": "trial,time,channel",
        "dtype": "float16",
        "processing": "per-trial per-channel time demean; no frequency filter",
    }
    expected = int(n) * int(n_times) * int(n_channels) * 2
    if CACHE_PATH.exists() and CACHE_META_PATH.exists() and CACHE_PATH.stat().st_size == expected:
        saved = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
        if saved == meta:
            print(f"Using EEG cache: {CACHE_PATH}")
            return meta

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cache = np.memmap(CACHE_PATH, dtype=np.float16, mode="w+", shape=(n, n_times, n_channels))
    started = time.time()
    with h5py.File(path, "r") as handle:
        source = handle["eeg"]
        block = 1024
        for start in range(0, n, block):
            stop = min(n, start + block)
            raw = np.asarray(source[start:stop], dtype=np.float32)
            raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
            raw -= raw.mean(axis=2, keepdims=True)
            cache[start:stop] = np.transpose(raw, (0, 2, 1))
            if start % 8192 == 0:
                print(f"Caching rows {stop:,}/{n:,}", flush=True)
    cache.flush()
    del cache
    CACHE_META_PATH.write_text(json.dumps(meta), encoding="utf-8")
    print(f"Cache written in {time.time() - started:.1f}s")
    return meta


def materialize(indices: np.ndarray, scale: float | None = None) -> tuple[torch.Tensor, float]:
    meta = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
    cache = np.memmap(
        CACHE_PATH,
        dtype=np.float16,
        mode="r",
        shape=(meta["n"], meta["n_times"], meta["n_channels"]),
    )
    values = np.asarray(cache[np.asarray(indices, dtype=np.int64)], dtype=np.float32)
    del cache
    # Each trial and channel is scaled by its own time-axis standard deviation.
    # The statistic comes from that trial alone, so validation and test participants
    # do not contribute to training normalisation.
    values = values / np.maximum(values.std(axis=1, keepdims=True), 1e-3)
    values = np.clip(values, -8.0, 8.0)
    return torch.from_numpy(values), 1.0


def build_vocabulary(tables: dict, split: dict) -> dict:
    if VOCAB_PATH.exists() and SEMANTIC_PATH.exists():
        saved = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
        if (
            saved.get("train") == list(split["train"])
            and saved.get("min_train_count") == MIN_TRAIN_COUNT
            and saved.get("vocabulary")
        ):
            print(f"Using saved vocabulary ({len(saved['vocabulary'])} words).")
            return saved
    train_idx = indices_for(tables["subject"], split["train"], tables["word"])
    counts = Counter(tables["word"][train_idx].tolist())
    eligible = sorted(word for word, count in counts.items() if count >= MIN_TRAIN_COUNT)
    prototypes, kept, missing = load_prototypes(eligible)
    kept_set = set(kept)
    payload = {
        "min_train_count": MIN_TRAIN_COUNT,
        "eligible_before_vectors": len(eligible),
        "vocabulary": kept,
        "missing_vectors": missing[:40],
        "n_missing_vectors": len(missing),
        "embedding_dim": int(prototypes.shape[1]),
        "train": list(split["train"]),
        "train_counts": {word: int(counts[word]) for word in kept},
    }
    VOCAB_PATH.parent.mkdir(parents=True, exist_ok=True)
    VOCAB_PATH.write_text(json.dumps(payload), encoding="utf-8")
    np.savez_compressed(SEMANTIC_PATH, words=np.asarray(kept, dtype=object), vectors=prototypes)
    print(
        f"Vocabulary: {len(kept)} words with vectors "
        f"({len(missing)} eligible words had no vector; min count {MIN_TRAIN_COUNT})."
    )
    return payload


def load_prototypes(words: list[str]) -> tuple[np.ndarray, list[str], list[str]]:
    """Stream the fastText text file once and keep only the requested words."""
    needed = set(words)
    found: dict[str, np.ndarray] = {}
    vec_path = resolve_vec_path()
    print(f"Reading word vectors from {vec_path}", flush=True)
    expected = None
    with vec_path.open("r", encoding="utf-8", errors="ignore") as handle:
        first = handle.readline().strip().split()
        if not (len(first) == 2 and all(part.isdigit() for part in first)):
            handle.seek(0)
        for line in handle:
            split_at = line.find(" ")
            if split_at <= 0:
                continue
            token = line[:split_at]
            if token not in needed or token in found:
                continue
            vector = np.fromstring(line[split_at + 1 :], sep=" ", dtype=np.float32)
            if vector.size == 0:
                continue
            if expected is None:
                expected = int(vector.size)
            if vector.size != expected:
                continue
            found[token] = vector
            if len(found) == len(needed):
                break
    kept = [word for word in words if word in found]
    missing = [word for word in words if word not in found]
    if len(kept) < 50:
        raise RuntimeError(f"Only {len(kept)} vocabulary words were found in {vec_path}.")
    matrix = np.stack([found[word] for word in kept]).astype(np.float32)
    return matrix, kept, missing


def encode_targets(words: np.ndarray, indices: np.ndarray, vocabulary: list[str]) -> np.ndarray:
    mapping = {word: i for i, word in enumerate(vocabulary)}
    return np.asarray([mapping.get(words[i], -1) for i in indices], dtype=np.int64)


def in_vocabulary(indices: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = targets >= 0
    return indices[mask], targets[mask]
