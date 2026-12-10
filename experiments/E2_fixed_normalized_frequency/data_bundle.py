"""Read-only loading of the E1 split, vocabulary, and prototypes."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch

from models.data import (
    encode_targets,
    ensure_eeg_cache,
    in_vocabulary,
    indices_for,
    load_split,
    read_tables,
)
from models.paths import H5_PATH, SEMANTIC_PATH, SPLIT_PATH, VOCAB_PATH
from objective import class_weights, prepare_prototypes

ROOT = Path(__file__).resolve().parents[2]

EXPECTED = {
    "vocabulary_size": 629,
    "the_index": 553,
    "the_train_count": 2269,
    "the_inv_sqrt_weight": 0.12476033740670621,
    "rows": {"train": 38217, "validation": 6217, "test": 7548},
    "e1_trainable": 682604,
    "train": [
        "YAC", "YAG", "YAK", "YDG", "YDR", "YFR", "YFS",
        "YHS", "YIS", "YLS", "YMD", "YMS", "YRH", "YRK",
    ],
    "validation": ["YRP", "YSD"],
    "test": ["YSL", "YTL"],
}

REFERENCE_FILES = [
    "results/E1_broadband_20261207_110759.json",
    "checkpoints/E1_broadband_20261207_110759.pt",
    "scripts/04_train_baseline.py",
    "models/broadband.py",
    "models/data.py",
    "models/metrics.py",
    "results/vocabulary.json",
    "results/subject_split.json",
    "data/word_semantic_vectors.npz",
    "e2/pipeline.py",
    "results/E2_frequency_metadata.json",
    "data/zuco_eeg_dataset.h5",
]


def configure_runtime(seed: int) -> torch.device:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")
        return torch.device("cuda")
    return torch.device("cpu")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reference_hashes() -> dict[str, str]:
    hashes = {}
    for relative in REFERENCE_FILES:
        path = ROOT / relative
        if not path.exists():
            raise FileNotFoundError(f"Missing reference file {path}.")
        hashes[relative.replace("\\", "/")] = sha256(path)
    return hashes


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_verified_data() -> dict:
    split = load_split()
    tables = read_tables()
    vocab_payload = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    vocabulary = list(vocab_payload["vocabulary"])
    stored = np.load(SEMANTIC_PATH, allow_pickle=True)
    stored_words = [str(word) for word in stored["words"].tolist()]
    raw = stored["vectors"].astype(np.float32)
    require(stored_words == vocabulary, "word-vector order does not match vocabulary.json.")
    require(len(vocabulary) == EXPECTED["vocabulary_size"], f"vocabulary size is {len(vocabulary)}.")
    require(vocabulary[EXPECTED["the_index"]] == "the", "index 553 is not 'the'.")
    require(
        list(split["train"]) == EXPECTED["train"]
        and list(split["validation"]) == EXPECTED["validation"]
        and list(split["test"]) == EXPECTED["test"],
        "participant split does not match the reference E1 split.",
    )
    require(
        set(split["train"]).isdisjoint(split["validation"])
        and set(split["train"]).isdisjoint(split["test"])
        and set(split["validation"]).isdisjoint(split["test"]),
        "participant partitions overlap.",
    )
    parts = {}
    subjects = {}
    for part in ("train", "validation", "test"):
        idx = indices_for(tables["subject"], split[part], tables["word"])
        y = encode_targets(tables["word"], idx, vocabulary)
        idx, y = in_vocabulary(idx, y)
        parts[part] = (idx, y)
        subjects[part] = tables["subject"][idx]
        require(len(y) == EXPECTED["rows"][part], f"{part} row count is {len(y)}, expected {EXPECTED['rows'][part]}.")
        require(int(y.min()) >= 0 and int(y.max()) < len(vocabulary), f"{part} labels leave 0..628.")
    y_train = parts["train"][1]
    counts = np.bincount(y_train, minlength=len(vocabulary)).astype(np.float64)
    require(int(counts.min()) >= 20, "a training class has fewer than 20 trials.")
    require(int(counts[EXPECTED["the_index"]]) == EXPECTED["the_train_count"], "training count of 'the' changed.")
    weight = class_weights(counts)
    require(
        abs(float(weight[EXPECTED["the_index"]]) - EXPECTED["the_inv_sqrt_weight"]) < 1e-8,
        "inverse-sqrt class weight of 'the' does not match the reference.",
    )
    for part in ("validation", "test"):
        present = np.unique(parts[part][1])
        require(len(present) == len(vocabulary), f"{part} does not contain every vocabulary class.")
    prototypes = prepare_prototypes(raw)
    require(prototypes.shape == (629, 300), f"prototype shape is {prototypes.shape}.")
    cache_meta = ensure_eeg_cache()
    require(cache_meta["n_times"] == 250 and cache_meta["n_channels"] == 105, "EEG cache shape is not 105 by 250.")
    require(
        cache_meta["processing"] == "per-trial per-channel time demean; no frequency filter",
        f"EEG cache processing is {cache_meta['processing']!r}.",
    )
    require(int(tables["n_channels"]) == 105 and int(tables["n_times"]) == 250, "HDF5 epoch shape is not 105 by 250.")
    return {
        "split": split,
        "vocabulary": vocabulary,
        "parts": parts,
        "subjects": subjects,
        "counts": counts,
        "class_weight": weight,
        "prototypes": prototypes,
        "cache_meta": cache_meta,
        "min_train_count": vocab_payload.get("min_train_count"),
        "h5_path": str(H5_PATH),
        "platform": platform.platform(),
    }
