"""Project paths and the fixed subject-independent split rule."""

from __future__ import annotations

import os
import string
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CHECKPOINT_DIR = ROOT / "checkpoints"
CACHE_DIR = DATA_DIR / "cache"

H5_PATH = DATA_DIR / "zuco_eeg_dataset.h5"
SPLIT_PATH = RESULTS_DIR / "subject_split.json"
VOCAB_PATH = RESULTS_DIR / "vocabulary.json"
SEMANTIC_PATH = DATA_DIR / "word_semantic_vectors.npz"
CACHE_PATH = CACHE_DIR / "eeg_trial_time_channel_f16.dat"
CACHE_META_PATH = CACHE_DIR / "eeg_cache_meta.json"

# Chosen before any training run in this project.
# Rule: sort the 18 ZuCo participant IDs, hold out the last four,
# validation = the first two of those four, test = the last two.
# This is an alphabetical hold-out, not a split tuned on accuracy.
SPLIT_RULE = "alphabetical_holdout_last4_val2_test2"


def resolve_vec_path() -> Path:
    env = os.environ.get("EEG_VEC")
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.extend(
        [
            DATA_DIR / "wiki-news-300d-1M.vec",
            ROOT.parent / "wiki-news-300d-1M.vec",
        ]
    )
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Pretrained word vectors not found. Set EEG_VEC to a fastText .vec file."
    )


def normalize_word(value) -> str:
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", errors="replace")
    text = str(value).strip().lower().replace("’", "'").replace("‘", "'")
    return text.strip(string.punctuation + "\"'`")


def alphabetical_subject_split(subject_ids: list[str]) -> dict[str, list[str]]:
    ids = sorted(set(subject_ids))
    if len(ids) != 18:
        raise RuntimeError(f"Expected 18 participants, found {len(ids)}: {ids}")
    return {
        "train": ids[:-4],
        "validation": ids[-4:-2],
        "test": ids[-2:],
    }
