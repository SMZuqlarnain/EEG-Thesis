"""Prepare six subject-group folds plus a subject- and sentence-disjoint split.

Each fold has three held-out test participants, two validation participants
selected only from the other fifteen, and thirteen training participants.
Vocabulary counts and fastText prototypes are built from fold-training rows
only. The seventh split withholds a fixed sentence-ID group from train and
validation and evaluates the same sentence IDs only on the held-out subjects.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from models.data import load_prototypes, read_tables
from models.paths import CACHE_META_PATH, CACHE_PATH, H5_PATH, SEMANTIC_PATH, SPLIT_PATH, VOCAB_PATH

OUT = ROOT / "experiments_v2" / "phase3" / "folds"
MIN_TRAIN_COUNT = 20


def make_subject_fold(subject_ids, fold_i):
    test = list(subject_ids[3 * fold_i:3 * fold_i + 3])
    remaining = [sid for sid in subject_ids if sid not in test]
    start = (fold_i * 2) % len(remaining)
    val = [remaining[(start + j) % len(remaining)] for j in range(2)]
    train = [sid for sid in remaining if sid not in val]
    assert len(train) == 13 and len(val) == 2 and len(test) == 3
    assert not set(train) & set(val) and not set(train) & set(test) and not set(val) & set(test)
    return {"train": train, "validation": val, "test": test}


def indices_for_subjects(tables, wanted, allowed_sentences=None):
    mask = np.isin(tables["subject"], wanted) & np.asarray([bool(w) for w in tables["word"]])
    if allowed_sentences is not None:
        mask &= np.isin(tables["sentence_id"], list(allowed_sentences))
    return np.flatnonzero(mask)


def prepare_split(name, tables, subjects, vector_map, unseen_sentences=None):
    all_sentences = set(map(int, np.unique(tables["sentence_id"])))
    train_sentences = all_sentences - set(unseen_sentences or [])
    train_idx = indices_for_subjects(tables, subjects["train"], train_sentences)
    val_idx = indices_for_subjects(tables, subjects["validation"], train_sentences)
    if unseen_sentences is None:
        test_idx = indices_for_subjects(tables, subjects["test"])
    else:
        test_idx = indices_for_subjects(tables, subjects["test"], set(unseen_sentences))

    counts = Counter(tables["word"][train_idx].tolist())
    eligible = sorted(word for word, count in counts.items() if count >= MIN_TRAIN_COUNT and word in vector_map)
    missing = sorted(word for word, count in counts.items() if count >= MIN_TRAIN_COUNT and word not in vector_map)
    vocabulary = eligible
    vectors = np.stack([vector_map[word] for word in vocabulary]).astype(np.float32)
    mapping = {word: i for i, word in enumerate(vocabulary)}
    y = {}
    filtered_indices = {}
    for part, indices in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        keep = np.asarray([tables["word"][i] in mapping for i in indices], dtype=bool)
        filtered_indices[part] = indices[keep]
        y[part] = np.asarray([mapping[tables["word"][i]] for i in indices[keep]], dtype=np.int64)

    for part, ids in (("train", subjects["train"]), ("validation", subjects["validation"]), ("test", subjects["test"])):
        observed = set(tables["subject"][filtered_indices[part]].tolist())
        assert observed <= set(ids)
    assert set(subjects["train"]).isdisjoint(subjects["validation"])
    assert set(subjects["train"]).isdisjoint(subjects["test"])
    assert set(subjects["validation"]).isdisjoint(subjects["test"])
    assert list(subjects["train"]) == sorted(subjects["train"])
    assert len(vocabulary) == vectors.shape[0]

    target_dir = OUT / name
    target_dir.mkdir(parents=True, exist_ok=False)
    np.save(target_dir / "prototypes_raw.npy", vectors.astype(np.float32))
    np.savez_compressed(
        target_dir / "indices_labels.npz",
        train_indices=filtered_indices["train"], train_y=y["train"],
        validation_indices=filtered_indices["validation"], validation_y=y["validation"],
        test_indices=filtered_indices["test"], test_y=y["test"],
    )
    train_counts = Counter(tables["word"][filtered_indices["train"]].tolist())
    test_sentence_ids = set(tables["sentence_id"][filtered_indices["test"]].tolist())
    train_sentence_ids = set(tables["sentence_id"][filtered_indices["train"]].tolist())
    config = {
        "split_name": name, "subject_partitions": subjects,
        "subject_partition_assertion_passed": True,
        "test_sentence_disjoint": unseen_sentences is not None,
        "n_test_sentence_ids_predeclared": len(unseen_sentences or []),
        "n_test_sentences_found_in_train": len(test_sentence_ids & train_sentence_ids),
        "min_training_word_count": MIN_TRAIN_COUNT,
        "vocabulary_size": len(vocabulary), "vocabulary": vocabulary,
        "vocabulary_count_source": "fold training participants and, for the unseen-sentence split, training sentences only",
        "training_counts_by_vocabulary_word": {word: int(train_counts[word]) for word in vocabulary},
        "missing_fasttext_vectors": missing,
        "rows_in_vocabulary": {part: int(len(filtered_indices[part])) for part in filtered_indices},
        "rows_before_vocabulary_filter": {"train": int(len(train_idx)), "validation": int(len(val_idx)), "test": int(len(test_idx))},
        "sentence_overlap_train_test_after_filter": len(test_sentence_ids & train_sentence_ids),
        "unseen_sentence_ids": sorted(map(int, unseen_sentences or [])),
        "candidate_set_scope": "identical across all model families within this split",
    }
    (target_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(name, "rows", config["rows_in_vocabulary"], "vocab", len(vocabulary), "train/test sentence overlap", config["sentence_overlap_train_test_after_filter"], flush=True)
    return {k: v for k, v in config.items() if k != "training_counts_by_vocabulary_word" and k != "vocabulary"}


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    tables = read_tables()
    subject_ids = sorted(set(tables["subject"].tolist()))
    assert len(subject_ids) == 18
    split_specs = []
    for fold_i in range(6):
        subjects = make_subject_fold(subject_ids, fold_i)
        train_idx = indices_for_subjects(tables, subjects["train"])
        eligible = {word for word, count in Counter(tables["word"][train_idx].tolist()).items() if count >= MIN_TRAIN_COUNT}
        split_specs.append((f"fold_{fold_i + 1:02d}", subjects, None, eligible))

    # Use the first subject fold so sentence-disjoint evaluation is paired
    # with a known subject group. The sentence set is sampled before metrics.
    unseen_subjects = make_subject_fold(subject_ids, 0)
    all_sentence_ids = np.unique(tables["sentence_id"])
    rng = np.random.default_rng(42)
    n_holdout = max(1, int(round(0.2 * len(all_sentence_ids))))
    heldout_sentences = sorted(map(int, rng.choice(all_sentence_ids, n_holdout, replace=False)))
    train_sentence_ids = set(map(int, all_sentence_ids)) - set(heldout_sentences)
    unseen_train_idx = indices_for_subjects(tables, unseen_subjects["train"], train_sentence_ids)
    unseen_eligible = {word for word, count in Counter(tables["word"][unseen_train_idx].tolist()).items() if count >= MIN_TRAIN_COUNT}
    split_specs.append(("unseen_sentence", unseen_subjects, heldout_sentences, unseen_eligible))

    union_words = sorted(set.union(*(spec[3] for spec in split_specs)))
    all_vectors, kept_words, globally_missing = load_prototypes(union_words)
    vector_map = {word: all_vectors[i] for i, word in enumerate(kept_words)}
    folds = [prepare_split(name, tables, subjects, vector_map, unseen) for name, subjects, unseen, _ in split_specs if name.startswith("fold_")]
    unseen_summary = prepare_split("unseen_sentence", tables, unseen_subjects, vector_map, heldout_sentences)
    manifest = {
        "fold_generation_seed": 42,
        "rule": "six consecutive alphabetical groups of 3 test subjects; 2 validation subjects selected from the other 15 by a deterministic rotating rule; remaining 13 train",
        "n_subjects": len(subject_ids), "all_subjects_tested_once_across_six_folds": True,
        "folds": folds, "unseen_sentence_split": unseen_summary,
        "union_eligible_word_count_before_vector_filter": len(union_words),
        "union_words_missing_fasttext_vectors": globally_missing,
        "unseen_sentence_holdout_fraction": n_holdout / len(all_sentence_ids),
        "training_only_vocabulary": True,
        "artifact_paths_relative_to_project": ["experiments_v2/phase3/folds"],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("wrote", OUT / "manifest.json")


if __name__ == "__main__":
    main()
