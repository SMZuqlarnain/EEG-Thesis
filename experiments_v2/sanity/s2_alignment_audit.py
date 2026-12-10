"""S2: inspect row/key/label consistency and save 20 contextual examples."""
from __future__ import annotations

import json
import sys

import h5py
import numpy as np

from common import write_result
from models.data import encode_targets, read_tables
from models.paths import H5_PATH, SEMANTIC_PATH, VOCAB_PATH


def main() -> None:
    tables = read_tables()
    vocabulary = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))["vocabulary"]
    vectors = np.load(SEMANTIC_PATH, allow_pickle=True)
    assert vectors["words"].tolist() == vocabulary
    row_ids = np.arange(tables["n"], dtype=np.int64)
    labels = encode_targets(tables["word"], row_ids, vocabulary)
    valid = np.flatnonzero(labels >= 0)
    rng = np.random.default_rng(42)
    chosen = np.sort(rng.choice(valid, 20, replace=False))

    keys = list(zip(tables["subject"].tolist(), tables["sentence_id"].tolist(), tables["word_id"].tolist()))
    duplicate_keys = len(keys) - len(set(keys))
    word_id_order_violations = 0
    groups: dict[tuple[str, int], list[int]] = {}
    for row, (subject, sentence_id) in enumerate(zip(tables["subject"], tables["sentence_id"])):
        groups.setdefault((str(subject), int(sentence_id)), []).append(row)
    for rows in groups.values():
        ids = tables["word_id"][rows]
        if len(ids) > 1 and np.any(np.diff(ids) <= 0):
            word_id_order_violations += 1

    examples = []
    for row in chosen.tolist():
        sid = str(tables["subject"][row])
        sent = int(tables["sentence_id"][row])
        wid = int(tables["word_id"][row])
        label = int(labels[row])
        context_rows = groups[(sid, sent)]
        context_rows = sorted(context_rows, key=lambda i: int(tables["word_id"][i]))
        pos = next(i for i, r in enumerate(context_rows) if r == row)
        neighbours = context_rows[max(0, pos - 2):pos + 3]
        examples.append({
            "row_index": row,
            "subject": sid,
            "sentence_id": sent,
            "word_index": wid,
            "word_string": str(tables["word"][row]),
            "label_id": label,
            "fasttext_row_index": label,
            "vocabulary_word_at_label": vocabulary[label],
            "label_matches_stored_word": vocabulary[label] == str(tables["word"][row]),
            "same_sentence_neighbours_sorted_by_word_index": [
                {"word_index": int(tables["word_id"][i]), "word": str(tables["word"][i])}
                for i in neighbours
            ],
        })

    with h5py.File(H5_PATH, "r") as h5:
        h5_lengths = {name: int(h5[name].shape[0]) for name in ("eeg", "subject", "sentence_id", "word_id", "word")}
        h5_attributes = {str(k): str(v) for k, v in h5.attrs.items()}
        has_event_alignment = all(name in h5 for name in ("onset_sample", "offset_sample", "sentence_text"))
    payload = {
        "check": "S2",
        "sampling_seed": 42,
        "n_rows": int(tables["n"]),
        "n_in_vocabulary_rows": int(len(valid)),
        "in_vocabulary_rows_by_subject": {
            str(subject): int(np.sum((tables["subject"] == subject) & (labels >= 0)))
            for subject in np.unique(tables["subject"])
        },
        "hdf5_row_lengths": h5_lengths,
        "all_row_lengths_match": len(set(h5_lengths.values())) == 1,
        "duplicate_subject_sentence_word_keys": int(duplicate_keys),
        "sentence_groups_with_nonincreasing_word_id": int(word_id_order_violations),
        "all_valid_vocab_labels_match_stored_word": bool(all(vocabulary[int(labels[i])] == str(tables["word"][i]) for i in valid)),
        "prototype_word_order_matches_vocabulary": bool(vectors["words"].tolist() == vocabulary),
        "hdf5_root_attributes": h5_attributes,
        "independent_source_event_alignment_fields_present": has_event_alignment,
        "provenance_limit": "The HDF5 has no source fixation/event table, onset/offset samples, or sentence text, so this audit verifies its stored row/key/label consistency but cannot independently establish the original fixation-to-word mapping or rule out an upstream one-word shift.",
        "manual_examples": examples,
    }
    for example in examples:
        print(json.dumps(example, ensure_ascii=False))
    write_result("S2_alignment_audit", payload)


if __name__ == "__main__":
    main()
