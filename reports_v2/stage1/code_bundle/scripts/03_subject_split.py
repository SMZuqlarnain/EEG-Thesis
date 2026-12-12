"""Write the subject-independent split before any training.

Train 14 / validation 2 / test 2. Participant IDs follow one documented
alphabetical rule. Rows are never shuffled across participants.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.data import read_tables  # noqa: E402
from models.paths import RESULTS_DIR, SPLIT_PATH, SPLIT_RULE, alphabetical_subject_split  # noqa: E402


def main() -> None:
    tables = read_tables()
    subjects = tables["subject"]
    split = alphabetical_subject_split(sorted(set(subjects.tolist())))
    counts = {
        part: {sid: int(np.sum(subjects == sid)) for sid in ids}
        for part, ids in split.items()
    }
    per_subject_unique = [
        len(set(tables["sentence_id"][subjects == sid].tolist())) for sid in split["train"] + split["validation"] + split["test"]
    ]
    global_unique = len(set(tables["sentence_id"].tolist()))
    ids_reused = sum(per_subject_unique) > global_unique + len(per_subject_unique)
    if ids_reused:
        train_sentences = set(tables["sentence_id"][np.isin(subjects, split["train"])].tolist())
        test_sentences = tables["sentence_id"][np.isin(subjects, split["test"])]
        shared = float(np.mean(np.isin(test_sentences, list(train_sentences)))) if len(test_sentences) else 0.0
        overlap_note = (
            "sentence_id values recur across participants. The fraction below is the share of "
            "test rows whose sentence_id also appears in training. That is consistent with shared "
            "reading material, which this split does not remove."
        )
    else:
        shared = None
        overlap_note = (
            "sentence_id values are not reused across participants, so this column cannot "
            "measure shared sentences. The split still keeps every participant in only one partition."
        )
    payload = {
        "rule": SPLIT_RULE,
        "train": split["train"],
        "validation": split["validation"],
        "test": split["test"],
        "counts": counts,
        "sample_split": "whole participants only; EEG rows from one participant stay in one partition",
        "stimulus_overlap": {
            "sentence_ids_reused_across_subjects": ids_reused,
            "global_unique_sentence_ids": global_unique,
            "sum_of_per_subject_unique_sentence_ids": int(sum(per_subject_unique)),
            "fraction_of_test_rows_whose_sentence_id_appears_in_train": shared,
            "note": overlap_note,
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("train", split["train"])
    print("validation", split["validation"])
    print("test", split["test"])
    print("sentence id reuse across subjects:", ids_reused, "shared_fraction:", shared)
    print("wrote", SPLIT_PATH)


if __name__ == "__main__":
    main()
