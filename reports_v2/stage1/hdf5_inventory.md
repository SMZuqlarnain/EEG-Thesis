# HDF5 inventory

Inspected file: `data/zuco_eeg_dataset.h5` (3,570,558,218 bytes; SHA-256 `cf05608d04da4ca42e0c81711d0175fe7a4858464f1f02932d3af0df53c43a23`). The Stage 1 workspace contains no active Python interpreter: `.research-venv\Scripts\python.exe` points to a missing Codex runtime path, and `py -3.12` resolves to an inaccessible WindowsApps alias. This inventory therefore records a previously saved read-only inspection at `reports/E2_sampling_rate_provenance/dataset_metadata_inventory.json`, corroborated by the saved S2 audit; it is not a fresh HDF5 read in this stage.

## HDF5 hierarchy

- Root attributes: none.
- Groups: none.
- Dataset attributes: none for every dataset.

| Dataset | Shape | dtype | Storage / values |
|---|---:|---|---|
| `/eeg` | `(79,509, 105, 250)` | `float32` | gzip level 4; chunks `(2485, 4, 8)`; fill value 0.0; no dimension scales or labels |
| `/sentence_id` | `(79,509,)` | `int32` | 349 unique values, min 0, max 348 |
| `/word_id` | `(79,509,)` | `int32` | 53 unique values, min 0, max 52 |
| `/subject` | `(79,509,)` | variable-length text stored as object | 18 participant IDs; stored as contiguous subject blocks |
| `/word` | `(79,509,)` | variable-length text stored as object | first rows: `Henry`, `Ford,`, `with`, `son`, `Edsel,`… |

No auxiliary arrays are present: no trial/run IDs, fixation duration, timestamps, event markers, onset/offset samples, sentence text, sample rate, epoch window, channel names/locations, units, filtering, reference, or preprocessing metadata. The saved inventory also records HDF5 libver `earliest`/`v200`, user block size 0, and empty attributes.

## Stored row/key structure (from prior saved audits)

- 79,509 EEG rows and all four label arrays have matching lengths.
- Subject is contiguous by row. Per-subject counts and half-open row spans are in the table below.
- The prior S2 audit found zero duplicate `(subject, sentence_id, word_id)` keys and zero sentence groups with non-increasing `word_id`. Thus the stored word positions are strictly increasing within each subject/sentence group, but the audit does not establish that every position is present.
- S2 examples contain gaps in `word_id` within sentences (e.g. IDs 11, 12, 13, then 16, 17 for one sentence); the exact count of missing position IDs per subject/sentence was not computed in the saved audit and remains unverified.
- Stored vocabulary labels matched the stored word strings on valid-vocabulary rows in S2. That checks internal label consistency only; it cannot validate the original EEG-to-fixation mapping.
- The saved quality report does not test complete row sorting by subject, then sentence, then word. It confirms only contiguous subject blocks; per-sentence word order is based on S2's grouping by key, not proof of sentence-level contiguous blocks.

| Subject | Epochs | Saved row span |
|---|---:|---:|
| YAC | 3,269 | 0–3,268 |
| YAG | 5,212 | 3,269–8,480 |
| YAK | 2,954 | 8,481–11,434 |
| YDG | 4,281 | 11,435–15,715 |
| YDR | 3,666 | 15,716–19,381 |
| YFR | 4,534 | 19,382–23,915 |
| YFS | 3,623 | 23,916–27,538 |
| YHS | 3,332 | 27,539–30,870 |
| YIS | 4,627 | 30,871–35,497 |
| YLS | 4,395 | 35,498–39,892 |
| YMD | 5,302 | 39,893–45,194 |
| YMS | 4,869 | 45,195–50,063 |
| YRH | 3,790 | 50,064–53,853 |
| YRK | 5,040 | 53,854–58,893 |
| YRP | 4,679 | 58,894–63,572 |
| YSD | 4,858 | 63,573–68,430 |
| YSL | 5,641 | 68,431–74,071 |
| YTL | 5,437 | 74,072–79,508 |

The subject IDs match the 18 IDs listed for ZuCo 2.0 in the existing offline sampling-rate audit. It reports 349 sentence IDs, matching the paper's count of normal-reading sentences, while the saved epochs average about 4,417 rows per participant. That same prior audit reports 15,138 words across 739 sentences per participant in the paper. These are not directly comparable counts because selection/retention rules are absent. The paper PDF was not located locally; this comparison is transcribed from the project's prior audit, not freshly verified from the article.

## Conclusion

The arrays carry useful internal structure (participant blocks and consistent word-position labels) but no independently verifiable timing or event data. A row-order check cannot rule out a uniform upstream word shift. Fixed length 250 does not determine duration or sampling rate.
