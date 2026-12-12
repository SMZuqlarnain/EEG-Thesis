# Stage 1 summary

## Scope and verdict

Stage 1 tested participant-specific structure, word-related signal, sentence-boundary signal, shared evoked structure, label-permutation validity, and source-to-cache provenance. The source pilot returned **Case 1 for YAC only**: 3,269 cached epochs match the same-word source rawEEG at k=0 with near-unit correlation. The first-250-sample crop/end-zero-pad transform matches the cache; match rate is 100% above the pooled source-random 99th-percentile threshold r=.3798. This verifies word-key alignment for YAC. Sampling rate, physical time window, and the other 17 participants remain unverified, so the multi-subject word-identity headline remains conditional on consistent conversion across participants.

## Evidence table

| Control | Result | Interpretation |
|---|---|---|
| C1 subject identity | Passed; held-out trials classified at 71.25% with summary features (chance 7.14%). | Subject-specific structure is present. |
| C2 word length | No improvement over train-mean R² in within-subject sentence-disjoint tests; binned accuracy below per-subject majority. | No detectable word-length signal under this design. |
| C3 alignment sweep | No test survived Holm correction; exploratory relative-position k=−1 p_adj=.231. | No decoding offset is established. |
| C3b first/last word | Weak sentence-boundary decoding. First-word 10-window k=0 survived correction; paired comparisons did not distinguish k=0 from −1/−2. | Sentence-level evidence, not lexical decoding. |
| C4 ERP | Same-word correlation was close to different-word and did not exceed label-permutation nulls after correction; time-shift nulls were lower. | Shared time-locked structure without convincing word-specific ERP structure. |
| C5 noise/shuffle | Gaussian noise and temporal shuffles reached chance. The old 53.2% row-label shuffle was invalid. | The corrected sentence-level label-permutation audit is the usable null. |
| Corrected C5 permutation | 200 full-pipeline sentence-level permutations on 8 fixed-seed subjects. Null means: 50.12% (10 windows), 50.15% (every 10th); replicate ranges 47.97–52.47% and 48.27–52.34%. | Null is near 50%; matched real first-word scores remain weak sentence-boundary evidence. |
| YAC source pilot | 3,269/3,269 cached keys and normalized word strings match source; best offset k=0 for all rows; match rate 100%; mean best-segment r=1.0000 under first-250 crop/end-zero-pad. | Case 1 for YAC. Multi-subject alignment and physical time units remain unverified. |

## Source-pilot evidence

The OSF file `resultsYAC_NR.mat` lists 349 sentences and 4,951 words. The cache has 3,269 YAC rows across sentence IDs 0–200 and 300–348; source IDs 201–299 have no cached rows. Each of the source `nFixations > 0`, `FFD > 0`, `GD > 0`, and rawEEG-present rules selects 3,274 keys; the cache includes 3,269, omitting five otherwise eligible keys. All cached keys belong to each rule, so the precise inclusion rule is not uniquely identifiable from this pilot.

The source file contains 105-channel variable-length word rawEEG segments. Correlation identifies a sample-domain operation (first 250 samples, zero-pad shorter segments), but there is no explicit sampling rate or physical unit, so a window in milliseconds cannot be reported. Random source segments had pooled 99th-percentile correlation r=.3798; all same-word best candidates exceeded that threshold. Other-subject source nulls were unavailable with one pilot file.

The source-to-cache alignment is verified for YAC; it does not establish that every participant used the same conversion. The neural retrieval result and the study-wide word-identity null therefore remain conditional on cross-subject conversion consistency. See [`pilot/YAC/report.md`](pilot/YAC/report.md) and [`rebuild_plan_update.md`](rebuild_plan_update.md).

## Decision

Do not claim a study-wide verified physical epoch window or sampling rate. The best next step is to cross-match source files for additional participants, especially the other 17 in the cache, and resolve the five missing YAC keys and absent sentence-ID block. The source makes author-provided word-level band features and variable-length fixation rawEEG available for follow-up; physical interpretation still requires acquisition documentation. No new neural training was run.
