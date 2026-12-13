# Stage 1 summary

> **Stage 3 update:** The sample-domain alignment verdict remains Case 1 for YAC/YSL/YTL/YDR only. Timing remains unresolved, and the all-18 pairwise result is weak and not above the duration-only baseline. See [`../stage3/stage3_summary.md`](../stage3/stage3_summary.md), [`../stage3/paper_tables.md`](../stage3/paper_tables.md), and [`../stage3/claims_final.md`](../stage3/claims_final.md) for the consolidated evidence.

## Scope and verdict

Stage 1 tested participant-specific structure, word-related signal, sentence-boundary signal, shared evoked structure, label-permutation validity, and source-to-cache provenance. The Stage 1 YAC pilot returned Case 1 for that participant. Stage 2 extended the direct match to **YAC, YSL, YTL, and YDR**; see [`../stage2/crossmatch_all.md`](../stage2/crossmatch_all.md). Sampling rate is estimated near 1,000 Hz from fixation duration versus source-segment length, not explicitly recorded in the MAT files. The other 14 participants remain unverified; results that use them remain conditional on the same conversion and labeling.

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
| Source-to-cache pilot and Stage 2 cross-match | YAC/YSL/YTL/YDR: 18,013/18,013 cached keys and normalized strings match; best offset k=0 for all rows after tie preference; 100% exceed subject-specific pooled null 99th percentiles; mean same-key r=1.0000. | Case 1 for these four subjects. Other 14 participants and physical time units remain unverified. |

## Source-pilot evidence

The OSF file `resultsYAC_NR.mat` lists 349 sentences and 4,951 words. The cache has 3,269 YAC rows across sentence IDs 0–200 and 300–348; source IDs 201–299 have no cached rows. Each of the source `nFixations > 0`, `FFD > 0`, `GD > 0`, and rawEEG-present rules selects 3,274 keys; the cache includes 3,269, omitting five otherwise eligible keys. All cached keys belong to each rule, so the precise inclusion rule is not uniquely identifiable from this pilot.

The source file contains 105-channel variable-length word rawEEG segments. Correlation identifies a sample-domain operation (first 250 samples, zero-pad shorter segments), but there is no explicit sampling rate or physical unit, so a window in milliseconds cannot be reported. Random source segments had pooled 99th-percentile correlation r=.3798; all same-word best candidates exceeded that threshold. Other-subject source nulls were unavailable with one pilot file.

The original source-to-cache alignment evidence below records the YAC pilot. Stage 2 verifies four subjects, documents the sampling-rate estimate, zero-padding, and cross-subject matches, and inspects official band fields. See [`pilot/YAC/report.md`](pilot/YAC/report.md), [`../stage2/timing_report.md`](../stage2/timing_report.md), [`../stage2/padding_audit.md`](../stage2/padding_audit.md), [`../stage2/band_features_probe.md`](../stage2/band_features_probe.md), and [`../stage2/crossmatch_all.md`](../stage2/crossmatch_all.md). The study-wide neural retrieval null remains conditional because 14 subjects, including the validation participants, have not been source-cross-matched.

## Decision

Do not claim a verified physical epoch window or explicit sampling rate. Stage 2 found that the cache uses a first-segment 250-sample crop with zero-padding and estimated an effective rate near 1,000 Hz. Four participants are directly matched; other 14 remain unverified. YDR has two source fixation-eligible keys absent from cache; YAC has five such source keys. Official band-feature vectors support a small exploratory feasibility probe, but no target has a corrected, replicated above-null result. The next useful step is to define and preregister a band-feature study using more verified subjects and authoritative feature documentation. No new neural training was run in Stage 2.
