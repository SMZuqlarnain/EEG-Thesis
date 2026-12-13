# Stage 4 summary

## Decision

Source-to-cache alignment is **Case 1 for all 18/18 ZuCo 2.0 NR participants**. The source documentation and in-file duration relation support **500 Hz (2 ms/sample)**; a 250-sample axis therefore spans **500 ms**. The cache itself stores a variable-length fixation segment, cropped at 250 samples or padded with zeros, so 500 ms is the allocated axis span rather than 500 ms of measured signal for every row.

The powered word-pair test found **no detectable band-specific word identity beyond duration**. Official FFD all-eight band vectors scored 50.137% mean balanced accuracy (subject-bootstrap 95% CI 49.575–50.702), compared with a full-pipeline permutation null mean of 50.048% (95% range 49.536–50.491; real percentile 60.5%, p=.398; 80%-power MDE=.731 percentage points) and duration-only at 50.809%. The cache-derived feature set reached 50.969% against its null (50.018%, p=.00498), but did not outperform L-only (paired difference +.160 pp, CI −.795 to +1.090; p=.745). No E1 run was warranted.

## Evidence at a glance

| Question | Finding | Evidence |
|---|---|---|
| Is cached word alignment verified? | Yes, all 18 subjects; 79,509 cache rows, exact keys/strings, same-key r≈1, k=0 | `crossmatch_all.md` and per-subject metrics |
| What is the time base? | Verified 500 Hz and 500 ms allocated 250-sample axis; row signal duration varies with padding/cropping | `sampling_rate_final.md`, `timing_documentation_metrics.json` |
| Do official bands decode matched-frequency words? | All-eight 50.137%, null 50.048%, p=.398, MDE=.731 pp; L-only 50.809% | `band_pairwise_results.md`, `band_pairwise_metrics.json` |
| Does cache EEG add identity beyond duration? | Cache 50.969% vs L-only 50.809%; paired difference not significant | Same files; train-only sensitivity |
| Does the conclusion change under strict Stage 3 scaling? | No; Stage 3 50.64% transductive, Stage 4 strict 50.969%, but L-only is comparable/higher | `band_pairwise_results.md` |

The 79,509-row total is across the 18 subject caches. All 18 source files were size/SHA verified against the OSF manifest. YMS is included in Stage 4 and is no longer dropped; the prior partial transfer was resumed and its completed file was verified.

## Caveats

The band result uses one fixed pair inventory and simple linear ridge models. Word pairs overlap, 200 permutations limit tail resolution, and the MDE is based on observed aggregate-null spread. The official file documents field suffixes but accessible documentation does not establish numeric frequency boundaries, so results are described as `t1`…`g2` fields, not physiological-band effects. A strong positive control for word identity remains absent. Stage 3 had a duplicated complete test-scoring pass after an aggregation bug and used unlabeled held-out epochs for participant-wise scaling; Stage 4 sensitivity uses training-only group statistics and is reported separately.

## Reproduction entry points

Exact Stage 4 commands and interpreter are recorded in [`../README_v2.md`](../README_v2.md#stage-4-all-subject-verification-and-band-pairwise-test). Run history, including the invalid first pilot and its correction, is in `experiment_log.md`.
