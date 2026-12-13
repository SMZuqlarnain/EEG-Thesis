# Final supported claims and limitations

## Claims supported by the saved evidence

1. **The cached epochs align with same-key source raw EEG for YAC, YSL, YTL, and YDR under a first-segment / first-250-sample crop / end-zero-pad operation.** Evidence: Table A in [`paper_tables.md`](paper_tables.md), `stage2/crossmatch_all.md`; 18,013/18,013 cached keys, mean same-key correlation 1.0, k=0 after tie handling. This does not establish timing in physical units or generalize to the other 14.
2. **The Phase 3 neural retrieval recipe did not exceed the training-frequency prior on top-1/top-5/MRR in the reported six-fold subject-disjoint evaluation.** Evidence: Table B; conditional on cache construction being uniform for the 14 unverified participants.
3. **The tested C2/C3 word-length and relative-position controls do not establish word-related decoding or a nonzero alignment shift.** Evidence: Table C; C3 no test survives Holm and the exploratory k=−1 effect has adjusted p=.231.
4. **The C3b first-word result is a modest sentence-boundary result.** The corrected C5 pseudo-boundary null is near chance, and first-word decoding at k=0 is above it on the fixed eight-subject subset; first-word paired comparisons do not resolve k=0 from k=−1/−2. Evidence: Table C and `stage1/adjusted_pvalues.md`.
5. **C4 shows shared time-locked structure but not reliable word-specific ERP structure beyond permutation nulls.** Evidence: Table C; different-word correlation is close to same-word correlation.
6. **The Stage 3 pairwise primary statistic has a small nominal excess over its full-pipeline permutation null (18-person mean 50.64% vs 50.03%, p=.0249), but the effect is smaller than the estimated 0.76-point MDE and does not exceed the duration-only score (50.92%).** Evidence: Table E and `pairwise_metrics.json`. All-18 results remain conditional; the four verified participants alone average 50.97%, but their bootstrap interval is wide (49.54–52.23%). This is not evidence of EEG-specific word identity beyond duration.
7. **The measured FFD-to-segment relationship does not resolve physical sampling rate.** Evidence: Table G and `sampling_rate_resolution.md`; approximate 1 kHz requires stored durations to be ms, while a 2-ms tick interpretation is consistent with 500 Hz but unverified.
8. **The cached input is heavily zero-padded and its loader normalization includes that tail.** Duration has some predictive information, but the duration-only identity ranking is essentially the frequency prior. Evidence: Table D and `stage2/padding_audit.md`.

## Claims not supported

- No claim that EEG has no word information generally, or that normalized DFT intervals correspond to physiological bands.
- No claim that all 18 subjects have verified alignment. Only four have source-to-cache cross-matches; YMS is permanently dropped, and the other 13 are unverified.
- No claim of reliable word identity beyond duration, or that the small lower-frequency-pair subgroup result is a confirmed effect. The subgroup result was exploratory, L-only was numerically higher, and no individual pair survived Holm correction.
- No claim that the cache represents a fixed-duration, physically timed EEG epoch. Sampling rate and window duration remain unresolved.
- No claim that the official band-feature probe is confirmatory; it is a four-subject, low-support exploratory analysis.

## Limitations

Cache construction is now directly verified for four subjects, not 18. The exact first raw fixation segment is cropped at 250 samples and zero-padded when shorter; 93.95–99.45% of verified-subject rows are zero-padded. The historical loader demeaned/scaled across the padded tail. There is no baseline or post-fixation window in this cache. The sampling rate is unresolved (plausible 500–1,000 Hz), and normalized DFT intervals must not be called physiological bands. Fourteen participants remain unverified. The dataset is a single corpus; the word-identity models are simple or hand-engineered for the new diagnostic; candidate-pair outcomes overlap by word; participant count is 18 and the four-verified subset is only four. No word-specific ERP structure was found by C4. The small Stage 3 pairwise excess is not distinguishable from duration-only explanation in the current design, and channel-shuffled input is an imperfect negative control. The complete fixed-seed Stage 3 pairwise pipeline was scored twice because the first pass failed during aggregation; no test result was inspected or used to change settings, but strict single-use test reporting was not achieved. Per-participant z-scoring also used each subject's unlabeled candidate-word epochs including held-out epochs (transductive), because the subject-disjoint fold has no per-test-subject training EEG; this differs from strict own-training-EEG-only scaling.

## Stage 4 update

1. **Source/cache alignment is verified for all 18 subjects.** There are 79,509 cache rows; keys and normalized strings match, best offset is k=0 for every row after tie preference, and same-key correlations are approximately 1.0. Evidence: [`stage4/crossmatch_all.md`](stage4/crossmatch_all.md).
2. **The physical time base is verified as 500 Hz, with a 500 ms allocated 250-sample axis.** This rests on the paper, OSF Data format documentation, and matching in-file duration/segment units. The actual signal span of a row is shorter when padded and cropped at 250 samples. Evidence: [`stage4/sampling_rate_final.md`](stage4/sampling_rate_final.md).
3. **The powered linear band-feature design does not detect word identity beyond duration.** All-eight BA=50.137%, null mean=50.048% (95% range 49.536–50.491), p=.398, MDE=.731 pp; L-only=50.809%. Evidence: [`stage4/band_pairwise_results.md`](stage4/band_pairwise_results.md).
4. **Cache features show a small above-permutation-null score but no supported increment beyond L.** Train-only BA=50.969% vs L-only=50.809%, paired difference +.160 pp (CI −.795 to +1.090, p=.745). This does not support EEG-specific identity information.

This resolves the Stage 3 conditional alignment limitation for the cached cohort. It does not establish that no word-level EEG signal exists generally. Principal limitations are the single corpus, lack of a strong positive identity control, simple linear models and hand-engineered features, pair dependence, padding/no baseline, undocumented numerical band boundaries, and Stage 3's duplicated score pass/transductive scaling (addressed only in the separately reported Stage 4 sensitivity).
