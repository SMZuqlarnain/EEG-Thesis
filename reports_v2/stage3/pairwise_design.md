# Stage 3 Part B — Pairwise design (frozen before model fitting)

This file records the final design used for the complete saved run. The initial attempt with an iterative classifier was interrupted before a full run and its partial outcomes were not inspected. The first complete spectral-ridge pass fit all 243 pair-folds but failed during post-fit aggregation; the same fixed-seed pipeline was repeated after a bookkeeping correction. No candidate, alpha grid, pair selection, or model change was made in response to test scores. See `experiment_log.md` for all attempts and the duplicate evaluation limitation.

## Split, vocabulary, and candidates

Use the existing six Phase 3 folds from `experiments_v2/phase3/folds/manifest.json`: 13 training participants, 2 validation participants, 3 held-out test participants per fold; each of the 18 participants is tested once. Normalize labels with the existing `read_tables()` vocabulary normalization, and compute counts from training participants only. For each fold, retain training words with count ≥150 and form all distinct pairs with count ratio <1.5 and character-length difference ≤1. Require ≥50 held-out test rows for each word across the three test participants and at least one validation example of each word. Pairs failing test support are omitted from that fold; no training/validation/test participant is changed.

| Fold | Train vocabulary ≥150 | Freq-ratio pairs | Also length matched | Dropped: test <50/word | Dropped: missing validation class | Retained pair-folds |
|---|---:|---:|---:|---:|---:|---:|
| fold_01 | 39 | 315 | 143 | 122 | 0 | 21 |
| fold_02 | 41 | 368 | 169 | 134 | 0 | 35 |
| fold_03 | 39 | 326 | 146 | 128 | 0 | 18 |
| fold_04 | 37 | 298 | 132 | 77 | 0 | 55 |
| fold_05 | 36 | 258 | 111 | 68 | 0 | 43 |
| fold_06 | 32 | 219 | 93 | 22 | 0 | 71 |

Total: **243 retained pair-folds** (18 unique held-out participants). Each retained word has at least 50 total test trials in its fold; subject-specific counts are stored in `pairwise_design.json`. This is a set of fold-specific comparisons, so a word can appear in more than one pair; participants, not pairs, are the independent unit.

## Features, model, and selection

Use linear ridge regression on binary {-1,+1} labels, threshold the decision at zero, and select alpha from [0.01, 0.1, 1, 10, 100] by validation balanced accuracy only. Do not use class weights: every candidate pair has training frequency ratio <1.5, and the primary metric is balanced accuracy. Fit only on training participants after selection; score held-out participants once. Feature set (i) is per-channel mean, variance, four normalized-DFT interval powers, and ten equal-window per-channel means, all computed using the non-padded samples. (ii) adds segment length as a covariate. (iii) uses length alone. The DFT intervals are normalized mathematical intervals, not physiological bands. The implementation z-scores features separately for each participant, without labels, using all that participant's available candidate-word feature rows. **This is unsupervised/transductive scaling and does not meet a strict interpretation of z-scoring only from each held-out participant's training EEG.** The six-fold leave-subject-group-out plan has no within-participant train rows for its held-out subjects; this normalization choice was fixed before the complete run but is a design limitation. Test labels are never used for normalization or fitting.

Exact source segment lengths are available only for YAC, YSL, YTL, and YDR. For the other 14, including YMS, the cache only provides a last-nonzero sample length capped at 250; it is censored and cannot be called true L. Therefore report the base non-padded feature set on all 18 (conditional on uniform cache construction), the L-added/L-only variants with the censored proxy on all 18, and a separate four-verified-subject comparison using source L. No physical millisecond covariate is used.

The ridge solution is evaluated with a spectral implementation that factors each pair/fold's train Gram matrix once; for each permutation it uses the permuted train/validation labels to solve every alpha and select by validation BA. This is algebraically the same centered ridge least-squares objective, and avoids refitting an iterative optimizer thousands of times.

## Primary statistic, permutation, and power

Primary feature set: (i). Compute BA per pair and held-out participant, average pairs within each participant, then average the 18 participant means. Report the four verified participants separately. Use 200 fixed-seed full-pipeline permutations: independently shuffle the two labels within each training participant and within each validation participant, preserving that participant's class counts; repeat validation-only alpha selection and ridge fitting; leave test labels untouched for scoring. This keeps test labels from influencing model selection while testing the complete fitting/selection pipeline. Report the permutation mean, 2.5th–97.5th percentiles, real-result percentile/p-value, and participant bootstrap 95% interval. L-added and L-only are diagnostic baselines without permutations.

Planning power uses the saved Stage 2 matched-pair subject-level permutation nulls from four participants (one pair each): pooled SD = **0.218 BA**. With n=18 and two-sided α=.05, 80% power gives conservative one-pair MDE = **14.4 BA points** by `(1.96+0.84)×SD/√18`. Averaging 13.5 pair scores per participant would project to **3.9 points** if pair errors were independent; pair overlap makes this optimistic. Recalculate the primary MDE using the actual Stage 3 permutation spread.

## Secondary analyses and controls

Exploratory per-pair, both-content-word, high- versus lower-training-frequency, and per-subject results; Holm correct within this secondary family. Noise controls: channel-marginal Gaussian noise, per-epoch temporal shuffle, and per-epoch channel shuffle, evaluated through the same feature/model/validation-selection pipeline and compared to BA=.5. Do not run E1 unless the primary pairwise result is above its permutation null and L-only does not explain it.

## Interpretation rule

If primary performance is within the permutation null and the realized MDE is small, report: **no recoverable word-identity information detected by this design**. If above the null, report the effect and compare it with L-only; only then may one small E1 validation-selected check be considered. All-18 results remain conditional on uniform cache construction for the 14 unverified subjects.
