# Stage 3 evidence tables

All earlier values below are transcribed from the cited saved reports; Stage 3 pairwise values come from `pairwise_metrics.json` and `pairwise_summary.json`. Six-fold retrieval values remain conditional on uniform cache construction because only four of 18 source files have been cross-matched.

## A. Source-to-cache alignment

| Participant | Cache rows | Exact key/string matches | Mean same-key r | Match rate above source-random 99th percentile | Best offset | Verdict |
|---|---:|---:|---:|---:|---:|---|
| YAC | 3,269 | 3,269 | 1.0000 | 100% | 0 | Case 1 |
| YSL | 5,641 | 5,641 | 1.0000 | 100% | 0 | Case 1 |
| YTL | 5,437 | 5,437 | 1.0000 | 100% | 0 | Case 1 |
| YDR | 3,666 | 3,666 | 1.0000 | 100% | 0 | Case 1 |
| **Four verified total** | **18,013** | **18,013** | **1.0000** | **100%** | **0** | **Case 1 for these four only** |

Source: `stage2/crossmatch_all.md`. The sample-domain transform is first raw fixation segment, first-250-sample crop, end zero-pad when short. The 14 other participants, including YMS, are unverified.

## B. Cross-subject word retrieval versus the frequency prior

| Protocol | Model/baseline | Top-1 | Top-5 | MRR |
|---|---|---:|---:|---:|
| Phase 3 subject-disjoint six-fold CV | Training majority | 5.93% [5.48, 6.32] | 16.58% [15.22, 17.68] | 11.75% [10.93, 12.36] |
| Same | E1 broadband | 5.91% [5.48, 6.29] | 16.47% [15.16, 17.53] | 11.65% [10.78, 12.31] |
| Same | E2 fixed four-region concat | 5.93% [5.48, 6.31] | 16.52% [15.20, 17.62] | 11.67% [10.78, 12.34] |
| Same | E3 adaptive gate | 5.93% [5.48, 6.32] | 16.42% [15.11, 17.47] | 11.66% [10.78, 12.31] |
| Same | E5 adaptive + adversary | 5.93% [5.49, 6.32] | 16.39% [15.12, 17.42] | 11.67% [10.79, 12.32] |
| Same | Ridge to fastText | 3.12% [2.78, 3.47] | 9.16% [8.27, 9.97] | 6.74% [6.10, 7.32] |
| Unseen-sentence holdout | Training majority | 8.00% [6.04, 10.07] | 20.84% [16.79, 23.90] | 15.25% [12.64, 17.50] |
| Same | E1 broadband | 8.00% [6.04, 10.07] | 20.93% [16.82, 23.91] | 15.10% [12.04, 17.45] |

Source: `final_results.md`, Tables 1–3 and unseen-sentence tables. The Phase 3 test fold mean is six held-out groups; the unseen-sentence result is one seed and three test participants. These are retrieval results against a strong prior, not a direct test that EEG carries no information.

## C. C1–C5 diagnostic controls

| Control | Result | Interpretation/scope |
|---|---|---|
| C1 subject identity | 71.25% summary and 77.59% summary + every-10th, vs 7.14% chance | Sanity gate passes, 14 training participants with random-trial holdout. |
| C2 word length | Sentence-disjoint ΔR² vs train-mean: +0.0003 summary (p=.753), −0.0005 10-window (p=.944), +0.0027 every-10th (p=.264); word-length binned accuracy below subject majority | No reliable word-length decoding. |
| C3 alignment sweep | No target/feature/offset survived Holm across 30 tests; exploratory relative-position k=−1 p_adj=.231 | No offset inferred. |
| C3b first-word | 10-window k=0 BA 57.79% [54.87,60.55], Holm p=.0028; every-10th 56.19% [52.94,59.52], Holm p=.0552; k=0 vs −1/−2 paired comparisons not significant | Weak sentence-boundary result, not word identity or a resolved offset. |
| C4 same/different word ERP | Same-word correlations .0205–.3175; different-word .0214–.3119; same-word vs label permutation none survive Holm; same-word vs circular-time-shift p_adj=.005 in all groups | Time-locked shared structure, no specific word structure. |
| Corrected C5 sentence-level label permutation | 200 permutations, eight subjects: null mean 50.12% [47.97,52.47] for 10-window and 50.15% [48.27,52.34] every-10th; real first-word 56.40%/55.30%, p=.00498 each | Corrected null is near chance; weak sentence boundary remains. Old 53.2% row-shuffle result invalid. |

Sources: `stage1/controls_results.md`, `stage1/adjusted_pvalues.md`, and `stage1/C5_permutation_audit/audit.md`. The corrected C5 audit uses eight fixed-seed participants, not all 18.

## D. Padding audit

| Subject | Zero-padded rows | Truncated rows | Mean padded fraction |
|---|---:|---:|---:|
| YAC | 94.71% | 5.26% | .545 |
| YSL | 96.28% | 3.62% | .504 |
| YTL | 93.95% | 5.92% | .462 |
| YDR | 99.45% | 0.55% | .590 |

Duration-only word identity gives top-1 3.94%, top-5 12.64%, MRR 8.61%; training-frequency prior gives 3.94%, 12.57%, 8.60%. Padding-aware C2/C3b tests did not survive Holm. Loader per-trial demeaning/scaling included the zero tail and therefore changes short-segment amplitude statistics. Source: `stage2/padding_audit.md`.

## E. Stage 3 matched-frequency pairwise test

243 retained pair-folds; training vocabulary count ≥150; train frequency ratio <1.5; word-length difference ≤1; at least 50 test trials per word per fold. Six existing Phase 3 folds hold out each participant once. Primary feature is summary + ten window means from non-padded samples; validation-only alpha selection; 200 full-pipeline train/validation label permutations. Participant is the aggregation and bootstrap unit.

| Features | Mean participant BA, 18 held-out participants [subject bootstrap 95% CI] | Verified four mean (95% subject bootstrap CI) |
|---|---:|---:|
| Non-padded summary + 10 windows | 50.64% [50.07, 51.22] | 50.97% [49.54, 52.23] |
| Same + L | 50.61% [50.02, 51.20] | 51.03% (n=4; see JSON for interval) |
| L only | 50.92% [50.39, 51.47] | 50.43% (n=4; see JSON for interval) |

Primary all-18 permutation null: mean 50.03%, 95% range 49.58–50.63%, real percentile 98%, one-sided empirical p=.0249 (200 permutations). Verified-four null mean 49.99%, range 49.31–50.74%, real percentile 99.5%, p=.0100. The all-18 result is conditional on uniform cache construction for the 14 unverified subjects. The observed primary effect is +0.64 BA points vs chance; the null-spread 80%-power MDE is 0.76 points, so the observed effect is below the design's estimated sensitivity. Duration-only is numerically higher than EEG on all 18 (50.92% vs 50.64%); EEG + L is 50.61%. Therefore the weak primary excess does not establish EEG word identity beyond duration.

Exploratory secondary group tests (Holm across three groups): lower-frequency pairs 121 pair-folds, BA 51.73%, null mean 50.09%, upper-tail p=.0050, Holm p=.0149; higher-frequency pairs 122, BA 50.01%, p=.5274, Holm p=1; both-content pairs 11, BA 49.42%, p=.6169, Holm p=1. L-only was higher in each group (52.04%, 51.33%, and 52.47%, respectively), so even the lower-frequency subgroup is not evidence beyond the duration-only cue. No per-pair test survived Holm across 243 comparisons. Noise/shuffle primary-feature controls: channel-marginal Gaussian 50.38%, time shuffle 50.18%, channel shuffle 50.87%. Channel shuffle did not collapse below the real score and should be reported as an imperfect negative control.

Per-subject primary balanced accuracy (pair-mean; all subjects held out once; unverified-subject values conditional):

| Subject | BA | Source alignment |
|---|---:|---|
| YAC | 48.99% | Verified |
| YAG | 50.08% | Conditional |
| YAK | 51.43% | Conditional |
| YDG | 49.95% | Conditional |
| YDR | 51.06% | Verified |
| YFR | 51.08% | Conditional |
| YFS | 50.86% | Conditional |
| YHS | 49.59% | Conditional |
| YIS | 48.14% | Conditional |
| YLS | 53.13% | Conditional |
| YMD | 51.89% | Conditional |
| YMS | 50.45% | Dropped; cache-only score conditional, source not analyzed |
| YRH | 50.55% | Conditional |
| YRK | 50.46% | Conditional |
| YRP | 51.44% | Conditional |
| YSD | 48.52% | Conditional |
| YSL | 52.63% | Verified |
| YTL | 51.21% | Verified |

Source and exact participant-level outputs: `stage3/pairwise_metrics.json`, `stage3/pairwise_summary.json`; frozen design: `stage3/pairwise_design.md` and `.json`.

## F. Official word-level band probe

Four-subject Stage 2 probe, one sentence split per subject, exploratory. Eight-band matched-frequency BA averaged 60.7%, but each per-subject test was very small and no subject passed 200 full-pipeline permutations (best YTL BA 90%, p=.104). Do not interpret normalized-DFT intervals in the cache as physiological frequency bands. Source: `stage2/band_features_probe.md`.

## G. Sampling-rate status

No explicit sampling rate/time axis was present in the four source MAT files. Segment length equals stored FFD + 1 in sample count, but raw duration median is 93–129 stored units; treating those units as milliseconds implies ~1,000 samples/s, whereas the source paper reports 500 Hz. A 2-ms duration tick interpretation would reconcile those observations, but the source files do not verify that unit. Sampling rate remains **unresolved**, plausible 500–1,000 Hz; do not map normalized DFT intervals to physiological bands. Full competing-hypothesis analysis: `stage3/sampling_rate_resolution.md`.

## Stage 4 verification and updated timing

The tables above preserve historical Stage 3 values. Stage 4 supersedes its four-subject alignment and unresolved-timing status: **18/18 subjects are now Case 1 verified**, with 79,509 cached rows, exact key/string matches, same-key mean correlations at numerical precision 1.0, 100% above the random-source 99th-percentile threshold, and all best offsets k=0. Timing is **verified at 500 Hz (2 ms/sample)** from the ZuCo 2.0 paper plus OSF Data format documentation and the in-file FFD+1 segment relation. The allocated 250-sample axis is 500 ms; the measured portion varies because of zero-padding/cropping. Full table: [`stage4/crossmatch_all.md`](stage4/crossmatch_all.md); timing rationale: [`stage4/sampling_rate_final.md`](stage4/sampling_rate_final.md).

Stage 4's training-only scaling pairwise analysis is the primary current sensitivity: official all-eight bands 50.137% (95% subject CI 49.575–50.702), permutation null 50.048% [49.536,50.491], p=.3980, MDE=.731 pp; L-only is 50.809%. Cache EEG is 50.969% (null mean 50.018%, p=.00498) but cache−L is +.160 pp (95% CI −.795,+1.090; p=.745). See [`stage4/band_pairwise_results.md`](stage4/band_pairwise_results.md).
