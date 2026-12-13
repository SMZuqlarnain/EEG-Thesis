# Stage 4 band-feature pairwise results

The frozen six-fold design recomputed the Stage 3 pair inventory exactly (243/243 pair-folds). The final ridge analysis ran once on all 18 held-out participants; no neural training was run. Each pair's alpha was selected on validation participants only. Primary features used training-only imputation/scaling; the participant-wise unlabeled-epoch scaling is a separately labeled transductive sensitivity.

## Primary result

| Feature set | Mean BA | Subject bootstrap 95% CI | Permutation null mean (95% range) | Real percentile | Upper-tail p | 80%-power MDE |
|---|---:|---:|---:|---:|---:|---:|
| Official FFD all-eight bands | 50.137% | [49.575, 50.702] | 50.048% ([49.536, 50.491]) | 60.5% | 0.3980 | 0.731 pp |

The observed all-eight score is 0.089 percentage points above its permutation mean, within the null and far below the realized 0.731-point MDE. The participant-paired all-eight minus L-only difference is −0.671 pp (95% bootstrap CI −1.472 to +0.098; sign-flip p=.123). Thus the primary result does not establish recoverable band-specific word information.

## Baselines and cache sensitivity

| Analysis | Mean BA | Subject bootstrap 95% CI | Permutation null mean (95% range) | Percentile / p |
|---|---:|---:|---:|---:|
| L-only, strict training-only scaling | 50.809% | [50.349, 51.308] | — | sign-flip p=0.0044; Holm=0.0666 |
| Cache non-padded EEG, strict training-only scaling | 50.969% | [50.313, 51.605] | 50.018% ([49.497, 50.513]) | 100.0% / p=0.0050 |
| Cache EEG + L | 50.980% | [50.290, 51.644] | — | paired vs L p=0.7295 |
| Official bands + L | 50.507% | [49.971, 51.078] | — | Holm=1.0000 |

Stage 3's transductive cache primary was 50.64% (permutation mean 50.03%, p=.0249, MDE .76 pp); L-only was 50.92%. Under strict training-only scaling, the cache score is 50.969% (null 50.018%, p=.00498, MDE .774 pp), and L-only is 50.809%. The cache-minus-L paired difference is only +0.160 pp (95% CI −0.795 to +1.090; sign-flip p=.745); EEG+L minus L is +0.171 pp (CI −0.783 to +1.092; p=.730). The conclusion does not change: the cache result does not demonstrate an EEG-specific identity effect beyond duration. Stage 3's duplicate complete test-scoring pass after an aggregation bug and transductive per-subject scaling remain procedural deviations; this single Stage 4 sensitivity run uses strict train-only scaling and is reported separately.

## Band ablations and other secondary features

Two-sided subject-level sign-flip tests versus BA=.5; Holm correction over the 15 nonprimary feature sets (8 individual bands, 4 band groups, cache EEG, L-only, all-eight+L). Full per-subject results are in `band_pairwise_metrics.json`.

| Feature set | Mean BA | Subject bootstrap 95% CI | Sign-flip p | Holm p |
|---|---:|---:|---:|---:|
| t1 | 50.266% | [49.779, 50.796] | 0.3377 | 1.0000 |
| t2 | 50.298% | [49.820, 50.775] | 0.2443 | 1.0000 |
| a1 | 50.218% | [49.641, 50.822] | 0.5001 | 1.0000 |
| a2 | 49.176% | [48.672, 49.683] | 0.0073 | 0.1018 |
| b1 | 49.949% | [49.581, 50.317] | 0.7921 | 1.0000 |
| b2 | 50.381% | [49.893, 50.868] | 0.1489 | 1.0000 |
| g1 | 49.838% | [49.280, 50.462] | 0.6122 | 1.0000 |
| g2 | 49.694% | [49.319, 50.060] | 0.1336 | 1.0000 |
| theta pair | 49.567% | [49.122, 50.027] | 0.0809 | 0.9706 |
| alpha pair | 50.262% | [49.916, 50.606] | 0.1663 | 1.0000 |
| beta pair | 49.867% | [49.441, 50.305] | 0.5576 | 1.0000 |
| gamma pair | 49.629% | [49.044, 50.215] | 0.2365 | 1.0000 |
| cache EEG | 50.969% | [50.313, 51.605] | 0.0129 | 0.1672 |
| L only | 50.809% | [50.349, 51.308] | 0.0044 | 0.0666 |
| all eight + L | 50.507% | [49.971, 51.078] | 0.1028 | 1.0000 |

The individual alpha2 result is below chance before correction (49.176%, raw p=.0073) but does not survive Holm (p=.1018); it does not support a positive band effect. No other individual band or group survives correction.

## Exploratory pair and frequency subgroups

No individual pair survives Holm correction across the 243 pairs. The lower-frequency half (split at the median training-frequency geometric mean) has participant-aggregated BA 51.048%, null mean 50.100%, 95% null range 49.270–50.919%, real percentile 99.0%, raw p=.0149 and Holm p=.0448 across the three subgroup tests. However, on the same pair group L-only is 52.172%; paired all-eight minus L-only is −1.124 pp (95% CI −3.270 to +0.684; p=.319). This corrected secondary result therefore does not show a band-specific benefit beyond duration. The both-content-word subgroup is 49.657% (p=.587, Holm=.677); higher-frequency pairs are 50.138% (p=.338, Holm=.677). These are exploratory groupings.

## Input controls

| Control feature input | Mean BA | Subject bootstrap 95% CI | Sign-flip p vs chance | Holm p in six-control family |
|---|---:|---:|---:|---:|
| Gaussian on standardized band features | 49.920% | [49.143, 50.653] | 0.8436 | 1.0000 |
| Band identities shuffled within row | 50.140% | [49.606, 50.677] | 0.6233 | 1.0000 |
| Channels shuffled within each band | 49.785% | [49.192, 50.385] | 0.5023 | 1.0000 |
| Cache Gaussian matched by source channel marginals | 50.445% | [49.845, 51.001] | 0.1583 | 0.7914 |
| Cache temporal shuffle | 49.916% | [49.276, 50.527] | 0.8027 | 1.0000 |
| Cache channel shuffle | 50.653% | [50.002, 51.354] | 0.0790 | 0.4741 |

All six controls are near chance after Holm correction. Static official band vectors have no temporal axis; time shuffling is therefore not defined for those vectors. The temporal shuffle was applied only to cache epochs.

## Participant-level scores

| Subject | Official all-eight bands | L-only | Cache EEG |
|---|---:|---:|---:|
| YAC | 49.367% | 53.058% | 51.124% |
| YAG | 51.240% | 51.873% | 50.227% |
| YAK | 48.489% | 49.195% | 50.861% |
| YDG | 48.489% | 51.752% | 50.492% |
| YDR | 50.488% | 49.877% | 50.598% |
| YFR | 50.844% | 51.521% | 49.036% |
| YFS | 48.816% | 52.522% | 50.371% |
| YHS | 50.583% | 50.044% | 52.082% |
| YIS | 51.458% | 51.393% | 49.725% |
| YLS | 51.574% | 50.075% | 52.343% |
| YMD | 48.925% | 50.306% | 52.122% |
| YMS | 48.743% | 50.578% | 52.552% |
| YRH | 50.492% | 51.609% | 48.011% |
| YRK | 50.003% | 50.468% | 53.336% |
| YRP | 48.602% | 50.475% | 51.585% |
| YSD | 51.797% | 50.115% | 48.858% |
| YSL | 50.201% | 49.455% | 51.551% |
| YTL | 52.364% | 50.243% | 52.567% |

## Support, scaling, and interpretation

All eight FFD direct vectors had 105 electrode values for every candidate cache row in every subject: zero rows with a wholly missing vector and zero nonfinite scalar values. The official direct FFD fields correspond to the first fixation, matching the exact cache fixation-selection rule. Unfixated words are not cached candidate rows; feature vectors are not synthesized for them. The data files and accessible documentation did not state the Hz boundaries for t1/t2/a1/a2/b1/b2/g1/g2, so no frequency ranges or physiological band labels are asserted.

The primary scaler and imputation statistics were fitted on training-participant rows only. The separate unlabeled per-participant scaling sensitivity is transductive: all unlabeled epochs from each held-out participant contributed to that participant's scaler. In this sensitivity, all-eight mean BA is 50.080% (95% CI 49.465–50.752) and L-only is 50.862% (CI 50.264–51.438); the interpretation is unchanged.

The all-eight primary result is within the full-pipeline permutation null and below L-only. Under the preregistered rule this supports **no detectable band-specific word-identity information beyond duration by this linear design**. The cache-derived primary clears its label-permutation null under train-only scaling, but the matched duration baseline is essentially equivalent; it is not evidence of duration-independent identity decoding. No E1 run was warranted.

Reproducibility: frozen design and pair identity check are `band_pairwise_design.md`, `band_pairwise_design.json`, and `pair_identity_verification.json`; full run config/metrics and post-fit group aggregation are `band_pairwise_config.json`, `band_pairwise_metrics.json`, and `derived_pairwise_summaries.json`. The first pilot attempt is retained but invalid for the intended 3-subject pilot scope; corrected pilot attempt 2 is recorded separately. See `experiment_log.md` for deviations and run commands.
