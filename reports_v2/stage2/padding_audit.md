# Padding and duration confound audit (four verified subjects)

True first-segment length L is obtained from each verified source file. Percent zero-padded is the share of cache rows whose L<250; truncated is L>250. The visible length feature uses the last nonzero cache sample and is capped at 250.

| Subject | Rows | Zero-padded | Truncated | Mean padded fraction | L quantiles (samples: min/p5/p25/p50/p75/p95/max) | Mean segment / pad duration estimate (ms) |
|---|---:|---:|---:|---:|---|---:|
| YAC | 3269 | 94.71% | 5.26% | 0.545 | 51 / 58 / 79 / 103 / 129 / 255 / 1117 | 120.2 / 136.3 |
| YSL | 5641 | 96.28% | 3.62% | 0.504 | 51 / 68 / 90 / 113 / 145 / 231 / 976 | 126.9 / 126.0 |
| YTL | 5437 | 93.95% | 5.92% | 0.462 | 51 / 62 / 92 / 124 / 168 / 260 / 648 | 138.2 / 115.4 |
| YDR | 3666 | 99.45% | 0.55% | 0.590 | 51 / 60 / 78 / 95 / 119 / 170 / 560 | 102.9 / 147.8 |

## Length associations

Subject-level Spearman correlations with word length and log training frequency, and point-biserial association with content/function status:

| Target | Subject effects | Mean | Subject-bootstrap 95% CI |
| word_length_chars | 0.060, 0.108, 0.140, 0.082 | 0.098 | [0.071, 0.125] |
| log1p_train_frequency | -0.154, -0.106, -0.159, -0.057 | -0.119 | [-0.157, -0.081] |
| content_word_indicator | 0.130, 0.056, 0.111, 0.057 | 0.089 | [0.057, 0.120] |

## Duration-only fixed subject split

Training participants: YAC, YAG, YAK, YDG, YDR, YFR, YFS, YHS, YIS, YLS, YMD, YMS, YRH, YRK; validation: YRP, YSD; test: YSL, YTL. Visible-length proxy exactly matched min(source L,250) for all verified rows (YAC, YSL, YTL, YDR); rows with L≤250 were exact. Test word-length R² was -0.0111 versus train-mean -0.0145 (alpha 1000000). First-word balanced accuracy was 0.5371 (chance 0.5; alpha 0.1). Duration-only word-identity metrics were top-1 0.0394, top-5 0.1264, MRR 0.0861; train-frequency prior was top-1 0.0394, top-5 0.1257, MRR 0.0860. The identity candidate set is 2,387 training words; all test rows were in-vocabulary. L is right-censored at 250, so this tests the padding-visible cue, not true length for truncated rows.

## Padding-aware within-subject reruns

Sentence-disjoint per-subject Ridge models used the same 70/15/15 sentence split and validation-only alpha selection as the Stage 1 controls. Feature variants: summary, 10 equal time-window channel means, every-10th-sample; each tested on the full padded 250 samples and on non-padded samples only, with and without log L. 95% intervals below resample subjects; exact two-sided sign-flip tests are over four subjects; Holm correction covers all 24 target-by-feature variants. No adjusted result crosses .05 (minimum exact sign-flip p is .125 with n=4).

| Feature / padding treatment | Mean word-length ΔR² over train-mean | 95% CI | Holm p | Mean first-word BA | 95% CI | Holm p |
| summary|full_250 | 0.0002 | [-0.0046, 0.0045] | 1.000 | 0.534 | [0.470, 0.605] | 1.000 |
| summary|full_250_plus_logL | -0.0054 | [-0.0180, 0.0035] | 1.000 | 0.513 | [0.475, 0.549] | 1.000 |
| summary_plus_10_windows|full_250 | 0.0143 | [0.0011, 0.0274] | 1.000 | 0.565 | [0.513, 0.617] | 1.000 |
| summary_plus_10_windows|full_250_plus_logL | 0.0142 | [0.0011, 0.0274] | 1.000 | 0.565 | [0.514, 0.617] | 1.000 |
| summary_plus_every_10th|full_250 | 0.0079 | [0.0009, 0.0149] | 1.000 | 0.503 | [0.466, 0.542] | 1.000 |
| summary_plus_every_10th|full_250_plus_logL | 0.0077 | [0.0009, 0.0145] | 1.000 | 0.533 | [0.503, 0.563] | 1.000 |
| summary|nonpadded | 0.0001 | [-0.0041, 0.0037] | 1.000 | 0.535 | [0.463, 0.593] | 1.000 |
| summary|nonpadded_plus_logL | 0.0001 | [-0.0041, 0.0037] | 1.000 | 0.535 | [0.463, 0.593] | 1.000 |
| summary_plus_10_windows|nonpadded | 0.0073 | [0.0012, 0.0134] | 1.000 | 0.589 | [0.563, 0.615] | 1.000 |
| summary_plus_10_windows|nonpadded_plus_logL | 0.0072 | [0.0012, 0.0133] | 1.000 | 0.591 | [0.566, 0.615] | 1.000 |
| summary_plus_every_10th|nonpadded | 0.0059 | [0.0009, 0.0109] | 1.000 | 0.581 | [0.535, 0.618] | 1.000 |
| summary_plus_every_10th|nonpadded_plus_logL | 0.0059 | [0.0009, 0.0109] | 1.000 | 0.581 | [0.535, 0.618] | 1.000 |

## Interpretation

94–99.5% of epochs are zero-padded. The loader computes each channel's mean and standard deviation over all 250 samples, including zero padding; it then subtracts that mean, divides by the full-row standard deviation (floor 0.001), and clips. Thus padding is no longer zero after demeaning (tail values equal −mean); short segments also have valid-region amplitude rescaled by the full-window standard deviation. Padding clearly provides a visible duration cue, but the duration-only identity model is nearly indistinguishable from the training-frequency prior. Word-length R² and first-word BA remain exploratory across four subjects; no padding-aware target survives Holm correction. Non-padded 10-window first-word BA averages near 0.59, but subject-bootstrap intervals/Holm tests are weak with n=4. No evidence here supports a word-identity gain from padding alone; padding may still modulate amplitude features and should be removed or explicitly controlled in future models.


## Comparison with earlier Stage 1 values (10-window feature)

| Subject | Stage 1 C2 R² | Stage 2 padded C2 R² | Stage 2 non-padded C2 R² | Stage 1 C3b BA | Stage 2 padded C3b BA | Stage 2 non-padded C3b BA |
| YAC | -0.0002 | -0.0002 | -0.0017 | 0.518 | 0.512 | 0.563 |
| YSL | 0.0258 | 0.0244 | 0.0137 | 0.604 | 0.615 | 0.563 |
| YTL | 0.0028 | 0.0224 | 0.0049 | 0.640 | 0.619 | 0.615 |
| YDR | -0.0023 | -0.0026 | -0.0010 | 0.451 | 0.515 | 0.615 |

These comparisons use the same stored sentence partition protocol. The non-padded 10-window first-word score rises for YAC and YDR, falls slightly for YSL and YTL, and averages .589 across the four. Word-length R² values remain close to the train-mean reference. The pattern is heterogeneous and the four-subject Holm-adjusted tests are not significant.
