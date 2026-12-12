# Multiplicity-adjusted C3/C3b results

Holm correction uses the full prespecified test families. C3 has 30 tests (2 targets × 3 feature sets × 5 offsets). C3b has 30 tests: 18 estimable balanced-accuracy tests against 0.5 (first/last word × 3 feature sets × 3 valid offsets) plus 12 paired subject-bootstrap comparisons (k=0 vs. adjacent estimable offsets). Structurally unsupported offsets are omitted. Paired intervals and tests resample subjects, not trials. All p-values below are Holm-adjusted unless identified otherwise. Raw and adjusted values are in `multiple_comparison_adjustments_final/metrics.json`.

## C3: adjusted sign-flip p-values vs. training-mean baseline

| Target | Features | k=−2 | k=−1 | k=0 | k=+1 | k=+2 |
|---|---|---:|---:|---:|---:|---:|
| Word length | Summary | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Relative position | Summary | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Word length | Summary + 10 windows | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Relative position | Summary + 10 windows | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Word length | Summary + every 10th | 1.000 | 1.000 | 1.000 | .267 | 1.000 |
| Relative position | Summary + every 10th | 1.000 | .231 | 1.000 | 1.000 | 1.000 |

No C3 result survives correction. In particular, the exploratory relative-position k=−1 effect is not significant after Holm correction (`p_adj=.231`).

## C3b: adjusted balanced-accuracy p-values vs. chance (.5)

| Target | Features | k=−2 | k=−1 | k=0 | Other offsets |
|---|---|---:|---:|---:|---|
| First word | Summary | 1.000 | 1.000 | 1.000 | +1/+2 structurally unavailable |
| First word | Summary + 10 windows | .112 | .147 | .0028 | +1/+2 structurally unavailable |
| First word | Summary + every 10th | .947 | .272 | .0552 | +1/+2 structurally unavailable |
| Last word | Summary | not estimable | not estimable | .030 | −1/−2 structurally unavailable |
| Last word | Summary + 10 windows | not estimable | not estimable | .031 | −1/−2 structurally unavailable |
| Last word | Summary + every 10th | not estimable | not estimable | .0028 | −1/−2 structurally unavailable |

## C3b: paired subject-bootstrap offset comparisons

The difference is BA(k=0) minus BA(the adjacent offset). Paired bootstrap CI is the 95% percentile interval over 18 subjects; the final column is Holm-adjusted over all 30 C3b tests.

| Target | Features | Comparison | Mean ΔBA [95% CI] | Raw bootstrap p | Adjusted p |
|---|---|---|---:|---:|---:|
| First word | Summary | 0 vs −1 | +.0154 [−.0201, +.0491] | .38300 | 1.000 |
| First word | Summary | 0 vs −2 | +.0154 [−.0255, +.0535] | .44902 | 1.000 |
| First word | Summary + 10 windows | 0 vs −1 | +.0116 [−.0270, +.0470] | .54659 | 1.000 |
| First word | Summary + 10 windows | 0 vs −2 | +.0200 [−.0243, +.0608] | .35945 | 1.000 |
| First word | Summary + every 10th | 0 vs −1 | +.0119 [−.0387, +.0625] | .64294 | 1.000 |
| First word | Summary + every 10th | 0 vs −2 | +.0269 [−.0035, +.0598] | .09622 | 1.000 |
| Last word | Summary | 0 vs +1 | +.0533 [+.0292, +.0784] | .00003 | .00087 |
| Last word | Summary | 0 vs +2 | +.0375 [+.0150, +.0593] | .00108 | .02808 |
| Last word | Summary + 10 windows | 0 vs +1 | +.0259 [−.0104, +.0606] | .15310 | 1.000 |
| Last word | Summary + 10 windows | 0 vs +2 | +.0364 [−.0009, +.0725] | .05200 | .88399 |
| Last word | Summary + every 10th | 0 vs +1 | +.0377 [+.0071, +.0682] | .01596 | .28728 |
| Last word | Summary + every 10th | 0 vs +2 | +.0558 [+.0352, +.0783] | .00001 | .00030 |

The first-word k=0 versus k=−1/−2 paired comparisons do not survive correction. Last-word detection favors k=0 over some positive offsets, consistent with no symmetric nonzero shift. These are weak sentence-boundary controls; they do not establish precise word-locked timing.

## C5 sentence-level permutation audit (separate from Holm families)

The corrected audit ran 200 complete permuted pipelines on a fixed-seed eight-subject subset. For each replicate, one pseudo-positive word was sampled within each sentence; permuted labels were used for training, validation-based alpha selection, and test scoring. Real outcomes were refit separately on the same participants with the same pipeline. The empirical p-values below were not added to the C3/C3b Holm family.

| Target | Features | Null mean BA | 95% permutation range | Matched real BA | Real percentile | Empirical p |
|---|---|---:|---:|---:|---:|---:|
| First word | Summary + 10 windows | 50.12% | 47.97–52.47% | 56.40% | 100% | .00498 |
| First word | Summary + every 10th | 50.15% | 48.27–52.34% | 55.30% | 100% | .00498 |
| Last word | Summary + 10 windows | 50.12% | 47.97–52.47% | 54.94% | 100% | .00498 |
| Last word | Summary + every 10th | 50.15% | 48.27–52.34% | 52.00% | 94.5% | .05970 |

The null-mean bootstrap intervals include chance. The old 53.2% result is invalid as a null because only its training labels were shuffled; real validation labels chose alpha and real test labels were scored. The corrected null is approximately 50%, while matched real first-word BA remains higher for both feature sets. See `C5_permutation_audit/metrics.json` and `audit.md`.
