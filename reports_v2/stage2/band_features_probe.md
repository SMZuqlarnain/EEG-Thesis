# Official band-feature feasibility probe (exploratory)

All models use within-subject sentence-disjoint 70/15/15 splits (seed 20261211), train-only median imputation/z-scoring, Ridge/RidgeClassifier, and alpha selected on validation only. Direct FFD band vectors were used for rows with nonempty 105-channel values. Four subjects only; all tests are exploratory.

| Feature | Valid rows YAC/YSL/YTL/YDR | Word length R² mean [95% CI] | First-word BA mean [95% CI] | Content/function BA mean [95% CI] | Matched pair per subject | Pair BA mean [95% CI] |
|---|---|---:|---:|---:|---|---:|
| t1 | 3269 / 5641 / 5437 / 3666 | -0.0045 [-0.0107,-0.0003] | 0.518 [0.483,0.554] | 0.501 [0.490,0.512] | president/to; as/with; by/from; a/was | 0.415 [0.275,0.637] |
| t2 | 3269 / 5641 / 5437 / 3666 | -0.0013 [-0.0030,0.0005] | 0.537 [0.496,0.577] | 0.517 [0.499,0.541] | president/to; as/with; by/from; a/was | 0.558 [0.446,0.688] |
| a1 | 3269 / 5641 / 5437 / 3666 | -0.0015 [-0.0033,0.0003] | 0.485 [0.408,0.562] | 0.502 [0.475,0.543] | president/to; as/with; by/from; a/was | 0.766 [0.632,0.910] |
| a2 | 3269 / 5641 / 5437 / 3666 | -0.0013 [-0.0027,0.0001] | 0.558 [0.507,0.588] | 0.513 [0.510,0.516] | president/to; as/with; by/from; a/was | 0.532 [0.358,0.688] |
| b1 | 3269 / 5641 / 5437 / 3666 | -0.0014 [-0.0029,0.0001] | 0.576 [0.509,0.643] | 0.523 [0.493,0.567] | president/to; as/with; by/from; a/was | 0.559 [0.500,0.618] |
| b2 | 3269 / 5641 / 5437 / 3666 | -0.0014 [-0.0050,0.0011] | 0.582 [0.491,0.675] | 0.495 [0.482,0.508] | president/to; as/with; by/from; a/was | 0.592 [0.458,0.725] |
| g1 | 3269 / 5641 / 5437 / 3666 | -0.0019 [-0.0034,-0.0003] | 0.522 [0.457,0.586] | 0.519 [0.506,0.532] | president/to; as/with; by/from; a/was | 0.595 [0.528,0.664] |
| g2 | 3269 / 5641 / 5437 / 3666 | -0.0014 [-0.0025,0.0001] | 0.492 [0.449,0.541] | 0.502 [0.494,0.512] | president/to; as/with; by/from; a/was | 0.414 [0.175,0.653] |
| all_eight | 3269 / 5641 / 5437 / 3666 | -0.0008 [-0.0029,0.0015] | 0.588 [0.447,0.685] | 0.506 [0.487,0.524] | president/to; as/with; by/from; a/was | 0.607 [0.500,0.800] |

## Matched-frequency pair and full-pipeline permutation null

The pair for each participant was selected from training rows only: both words occurred at least five times and training-count ratio ≤1.25, minimizing log frequency ratio. The eight-band concatenated feature model was tested with 200 full-pipeline permutations per subject. For each permutation, labels were globally shuffled within train, validation, and test partitions separately (preserving each partition's class balance); alpha selection and classifier fitting were repeated, and the permuted test labels were scored. Shuffling within sentence was rejected after audit because singleton pair occurrences made the null nearly unchanged from real labels.

| Subject | Pair | Test BA | Null mean | Null 2.5–97.5% | Real percentile | Upper-tail p |
| YAC | president vs to | 0.500 | 0.481 | [0.000, 1.000] | 72.0% | 0.682 |
| YSL | as vs with | 0.500 | 0.487 | [0.125, 0.875] | 67.0% | 0.582 |
| YTL | by vs from | 0.900 | 0.538 | [0.100, 0.900] | 99.5% | 0.104 |
| YDR | a vs was | 0.528 | 0.512 | [0.250, 0.750] | 59.0% | 0.488 |

No subject's matched-frequency score has a permutation p<.05; the YTL 0.90 result has a broad null reaching 0.90 and p=.104. For the four-subject mean across the eight-band pair, observed BA is 0.607. Individual bands have small positive/negative word-length R² near zero and sometimes elevated first-word/content BA; with one held-out sentence split per subject and no corrected band-wise tests, these do not establish a replicable band effect.

## Structure, missingness, key alignment, and band ranges

The source exposes 80 EEG-related word fields: five fixation measures (FFD, SFD, GD, GPT, TRT) × eight suffixes (t1, t2, a1, a2, b1, b2, g1, g2), each with a direct and `_diff` variant. The direct vectors are 105×1 float64 (105 electrodes); `_diff` vectors are 48×1 float64. MATLAB encodes empty fields using the `MATLAB_empty` attribute and a two-element uint64 shape marker; these are missing values, not feature values. The direct FFD features are keyed by the word's index in each sentence and map exactly to cached `(sentence_id, word_id)` keys for the four verified subjects. Some numeric feature vectors contain NaNs and zeros; zeros are retained as stored numeric values. The source files do not provide documented Hz boundaries or units for these suffixes; no physiological band ranges are inferred. The `_diff` semantics also remain undocumented from these files.


## Comparison with duration-only baselines

The baseline is the last nonzero cache sample (capped at 250), which was exactly validated against min(source length, 250) on all four subjects. This is the padding-visible duration cue; it cannot distinguish lengths above 250 samples. The matched pair is selected from the training sentences with the same frequency rule as for band models.

| Subject | Target | Eight-band BA/R² | Duration-only BA/R² | Baseline |
| YAC | Word length R² | 0.0028 | -0.0005 | train-mean R²=-0.0001 |
| YAC | First word BA | 0.370 | 0.468 | chance BA=.500 |
| YAC | Content/function BA | 0.530 | 0.589 | chance BA=.500 |
| YAC | Pair president, to BA | 0.500 | 0.750 | pair prior BA=.500 |
| YSL | Word length R² | -0.0034 | 0.0013 | train-mean R²=-0.0025 |
| YSL | First word BA | 0.679 | 0.610 | chance BA=.500 |
| YSL | Content/function BA | 0.518 | 0.522 | chance BA=.500 |
| YSL | Pair as, with BA | 0.500 | 0.625 | pair prior BA=.500 |
| YTL | Word length R² | -0.0001 | 0.0144 | train-mean R²=-0.0000 |
| YTL | First word BA | 0.691 | 0.497 | chance BA=.500 |
| YTL | Content/function BA | 0.486 | 0.574 | chance BA=.500 |
| YTL | Pair by, from BA | 0.900 | 0.100 | pair prior BA=.500 |
| YDR | Word length R² | -0.0023 | -0.0011 | train-mean R²=-0.0030 |
| YDR | First word BA | 0.613 | 0.591 | chance BA=.500 |
| YDR | Content/function BA | 0.489 | 0.543 | chance BA=.500 |
| YDR | Pair a, was BA | 0.528 | 0.417 | pair prior BA=.500 |

## Field names and missing-value counts

Field names are the full cross-product listed below. For each fixation measure, direct fields are the eight suffixes; every one also has an `_diff` form:

- FFD: `FFD_t1`, `FFD_t2`, `FFD_a1`, `FFD_a2`, `FFD_b1`, `FFD_b2`, `FFD_g1`, `FFD_g2`; `_diff` counterparts for all eight.
- SFD: `SFD_t1`, `SFD_t2`, `SFD_a1`, `SFD_a2`, `SFD_b1`, `SFD_b2`, `SFD_g1`, `SFD_g2`; `_diff` counterparts for all eight.
- GD: `GD_t1`, `GD_t2`, `GD_a1`, `GD_a2`, `GD_b1`, `GD_b2`, `GD_g1`, `GD_g2`; `_diff` counterparts for all eight.
- GPT: `GPT_t1`, `GPT_t2`, `GPT_a1`, `GPT_a2`, `GPT_b1`, `GPT_b2`, `GPT_g1`, `GPT_g2`; `_diff` counterparts for all eight.
- TRT: `TRT_t1`, `TRT_t2`, `TRT_a1`, `TRT_a2`, `TRT_b1`, `TRT_b2`, `TRT_g1`, `TRT_g2`; `_diff` counterparts for all eight.

`MATLAB_empty=1` is used for unfixated-word FFD fields and for fixation-measure values that are undefined for that word (for example, SFD when there is no second fixation). These empty arrays are represented by a 2-element uint64 shape marker and are not feature values. Fixed-word direct arrays are 105×1 float64; fixed-word `_diff` arrays are 48×1 float64. FFD_t1 is populated for every fixated word in these files. Numeric vectors also contain sparse NaNs and zeros; these are not converted to the empty marker. The exact per-field, per-subject counts are in `band_inventory.json`.

| Subject | Source words | Fixated words | Unfixated words | Empty FFD_t1 among unfixated | Empty SFD_t1 among fixated | Numeric FFD_t1 NaN fraction | Numeric FFD_t1 zero fraction |
| YAC | 4951 | 3274 | 1677 | 1677 | 833 | 0.00153 | 0.00951 |
| YSL | 6828 | 5645 | 1183 | 1183 | 1929 | 0.00071 | 0.00952 |
| YTL | 6828 | 5438 | 1390 | 1390 | 1870 | 0.00018 | 0.00952 |
| YDR | 6828 | 3668 | 3160 | 3160 | 1220 | 0.00055 | 0.00952 |