# Plan for a confirmatory official band-feature study

## Data and feature definition

Use the ZuCo 2.0 normal-reading MATLAB results files and the word-level vectors directly. The currently inspected direct fields are `FFD_<band>`, `SFD_<band>`, `GD_<band>`, `GPT_<band>`, and `TRT_<band>` for suffixes `t1`, `t2`, `a1`, `a2`, `b1`, `b2`, `g1`, `g2`; they are keyed by sentence and word index and contain 105-channel vectors when populated. Also preserve the `_diff` fields as a separate feature family until the dataset documentation establishes their meaning. Do not assign frequency boundaries or call the suffixes physiological bands without an authoritative field definition. Treat MATLAB-empty markers as missing and retain numeric zeros/NaNs according to a preregistered imputation rule.

For the cache-derived comparison, use fixation-locked time samples only after removing zero padding; compare with official FFD band vectors on the same matched word keys. The source rawEEG segment is the first fixation segment in these verified subjects. Keep any duration measure out of the primary model and report it as a separate duration-only baseline and as an explicit covariate ablation.

## Tasks

1. **Matched-frequency pairwise word discrimination:** choose pairs using training-participant counts only, require minimum support for each word, constrain their training-frequency ratio (e.g. ≤1.25), and report balanced accuracy/top-1 with 50% chance. Add subject-specific pair choices and the exact counts.
2. **Content-word retrieval:** define content/function labels from a frozen stopword or POS resource. If official POS annotations are present, make POS a separate target rather than silently substituting a stopword heuristic.
3. **Coarse word targets:** character length and relative sentence position; include POS only if verified annotations exist.
4. **Word identity:** a restricted candidate-vocabulary retrieval result can be secondary. Report candidate support, training-frequency prior, and a matched-frequency pair task as the main lexical comparison.

## Split and selection protocol

- **Within subject:** fixed 70/15/15 sentence-disjoint train/validation/test partitions using Stage 2 seed `20261211`; one sentence cannot appear in multiple partitions. Fit one model per participant. Bootstrap and permutation uncertainty at the participant level.
- **Cross subject:** reuse the existing 14-train / 2-validation / 2-test participant split. Use validation participants only for feature, alpha, and checkpoint selection; report the held-out participants once. Keep sentences grouped if stimulus identity can recur across subjects, and add a stricter sentence-disjoint cross-subject sensitivity if sufficient independent sentences remain.
- Feature imputation and z-scoring are estimated from training data only. Select ridge/logistic regularization on validation participants or validation sentences only. Freeze all choices before test evaluation.

## Feature ablations

Compare (a) broadband raw EEG after padding removal where source sampling metadata permit a defined window, (b) each of the eight supplied sub-band feature vectors separately, (c) theta-like pair, alpha-like pair, beta-like pair, gamma-like pair only after official ranges are verified, (d) all eight together, and (e) direct and `_diff` features as separate families. Until definitions are verified, call these by their literal suffixes rather than by named frequency bands. Include feature-count-matched controls and train-only dimensionality reduction where needed.

## Controls and inference

- Duration-only feature and prior baseline for each task.
- Balanced-label or training-prior baseline for retrieval, with same candidate vocabulary.
- At least 1,000 full-pipeline label permutations for primary pairwise results; permute within each pre-established split, preserve partition class counts, and rerun validation-based selection, class weighting, and fitting.
- Gaussian noise matched to per-channel training mean/variance, temporal shuffle, channel shuffle, sentence-label shuffle, and label permutation controls.
- Holm correction across preregistered primary task × feature-family comparisons; subject-bootstrap intervals and exact or Monte Carlo sign-flip tests on subject-level effects.
- Padding-only versus non-padded source segment features and matched-L analyses to distinguish EEG content from duration cues.

## Files and feasibility

Four subjects are verified locally: YAC, YSL, YTL, YDR. The partial YMS file is permanently excluded and was moved outside `data/source_pilot/`; it is not analyzed. For a future study omitting YMS, the fixed split would need a documented adjustment: 11 remaining training participants plus the two validation participants require 13 additional complete NR files; retain YSL/YTL as the held-out test participants. No additional files are downloaded in this stage. The official feature vectors are small compared with raw EEG; data prep should fit in minutes per subject, and regularized linear analyses are expected to run on CPU in minutes to tens of minutes, depending on the number of permutations and pairwise candidate sets. Verify available disk and file sizes before any future transfer.

## Gate before a full study

Obtain an authoritative description of the suffixes, `_diff` construction, feature units, and missing-value semantics. Freeze the pair-selection and target definitions, preregister the primary comparison and correction family, and confirm candidate supports on training/validation only. The current four-subject probe is exploratory and is insufficient for claims about generalization.
