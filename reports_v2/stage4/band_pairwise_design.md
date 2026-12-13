# Stage 4 band-feature pairwise design (frozen before fitting)

This design inherits all six Stage 3 leave-subject-group-out folds and the exact 243 saved matched-frequency, length-matched pair-folds. The exact vocabulary and trial-support rules are defined by `reports_v2/stage3/pairwise_design.json`; this file was frozen before any Stage 4 band-feature fitting.

## Pair and model protocol

Use only the official FFD direct band fields because the source/cache cross-match shows the cache selects the first rawEEG fixation segment and FFD fields describe the first fixation. Use eight 105-electrode fields: FFD_t1/t2/a1/a2/b1/b2/g1/g2. Drop and count rows with empty or non-finite required vectors. No frequency ranges are assumed here; see the cited Stage 4 timing/source documentation only if boundaries are documented there.

Reuse the saved six folds, training-only vocabulary, pair eligibility and validation-only alpha selection (ridge on ±1 labels, zero threshold; alpha grid [0.01,0.1,1,10,100]). A feature set/fold drops a pair if missing vectors leave fewer than 50 test examples per word or either validation class is absent. Report actual support and confirm pair identity against the 243-record Stage 3 inventory.

Primary scaling uses feature means/SDs fitted on training-participant rows only, then applies those statistics to validation and test. A participant-wise unlabeled scaling run is a labeled transductive sensitivity. Aggregate BA over pair-folds within participant; participants are the bootstrap unit. At least 200 full-pipeline permutations shuffle labels separately within each training and validation participant, redo validation-selected alpha/fitting, and leave test labels untouched.

## Feature sets and controls

Primary: all eight bands. Secondary: each band individually; four two-band groups (theta, alpha, beta, gamma); cache-derived non-padded summary plus ten windows; L-only; all-eight plus L. Use subject-level two-sided sign-flip tests versus BA=.5 and Holm correction across these 15 secondary feature sets; cache+L is the separate Stage 3 sensitivity. Gaussian control inputs are iid normal and pass through the same train-only feature scaling (unit location/variance); band-shuffling permutes band identity across band blocks within electrode, and channel-shuffling permutes electrode order. Time shuffling is not defined for static word-level band vectors; it is applied to cache epochs as a temporal control. Holm-correct the six control variants as their own exploratory family.

## Power and interpretation

The pilot uses three held-out subjects and ten permutations solely to expose schema/aggregation defects. After it passes, the full analysis runs once with 200 permutations. Realized MDE is `(1.959964 + 0.841621) × SD(null participant-aggregate BA)`, reported in percentage points. The null statistic is already averaged over the 18 independent held-out participants; do not divide by √18 a second time. Pair overlap and 200-draw tail resolution remain limitations. Evidence requires all-eight above the full-pipeline permutation null and above L-only. Within-null or at/below L-only means no detectable band-specific word information. E1 is permitted only if both comparisons favor all-eight.

The Stage 3 primary pair inventory contains 243 pair-folds; the run must programmatically assert exact pair identities before fitting. No test scores may inform any selection.
