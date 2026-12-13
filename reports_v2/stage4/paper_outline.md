# Paper outline and evidence map

## Abstract
- Report the six-fold subject-disjoint neural word retrieval comparison with the training-frequency baseline (Table 1; `reports_v2/final_results.md`).
- Report source-to-cache verification for all 18 subjects and verified 500 Hz/500 ms allocated axis (Table 2; `stage4/crossmatch_all.md`, `stage4/sampling_rate_final.md`).
- Report no detectable band-specific matched-frequency pair decoding beyond duration (Table 5; `stage4/band_pairwise_results.md`).

## Introduction
- Motivate lexical identity decoding from fixation-locked EEG as a testable retrieval task; describe the study as a single-corpus evaluation, not a general claim that EEG contains no lexical information.
- State the main question as whether tested models recover identity beyond training-frequency and duration cues (Tables 1 and 5).

## Methods
- Dataset and provenance: ZuCo 2.0 NR, 18 subjects; source/cache direct cross-match, exact keys and normalized word strings; first raw fixation segment, crop to 250 samples, pad if short (79,509 rows; Table 2; Stage 4 crossmatch reports).
- Timing: paper §3.5 and OSF data-format wiki establish 500 Hz and duration ticks at 2 ms/sample; explain the 250-sample allocated 500 ms axis and variable observed segment lengths (Table 7; `sampling_rate_final.md`).
- Retrieval: training-only vocabulary, six leave-subject-group-out folds, validation-only selection; historical neural results and priors (Table 1; unchanged `final_results.md`).
- Controls: C1–C5, padding analysis, corrected full-pipeline label permutation (Tables 3–4; `stage1/controls_results.md`, `stage2/padding_audit.md`).
- Pairwise bands: 243 pair-folds, 18 participants, FFD eight-field vectors, training-only scaling primary, 200 train/validation permutations; define subject bootstrap, Holm families, controls and MDE (Tables 5–6; frozen `band_pairwise_design.md`).

## Results
1. **Word retrieval:** neural models remain at the training-frequency prior in subject-disjoint and unseen-sentence evaluation (Table 1; `final_results.md`).
2. **Alignment and timing:** all 18 subjects Case 1; 79,509 rows, k=0 and near-exact same-key correlations; 500 Hz documented (Table 2; `crossmatch_all.md`, `sampling_rate_final.md`).
3. **C1–C5 and padding:** C1 passes; word-length and relative-position controls show no Holm-significant effects; C3b is weak sentence-boundary decodability; C4 finds shared time-locked but not word-specific structure; padding is prevalent and duration-only identity is near the frequency prior (Tables 3–4; Stage 1/2 reports).
4. **Matched-frequency pairwise result:** all-eight bands are within their full-pipeline null and below duration-only; cache features clear the label null but not duration-only; no individual pair survives Holm (Table 5; `band_pairwise_results.md`).
5. **Ablations and controls:** individual bands/groups, Gaussian, band identity shuffle, channel shuffle, and cache time/channel shuffles do not establish robust above-null effects after correction (Table 6; same report).
6. **Stage 3 sensitivity:** strict training-only scaling does not change the duration-controlled conclusion; disclose Stage 3 duplicated scoring pass and transductive scaling (Table 5; `band_pairwise_results.md`, `experiment_log.md`).

## Discussion and limitations
- Interpret only as no detectable identity information under these candidate, split, and linear-model designs; do not infer absence of all word-level EEG signal.
- Limitations: one dataset; no strong positive lexical-identity control; simple hand-engineered/linear features; many padded epochs and no pre-fixation baseline; pair overlap; finite permutation count; band suffix Hz boundaries not documented; earlier Stage 3 procedural deviations.

## Figures to produce
- Figure 1: study pipeline and six-fold subject-disjoint split.
- Figure 2: neural top-1/top-5/MRR against training-frequency prior by fold.
- Figure 3: subject-level source/cache cross-match correlation and offset distribution.
- Figure 4: C3b offset curve and C4 same-word/different-word/null correlations.
- Figure 5: primary band-feature permutation distribution with observed score, L-only, and subject-level points.
- Figure 6: per-band/group ablation results with subject-bootstrap intervals.

## Reproducibility statement
Use the pinned `reports_v2/requirements.txt` and Python 3.11.9 environment. Stage 4 configs, metrics, run logs, scripts, downloaded source-file IDs/sizes/hashes, and exact commands are listed under `reports_v2/stage4/` and `README_v2.md`. Earlier runs retain `git_commit: null`; Stage 4 work is locally committed with the hash recorded in the README.
