# Final results: ZuCo 2.0 word-level EEG retrieval (v2)

> **Stage 3 conclusion:** Direct source cross-match verifies sample-domain cache alignment for YAC, YSL, YTL, and YDR only; the other 14 (including permanently dropped YMS) are unverified. The physical sample rate remains unresolved (plausible 500–1,000 Hz). The matched-frequency pairwise primary was 50.64% BA (18 participants) vs. 50.03% permutation-null mean [49.58, 50.63], p=.0249, with a 50.07–51.22% participant-bootstrap CI. Its +0.64-point effect was smaller than the 0.76-point MDE, and L-only scored 50.92% (EEG+L 50.61%); therefore this does not establish word-identity information beyond duration. The all-18 result is conditional on uniform cache construction for the 14 unverified participants. See [`stage3/stage3_summary.md`](stage3/stage3_summary.md) and [`stage3/paper_tables.md`](stage3/paper_tables.md).

> **Stage 2 alignment update (supersedes the Stage 1-only caveat below):** Source-to-cache alignment is verified for YAC, YSL, YTL, and YDR. All 18,013 cached rows match same-key source rawEEG at correlation 1.0; all best offsets are k=0 after exact ties prefer k=0, and every row exceeds its subject's pooled random-source 99th-percentile threshold. The transform is first-segment crop/pad to 250 samples. Sampling rate and physical epoch duration remain estimates; the other 14 participants remain unverified, so cohort-wide results remain conditional.

> **Historical Stage 1 interpretation:** At the time, only YAC had been cross-matched. This paragraph records the Stage 1 conclusions and is superseded for provenance/alignment scope by the Stage 2 update above; its C2-C5 findings remain as reported. C2 word-length decoding is weak. C3b provides a weak sentence-boundary result, with first/last-word curves numerically peaking at k=0; first-word paired comparisons do not distinguish k=0 from k=−1/−2 after correction. The apparent C3 k=−1 relative-position effect is not significant after Holm correction (p_adj=.231). C4 shows consistent time-locked structure but no word-specific structure beyond label-permutation nulls. The earlier 53.2% training-row-only label permutation was invalid because real validation labels chose alpha and real test labels scored the model. In a corrected 200-permutation sentence-level audit on eight subjects, null means were 50.12%/50.15%; matched real first-word balanced accuracy was 56.40%/55.30%. Gaussian noise and temporal shuffling reached chance; channel shuffle retained modest residual accuracy for 10-window features. These results support only weak sentence-boundary decodability. Full Stage 1 results: [controls and gate](stage1/controls_results.md); [adjusted p-values](stage1/adjusted_pvalues.md); [permutation audit](stage1/C5_permutation_audit/audit.md); [YAC source pilot](stage1/pilot/YAC/report.md); [rebuild-plan update](stage1/rebuild_plan_update.md).

## Result in one paragraph

The sanity gate passed, but the validation-selected neural recipe did not escape prior-dominated decoding. Across six subject-disjoint test folds covering all 18 participants, neural models had mean top-1 of 5.91–5.93% against a training-majority baseline of 5.93%; mean top-5 and MRR were slightly lower. Eight neural model families were evaluated across six folds. The final schedule used seed 42 in all folds and seeds 43/44 in folds 1–3, so each neural headline is based on six held-out subject groups and 12 run-seed evaluations per model. The results support failure to demonstrate robust cross-subject word retrieval under this data, candidate set, and recipe. They do **not** establish that EEG or normalized frequency regions contain no word information.

## Protocol and coverage

- Source table: 79,509 stored word-locked epochs, 105 channels × 250 samples, 18 participants. The internal audit found 51,982 rows in the original fixed-vocabulary split; the new fold-specific train-only vocabularies retain 33,163–40,055 training rows and 7,248–10,228 test rows per fold.
- Six consecutive alphabetical test groups contain three participants each. Each fold uses 13 train, 2 validation, and 3 held-out participants, with automated pairwise disjointness assertions. All 18 participants appear in exactly one test group. The six test folds contain 51,392 in-vocabulary trials in total.
- Vocabulary and 300-dimensional fastText prototypes are created from fit-training participants only, with minimum training count 20 and only words with available fastText vectors. Candidate vocabularies vary from 552 to 646 across folds; within a split, the same candidates are used for every model. The separate unseen-sentence split has 521 candidates.
- Neural models: eight epochs, batch size 256, AdamW learning rate 3e-4, weight decay .01, two warmup epochs, gradient clip norm 1.0, and validation-MRR checkpoint selection. All use the Phase 2 validation winner: frozen-prototype softmax/InfoNCE at temperature .05. E1 broadband; E2 fixed concat of four equal normalized-DFT intervals; R0–R3 one interval each; E3 adaptive gate; E5 E3 plus gradient-reversal subject adversary.
- Ridge uses per-channel mean/variance, four normalized-DFT interval powers, and every tenth time sample. Its alpha is chosen from [.1, 1, 10] by validation MRR in each split, then test is evaluated once. The majority baseline ranks classes by training frequency.
- Standard subject-disjoint folds have sentence overlap between training and test participants (348–349 sentence IDs per fold). A separate split holds out 70 sentence IDs, has zero train/test sentence overlap, and evaluates 1,137 in-vocabulary trials from three held-out subjects.
- Seed coverage: seed 42 in six folds; seeds 43 and 44 in folds 1–3. Ridge is deterministic; one validation-selected fit per fold. The unseen-sentence run uses seed 42 only.
- All fold CI values below are percentile bootstrap intervals over six held-out-fold means after averaging available seeds within each fold (20,000 resamples). They are intervals across these folds, not population guarantees.

## Subject-disjoint cross-validation

### Primary retrieval metrics

Values are mean percent with 95% CI across folds.

| Model | Top-1 | Top-5 | MRR |
|---|---:|---:|---:|
| Training majority | 5.93% [5.48, 6.32] | 16.58% [15.22, 17.68] | 11.75% [10.93, 12.36] |
| E1 broadband Transformer | 5.91% [5.48, 6.29] | 16.47% [15.16, 17.53] | 11.65% [10.78, 12.31] |
| E2 fixed four-region concat | 5.93% [5.48, 6.31] | 16.52% [15.20, 17.62] | 11.67% [10.78, 12.34] |
| R0 single region | 5.93% [5.49, 6.31] | 16.46% [15.14, 17.53] | 11.68% [10.80, 12.33] |
| R1 single region | 5.93% [5.48, 6.31] | 16.49% [15.17, 17.57] | 11.64% [10.75, 12.29] |
| R2 single region | 5.93% [5.48, 6.32] | 16.48% [15.19, 17.53] | 11.67% [10.79, 12.32] |
| R3 single region | 5.92% [5.47, 6.31] | 16.52% [15.23, 17.64] | 11.66% [10.78, 12.32] |
| E3 adaptive gate | 5.93% [5.48, 6.32] | 16.42% [15.11, 17.47] | 11.66% [10.78, 12.31] |
| E5 adaptive + adversary | 5.93% [5.49, 6.32] | 16.39% [15.12, 17.42] | 11.67% [10.79, 12.32] |
| Ridge to fastText | 3.12% [2.78, 3.47] | 9.16% [8.27, 9.97] | 6.74% [6.10, 7.32] |

### Additional requested metrics

Macro-F1, balanced accuracy and frequency-balanced accuracy are shown with the same fold-level 95% CIs. Content-word evaluation removes 115 English stopwords from the target trials, while retaining each fold's full shared candidate set. The stopword list is saved at `reports_v2/stopwords_english.txt`.

| Model | Macro-F1 | Balanced accuracy | Frequency-balanced accuracy | Content top-1 | Content top-5 | Content MRR | Unique predictions | Most-common share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training majority | 0.000182 [0.000166, 0.000196] | 0.001627 [0.001568, 0.001708] | 2.30% [2.17, 2.43] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 1.19% [1.15, 1.24] | 1.00 [1.00, 1.00] | 100.00% [100.00, 100.00] |
| E1 broadband Transformer | 0.000192 [0.000175, 0.000203] | 0.001628 [0.001569, 0.001709] | 2.29% [2.17, 2.42] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.01] | 1.11% [1.06, 1.16] | 2.67 [1.83, 3.39] | 99.44% [98.48, 99.95] |
| E2 fixed four-region concat | 0.000183 [0.000167, 0.000197] | 0.001627 [0.001566, 0.001708] | 2.30% [2.17, 2.43] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.01] | 1.11% [1.04, 1.19] | 1.61 [1.06, 2.50] | 99.87% [99.65, 100.00] |
| R0 single region | 0.000188 [0.000174, 0.000198] | 0.001629 [0.001570, 0.001709] | 2.30% [2.17, 2.43] | 0.00% [0.00, 0.00] | 0.01% [0.00, 0.01] | 1.12% [1.06, 1.17] | 2.06 [1.44, 2.67] | 99.90% [99.85, 99.96] |
| R1 single region | 0.000182 [0.000166, 0.000196] | 0.001626 [0.001566, 0.001708] | 2.30% [2.17, 2.43] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 1.11% [1.06, 1.17] | 1.67 [1.17, 2.28] | 99.96% [99.89, 100.00] |
| R2 single region | 0.000183 [0.000167, 0.000197] | 0.001628 [0.001567, 0.001709] | 2.30% [2.17, 2.43] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 1.07% [1.01, 1.14] | 1.50 [1.06, 2.11] | 99.99% [99.98, 100.00] |
| R3 single region | 0.000188 [0.000170, 0.000202] | 0.001632 [0.001575, 0.001710] | 2.30% [2.16, 2.43] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 1.06% [1.01, 1.11] | 1.17 [1.00, 1.39] | 99.34% [98.01, 100.00] |
| E3 adaptive gate | 0.000188 [0.000172, 0.000202] | 0.001629 [0.001569, 0.001711] | 2.30% [2.17, 2.43] | 0.00% [0.00, 0.00] | 0.01% [0.00, 0.01] | 1.10% [1.04, 1.15] | 2.94 [1.72, 4.67] | 99.87% [99.81, 99.94] |
| E5 adaptive + adversary | 0.000190 [0.000177, 0.000206] | 0.001630 [0.001569, 0.001710] | 2.30% [2.17, 2.43] | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 1.08% [1.04, 1.13] | 2.17 [1.50, 2.83] | 99.89% [99.79, 99.98] |
| Ridge to fastText | 0.001019 [0.000712, 0.001402] | 0.001608 [0.001363, 0.001862] | 1.22% [1.10, 1.35] | 0.05% [0.03, 0.06] | 0.35% [0.25, 0.43] | 0.77% [0.71, 0.82] | 301.83 [281.33, 322.17] | 34.53% [31.74, 37.55] |

Neural models predict only 1.17–2.94 words on average across folds; the most common prediction accounts for 99.34–99.99% of neural predictions (E1 is 99.44%). Content-word top-1 is zero for all neural models because their dominant prediction is “the,” which is excluded as a target. Ridge predicts about 302 words on average, but its top-1/top-5/MRR remain below the majority baseline.

### Paired tests against the training-frequency majority

Tests use 10,000 two-sided sign flips on 18 participant-level paired differences after averaging seeds within participant. The p-values are Holm-adjusted within each metric; the small number of subjects limits inference.

| Model | Top-1 Δ pp (Holm p) | Top-5 Δ pp (Holm p) | MRR Δ pp (Holm p) |
|---|---:|---:|---:|
| E1 broadband Transformer | -0.016 [-0.048, +0.004] pp; p=1.0000 | -0.100 [-0.228, +0.020] pp; p=0.5364 | -0.095 [-0.150, -0.046] pp; p=0.0066 |
| E2 fixed four-region concat | -0.004 [-0.007, -0.001] pp; p=1.0000 | -0.056 [-0.165, +0.060] pp; p=0.5364 | -0.075 [-0.132, -0.026] pp; p=0.0156 |
| R0 single region | +0.000 [-0.005, +0.006] pp; p=1.0000 | -0.108 [-0.238, +0.016] pp; p=0.5364 | -0.073 [-0.130, -0.024] pp; p=0.0156 |
| R1 single region | -0.004 [-0.009, +0.000] pp; p=1.0000 | -0.094 [-0.195, +0.016] pp; p=0.5364 | -0.111 [-0.171, -0.060] pp; p=0.0040 |
| R2 single region | +0.001 [+0.000, +0.002] pp; p=1.0000 | -0.090 [-0.176, -0.012] pp; p=0.3227 | -0.083 [-0.134, -0.041] pp; p=0.0063 |
| R3 single region | -0.011 [-0.031, +0.000] pp; p=1.0000 | -0.064 [-0.135, -0.003] pp; p=0.5364 | -0.086 [-0.139, -0.041] pp; p=0.0066 |
| E3 adaptive gate | +0.003 [-0.004, +0.010] pp; p=1.0000 | -0.157 [-0.299, -0.023] pp; p=0.3227 | -0.094 [-0.143, -0.049] pp; p=0.0066 |
| E5 adaptive + adversary | +0.001 [-0.004, +0.006] pp; p=1.0000 | -0.187 [-0.321, -0.059] pp; p=0.1152 | -0.084 [-0.136, -0.038] pp; p=0.0066 |
| Ridge to fastText | -2.821 [-3.070, -2.568] pp; p=0.0009 | -7.385 [-8.201, -6.605] pp; p=0.0009 | -5.010 [-5.429, -4.594] pp; p=0.0018 |

No neural top-1 difference is significant after correction, and no top-5 difference remains significant after correction. Neural MRR is consistently slightly lower than the majority baseline (Holm-adjusted p values are below .016 for all eight neural models); the absolute paired deficits are only about 0.07–0.11 percentage points. The ridge baseline is substantially below majority on all three primary metrics. These paired tests compare the models with a strong frequency prior; they do not test whether any EEG signal exists.

## Unseen-sentence evaluation

This separate run tests three held-out participants on 70 sentences absent from training. It uses one seed, so the hierarchical 95% intervals resample these three subjects and then their trials; they do not capture seed variation.

| Model | Top-1 | Top-5 | MRR | Unique predictions | Most-common share |
|---|---:|---:|---:|---:|---:|
| Training majority | 8.00% [6.04, 10.07] | 20.84% [16.79, 23.90] | 15.25% [12.64, 17.50] | 1 | 100.00% |
| E1 broadband Transformer | 8.00% [6.04, 10.07] | 20.93% [16.82, 23.91] | 15.10% [12.04, 17.45] | 1 | 100.00% |
| E2 fixed four-region concat | 7.83% [5.95, 9.84] | 22.43% [17.41, 25.79] | 15.19% [12.43, 17.48] | 4 | 99.30% |
| R0 single region | 8.00% [6.04, 10.07] | 21.46% [16.91, 24.61] | 15.36% [12.72, 17.63] | 3 | 99.82% |
| R1 single region | 8.00% [6.04, 10.07] | 21.02% [17.41, 23.76] | 15.20% [12.59, 17.47] | 3 | 99.82% |
| R2 single region | 8.00% [6.04, 10.07] | 20.76% [17.27, 23.57] | 15.19% [12.59, 17.52] | 1 | 100.00% |
| R3 single region | 8.00% [6.04, 10.07] | 20.93% [16.91, 24.12] | 15.00% [12.34, 17.36] | 1 | 100.00% |
| E3 adaptive gate | 8.00% [6.04, 10.07] | 21.55% [17.15, 24.60] | 15.37% [12.64, 17.64] | 2 | 99.38% |
| E5 adaptive + adversary | 8.00% [6.04, 10.07] | 21.72% [17.27, 24.89] | 15.48% [12.61, 17.73] | 2 | 99.91% |
| Ridge to fastText | 4.40% [3.17, 5.80] | 12.49% [10.39, 14.61] | 8.92% [7.47, 10.35] | 128 | 33.69% |

Content-word-only results use the same full candidate set and include only non-stopword target trials:

| Model | Content trials | Top-1 | Top-5 | MRR |
|---|---:|---:|---:|---:|
| Training majority | 541 | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 1.32% [1.16, 1.48] |
| E1 broadband Transformer | 541 | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 1.19% [1.03, 1.34] |
| E2 fixed four-region concat | 541 | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 1.25% [1.10, 1.40] |
| R0 single region | 541 | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 1.31% [1.12, 1.49] |
| R1 single region | 541 | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 1.27% [1.07, 1.47] |
| R2 single region | 541 | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 1.28% [1.08, 1.49] |
| R3 single region | 541 | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 1.24% [1.08, 1.42] |
| E3 adaptive gate | 541 | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 1.33% [1.15, 1.50] |
| E5 adaptive + adversary | 541 | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] | 1.24% [1.10, 1.39] |
| Ridge to fastText | 541 | 0.00% [0.00, 0.00] | 0.55% [0.00, 1.57] | 0.90% [0.59, 1.33] |

All neural models tie the unseen-sentence majority at 8.00% top-1; their outputs remain highly concentrated. E5 has a numerically higher top-5/MRR than majority in this one split, but intervals are broad and overlap, with only three test subjects and one seed. This is not enough to claim generalization to unseen sentences.

## Collapse diagnosis

- **S1 passed:** E1 reached 98.83% train top-1 (253/256 trials, 24 classes) at epoch 18. The network can fit a small set, so the main failure is not a general inability to optimize or an obvious label-index/loss wiring bug.
- **S2 stored alignment passed with a provenance limit:** 20 sampled trials and their neighboring word indices were manually checked; 51,982 in-vocabulary labels match stored words, row lengths and prototype ordering. No source fixation/event timing is present, so this cannot rule out an upstream word-to-EEG offset.
- **S3 matched the prior:** shuffled-label E1 produced one validation class and 5.742% top-1, exactly the validation majority rate. A separate six-epoch run selected on validation MRR then predicted “the” on all 7,548 original test trials: top-1 5.790% vs. 5.790% majority, top-5 18.442% vs. 18.455%, and MRR 12.521% vs. 12.578%. Test metrics did not select the checkpoint.
- **S4/S5 simple baselines did not beat majority:** ridge and logistic feature baselines were below validation majority. Across four within-subject participants and both random-trial and sentence-disjoint splits, all eight logistic runs were below each subject's own training-majority rate. This does not rule out within-subject decoding by other models or for other participants.
- **Phase 2 made no fix:** 14 validation-only, seed-42 E1 recipes compared losses, weighting/sampling, temperature, endpoint learning rates, weight decay and global train-channel normalization. The best validation MRR was prototype softmax/InfoNCE at temperature .05 (.11167), but it still gave majority top-1 (5.742%), two unique validation predictions, and “the” on 99.95% of predictions. Inverse-frequency CE produced 118 unique predictions but only .01003 MRR and .145% top-1; square-root sampling and inverse-square-root weighting diversified outputs while lowering retrieval. Label smoothing, learning-rate endpoints, zero weight decay, global train-only z-scoring, MSE regression, and the original combined loss did not resolve collapse.
- The final fold runs preserve this collapse: the neural models are effectively trial-independent at the argmax level, with top-1 matching majority and content-word top-1 at zero. Their slightly lower MRR after paired testing indicates a small ranking disadvantage, not a useful EEG decoder.
- Phase 2 did not exhaustively sweep batch size, warmup duration, or clipping threshold. Final values were held fixed at batch 256, two warmup epochs, and clip norm 1.0. No test participant was used to choose settings or checkpoints.

The broken content metric was caught during final review: the first saved stopword file contained literal `\n` characters. It was corrected to 115 real lines, and content-word metrics in all 118 fixed-alpha and validation-selected run JSON files were recomputed from saved predictions. This post-hoc evaluation correction did not change predictions, training, validation selection, or primary test metrics.

## Phase 4 diagnostics

### Subject identity in frozen embeddings

Five-fold sentence-grouped linear probes use only the held-out subjects' frozen E3/E5 embeddings; chance is 33.33%. The intervals below bootstrap six held-out groups.

| Embedding | Probe accuracy | 95% CI across held-out subject groups |
|---|---:|---:|
| E3 | 81.91% | [78.19, 85.80]% |
| E5 | 79.45% | [76.57, 82.51]% |

E5 minus E3 probe accuracy is -2.46 pp [-3.54, -1.31] percentage points. Subject identity remains far above chance in both embedding sets. E5 reduces decodability modestly in this probe but does not support a subject-invariance claim.

### Per-subject top-1 and each subject's own majority rate

| Subject | Own test majority | Train majority | E1 broadband Transformer | E2 fixed four-region concat | R0 single region | R1 single region | R2 single region | R3 single region | E3 adaptive gate | E5 adaptive + adversary | Ridge to fastText |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YAC | 4.88% | 4.88% | 4.81% | 4.86% | 4.88% | 4.88% | 4.88% | 4.88% | 4.88% | 4.88% | 2.97% |
| YAG | 6.30% | 6.30% | 6.06% | 6.28% | 6.29% | 6.30% | 6.31% | 6.30% | 6.29% | 6.30% | 3.67% |
| YAK | 6.70% | 6.70% | 6.70% | 6.68% | 6.70% | 6.70% | 6.70% | 6.70% | 6.70% | 6.70% | 2.89% |
| YDG | 5.15% | 5.15% | 5.17% | 5.15% | 5.16% | 5.14% | 5.15% | 5.00% | 5.16% | 5.15% | 2.44% |
| YDR | 5.69% | 5.69% | 5.72% | 5.69% | 5.72% | 5.69% | 5.69% | 5.64% | 5.74% | 5.72% | 3.31% |
| YFR | 6.75% | 6.75% | 6.74% | 6.74% | 6.74% | 6.75% | 6.75% | 6.75% | 6.74% | 6.75% | 3.74% |
| YFS | 5.40% | 5.40% | 5.42% | 5.40% | 5.42% | 5.40% | 5.40% | 5.40% | 5.42% | 5.42% | 2.96% |
| YHS | 5.69% | 5.69% | 5.69% | 5.69% | 5.69% | 5.69% | 5.69% | 5.69% | 5.66% | 5.71% | 2.56% |
| YIS | 4.03% | 4.03% | 4.03% | 4.03% | 4.03% | 4.03% | 4.03% | 4.03% | 4.03% | 4.01% | 1.98% |
| YLS | 6.17% | 6.17% | 6.17% | 6.17% | 6.17% | 6.17% | 6.17% | 6.17% | 6.17% | 6.17% | 2.79% |
| YMD | 6.55% | 6.55% | 6.52% | 6.55% | 6.52% | 6.52% | 6.55% | 6.55% | 6.55% | 6.52% | 3.36% |
| YMS | 6.57% | 6.57% | 6.57% | 6.57% | 6.57% | 6.57% | 6.57% | 6.57% | 6.57% | 6.57% | 2.87% |
| YRH | 6.15% | 6.15% | 6.15% | 6.15% | 6.15% | 6.15% | 6.15% | 6.15% | 6.15% | 6.15% | 3.36% |
| YRK | 6.61% | 6.61% | 6.61% | 6.61% | 6.61% | 6.58% | 6.61% | 6.61% | 6.64% | 6.61% | 3.81% |
| YRP | 6.80% | 6.80% | 6.80% | 6.80% | 6.80% | 6.80% | 6.80% | 6.80% | 6.80% | 6.80% | 4.38% |
| YSD | 5.02% | 5.02% | 5.02% | 5.02% | 5.02% | 5.02% | 5.02% | 5.02% | 5.02% | 5.02% | 2.97% |
| YSL | 5.55% | 5.55% | 5.55% | 5.55% | 5.55% | 5.55% | 5.55% | 5.55% | 5.55% | 5.55% | 2.57% |
| YTL | 6.52% | 6.52% | 6.52% | 6.52% | 6.52% | 6.52% | 6.52% | 6.52% | 6.52% | 6.52% | 3.09% |

![Per-subject top-1 and majority rates](figures/per_subject_performance.svg)

### Performance by word frequency, length, and sentence position

Frequency quartiles are formed from training-participant word counts. Each value averages seeds within each fold, then averages the six fold values equally.

| Model | Q1 least frequent | Q2 | Q3 | Q4 most frequent |
|---|---:|---:|---:|---:|
| Training majority | 0.000% | 0.000% | 0.000% | 9.212% |
| E1 broadband Transformer | 0.000% | 0.000% | 0.000% | 9.178% |
| E3 adaptive gate | 0.000% | 0.000% | 0.000% | 9.215% |
| E5 adaptive + adversary | 0.000% | 0.000% | 0.000% | 9.213% |
| Ridge to fastText | 0.020% | 0.000% | 0.023% | 4.833% |

Word-length quartiles and relative-position quartiles are descriptive. The models mostly predict “the,” so these results show where that token appears in the target distribution; they do not isolate morphology or position effects.

| Model | Word-length Q1 | Q2 | Q3 | Q4 | Sentence-position Q1 | Q2 | Q3 | Q4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 broadband Transformer | 11.121% | 12.514% | 0.000% | 0.000% | 5.144% | 6.112% | 6.338% | 6.125% |
| E2 fixed four-region concat | 11.182% | 12.524% | 0.000% | 0.000% | 5.167% | 6.129% | 6.348% | 6.145% |
| R0 single region | 11.197% | 12.523% | 0.000% | 0.000% | 5.172% | 6.125% | 6.360% | 6.145% |
| R1 single region | 11.186% | 12.518% | 0.000% | 0.000% | 5.160% | 6.129% | 6.347% | 6.151% |
| R2 single region | 11.191% | 12.533% | 0.000% | 0.000% | 5.167% | 6.132% | 6.354% | 6.153% |
| R3 single region | 11.169% | 12.508% | 0.000% | 0.000% | 5.182% | 6.129% | 6.332% | 6.118% |
| E3 adaptive gate | 11.193% | 12.538% | 0.000% | 0.000% | 5.181% | 6.129% | 6.351% | 6.151% |
| E5 adaptive + adversary | 11.192% | 12.530% | 0.000% | 0.000% | 5.182% | 6.125% | 6.354% | 6.143% |
| Ridge to fastText | 6.813% | 5.553% | 0.090% | 0.013% | 2.983% | 3.060% | 3.389% | 3.052% |

![Top-1 by training frequency](figures/top1_vs_word_frequency.svg)

### Word-averaged epoch cross-subject correlation

For each of the five most frequent words, cached test epochs were averaged within subject and flattened across channels and samples. Each mean below is over 153 pairs from 18 subjects with at least 10 test examples per subject.

| Word | Mean training count per fold | Mean pairwise correlation | Median |
|---|---:|---:|---:|
| the | 2245.5 | 0.301 | 0.326 |
| was | 1188.7 | 0.223 | 0.245 |
| and | 1104.5 | 0.214 | 0.230 |
| in | 896.8 | 0.303 | 0.338 |
| of | 875.7 | 0.239 | 0.232 |

These descriptive correlations are positive but do not establish word-specific signal: no shuffled-word or word-matched noise control was run, and common evoked structure can contribute to correlation.

An additional archived Phase 2.5 output reports a held-out E1 subject-ID probe, near-zero held-out R² for word length in most seeds, and groupwise averages for the word “the.” The saved JSON/data and plot are under `experiments_v2/phase2_5_controls_extended/` and `reports_v2/phase2_5_controls_extended/`. Its original execution script is absent, so it is not part of the reproducible primary analysis. The E3/E5 probe, frequency/length/position summaries, and five-word cross-subject correlations above are generated by the included Phase 4 script.

### Legacy 40.34% result

The current and duplicate workspace copies contain references to the approximate 40.34% figure in report/protocol prose, but no source code, config, saved predictions, or auditable split that reproduces it. It was not rerun because the producing experiment could not be located. It is excluded from all comparisons; available evidence is insufficient to call it either valid or leakage.

### Sampling rate and interval labels

The ZuCo 2.0 paper reports original acquisition at 500 Hz and a .1–100 Hz preprocessing bandpass ([Hollenstein et al., 2020](https://aclanthology.org/2020.lrec-1.18.pdf)). The supplied HDF5 has no root attributes, event onsets/offsets, epoch timing, or resampling provenance, and the cache stores only 250 samples per epoch. The effective rate and epoch window of this tensor therefore remain unverified. All four regions stay labeled as equal normalized DFT intervals; no physiological-band experiment was run.

## Figures

- ![Unique predictions by model](figures/unique_predictions_per_model.svg)
- ![Top-1 by word frequency](figures/top1_vs_word_frequency.svg)
- ![Phase 2 best and worst training curves](figures/phase2_training_curves_best_worst.svg)
- ![Per-subject performance](figures/per_subject_performance.svg)

The generated aggregation and diagnostic values are also saved in `experiments_v2/phase3/analysis_summary.json`.

## Limitations

1. Only 18 subjects are available. The CV intervals are based on six groups, and the permutation tests on 18 paired participants; neither supports broad population claims.
2. Three seeds were run on only three of six folds; folds 4–6 use seed 42. The unseen-sentence split uses one seed and three held-out subjects.
3. Standard subject-disjoint CV reuses many sentence IDs between fit and test participants. Only the smaller 70-sentence split isolates sentences.
4. Fold candidate sets vary (552–646 words) because vocabulary and fastText vectors are fit/filtering train-only. Therefore folds differ in candidate difficulty, although models within a fold share candidates.
5. The S5 within-subject check covers four subjects and one simple logistic recipe; it cannot establish absence of within-subject EEG information.
6. Four subjects (YAC, YSL, YTL, YDR) have direct source/cache key and EEG matches. The other 14 participants remain unverified. Sampling rate is estimated near 1,000 Hz from fixation-duration/sample-count agreement; the source has no explicit rate/time vector, so the physical window is not verified.
7. C4 shuffle/permutation controls show time-locked structure but no word-specific structure above label-permutation nulls. This does not establish absence of all word-related signal.
8. Phase 2 used one seed and did not fully sweep batch size, warmup duration, gradient clipping, or all optimizer schedules. The full CV follows the validation-MRR winner among the tested recipes only.
9. The approximate 40.34% legacy result is not reproducible from the available scripts/configs and cannot be classified as leakage from the current evidence.
10. Earlier runs record `git_commit: null`; the Stage 2 code/reports state is committed separately. Earlier result numbers remain unchanged.
11. The corrected content-word analysis excludes non-stopword target trials but retains the shared full candidate vocabulary; it does not rerank over a stopword-free candidate set.
12. The archived Phase 2.5 control output has configuration/result metadata and saved arrays but no source runner, so those supplementary values are not independently reproducible from the current tree.

## Phase 3 completion status

- Fixed matrix: 111/111 jobs complete. Validation-selected ridge adds seven split-specific alpha selections; final aggregate uses that version and retains the earlier alpha-1 pilot records in the log.
- Protocol assertions passed for six subject-disjoint folds, all participants held out once, and zero sentence overlap in the separate sentence holdout.
- No test metrics were used to select checkpoints or ridge alpha; test performance is final reporting only.

## Stage 2 alignment, padding, and band-feature update

Stage 2 directly cross-matched four source files. Every cached row in YAC, YSL, YTL, and YDR matches its source word key and first raw fixation segment at correlation 1.0; best offset is k=0 after ties are resolved in favor of the labeled key. YDR contains two source keys that meet fixation eligibility but are absent from the cache. The other 14 participants remain unverified, so the multi-subject neural word-identity null remains conditional on their conversion and labeling.

| Subject | Cached rows | Keys matched | Best offset | Match rate above random-source 99th percentile | Estimated effective rate |
|---|---:|---:|---:|---:|---:|
| YAC | 3,269 | 3,269 | 0 | 100% | 1,000 Hz |
| YSL | 5,641 | 5,641 | 0 | 100% | 1,000 Hz |
| YTL | 5,437 | 5,437 | 0 | 100% | 1,000 Hz |
| YDR | 3,666 | 3,666 | 0 | 100% | 998.5 Hz |

The cache uses the first fixation segment, cropped to 250 samples and zero-padded when shorter. FFD versus segment length implies approximately 1,000 samples/s, but none of the MAT files states the sampling rate or time vector explicitly; about 250 ms is an estimate only. Between 93.95% and 99.45% of epochs are zero-padded in the verified participants. The existing loader includes the padded tail in per-trial demeaning and scaling, which alters amplitude statistics. On the fixed subject-disjoint duration-only check, word-identity top-1 was identical to the training-frequency prior and MRR differed by only 0.0002. Padding-aware within-subject C2/C3b controls on four subjects produced no Holm-significant target. The non-padded 10-window first-word BA averaged 0.589, a weak exploratory sentence-level pattern with broad subject uncertainty.

The source contains 80 official word-level EEG-related fields across five fixation measures and eight literal suffixes; direct fields are 105-channel vectors and `_diff` fields are 48-element vectors. Band boundaries and `_diff` semantics are not documented in the source files. The four-subject probe found no matched-frequency pair above its 200-permutation full-pipeline null at p<.05 (YTL was highest at BA=.90, p=.104, with a broad null); all band results are exploratory. The incomplete YMS transfer was moved to `data/source_pilot_incomplete/`, dropped permanently, and not analyzed.

See [`stage2/crossmatch_all.md`](stage2/crossmatch_all.md), [`stage2/timing_report.md`](stage2/timing_report.md), [`stage2/padding_audit.md`](stage2/padding_audit.md), [`stage2/band_features_probe.md`](stage2/band_features_probe.md), and [`stage2/band_features_plan.md`](stage2/band_features_plan.md) for methods and subject-level metrics.

## Stage 4 alignment and band-feature update

Stage 4 verified source/cache alignment for all 18 participants: 79,509 cached rows, exact key and normalized word-string matches, same-key correlation approximately 1.0, every row above its random-source null 99th percentile, and k=0 for all best-offset assignments. The transform is first raw fixation segment, first-250-sample crop and end zero-pad if short. The physical sampling rate is **verified at 500 Hz** from the paper and OSF data-format documentation plus in-file duration/segment relation. The cache's allocated 250-sample axis spans 500 ms; valid signal duration varies by row. See `stage4/crossmatch_all.md` and `stage4/sampling_rate_final.md`.

The Stage 4 powered pairwise analysis re-used 243 matched-frequency, length-matched pair-folds and six subject-group folds. Official FFD all-eight features scored 50.137% mean participant BA (95% subject-bootstrap CI 49.575–50.702), within the 200-permutation null (mean 50.048%, 95% range 49.536–50.491; percentile 60.5%, p=.398) and below the 0.731-point MDE. L-only scored 50.809%. The cache feature set scored 50.969% (null 50.018%, p=.00498), but cache-minus-L was +.160 points (95% CI −.795 to +1.090, p=.745). The conclusion remains: these models show no detectable word identity beyond duration. No E1 was warranted.

The Stage 3 sensitivity's historical result remains 50.64% with the previously reported null, below its MDE and below L-only 50.92%. Stage 3 used a duplicate full test-scoring pass after an aggregation bug and transductive unlabeled-subject scaling. Stage 4 strict train-only scaling is separate and does not change the conclusion. See `stage4/band_pairwise_results.md` and `stage4/experiment_log.md`.
