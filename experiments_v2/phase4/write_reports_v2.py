"""Render requested Markdown reports from the saved Phase 4 analysis JSON."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports_v2"
ANALYSIS = ROOT / "experiments_v2" / "phase3" / "analysis_summary.json"
MODELS = ["E1", "E2", "R0", "R1", "R2", "R3", "E3", "E5", "ridge"]
LABELS = {
    "majority": "Training majority",
    "E1": "E1 broadband Transformer",
    "E2": "E2 fixed four-region concat",
    "R0": "R0 single region",
    "R1": "R1 single region",
    "R2": "R2 single region",
    "R3": "R3 single region",
    "E3": "E3 adaptive gate",
    "E5": "E5 adaptive + adversary",
    "ridge": "Ridge to fastText",
}


def ci_rate(section, metric):
    item = section[metric]
    lo, hi = item["bootstrap_95_ci_over_six_fold_means"]
    return f"{item['mean']*100:.2f}% [{lo*100:.2f}, {hi*100:.2f}]"


def ci_decimal(section, metric, digits=6):
    item = section[metric]
    lo, hi = item["bootstrap_95_ci_over_six_fold_means"]
    return f"{item['mean']:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def ci_count(section, metric):
    item = section[metric]
    lo, hi = item["bootstrap_95_ci_over_six_fold_means"]
    return f"{item['mean']:.2f} [{lo:.2f}, {hi:.2f}]"


def unseen_cell(point, ci, key):
    lo, hi = ci[key]
    return f"{point[key]*100:.2f}% [{lo*100:.2f}, {hi*100:.2f}]"


def main():
    d = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    cv = d["cv"]
    model_table = ["| Model | Top-1 | Top-5 | MRR |", "|---|---:|---:|---:|"]
    for name in ["majority"] + MODELS:
        values = cv["majority_baseline"] if name == "majority" else cv["models"][name]
        model_table.append(f"| {LABELS[name]} | {ci_rate(values, 'top1')} | {ci_rate(values, 'top5')} | {ci_rate(values, 'mrr')} |")

    diagnostic_table = ["| Model | Macro-F1 | Balanced accuracy | Frequency-balanced accuracy | Content top-1 | Content top-5 | Content MRR | Unique predictions | Most-common share |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ["majority"] + MODELS:
        values = cv["majority_baseline"] if name == "majority" else cv["models"][name]
        diagnostic_table.append(
            f"| {LABELS[name]} | {ci_decimal(values, 'macro_f1')} | {ci_decimal(values, 'balanced_accuracy')} | "
            f"{ci_rate(values, 'frequency_balanced_accuracy')} | {ci_rate(values, 'content_top1')} | "
            f"{ci_rate(values, 'content_top5')} | {ci_rate(values, 'content_mrr')} | "
            f"{ci_count(values, 'unique_predictions')} | {ci_rate(values, 'most_common_prediction_share')} |"
        )

    stats_table = ["| Model | Top-1 Δ pp (Holm p) | Top-5 Δ pp (Holm p) | MRR Δ pp (Holm p) |", "|---|---:|---:|---:|"]
    for name in MODELS:
        test = d["paired_tests_vs_majority_by_subject"][name]["paired_vs_training_majority"]
        cells = []
        for metric in ("top1", "top5", "mrr"):
            entry = test[metric]
            lo, hi = entry["bootstrap_95_ci_over_subjects"]
            cells.append(f"{entry['mean_paired_difference']*100:+.3f} [{lo*100:+.3f}, {hi*100:+.3f}] pp; p={entry['holm_adjusted_p_within_metric']:.4f}")
        stats_table.append(f"| {LABELS[name]} | {cells[0]} | {cells[1]} | {cells[2]} |")

    unseen = d["unseen_sentence"]
    unseen_table = ["| Model | Top-1 | Top-5 | MRR | Unique predictions | Most-common share |", "|---|---:|---:|---:|---:|---:|"]
    for name in ["majority"] + MODELS:
        if name == "majority":
            item = unseen["majority_baseline"]
            point, ci = item["point_metrics"], item["hierarchical_bootstrap_95_ci_by_subject_then_trial"]
            unique, share = 1, 1.0
        else:
            item = unseen["models"][name]
            point, ci = item["point_metrics"], item["hierarchical_bootstrap_95_ci_by_subject_then_trial"]
            unique, share = point["unique_predictions"], point["most_common_prediction_share"]
        unseen_table.append(
            f"| {LABELS[name]} | {unseen_cell(point, ci, 'top1')} | {unseen_cell(point, ci, 'top5')} | "
            f"{unseen_cell(point, ci, 'mrr')} | {unique} | {share*100:.2f}% |"
        )

    content_table = ["| Model | Content trials | Top-1 | Top-5 | MRR |", "|---|---:|---:|---:|---:|"]
    for name in ["majority"] + MODELS:
        if name == "majority":
            item = unseen["majority_baseline"]
            point = item["content_word_only_same_candidate_set"]
            ci = item["content_word_only_hierarchical_bootstrap_95_ci"]
        else:
            item = unseen["models"][name]
            point = item["content_word_only_same_candidate_set"]
            ci = item["content_word_only_hierarchical_bootstrap_95_ci"]
        content_table.append(
            f"| {LABELS[name]} | {point['n']} | {unseen_cell(point, ci, 'top1')} | "
            f"{unseen_cell(point, ci, 'top5')} | {unseen_cell(point, ci, 'mrr')} |"
        )

    per_subject = d["paired_tests_vs_majority_by_subject"]
    subject_ids = sorted(per_subject["E1"]["per_subject"])
    subject_table = [
        "| Subject | Own test majority | Train majority | " + " | ".join(LABELS[m] for m in MODELS) + " |",
        "|---|---:|---:|" + "---:|" * len(MODELS),
    ]
    for sid in subject_ids:
        baseline_row = per_subject["E1"]["per_subject"][sid]
        subject_table.append(
            f"| {sid} | {baseline_row['own_test_majority_rate']*100:.2f}% | {baseline_row['baseline_top1']*100:.2f}% | "
            + " | ".join(f"{per_subject[m]['per_subject'][sid]['top1']*100:.2f}%" for m in MODELS)
            + " |"
        )

    freq = d["word_frequency_length_position"]["frequency_quartiles"]
    freq_table = ["| Model | Q1 least frequent | Q2 | Q3 | Q4 most frequent |", "|---|---:|---:|---:|---:|"]
    for name in ["majority", "E1", "E3", "E5", "ridge"]:
        q = freq[name]
        freq_table.append(f"| {LABELS[name]} | {q['1']['mean_top1']*100:.3f}% | {q['2']['mean_top1']*100:.3f}% | {q['3']['mean_top1']*100:.3f}% | {q['4']['mean_top1']*100:.3f}% |")

    length = d["word_frequency_length_position"]["word_length_quartiles"]
    position = d["word_frequency_length_position"]["sentence_position_quartiles"]
    factor_table = ["| Model | Word-length Q1 | Q2 | Q3 | Q4 | Sentence-position Q1 | Q2 | Q3 | Q4 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in MODELS:
        l, p = length[name], position[name]
        factor_table.append("| " + LABELS[name] + " | " + " | ".join(f"{l[str(i)]['mean_top1']*100:.3f}%" for i in range(1,5)) + " | " + " | ".join(f"{p[str(i)]['mean_top1']*100:.3f}%" for i in range(1,5)) + " |")

    probe = d["subject_identity_probe"]
    probe_table = ["| Embedding | Probe accuracy | 95% CI across held-out subject groups |", "|---|---:|---:|"]
    for name in ("E3", "E5"):
        item = probe["models"][name]
        lo, hi = item["bootstrap_95_ci_over_heldout_subject_folds"]
        probe_table.append(f"| {name} | {item['mean_accuracy']*100:.2f}% | [{lo*100:.2f}, {hi*100:.2f}]% |")
    delta = probe["E5_minus_E3_fold_paired_difference"]
    probe_delta = f"{delta['mean']*100:+.2f} pp [{delta['bootstrap_95_ci_over_folds'][0]*100:+.2f}, {delta['bootstrap_95_ci_over_folds'][1]*100:+.2f}]"

    corr_table = ["| Word | Mean training count per fold | Mean pairwise correlation | Median |", "|---|---:|---:|---:|"]
    for word, row in d["word_averaged_epoch_cross_subject_correlation"]["words"].items():
        corr_table.append(f"| {word} | {row['mean_training_count_across_folds']:.1f} | {row['mean_pairwise_cross_subject_correlation']:.3f} | {row['median_pairwise_cross_subject_correlation']:.3f} |")

    phase2 = d["phase2_best_worst_curves"]
    best, worst = phase2["best_recipe"], phase2["worst_recipe"]
    progress = json.loads((ROOT / "experiments_v2" / "phase3" / "suite_progress.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "experiments_v2" / "phase3" / "folds" / "manifest.json").read_text(encoding="utf-8"))
    fold_manifest = {row["split_name"]: row for row in manifest["folds"]}
    cv_fold_sizes = [fold_manifest[f"fold_{i:02d}"]["vocabulary_size"] for i in range(1,7)]
    fold_test_rows = [fold_manifest[f"fold_{i:02d}"]["rows_in_vocabulary"]["test"] for i in range(1,7)]
    unseen_cfg = manifest["unseen_sentence_split"]
    seed_counts = cv["seed_counts_by_fold"]["E1"]
    paired_tests = d["statistics"]["paired_tests"]

    final = f"""# Final results: ZuCo 2.0 word-level EEG retrieval (v2)

## Result in one paragraph

The sanity gate passed, but the validation-selected neural recipe did not escape prior-dominated decoding. Across six subject-disjoint test folds covering all 18 participants, neural models had mean top-1 of 5.91–5.93% against a training-majority baseline of 5.93%; mean top-5 and MRR were slightly lower. Eight neural model families were evaluated across six folds. The final schedule used seed 42 in all folds and seeds 43/44 in folds 1–3, so each neural headline is based on six held-out subject groups and 12 run-seed evaluations per model. The results support failure to demonstrate robust cross-subject word retrieval under this data, candidate set, and recipe. They do **not** establish that EEG or normalized frequency regions contain no word information.

## Protocol and coverage

- Source table: 79,509 stored word-locked epochs, 105 channels × 250 samples, 18 participants. The internal audit found 51,982 rows in the original fixed-vocabulary split; the new fold-specific train-only vocabularies retain 33,163–40,055 training rows and 7,248–10,228 test rows per fold.
- Six consecutive alphabetical test groups contain three participants each. Each fold uses 13 train, 2 validation, and 3 held-out participants, with automated pairwise disjointness assertions. All 18 participants appear in exactly one test group. The six test folds contain {sum(fold_test_rows):,} in-vocabulary trials in total.
- Vocabulary and 300-dimensional fastText prototypes are created from fit-training participants only, with minimum training count 20 and only words with available fastText vectors. Candidate vocabularies vary from {min(cv_fold_sizes)} to {max(cv_fold_sizes)} across folds; within a split, the same candidates are used for every model. The separate unseen-sentence split has {unseen_cfg['vocabulary_size']} candidates.
- Neural models: eight epochs, batch size 256, AdamW learning rate 3e-4, weight decay .01, two warmup epochs, gradient clip norm 1.0, and validation-MRR checkpoint selection. All use the Phase 2 validation winner: frozen-prototype softmax/InfoNCE at temperature .05. E1 broadband; E2 fixed concat of four equal normalized-DFT intervals; R0–R3 one interval each; E3 adaptive gate; E5 E3 plus gradient-reversal subject adversary.
- Ridge uses per-channel mean/variance, four normalized-DFT interval powers, and every tenth time sample. Its alpha is chosen from [.1, 1, 10] by validation MRR in each split, then test is evaluated once. The majority baseline ranks classes by training frequency.
- Standard subject-disjoint folds have sentence overlap between training and test participants (348–349 sentence IDs per fold). A separate split holds out {unseen_cfg['n_test_sentence_ids_predeclared']} sentence IDs, has zero train/test sentence overlap, and evaluates {unseen_cfg['rows_in_vocabulary']['test']:,} in-vocabulary trials from three held-out subjects.
- Seed coverage: seed 42 in six folds; seeds 43 and 44 in folds 1–3. Ridge is deterministic; one validation-selected fit per fold. The unseen-sentence run uses seed 42 only.
- All fold CI values below are percentile bootstrap intervals over six held-out-fold means after averaging available seeds within each fold (20,000 resamples). They are intervals across these folds, not population guarantees.

## Subject-disjoint cross-validation

### Primary retrieval metrics

Values are mean percent with 95% CI across folds.

{chr(10).join(model_table)}

### Additional requested metrics

Macro-F1, balanced accuracy and frequency-balanced accuracy are shown with the same fold-level 95% CIs. Content-word evaluation removes 115 English stopwords from the target trials, while retaining each fold's full shared candidate set. The stopword list is saved at `reports_v2/stopwords_english.txt`.

{chr(10).join(diagnostic_table)}

Neural models predict only 1.17–2.94 words on average across folds; the most common prediction accounts for 99.34–99.99% of neural predictions (E1 is 99.44%). Content-word top-1 is zero for all neural models because their dominant prediction is “the,” which is excluded as a target. Ridge predicts about 302 words on average, but its top-1/top-5/MRR remain below the majority baseline.

### Paired tests against the training-frequency majority

Tests use 10,000 two-sided sign flips on 18 participant-level paired differences after averaging seeds within participant. The p-values are Holm-adjusted within each metric; the small number of subjects limits inference.

{chr(10).join(stats_table)}

No neural top-1 difference is significant after correction, and no top-5 difference remains significant after correction. Neural MRR is consistently slightly lower than the majority baseline (Holm-adjusted p values are below .016 for all eight neural models); the absolute paired deficits are only about 0.07–0.11 percentage points. The ridge baseline is substantially below majority on all three primary metrics. These paired tests compare the models with a strong frequency prior; they do not test whether any EEG signal exists.

## Unseen-sentence evaluation

This separate run tests three held-out participants on {unseen_cfg['n_test_sentence_ids_predeclared']} sentences absent from training. It uses one seed, so the hierarchical 95% intervals resample these three subjects and then their trials; they do not capture seed variation.

{chr(10).join(unseen_table)}

Content-word-only results use the same full candidate set and include only non-stopword target trials:

{chr(10).join(content_table)}

All neural models tie the unseen-sentence majority at 8.00% top-1; their outputs remain highly concentrated. E5 has a numerically higher top-5/MRR than majority in this one split, but intervals are broad and overlap, with only three test subjects and one seed. This is not enough to claim generalization to unseen sentences.

## Collapse diagnosis

- **S1 passed:** E1 reached 98.83% train top-1 (253/256 trials, 24 classes) at epoch 18. The network can fit a small set, so the main failure is not a general inability to optimize or an obvious label-index/loss wiring bug.
- **S2 stored alignment passed with a provenance limit:** 20 sampled trials and their neighboring word indices were manually checked; 51,982 in-vocabulary labels match stored words, row lengths and prototype ordering. No source fixation/event timing is present, so this cannot rule out an upstream word-to-EEG offset.
- **S3 matched the prior:** shuffled-label E1 produced one validation class and 5.742% top-1, exactly the validation majority rate. A separate six-epoch run selected on validation MRR then predicted “the” on all 7,548 original test trials: top-1 5.790% vs. 5.790% majority, top-5 18.442% vs. 18.455%, and MRR 12.521% vs. 12.578%. Test metrics did not select the checkpoint.
- **S4/S5 simple baselines did not beat majority:** ridge and logistic feature baselines were below validation majority. Across four within-subject participants and both random-trial and sentence-disjoint splits, all eight logistic runs were below each subject's own training-majority rate. This does not rule out within-subject decoding by other models or for other participants.
- **Phase 2 made no fix:** 14 validation-only, seed-42 E1 recipes compared losses, weighting/sampling, temperature, endpoint learning rates, weight decay and global train-channel normalization. The best validation MRR was prototype softmax/InfoNCE at temperature .05 (.11167), but it still gave majority top-1 (5.742%), two unique validation predictions, and “the” on 99.95% of predictions. Inverse-frequency CE produced 118 unique predictions but only .01003 MRR and .145% top-1; square-root sampling and inverse-square-root weighting diversified outputs while lowering retrieval. Label smoothing, learning-rate endpoints, zero weight decay, global train-only z-scoring, MSE regression, and the original combined loss did not resolve collapse.
- The final fold runs preserve this collapse: the neural models are effectively trial-independent at the argmax level, with top-1 matching majority and content-word top-1 at zero. Their slightly lower MRR after paired testing indicates a small ranking disadvantage, not a useful EEG decoder.
- Phase 2 did not exhaustively sweep batch size, warmup duration, or clipping threshold. Final values were held fixed at batch 256, two warmup epochs, and clip norm 1.0. No test participant was used to choose settings or checkpoints.

The broken content metric was caught during final review: the first saved stopword file contained literal `\\n` characters. It was corrected to 115 real lines, and content-word metrics in all 118 fixed-alpha and validation-selected run JSON files were recomputed from saved predictions. This post-hoc evaluation correction did not change predictions, training, validation selection, or primary test metrics.

## Phase 4 diagnostics

### Subject identity in frozen embeddings

Five-fold sentence-grouped linear probes use only the held-out subjects' frozen E3/E5 embeddings; chance is 33.33%. The intervals below bootstrap six held-out groups.

{chr(10).join(probe_table)}

E5 minus E3 probe accuracy is {probe_delta} percentage points. Subject identity remains far above chance in both embedding sets. E5 reduces decodability modestly in this probe but does not support a subject-invariance claim.

### Per-subject top-1 and each subject's own majority rate

{chr(10).join(subject_table)}

![Per-subject top-1 and majority rates](figures/per_subject_performance.svg)

### Performance by word frequency, length, and sentence position

Frequency quartiles are formed from training-participant word counts. Each value averages seeds within each fold, then averages the six fold values equally.

{chr(10).join(freq_table)}

Word-length quartiles and relative-position quartiles are descriptive. The models mostly predict “the,” so these results show where that token appears in the target distribution; they do not isolate morphology or position effects.

{chr(10).join(factor_table)}

![Top-1 by training frequency](figures/top1_vs_word_frequency.svg)

### Word-averaged epoch cross-subject correlation

For each of the five most frequent words, cached test epochs were averaged within subject and flattened across channels and samples. Each mean below is over 153 pairs from 18 subjects with at least 10 test examples per subject.

{chr(10).join(corr_table)}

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
6. The cached epochs lack verified sample rate, timing window, and independent word-fixation alignment provenance. The HDF5's stored labels are internally consistent but could still inherit an upstream timing error.
7. The word-averaged response correlations have no shuffle/null comparison; they are not a signal-to-noise test of word specificity.
8. Phase 2 used one seed and did not fully sweep batch size, warmup duration, gradient clipping, or all optimizer schedules. The full CV follows the validation-MRR winner among the tested recipes only.
9. The approximate 40.34% legacy result is not reproducible from the available scripts/configs and cannot be classified as leakage from the current evidence.
10. The workspace is not a Git repository; no final commit hash is available. Per-run configs record `git_commit: null`.
11. The corrected content-word analysis excludes non-stopword target trials but retains the shared full candidate vocabulary; it does not rerank over a stopword-free candidate set.
12. The archived Phase 2.5 control output has configuration/result metadata and saved arrays but no source runner, so those supplementary values are not independently reproducible from the current tree.

## Phase 3 completion status

- Fixed matrix: {progress['jobs_finished']}/{progress['jobs_total']} jobs complete. Validation-selected ridge adds seven split-specific alpha selections; final aggregate uses that version and retains the earlier alpha-1 pilot records in the log.
- Protocol assertions passed for six subject-disjoint folds, all participants held out once, and zero sentence overlap in the separate sentence holdout.
- No test metrics were used to select checkpoints or ridge alpha; test performance is final reporting only.
"""
    (REPORTS / "final_results.md").write_text(final, encoding="utf-8")

    claims = """# Claims versus evidence

## Main claim proposed from these runs

1. **Claim:** Under the train-only-vocabulary, subject-disjoint protocol, the tested neural models do not demonstrate cross-subject word-level retrieval above a training-frequency majority baseline. **Evidence:** `final_results.md` Tables 1–3; neural top-1 is at the majority rate, top-5 is slightly lower, and paired MRR differences are slightly negative after Holm correction.
2. **Claim:** The neural argmax outputs collapse toward the most frequent training word. **Evidence:** `final_results.md` additional-metrics table and `figures/unique_predictions_per_model.svg`; mean unique predictions are below 3 for each neural model and the most common output share is at least 99.3%.
3. **Claim:** The current evidence does not establish successful unseen-sentence generalization. **Evidence:** `final_results.md` unseen-sentence tables: one seed and three test subjects; top-1 ties the majority baseline and intervals are broad.
4. **Claim:** E5 does not establish subject-invariant embeddings. **Evidence:** `final_results.md` subject-probe table: E3 and E5 both remain far above the 33.3% probe chance level.
5. **Claim:** No tested within-subject model exceeded its own majority baseline in the S5 diagnostic. **Evidence:** `reports_v2/sanity_summary.md` and `experiments_v2/sanity/results/S5_within_subject.json`. Scope is limited to four subjects and the tested logistic-feature recipe.

## Claims deliberately excluded

- “Normalized frequency regions do not carry word information.” The models collapsed, and no experiment isolates that representation-level hypothesis.
- “There is no within-subject EEG signal.” S5 tested one simple model on four subjects and cannot support this statement.
- “The embeddings are subject-invariant.” E5 probe accuracy is still far above chance.
- “The method generalizes to unseen sentences.” Only one three-subject, one-seed holdout was run; it did not show above-majority top-1.
- “The legacy 40.34% result was caused by leakage.” Its source run could not be located, so the available evidence cannot distinguish leakage from other protocol differences.
- Physiological theta/alpha/beta/gamma claims. Only normalized DFT intervals are documented for the supplied epochs because their effective sampling rate and window are unknown.
"""
    (REPORTS / "claims_vs_evidence.md").write_text(claims, encoding="utf-8")

    phase3_status = """# Phase 3 status

1. Prepared six folds with 13 train, 2 validation, and 3 test participants; all 18 participants are held out exactly once.
2. Each split builds vocabulary and fastText prototypes from training participants only, with a minimum count of 20; per-split candidate sets are shared across models.
3. Completed all 111 scheduled neural, fixed-alpha ridge pilot, and unseen-sentence jobs; 8 neural models use seeds 42/43/44 on folds 1–3 and seed 42 on folds 4–6.
4. Added seven ridge regularization sweeps over alpha [.1, 1, 10], selecting alpha by validation MRR before each test evaluation; alpha 10 won in six subject folds, alpha 1 in unseen-sentence split.
5. The separate sentence holdout has zero train/test sentence-ID overlap, 70 held-out sentence IDs, three test participants, and 1,137 in-vocabulary test trials.
6. The final neural top-1 means are 5.91–5.93% versus 5.93% majority; all neural models predict only 1–3 unique words on average.
7. Fold bootstrap intervals, participant-paired tests, and the output-collapse diagnostics are in `experiments_v2/phase3/analysis_summary.json` and `reports_v2/final_results.md`.
8. Phase 3 conclusion: no robust cross-subject word-level retrieval above the frequency baseline was demonstrated. Standard CV shares sentences across participants; unseen-sentence evidence is limited to one seed and three test subjects.
"""
    (REPORTS / "phase3_status.md").write_text(phase3_status, encoding="utf-8")

    phase4_status = """# Phase 4 status

1. Ran a sentence-grouped five-fold linear subject probe on E3 and E5 embeddings from held-out subjects.
2. Probe accuracies were 81.91% for E3 and 79.45% for E5, both above 33.33% chance; E5 does not support an invariance claim.
3. Aggregated per-subject top-1 against each subject's own majority and generated a plot for all 18 participants.
4. Computed top-1 by train-frequency, target-word length, and relative sentence position; neural quartile performance follows the collapsed majority prediction.
5. Compared flattened word-averaged test epochs for five frequent words across 18 subjects; positive correlations are descriptive and have no shuffle/null control.
6. Searched both workspace copies for the 40.34% producing config/code; only report prose references were found, so it remains unverified and excluded.
7. The paper confirms original acquisition at 500 Hz, but the supplied cache does not verify effective sample rate or epoch timing; normalized DFT labels are retained.
8. Inspected supplementary Phase 2.5 identity/word-attribute/ERP outputs; preserved their JSON/data/plot, but excluded them from the reproducible primary evidence because the runner script is absent.
"""
    (REPORTS / "phase4_status.md").write_text(phase4_status, encoding="utf-8")

    readme = r"""# ZuCo 2.0 EEG retrieval v2 reproduction

This folder describes the verified v2 negative-results evaluation. The analysis scripts and all run configs/metrics live under `experiments_v2/`. The workspace was not a Git checkout, so no commit hash exists; individual JSON configs have `git_commit: null`.

## Inputs and environment

- Python 3.12.16
- PyTorch 2.5.1+cu121 (CUDA 12.1 runtime; the recorded run used an RTX 4060 Laptop GPU)
- NumPy 1.26.4; h5py 3.11.0
- `data/zuco_eeg_dataset.h5` (79,509 epochs), `data/cache/` generated from it, and the 300-d fastText `.vec` file.
- The vector file can be supplied through `EEG_VEC`; the code also checks `data/wiki-news-300d-1M.vec` and the project parent directory.

On PowerShell from the project root:

```powershell
py -3.12 -m venv .research-venv
.\.research-venv\Scripts\Activate.ps1
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r reports_v2\requirements.txt
$env:EEG_VEC = (Resolve-Path ..\Bisma_Research_Copy\wiki-news-300d-1M.vec).Path
```

Adjust `EEG_VEC` if the file is elsewhere. The HDF5 is expected at `data/zuco_eeg_dataset.h5` (the path constant is in `models/paths.py`). To build the float16 cache if it does not exist:

```powershell
python -c "from models.data import ensure_eeg_cache; ensure_eeg_cache()"
```

## Reproduction order

Run these commands from a clean copy with input data in place. The fold preparer and run scripts refuse to overwrite existing outputs; keep previous runs and start a fresh project copy for a complete rerun.

```powershell
python experiments_v2\sanity\s1_overfit_tiny.py
python experiments_v2\sanity\s2_alignment_audit.py
python experiments_v2\sanity\s3_shuffled_labels.py
python experiments_v2\sanity\s3_shuffled_labels_test.py
python experiments_v2\sanity\s4_simple_baselines.py
python experiments_v2\sanity\s5_within_subject.py
python experiments_v2\sanity\s6_logit_variability.py
python experiments_v2\phase2\run_suite.py
python experiments_v2\phase3\prepare_folds.py
python experiments_v2\phase3\run_phase3_suite.py
python experiments_v2\phase3\tune_ridge_validation.py
python experiments_v2\phase4\recompute_content_word_metrics.py
python experiments_v2\phase4\analyze_results.py
python experiments_v2\phase4\write_reports_v2.py
```

`run_phase3_suite.py` runs the 111 planned jobs: all eight neural models in six folds with seed 42, seeds 43/44 on folds 1–3, all eight models on the sentence holdout with seed 42, and fixed-alpha ridge pilots. `tune_ridge_validation.py` then writes the final ridge results to `experiments_v2/phase3/ridge_validation_selected/`; these are selected from alpha {.1, 1, 10} by validation MRR and are the ridge results used in the final report. `recompute_content_word_metrics.py` applies the saved 115-word stopword list to saved test predictions without changing model outputs. `analyze_results.py` writes the JSON summary and four SVG figures; `write_reports_v2.py` renders the Markdown reports from that summary.

The final run used 8 epochs, batch size 256, learning rate 3e-4, weight decay .01, two warmup epochs, clip norm 1.0, seed 42 in all folds and seeds 43/44 in the first three folds. The unseen-sentence split has one seed. Alpha for ridge is selected separately on validation data for each split. Checkpoints and test outputs are retained per run.

## Files

- `sanity_summary.md`, `phase2_status.md`, `phase3_status.md`, `phase4_status.md`
- `experiment_log.md`, `final_results.md`, `claims_vs_evidence.md`
- `figures/`: per-subject performance, unique predictions, frequency trend, and Phase 2 curves
- `requirements.txt`: pinned runtime dependencies
- `sampling_rate_audit.md`: verified and unverified timing metadata
- `experiments_v2/phase2_5_controls_extended/`: archived supplementary outputs; original runner source is missing, so these are not reproduced by the commands above

## Reproducibility limits

The HDF5 and cache do not contain sample-rate/epoch-window provenance or independent fixation event times. The official paper reports original acquisition at 500 Hz, but that does not establish the effective rate of this 250-sample cache. The reports therefore retain normalized DFT interval labels. The six main folds reuse sentence IDs across participants; only the separate 70-sentence split is sentence-disjoint. No Git commit hash is available for this workspace.
""".replace("alpha {.1, 1, 10}", "alpha [0.1, 1, 10]")
    (REPORTS / "README_v2.md").write_text(readme, encoding="utf-8")

    print(json.dumps({"written": ["reports_v2/final_results.md", "reports_v2/claims_vs_evidence.md", "reports_v2/phase3_status.md", "reports_v2/phase4_status.md", "reports_v2/README_v2.md"]}, indent=2))


if __name__ == "__main__":
    main()
