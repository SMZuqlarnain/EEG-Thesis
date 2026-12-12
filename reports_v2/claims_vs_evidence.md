# Claims versus evidence

## Stage 1 provenance/alignment status — unresolved

**The cached epochs are not verified as fixation-locked to the stored word labels.** The HDF5 has no sampling rate, epoch bounds, onset times, or fixation-event table, and no converter from the source ZuCo 2.0 files was found. Within-subject sentence-disjoint C2 found no clear word-length decoding over the training-mean baseline. C3b is a weak sentence-level result: first/last-word balanced accuracy peaks numerically at k=0, but first-word paired k=0 vs. k=−1/−2 tests did not survive correction. The apparent C3 k=−1 relative-position result is not significant after Holm correction (p_adj=.231). C4 shows consistent time-locked structure but no word-specific structure beyond label-permutation nulls. The previous 53.2% label-permutation result was invalid because real validation labels selected alpha and real test labels scored the model. The corrected 200-permutation sentence-level null averaged 50.12%/50.15% on an eight-subject subset; matched real first-word BA was 56.40%/55.30%, supporting only a weak sentence-boundary effect. Gaussian noise and temporal shuffling reached chance; channel shuffle retained modest residual accuracy for 10-window features. The neural word-retrieval null remains conditional on unresolved provenance/alignment. `data/source_pilot/` was empty, so the source-MAT pilot was not run. See [Stage 1 controls](stage1/controls_results.md), [adjusted p-values](stage1/adjusted_pvalues.md), [permutation audit](stage1/C5_permutation_audit/audit.md), [provenance](stage1/provenance_report.md), and [rebuild plan](stage1/rebuild_plan.md).

## Main claim proposed from these runs

1. **Claim:** Under the train-only-vocabulary, subject-disjoint protocol, the tested neural models do not demonstrate cross-subject word-level retrieval above a training-frequency majority baseline. **Evidence:** `final_results.md` Tables 1–3; neural top-1 is at the majority rate, top-5 is slightly lower, and paired MRR differences are slightly negative after Holm correction.
2. **Claim:** The neural argmax outputs collapse toward the most frequent training word. **Evidence:** `final_results.md` additional-metrics table and `figures/unique_predictions_per_model.svg`; mean unique predictions are below 3 for each neural model and the most common output share is at least 99.3%.
3. **Claim:** The current evidence does not establish successful unseen-sentence generalization. **Evidence:** `final_results.md` unseen-sentence tables: one seed and three test subjects; top-1 ties the majority baseline and intervals are broad.
4. **Claim:** E5 does not establish subject-invariant embeddings. **Evidence:** `final_results.md` subject-probe table: E3 and E5 both remain far above the 33.3% probe chance level.
5. **Claim:** No tested within-subject model exceeded its own majority baseline in the S5 diagnostic. **Evidence:** `reports_v2/sanity_summary.md` and `experiments_v2/sanity/results/S5_within_subject.json`. Scope is limited to four subjects and the tested logistic-feature recipe.
6. **Claim:** Stage 1 does not verify the cached EEG-to-word timing. **Evidence:** the HDF5 lacks timing/event metadata; `data/source_pilot/` is empty; C2 word-length decoding is weak; the apparent C3 k=−1 result is not significant after Holm correction; C3b provides a weak sentence-boundary result; and C4 supports shared time-locked structure without word-specific structure. The corrected sentence-level label-permutation null is approximately chance, replacing the invalid prior 53.2% row-shuffle control.

## Claims deliberately excluded

- “Normalized frequency regions do not carry word information.” The models collapsed, and no experiment isolates that representation-level hypothesis.
- “There is no within-subject EEG signal.” S5 tested one simple model on four subjects and cannot support this statement.
- “The embeddings are subject-invariant.” E5 probe accuracy is still far above chance.
- “The method generalizes to unseen sentences.” Only one three-subject, one-seed holdout was run; it did not show above-majority top-1.
- “The legacy 40.34% result was caused by leakage.” Its source run could not be located, so the available evidence cannot distinguish leakage from other protocol differences.
- Physiological theta/alpha/beta/gamma claims. Only normalized DFT intervals are documented for the supplied epochs because their effective sampling rate and window are unknown.
