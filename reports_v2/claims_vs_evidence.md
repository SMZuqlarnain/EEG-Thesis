# Claims versus evidence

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
