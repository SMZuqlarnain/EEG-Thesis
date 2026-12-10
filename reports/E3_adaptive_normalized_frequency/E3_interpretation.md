# E3 interpretation

The result does not support the claim that adaptive normalized-frequency weighting improves word-level semantic decoding.

No significance test was performed. Differences below are numerical differences on this fixed test split.

1. Top-1 matches E2's validation-MRR checkpoint (5.790% versus 5.790%) and is higher than E1's validation-MRR checkpoint (5.776%).
2. Top-5 is higher than E2 (18.256% versus 18.230%) and higher than E1 (18.177%).
3. MRR is higher than E2 (0.1230 versus 0.1229) and higher than E1 (0.1220).
4. Macro-F1 matches E2 (0.000174 versus 0.000174). Balanced accuracy matches E2 (0.001590 versus 0.001590). Both sit on the majority-word floor because every trial is predicted as "the".
5. Prediction collapse: 100.00% of E3 primary predictions are "the", so there is 1 unique predicted word. E2's primary checkpoint also predicted only "the". E1's validation-MRR checkpoint predicted "the" for 90.05% of trials and used 11 words.
6. Classes with nonzero recall: E3 has 1, E2's primary checkpoint has 1, and E1's validation-MRR checkpoint has 5.
7. Trial-specific ranking: 0.03% of test trials share one complete ranking, and the mean pairwise Spearman correlation is 0.9899. A high share or a high correlation means MRR is largely a property of one prototype order rather than a different order for each trial.
8. On the primary checkpoint the mean within-region standard deviation is 0.0142. The weights vary slightly across trials, and no trial gives one region more than half of the weight. That variation does not show that a region carries word information. The secondary, epoch-20 checkpoint is different: its mean weights are about 0.993, 0.004, 0.002, and 0.001, and every test trial gives R0 more than three quarters of the weight. The validation history shows the same concentration developing after epoch 1. The learned gate therefore becomes nearly a single-region switch, and that checkpoint still does not decode words.
9. Primary-checkpoint participant means are approximately 0.178, 0.318, 0.348, 0.156 for YSL and 0.181, 0.327, 0.341, 0.152 for YTL. The two participants receive similar gates.
10. YSL Top-1 matches E2's YSL result. YTL Top-1 matches E2's YTL result. Both participants are predicted entirely as "the".
11. Against E2, the primary comparison is the validation-MRR checkpoint on both sides. The answers above are that comparison. E2's cosine-gap checkpoint is a secondary diagnostic and is in `baseline_comparison.csv`.
12. Against the broadband E1 validation-MRR checkpoint, Top-1 is higher, Top-5 is higher, and MRR is higher. The original E1 cosine-gap run is also listed in the comparison table and is not the same checkpoint.
13. The result does not support the claim that adaptive normalized-frequency weighting improves word-level semantic decoding.
14. The effective sampling rate and the epoch duration are unknown, so the regions are normalized-frequency intervals rather than physiological bands. Only YSL and YTL are held out. Sentence identifiers in the test rows also occur in training, so this is unseen-participant performance on overlapping sentence material. It is not unseen-sentence generalisation and it is not a population estimate.

## Applicable cases

- Case 1 applies relative to E2. MRR is higher, and the predictions remain concentrated on very few classes. That is a numerical ranking change without evidence of word-level decoding.
- Case 2 applies. Top-1 is at or below the majority-word baseline, so the model has not shown a reliable gain over predicting 'the'.

## What would have counted as support

Support would have required retrieval above the majority baseline, a real reduction in single-class prediction, and the same direction of change in both held-out participants. A higher MRR with a collapsed prediction set would not have been enough.
