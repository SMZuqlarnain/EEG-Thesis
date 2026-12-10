# E2 results

Training finished. The test set was scored only after both validation checkpoints had been saved. The primary checkpoint is validation MRR, epoch 1. The cosine-gap checkpoint, epoch 16, is a diagnostic and is not the result used to answer the experimental question.

## Answer

A fixed normalized-frequency representation did not improve word-level semantic decoding relative to broadband E1.

The primary E2 model predicts the word "the" on every test trial. Its top-1 accuracy equals the test frequency of "the" (437 / 7,548 = 0.05790). Its macro-F1 and balanced accuracy equal the always-predict-"the" baseline. Mean pairwise cosine among the test embeddings is 0.9978, and the norm of the mean embedding direction is 0.9989. One class has any correct prediction. That is a constant classifier, not word retrieval.

The same description holds for YSL and for YTL separately. Each participant's top-1 equals that participant's own rate of "the" (YSL 207 / 3,876 = 0.05341; YTL 230 / 3,672 = 0.06264). Both embeddings are collapsed.

## Primary test metrics

Full 629-word vocabulary. 7,548 trials. Score matrix float32.

| Metric | E2, validation MRR, epoch 1 | Majority class | Uniform ranking | E1, validation MRR, epoch 3 | E1 reference, cosine gap |
|---|---:|---:|---:|---:|---:|
| Top-1 | 0.05790 | 0.05790 | 0.00159 | 0.05776 | 0.05114 |
| Top-5 | 0.1823 | 0.1846 | 0.00795 | 0.1818 | 0.1570 |
| MRR | 0.1229 | 0.1057 | 0.01116 | 0.1220 | 0.1097 |
| Macro-F1, all 629 classes | 0.000174 | 0.000174 | — | 0.000450 | 0.000407 |
| Balanced accuracy | 0.001590 | 0.001590 | 0.001590 | 0.002245 | 0.001927 |
| Cosine gap, rolled word | +0.000006 | — | — | +0.000674 | +0.001325 |
| Mean cosine, labelled word | 0.05904 | — | — | 0.06101 | 0.05720 |
| Mean cosine, rolled word | 0.05903 | — | — | 0.06033 | 0.05588 |
| Distinct predicted words | 1 | 1 | — | 11 | — |
| Share predicted "the" | 100% | 100% | — | 90.1% | — |
| Prediction entropy (nats) | 0 | — | 6.444 | 0.406 | — |
| Classes with a correct prediction | 1 | 1 | — | 5 | — |
| Mean pairwise embedding cosine | 0.9978 | — | — | — | — |
| Mean embedding direction norm | 0.9989 | — | — | — | — |

The majority top-5 treats the five most frequent training words, which are "the", "was", "and", "in", and "of", as the predicted set. E2's top-5 is 0.1823, below that baseline of 0.1846. The MRR of 0.1229 is above the MRR of a frequency-ordered constant ranking (0.1057) because the collapsed embedding induces one fixed ranking of the 629 prototypes, and that ranking is not the training-frequency order. It is still one ranking for every trial. It does not change with the EEG beyond the constant direction.

The E1 MRR checkpoint is the selection-matched comparison. Its MRR is 0.1220. E2's MRR is 0.0009 higher, and E2 is the more collapsed of the two: one predicted word against eleven, and one class with a correct trial against five. Macro-F1 is lower. That is not an improvement in word-level decoding.

The original E1 reference was selected by cosine gap, so its lower top-1 and MRR are the pattern already reported for that selection rule. Beating that checkpoint on MRR, while predicting only "the", does not answer the E2 question in the affirmative.

## Participants

Trial-level top-1, top-5, and MRR still rank each trial against all 629 prototypes. Macro-F1 below averages all 629 classes.

| Metric | YSL, epoch 1 | YTL, epoch 1 | YSL, epoch 16 | YTL, epoch 16 |
|---|---:|---:|---:|---:|
| Trials | 3,876 | 3,672 | 3,876 | 3,672 |
| Top-1 | 0.05341 | 0.06264 | 0.04850 | 0.05937 |
| Top-5 | 0.1837 | 0.1808 | 0.1563 | 0.1563 |
| MRR | 0.1212 | 0.1246 | 0.1084 | 0.1141 |
| Macro-F1 | 0.000161 | 0.000187 | 0.000267 | 0.000279 |
| Balanced accuracy | 0.001597 | 0.001603 | 0.001987 | 0.001541 |
| Cosine gap | −0.000056 | +0.000072 | +0.000890 | +0.000893 |
| Share predicted "the" | 100% | 100% | 86.2% | 85.3% |
| Classes with a correct prediction | 1 | 1 | 3 | 3 |
| Mean pairwise cosine | 0.9980 | 0.9977 | 0.9351 | 0.9182 |

YSL's epoch-1 cosine gap is slightly negative. Neither reader shows a retrieval pattern that the other lacks. The two-participant difference in top-1 is the difference in how often each reader fixated "the".

## Secondary checkpoint

Epoch 16 had the largest validation roll-1 cosine gap. On the test set it predicts 25 distinct words and assigns 85.7% of predictions to "the". Entropy is 0.736 nats, against 6.444 for a uniform prediction. Mean pairwise cosine is 0.920. Four classes have nonzero recall:

| Word | Support | Predictions | Recall | Precision |
|---|---:|---:|---:|---:|
| the | 437 | 6,471 | 0.906 | 0.061 |
| and | 288 | 156 | 0.028 | 0.051 |
| was | 267 | 8 | 0.004 | 0.125 |
| 1987 | 6 | 216 | 0.167 | 0.005 |

"was" and "1987" are one correct trial each. "and" is eight. Top-1 falls to 0.0538, below the majority baseline, and MRR falls to 0.1112. Predicting more strings did not produce class-level decoding. This checkpoint is not used as the E2 result.

## Training

Twenty epochs completed. No early stopping. Training loss moved from 11.960 to 11.820. Validation MRR was highest at epoch 1 (0.1100), when validation predictions were also 100% "the". The cosine gap rose from about \(4 \times 10^{-5}\) to about 0.0016 at epoch 16 and was not used for the primary selection. Across the schedule, higher gap coexists with lower MRR and a still-dominant prediction of "the". The history is `experiments/E2_fixed_normalized_frequency/logs/training_history.csv`. The curves are `plots/training_curves.png`.

## What would have counted as an improvement

E2 would have needed to beat the majority top-1 and top-5, raise MRR without remaining a one-class predictor, and show correct retrieval of more than an isolated class, in the same direction for both held-out participants. None of those conditions is met.
