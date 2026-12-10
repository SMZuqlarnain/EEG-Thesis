# E1 checkpoint selection: validation MRR versus validation cosine gap

One training run of the reference broadband model. Both checkpoints were chosen from validation scores only. Each was then scored once on the held-out test participants. Test performance was not used to choose an epoch, change a hyperparameter, or start another run.

Reference run: `E1_broadband_20261207_110759`. That run's checkpoint and results were not modified. The current `scripts/04_train_baseline.py` was not used. It now trains on content-word trials only and selects by content-candidate top-1, which is not the reference objective.

## Configuration that was verified before training

| Choice | Value used |
|---|---|
| Model | `BroadbandEEGTransformer`, d_model 128, 4 heads, 3 pre-norm layers, dropout 0.15. 682,604 trainable parameters. Prototypes frozen. |
| Logits | Cosine to frozen prototypes, divided by temperature 0.1. No class bias. No frequency filter. Sampling rate not assumed. |
| Vocabulary | 629 words, minimum 20 training trials. Index of "the" is 553. |
| Rows | Train 38,217, validation 6,217, test 7,548. Every class occurs in validation and in test. |
| Participants | Train: YAC, YAG, YAK, YDG, YDR, YFR, YFS, YHS, YIS, YLS, YMD, YMS, YRH, YRK. Validation: YRP, YSD. Test: YSL, YTL. |
| EEG | Cached per-trial per-channel time demean, then per-trial per-channel z-score over time. No shared scale. |
| Word vectors | Unweighted mean of the 629 vectors removed, then each vector L2-normalised. |
| Objective | Inverse-square-root weighted cross-entropy on all in-vocabulary trials, plus same-word contrastive loss at weight 1, plus variance hinge at weight 0.1. Closed-class trials were included. |
| Optimiser | AdamW, learning rate 3e-4, weight decay 0.01, gradient clip 1, linear warmup for 2 epochs, then cosine decay. Batch size 256. Seed 42. cuDNN benchmark on, deterministic mode off, TF32 allowed. |
| Augmentation | One batch time shift in −4…+4, one shared 12-sample zero span, 5% channel dropout, gain in [0.9, 1.1], Gaussian noise of standard deviation 0.02. |
| Epochs | 20. |

The reference checkpoint records patience 6 and `min_epochs` 8. Early stopping was not applied, so both selection rules saw all 20 epochs. The cosine gap was still increasing at epoch 20, so patience 6 would not have stopped this run. The executed schedule is the same 20 epochs the reference run completed.

Class-index alignment was checked against the audit and not reopened: vocabulary length 629, "the" at index 553, training count of "the" equal to 2,269, and the inverse-square-root weight of "the" equal to 0.1247603374.

## How the two checkpoints were chosen

After every epoch the full validation set was scored against all 629 prototypes. Top-1, top-5, mean reciprocal rank, and the cosine gap were computed from one float32 logit matrix. Ranks use a stable argsort. A tied score keeps the lower class index. A tied epoch keeps the earlier epoch. No epoch actually tied.

The cosine gap is the reference E1 gap: mean cosine of the true word minus mean cosine of the word on the circularly shifted label (`np.roll(y, 1)`). Cosine is the logit multiplied by temperature 0.1. The gap against the mean of the other 628 classes was stored and was not used for selection. On a collapsed embedding that second gap is large even when the trial is ignored, which is why the reference run did not select on it.

## Validation

| Metric | Best-MRR checkpoint | Best-cosine-gap checkpoint |
|---|---:|---:|
| Selected epoch | 3 | 20 |
| Top-1 | 0.0560 | 0.0532 |
| Top-5 | 0.1570 | 0.1372 |
| MRR | 0.1106 | 0.1026 |
| Balanced accuracy | 0.001598 | 0.001601 |
| Macro-F1 | 0.000250 | 0.000381 |
| Weighted-F1 | 0.00784 | 0.00916 |
| Cosine gap | +0.000862 | +0.001944 |
| Unique predicted classes | 9 | 35 |
| Percentage predicted as "the" | 92.6% | 87.3% |
| Prediction entropy (nats) | 0.320 | 0.678 |
| Classes with nonzero recall | 2 | 4 |

Uniform entropy over 629 classes is 6.444. Chance balanced accuracy for a constant prediction is 0.001590. Validation top-1 at epoch 1 is 0.05742, which is the validation rate of "the", and that epoch predicts "the" on every trial.

The MRR checkpoint's nonzero-recall words are "the" (recall 0.936, precision 0.058) and "was" (recall 0.069, precision 0.037). The gap checkpoint adds "and" (recall 0.046) and "president" (recall 0.042, 2 hits in 48 trials). "the" is still 5,428 of 6,217 validation predictions at epoch 20.

Across the 20 epochs the cosine gap correlates −0.91 with MRR, −0.91 with top-1, +0.29 with balanced accuracy, and +0.88 with macro-F1. The macro-F1 correlation is a correlation of very small numbers: the best macro-F1 is 0.000405 at epoch 18. The best balanced accuracy is 0.001795 at epoch 14. Neither selection rule chooses those epochs.

### Epoch history

| Epoch | Loss | Top-1 | Top-5 | MRR | Balanced accuracy | Macro-F1 | Cosine gap | % "the" | Nonzero recall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11.994 | 0.0574 | 0.1536 | 0.1094 | 0.001590 | 0.000173 | +0.000287 | 100.0 | 1 |
| 2 | 11.921 | 0.0571 | 0.1424 | 0.1074 | 0.001587 | 0.000190 | +0.000489 | 99.5 | 2 |
| 3 | 11.905 | 0.0560 | 0.1570 | 0.1106 | 0.001598 | 0.000250 | +0.000862 | 92.6 | 2 |
| 4 | 11.893 | 0.0573 | 0.1427 | 0.1088 | 0.001585 | 0.000173 | +0.000811 | 99.7 | 1 |
| 5 | 11.888 | 0.0573 | 0.1483 | 0.1099 | 0.001585 | 0.000172 | +0.000694 | 99.9 | 1 |
| 6 | 11.882 | 0.0571 | 0.1546 | 0.1102 | 0.001598 | 0.000225 | +0.000814 | 98.4 | 2 |
| 7 | 11.876 | 0.0568 | 0.1465 | 0.1085 | 0.001610 | 0.000255 | +0.001149 | 98.1 | 3 |
| 8 | 11.869 | 0.0555 | 0.1498 | 0.1074 | 0.001540 | 0.000184 | +0.001214 | 96.5 | 2 |
| 9 | 11.861 | 0.0552 | 0.1440 | 0.1056 | 0.001627 | 0.000255 | +0.001461 | 92.3 | 3 |
| 10 | 11.855 | 0.0568 | 0.1477 | 0.1075 | 0.001595 | 0.000227 | +0.001071 | 98.6 | 2 |
| 11 | 11.846 | 0.0540 | 0.1441 | 0.1049 | 0.001563 | 0.000309 | +0.001271 | 92.7 | 4 |
| 12 | 11.839 | 0.0548 | 0.1443 | 0.1048 | 0.001623 | 0.000321 | +0.001468 | 92.1 | 4 |
| 13 | 11.831 | 0.0548 | 0.1396 | 0.1044 | 0.001606 | 0.000356 | +0.001887 | 92.1 | 5 |
| 14 | 11.822 | 0.0534 | 0.1406 | 0.1029 | 0.001795 | 0.000282 | +0.001938 | 88.5 | 4 |
| 15 | 11.816 | 0.0542 | 0.1414 | 0.1041 | 0.001586 | 0.000341 | +0.001753 | 90.5 | 4 |
| 16 | 11.810 | 0.0526 | 0.1380 | 0.1023 | 0.001533 | 0.000321 | +0.001870 | 87.7 | 4 |
| 17 | 11.807 | 0.0545 | 0.1396 | 0.1043 | 0.001613 | 0.000375 | +0.001839 | 91.4 | 5 |
| 18 | 11.804 | 0.0532 | 0.1387 | 0.1030 | 0.001615 | 0.000405 | +0.001900 | 88.3 | 5 |
| 19 | 11.799 | 0.0532 | 0.1377 | 0.1028 | 0.001601 | 0.000379 | +0.001938 | 87.4 | 4 |
| 20 | 11.800 | 0.0532 | 0.1372 | 0.1026 | 0.001601 | 0.000381 | +0.001944 | 87.3 | 4 |

Training loss moves from 11.994 to 11.800. Cross-entropy stays near `log(629) ≈ 6.44` and the contrastive term stays near 5.54. The same flat loss was reported for the reference run.

## Test

These numbers were computed after both checkpoints had been saved. The same 7,548 test trials and the same metric code were used for both. YSL and YTL did not enter training or checkpoint selection.

Full-vocabulary metrics below pass all 629 classes. Every test class is present, so macro-F1 over classes in `y_true` equals macro-F1 over 629 classes. The frequency of "the" in the test set is 437/7,548 = 0.05790. The published majority top-5 for this split is 0.1846. Chance top-1 and chance balanced accuracy are 0.001590.

| Metric | Best-MRR checkpoint (epoch 3) | Best-cosine-gap checkpoint (epoch 20) |
|---|---:|---:|
| Top-1 | 0.0578 | 0.0531 |
| Top-5 | 0.1818 | 0.1602 |
| MRR | 0.1220 | 0.1110 |
| Balanced accuracy | 0.002245 | 0.001675 |
| Macro-F1 | 0.000450 | 0.000397 |
| Weighted-F1 | 0.00846 | 0.00955 |
| Cosine gap | +0.000674 | +0.001216 |
| Unique predicted classes | 11 | 36 |
| Percentage predicted as "the" | 90.1% | 85.3% |
| Prediction entropy (nats) | 0.406 | 0.760 |
| Classes with nonzero recall | 5 | 6 |

Words with recall above zero, MRR checkpoint:

| Word | Support | Predictions | Recall | Precision |
|---|---:|---:|---:|---:|
| the | 437 | 6,797 | 0.945 | 0.061 |
| was | 267 | 605 | 0.075 | 0.033 |
| george | 32 | 23 | 0.031 | 0.043 |
| 1986 | 9 | 42 | 0.111 | 0.024 |
| 1934 | 4 | 38 | 0.250 | 0.026 |

The two year labels each contribute one correct trial. "george" contributes one.

Words with recall above zero, cosine-gap checkpoint:

| Word | Support | Predictions | Recall | Precision |
|---|---:|---:|---:|---:|
| the | 437 | 6,436 | 0.876 | 0.060 |
| was | 267 | 219 | 0.026 | 0.032 |
| and | 288 | 113 | 0.024 | 0.062 |
| his | 191 | 37 | 0.010 | 0.054 |
| january | 9 | 33 | 0.111 | 0.030 |
| in | 206 | 12 | 0.005 | 0.083 |

"january" is one correct trial. "in" is one. The most common non-"the" prediction at this checkpoint is "1950" (357 times, precision 0).

The leading confusions at both checkpoints are function words predicted as "the": "and", "was", "in", and "of".

### YSL and YTL

Trial-level top-1, top-5, MRR, and cosine gap still rank each trial against all 629 prototypes. Participant macro-F1 below is the average over all 629 classes. YSL's labels contain 626 classes and YTL's contain 624, so a present-class average is a slice score. Those two averages differ only in the fifth significant figure and are not repeated here.

YSL has 3,876 trials, of which 207 are "the" (0.0534). YTL has 3,672 trials, of which 230 are "the" (0.0626).

| Metric | YSL, MRR epoch | YSL, gap epoch | YTL, MRR epoch | YTL, gap epoch |
|---|---:|---:|---:|---:|
| Top-1 | 0.0503 | 0.0485 | 0.0656 | 0.0580 |
| Top-5 | 0.1832 | 0.1631 | 0.1803 | 0.1571 |
| MRR | 0.1185 | 0.1078 | 0.1257 | 0.1144 |
| Balanced accuracy | 0.00262 | 0.00177 | 0.00186 | 0.00157 |
| Macro-F1 (629 classes) | 0.000370 | 0.000303 | 0.000412 | 0.000398 |
| Cosine gap | +0.000495 | +0.001154 | +0.000863 | +0.001283 |
| Unique predicted classes | 8 | 26 | 10 | 26 |
| Percentage predicted as "the" | 91.4% | 85.6% | 88.6% | 84.9% |
| Prediction entropy (nats) | 0.375 | 0.695 | 0.428 | 0.772 |
| Classes with nonzero recall | 4 | 5 | 3 | 4 |

YSL words with recall above zero are "the", "was", "1986", and "1934" at the MRR checkpoint, and "the", "was", "and", "in", and "january" at the gap checkpoint. YTL words are "the", "was", and "george" at the MRR checkpoint, and "the", "was", "and", and "his" at the gap checkpoint.

## Answers

1. Selecting by validation MRR raises test MRR from 0.111 to 0.122.
2. It also raises test top-1 from 0.0531 to 0.0578 and test top-5 from 0.160 to 0.182.
3. On the test set the MRR checkpoint is also slightly higher in balanced accuracy (0.00225 versus 0.00167) and macro-F1 (0.000450 versus 0.000397). On validation the two balanced accuracies are 0.001598 and 0.001601, and the gap checkpoint has the higher macro-F1. Both class-averaged scores stay near the single-class floor of 0.00159. The validation epoch with the highest balanced accuracy was epoch 14, and neither rule selected it.
4. The gap checkpoint predicts 36 classes rather than 11, but only six classes have any correct test trial, against five for the MRR checkpoint. The additional correct classes are "and", "his", "in", and "january", the last two of which are one hit each. Predicting a wider set of words is not the same as recognising a wider set.
5. The majority-word collapse remains. The MRR checkpoint assigns 90.1% of test predictions to "the". The gap checkpoint assigns 85.3%. Entropy is 0.41 and 0.76 nats, against 6.44 for a uniform prediction. Precision of "the" is about 0.06 at both checkpoints.
6. The validation history shows a real trade-off between the cosine gap and trial-level retrieval: as the gap rises, MRR and top-1 fall, while macro-F1 rises inside a range below 0.0005. That trade-off does not produce a test checkpoint with class-level recognition. The gap-selected model is worse on test MRR, top-1, top-5, balanced accuracy, and macro-F1. Its only clear test gains are the cosine gap itself, prediction entropy, and the number of distinct predicted strings.
7. Neither checkpoint is evidence of broad word-level semantic decoding. Pooled test top-1 at the MRR checkpoint is 0.0578, below the 0.0579 rate of always predicting "the". Test top-5 is below the majority top-5. Five or six classes have nonzero recall, and the hits outside "the" and "was" are single trials of low-support words. A higher cosine gap does not change that description.
8. The direction is the same for YSL and YTL. For both readers the MRR checkpoint has higher top-1, top-5, and MRR, and a higher share of "the". The gap checkpoint has the higher cosine gap and more predicted classes, and it is still dominated by "the". Absolute level differs: YTL is higher than YSL on top-1 and MRR at both checkpoints. YTL at the MRR checkpoint is 0.0656 against its own "the" rate of 0.0626, which is 11 trials above a constant "the" prediction. YSL is below its own "the" rate at both checkpoints (0.0503 and 0.0485 against 0.0534). The participant difference does not change the conclusion.

## Deviations from the reference run

The training objective, architecture, data split, vocabulary, augmentation, optimiser, seed, and epoch count match the reference. Three procedural points differ, and they are recorded rather than treated as a better model.

- Checkpoint selection saved two states from validation MRR and the roll-1 cosine gap. The reference saved only the gap checkpoint.
- Ranking metrics for selection and for the reported tables come from one float32 logit matrix. The reference computed the cosine gap from embeddings and did not log MRR. Epoch-1 gap here is +0.00028694; the reference epoch-1 gap is +0.00028722.
- The run is seeded and uses the reference cuDNN benchmark setting, so it is not bitwise identical to `E1_broadband_20261207_110759`. That run's gap checkpoint was epoch 17. This run's gap checkpoint is epoch 20. Loss stays in the same range, about 11.8 to 12.0.

No frequency filter, new loss, new sampler, or architecture change was introduced. Original E1 files were hashed before and after the run and were unchanged.
