# E1_v2 issue audit

No new training was run. Test labels were not used to choose a checkpoint. Original E1 files were not modified.

## 1. Evaluation correctness

The 629-class candidate set is the one used for top-1, top-5, MRR, balanced accuracy, macro-F1, and the cosine gap.

Confirmed:

- Vocabulary length is 629. The index of “the” is 553.
- Saved test labels match `encode_targets` on the same vocabulary. Every label is in `0…628`.
- Every one of the 629 classes occurs at least once in the validation labels and at least once in the test labels.
- Saved predictions are inside `0…628`.
- For the full test set, macro-F1 over classes present in `y_true` equals macro-F1 over all 629 labels. The same is true of balanced accuracy. The slice is the full vocabulary.
- Logit argmax and cosine argmax agree on every trial except one trial in `replicate` and one trial in `class_contrastive`. That is a float32 logit versus a float64 recomputed cosine, on a near-tie. It is not a shifted class index. Top-5 differs by at most one trial for the same reason: classification top-5 uses `argpartition` on float32 logits, and MRR uses `argsort` on float64 cosines.

The sklearn warning is real and narrow. `content_word_report` scores only trials whose true word is open-class, then calls `f1_score`. The predictions on those trials still include function words, which are absent from that slice’s `y_true`. Sklearn warns. Runs that also predict classes a single participant never produced warn again inside the per-participant F1. The warning does not add those classes to the 629-way top-1, top-5, or MRR. Macro-F1 in the content-word slice is averaged over classes present in that slice, so it is not the 629-class macro-F1.

Recommended correction, when edits are approved: compute top-1, top-5, MRR, and the cosine gap from one float32 score matrix. Pass `labels=np.arange(629)` into every full-vocabulary F1 call. For a content-word or single-participant slice, keep the restricted average and record that it is not the 629-class score, so the warning is not mistaken for a mapping error.

## 2. Why MRR falls while balanced accuracy and macro-F1 rise

Balanced accuracy and macro-F1 are unweighted means over classes. MRR and top-1 are means over trials. A few correct rare-class predictions raise the first pair and do almost nothing for the second. The frequent-word neighborhood does the opposite: it makes the true word’s rank look good on ordinary trials and leaves most class recalls at zero.

`classification_only` validation, same run:

| Epoch chosen by | Top-1 | Top-5 | Balanced accuracy | Macro-F1 | MRR | Cosine gap |
|---|---:|---:|---:|---:|---:|---:|
| MRR, top-1, or top-5 (epoch 1) | 0.0574 | 0.1514 | 0.00159 | 0.000173 | 0.1082 | +0.00026 |
| Cosine gap (epoch 19) | 0.0312 | 0.0849 | 0.00237 | 0.001402 | 0.0666 | +0.00311 |

Epoch 1 is the majority-word operating point. By epoch 19 the cosine gap, balanced accuracy, and macro-F1 are higher, and MRR, top-1, and top-5 are lower. The test checkpoint from that gap epoch predicts 344 classes, assigns 24.9% of predictions to “the,” and has MRR 0.059. Eighteen classes have recall above zero. Several of those classes have 3–8 test trials, so one hit is a recall of 0.12–0.33 and moves macro-F1.

`inverse_frequency` never reaches the majority-word MRR. Its best validation MRR is 0.0110 at epoch 10. The gap-selected epoch 19 has validation MRR 0.0100. Test MRR is 0.0092. Test predictions are rare words (`radio` 731 times, `detroit` 549, `1983` 348). Ten classes have recall above zero, all with small support. Balanced accuracy on test is 0.00293 because those small classes count equally with “the,” whose recall is zero.

Confirmed mechanism: inverse-frequency cross-entropy gives every class the same total loss mass. There are hundreds of rare classes. Their gradients pull embeddings toward rare prototypes. The test labels are still dominated by frequent words, so the rank of the true word falls to about chance. This is not a class-index error. Top-1 and semantic top-1 match exactly.

## 3. Balanced sampling

The sampler is `WeightedRandomSampler` on a `TensorDataset` of paired `(eeg, label)` rows, with replacement, one epoch of `len(train)` draws, weight `1/count[label]`. Labels stay attached to their EEG rows. Evaluation still takes `argmax` over all 629 logits. There is no dropped candidate column and no remapped index.

In 200 simulated batches of 256, a natural shuffle gives “the” about 11% of the trials that have a same-word partner. The balanced sampler gives “the” none. A word with 20 training trials is about 100 times more likely to be drawn than “the.” The run also kept the original inverse-square-root class weights, so rare words are over-represented in the batch and then up-weighted again in the loss.

Test behavior matches that training distribution. “the” is 0% of predictions. The leading predictions are low-count words: `1947` (339), `aristotle` (273), `brevet` (261), `sitcom` (226), `1997` (222). Seven classes have recall above zero, each with 3 or 4 test trials. Validation MRR stays between 0.0053 and 0.0071 for all 20 epochs. Uniform MRR is about 0.0102. The ranker is worse than a uniform ranking because the embedding points at prototypes the test sentences rarely contain. Mean cosine to the true word on test is −0.049.

Recommended correction, if this ablation is repeated: equalize class exposure once. Use uniform cross-entropy weights with the balanced sampler. Keep the 629-way evaluation. Treat the completed run as a confounded ablation, not as a broken index map.

## 4. Loss and gradient magnitudes

One unchanged training batch of 256, evaluated at the saved checkpoints. Gradient norms are the root-sum-square inside each module. No optimizer step was taken.

| Checkpoint | CE loss | Contrastive loss in the objective | Variance loss | Stem grad, CE | Stem grad, contrastive | Stem grad, variance |
|---|---:|---:|---:|---:|---:|---:|
| replicate | 6.289 | 5.545 | 0.041 | 0.440 | 0.714 | 0.026 |
| class_contrastive | 6.314 | 5.567 | 0.042 | 0.366 | 1.102 | 0.017 |
| classification_only | 6.080 | 0 | 0.009 if computed, weight 0 | 1.038 | 10.05 if the term is evaluated, weight 0 | 0.027 |

The variance hinge is active on the collapsed models and almost quiet once embeddings spread. At weight 0.1 its parameter gradient is about 30–60 times smaller than the contrastive gradient. It is not shaping the representation.

On `replicate`, the contrastive gradient through the stem is larger than the cross-entropy gradient. On `classification_only`, same-word trials are no longer aligned, so the contrastive loss that was turned off would now be 7.16 and its stem gradient would be about ten times the cross-entropy gradient. Putting that term back at weight 1 would overwhelm the classification gradient and pull the representation back together. That is interference with a spread embedding, and it is also the term that creates the frequent-word neighborhood behind MRR 0.11. The class-averaged contrastive loss has a still larger stem gradient than cross-entropy and the checkpoint remains collapsed (73.7% predicted “the”). Averaging once per class did not remove that pull.

## 5. Prediction distribution on the saved test checkpoints

Entropy is in nats. The uniform entropy over 629 classes is 6.444. Full per-class recall vectors are in `results/E1v2_*.json`.

| Configuration | Unique predicted | Percent “the” | Entropy | Classes with recall > 0 |
|---|---:|---:|---:|---:|
| replicate | 48 | 78.9% | 1.078 | 5 |
| replicate, balanced-accuracy epoch | 40 | 82.4% | 0.930 | 5 |
| class_contrastive | 22 | 73.7% | 0.972 | 3 |
| frequency-weighted centre | 42 | 76.2% | 1.098 | 5 |
| classification_only | 344 | 24.9% | 3.926 | 18 |
| inverse_frequency | 303 | 0% | 4.352 | 10 |
| balanced_batch | 270 | 0% | 4.600 | 7 |

Recall above zero is concentrated on either “the,” “and,” and “was,” or on classes with fewer than ten test trials. No configuration has a broad recall profile.

## 6. Checkpoint selection, validation only

Cosine-gap selection and MRR selection choose different epochs. These figures are validation scores. The MRR-maximizing weights were not saved, so they were not scored on the test set.

| Configuration | Gap epoch | Val MRR at gap epoch | MRR epoch | Val MRR at MRR epoch | Val top-1 at MRR epoch |
|---|---:|---:|---:|---:|---:|
| replicate | 20 | 0.1008 | 1 | 0.1093 | 0.0574 |
| class_contrastive | 19 | 0.1005 | 3 | 0.1096 | 0.0574 |
| frequency-weighted centre | 20 | 0.1011 | 3 | 0.1094 | 0.0574 |
| classification_only | 19 | 0.0666 | 1 | 0.1082 | 0.0574 |
| inverse_frequency | 19 | 0.0100 | 10 | 0.0110 | 0.0014 |
| balanced_batch | 19 | 0.0068 | 9 | 0.0071 | 0.0010 |

Gap selection lowers validation MRR for every run that starts near the majority-word solution. The epoch with the best validation MRR is an early epoch whose top-1 equals the validation rate of “the” (0.0574), except for the two runs that never predict “the.” Selecting by MRR would keep that early operating point. It would not, on this evidence, select a model with broad class recall. Balanced accuracy prefers later epochs and those epochs have lower MRR.

## 7. Validation metrics at the checkpoint that was saved

The saved rule was maximum validation cosine gap, except the extra replicate row, which uses maximum validation balanced accuracy. Macro-F1 is over all 629 validation classes, because every class occurs in validation.

| Configuration | Epoch | Top-1 | Top-5 | Balanced accuracy | Macro-F1 | MRR | Cosine gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| replicate | 20 | 0.0516 | 0.1366 | 0.00171 | 0.000396 | 0.1008 | +0.00184 |
| replicate, select by balanced accuracy | 17 | 0.0534 | 0.1380 | 0.00223 | 0.000507 | 0.1019 | +0.00178 |
| class_contrastive | 19 | 0.0523 | 0.1362 | 0.00189 | 0.000432 | 0.1005 | +0.00197 |
| frequency-weighted centre | 20 | 0.0524 | 0.1359 | 0.00208 | 0.000524 | 0.1011 | +0.00204 |
| classification_only | 19 | 0.0312 | 0.0849 | 0.00237 | 0.001402 | 0.0666 | +0.00311 |
| inverse_frequency | 19 | 0.0011 | 0.0053 | 0.00133 | 0.000387 | 0.0100 | +0.00189 |
| balanced_batch | 19 | 0.0003 | 0.0047 | 0.00079 | 0.000046 | 0.0068 | +0.00222 |

## Confirmed problems and hypotheses

Confirmed:

- The sklearn warning comes from scoring a slice whose predictions include classes that slice does not contain. The full-vocabulary top-1, top-5, MRR, and 629-class macro-F1 are on the intended candidate set.
- One-trial disagreements between logit argmax and recomputed cosine are numerical ties.
- Balanced accuracy and macro-F1 rise when a handful of rare classes receive a hit. MRR falls when embeddings leave the frequent-word neighborhood.
- The balanced sampler pairs labels with the correct rows and still evaluates 629 classes. It also removes “the” from training batches, and the unchanged inverse-square-root weights amplify rare classes a second time.
- The contrastive gradient is larger than the cross-entropy gradient at the collapsed checkpoints. The variance gradient is negligible at weight 0.1.
- Cosine-gap selection has lower validation MRR than the epoch with the best validation MRR. That MRR epoch is the majority-word regime for the collapsed runs.

Hypothesis, not established as a bug:

- A smaller contrastive weight could keep some same-word structure without a full collapse. The gradient ratio says the current weight of 1 dominates cross-entropy. Whether a lower weight improves both MRR and balanced accuracy is untested.

Recommended next experiment, after approval only: rerun the original objective once, save the epoch with the best validation MRR and the epoch with the best validation cosine gap, and score each once on the test set. In a separate run, repeat balanced sampling with uniform class weights. Leave E2 unstarted. Do not pick the winner from the test numbers.
