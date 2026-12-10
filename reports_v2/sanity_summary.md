# Phase 1 sanity summary

## Gate decision

**S1 passed.** E1 memorized 256 in-vocabulary training trials from 24 words: training top-1 reached **98.83% (253/256) at epoch 18**. This demonstrates that the current model, label indices, loss, and training path can fit a small EEG subset. Phase 2 may proceed. It does not establish generalization.

## Checks

- **S1 — tiny-subset overfit:** PASS. Seed 42; 24 classes sampled from the training partition; 629 prototype candidates; vanilla cross-entropy; no augmentation; 100-epoch cap. The model stopped at epoch 18 after reaching the predeclared 98% threshold. Full curve and checkpoint: `experiments_v2/sanity/results/S1_overfit_tiny.json` and `experiments_v2/sanity/artifacts/S1_e1_overfit.pt`.
- **S2 — label/feature alignment:** the HDF5 arrays have matching row counts; there are zero duplicate `(subject, sentence_id, word_id)` keys and zero sentence groups with non-increasing word indices. In all **51,982 in-vocabulary rows**, stored word strings agree with their vocabulary label and fastText row. I manually inspected the 20 saved examples and their neighboring word indices; the stored text sequence is consistent. The file has no event onsets, offsets, or source fixation table, so this cannot independently prove the upstream EEG-to-word timing or exclude an upstream one-word shift. See `experiments_v2/sanity/results/S2_alignment_audit.json`.
- **S3 — shuffled labels:** six-epoch E1 trained after permuting only training labels predicts one class. Validation top-1 is **5.742%**, exactly the validation majority. A separate held-out evaluation selected its checkpoint by validation MRR, then obtained test top-1 **5.790%** vs. test majority **5.790%**, top-5 **18.442% vs. 18.455%**, and MRR **12.521% vs. 12.578%**. It predicted “the” on all 7,548 test trials; no test metric was used for tuning.
- **S4 — simple baselines:** evaluated on validation participants. Ridge-to-fastText obtains **3.442% top-1, 9.217% top-5, MRR 0.0695**; multinomial logistic obtains **1.287% top-1, 5.614% top-5, MRR 0.0440**. Validation majority is 5.742% top-1 and 15.602% top-5. Neither simple baseline beats it on trial-weighted retrieval.
- **S5 — within-subject:** four global-training participants (YAC, YAG, YAK, YDG), each tested with a random-trial split and a sentence-disjoint split. All eight logistic runs are below their own training-majority top-1 (model range **0.00–1.91%**, majority range **4.62–7.96%**). The baseline did not find within-subject decoding above majority. This is evidence for this simple model/feature recipe, not proof that the EEG contains no within-subject signal.
- **S6 — logit variability:** evaluated only on the two validation participants. E1 predicts 32 words, with “the” at **87.31%**; mean across-trial logit SD per class is 0.261 and argmax-label entropy is 0.690 nats. E3 predicts only “the” (**100%**); mean across-trial logit SD per class is 0.0327 and argmax-label entropy is 0 nats. Both have high softmax entropy (6.318 and 6.342 nats of 6.444 possible), so softmax entropy alone obscures the argmax collapse.

## Interpretation and next phase

The gate passes because the model can memorize a small subset. The original cross-subject collapse is not explained by a general inability to optimize or an obvious class-index wiring error. The shuffled-label control reproduces the majority operating point on validation and the original held-out test partition; simple feature baselines and the tested within-subject logistic baseline do not beat majority. Proceed to Phase 2 on validation only, compare one training change at a time, and retain the unseen-sentence and independent alignment limitations.

## Phase 1 status (8 lines)

1. Ran six separate sanity scripts and saved JSON results; S1 also saved a checkpoint and training curve.
2. S1 passed at 98.83% training top-1 on 256 trials / 24 words at epoch 18.
3. S2 passed internal row, vocabulary, prototype-order, and word-index consistency checks; source event alignment is unavailable.
4. S3 shuffled-label validation top-1 matched the 5.742% majority; its separate test top-1 also matched majority at 5.790% with top-5/MRR within 0.02/0.06 percentage points.
5. S4 ridge and logistic top-1 were 3.442% and 1.287%, both below majority.
6. S5’s eight within-subject runs were all below their own majority top-1; no within-subject success was found with this recipe.
7. S6 found E3 argmax predictions fully constant and E1 strongly dominated by “the”; those logit diagnostics use validation only.
8. Gate: **PASS**; next is a validation-only Phase 2 loss/sampling/optimization/normalization diagnosis.
