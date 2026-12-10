# E1 audit: broadband EEG Transformer

Reference run: `E1_broadband_20261207_110759`  
Checkpoint: `checkpoints/E1_broadband_20261207_110759.pt`  
Results: `results/E1_broadband_20261207_110759.json`  
Audit measurements: `reports/e1_audit_measurements.json`  
Hardware used for the reload: NVIDIA GeForce RTX 4060 Laptop GPU.  
Git: this directory is not a repository, so no commit hash is available.

E1 is a subject-independent broadband baseline. It does not test frequency-specific or adaptive frequency-specific learning. The held-out evaluation is generalisation to two unseen participants who read sentence IDs that also occur in training. It is not generalisation to unseen sentences.

A later run, `E1_broadband_20261207_113401`, used a different objective (content-word trials only, checkpoint by content-candidate top-1). It is not part of the E1 reference and is not compared as if it were.

## What the reference implementation did

The saved configuration is the authority for E1. The current `scripts/04_train_baseline.py` no longer matches that run. See the source-drift section.

| Choice | E1 as run |
|---|---|
| Participants | Alphabetical hold-out. Train 14, validation YRP and YSD, test YSL and YTL. |
| Vocabulary | 629 words with at least 20 training trials and a fastText vector. |
| Normalisation | Per-trial, per-channel z-score over time. No shared scale. No filter. |
| Word vectors | Unweighted mean of the 629 vectors removed, then each vector L2-normalised. Frozen. |
| Encoder | Spatial-temporal stem, 31 learned-position tokens, 3 pre-norm Transformer layers, d_model 128, then a linear map to 300-d. |
| Logits | Cosine similarity to the frozen prototypes, divided by temperature 0.1. No class bias. |
| Loss | Weighted cross-entropy + same-word contrastive loss (weight 1) + variance hinge (weight 0.1). |
| Class weights | Inverse square root of the training count, rescaled to sum to 629. |
| Augmentation | One circular time shift per batch, one shared 12-sample zero span, 5% channel dropout, gain in [0.9, 1.1], Gaussian noise with standard deviation 0.02. |
| Selection | Maximum validation cosine gap over 20 epochs. The selected epoch is 17. |
| Seed | 42. Trainable parameters: 682,604. Prototypes are a buffer, not parameters. |

The stem maps `(batch, 105, 250)` to `(batch, 31, 128)`. The embedding is `(batch, 300)`. Logits are `(batch, 629)`. A zero input produces finite logits. Reloading the checkpoint into the current `BroadbandEEGTransformer` reports no missing or unexpected weights. The stored prototypes match the rebuilt centred vectors to `6e-8`.

## A. Data integrity

Confirmed from the HDF5 tables and the saved vocabulary, without refitting either.

| Check | Result |
|---|---|
| Epochs, channels, samples | 79,509 × 105 × 250 |
| Participants | 18, each stored as one contiguous block |
| Partitions | Disjoint, and their union is the full participant set |
| Empty word labels | 27, excluded before vocabulary and training |
| Unique non-empty words | 2,386 |
| Duplicate subject–sentence–word keys | 0 |
| In-vocabulary rows | Train 38,217, validation 6,217, test 7,548 |
| Vocabulary source | Training participants only, minimum count 20 |
| Vector file order | Identical to `vocabulary.json` |
| Words with no vector | 26 eligible words dropped, not filled with random vectors |
| Shared normalisation fit on val/test | None. Each trial is scaled by its own channel standard deviations. |
| Test used for selection | No. The saved history uses validation metrics only. |
| Sentence IDs in test that also appear in train | 100% of test rows |

Test rows reload to the same participants and the same scores as the JSON: YSL 3,876 trials, top-1 4.70%; YTL 3,672 trials, top-1 5.56%. Recomputed test top-1 is 5.1139%, balanced accuracy is 0.001927, and MRR is 0.10965, against saved 5.1139%, 0.001927, and 0.10968. The class-index mapping between labels and prototypes is intact.

Macro-F1 in the original metric code averages over classes present in `y_true`. On this test split every one of the 629 classes occurs at least once, so that choice does not hide missing classes here. The implementation would overstate macro-F1 on a slice that omitted classes.

## B. Model

Positional encoding is a learned `(1, 31, 128)` parameter added to every token. There is no attention mask and no padding; every token is valid. The encoder is pre-norm, GELU, four heads, three layers.

A bypass adds the mean of three fixed time windows (samples 0–79, 80–169, 170–249) after the Transformer. Those windows assume 250 samples. They are not frequency bands.

Embeddings are L2-normalised. On the test set their norms are 1.0 and every logit and embedding is finite. They are not diverse. Mean pairwise cosine is 0.896 (5th–95th percentile 0.838–0.946). The norm of the mean embedding is 0.946, so the cloud is a tight cap around one direction. The mean per-dimension standard deviation is 0.018.

## C. Loss

### Weighted cross-entropy

PyTorch mean-reduced cross-entropy weights each trial by `weight[y]` and divides by the sum of those weights. The inverse-square-root weights are applied in that sense.

They do not equalize classes. A class with count `n` still contributes total mass proportional to `sqrt(n)`. For “the” (`n = 2,269`) that share is 1.11% of the training loss mass. The ten most frequent words together are 6.83%. A rare word with 20 trials receives a per-trial weight about 10.6 times the weight of “the”. Inverse-frequency weighting would give every class an equal 0.159% share, including “the”.

So the cross-entropy term is not secretly a majority-class loss. Incorrect class weighting is not the main reason the argmax is “the”.

On a 256-trial training batch from the reloaded model, with no augmentation and no parameter update:

| Term | Value | Weight in the total |
|---|---:|---:|
| Cross-entropy | 6.218 | 6.218 |
| Contrastive | 5.622 | 5.622 |
| Variance hinge | 0.0401 | 0.0040 |
| Total | 11.843 | |

The training log moves only from 11.994 at epoch 1 to 11.798 at epoch 20. Both the cross-entropy and the contrastive term are still near the value expected when cosine scores are weakly informative (`log 629 ≈ 6.44`, and a same-word InfoNCE term of about 5–6).

### Same-word contrastive loss

For a batch embedding matrix `Z` of unit vectors and labels `y`:

1. Logits are `Z Z^T / 0.1`, with the diagonal set to `-1e4` after a max subtraction.
2. Positives are other trials in the batch with the same label.
3. The loss is the mean, over trials that have at least one positive, of the negative log of the average positive softmax probability.
4. Trials whose word appears once in the batch are dropped.

Gradients reach the stem (gradient norm 1.30), the embedding layer (1.01), the Transformer (0.55), the bypass (0.27), and the positional parameters (0.05). The prototype buffer does not require gradients.

The positive set is dominated by frequent words. Across all training pairs, “the” accounts for 38.4% of same-word pair slots and the ten most frequent words account for 81.1%. In the probed batch, 156 of 352 positive slots were “the”, and only 46 of 179 classes in the batch entered the contrastive mean. A simulation of random batches puts 466 classes below 0.1 expected paired trials per batch.

This loss pulls repeated words together. It barely sees rare words. It does not, by itself, require the whole batch to collapse: if every vector were identical, positives and negatives would have the same cosine and the loss would remain large. Combined with a weak EEG signal, the frequent-word pairs are the only reliable attractors.

### Variance hinge

`mean(relu(1/sqrt(300) - std(Z, dim=batch)))`. The target standard deviation is 0.0577, the isotropic value for a unit vector. The test embeddings sit at 0.018, so the hinge is active. At weight 0.1 it contributes about 0.004 to a loss near 11.8. It cannot compete with the other two terms, and it did not prevent collapse.

### Prototype geometry

After the unweighted mean is removed, the frequency-weighted centroid of the 629 vectors still has cosine 0.78 with “the”, then 0.67 with “in”, 0.66 with “of”, and 0.66 with “and”. The mean test embedding’s nearest prototypes are the, and, was, of, his, in, a, to. A representation that collapses toward the words the batch actually contains will have argmax “the”.

## D. Prediction collapse

Test set, selected checkpoint:

| Diagnostic | Value |
|---|---:|
| Unique predicted classes | 44 of 629 |
| Predictions equal to “the” | 6,153 / 7,548 = 81.52% |
| True frequency of “the” | 5.79% |
| Prediction entropy | 0.971 nats |
| Label entropy | 5.571 nats |
| Uniform entropy | 6.444 nats |
| Classes with recall above 0 | 6 |
| Recall of “the” | 0.840 |
| Precision of “the” | 0.060 |

YSL: 80.4% predicted “the”, top-1 4.70%. YTL: 82.7% predicted “the”, top-1 5.56%. Validation is the same pattern: 87.3% predicted “the”, 32 unique classes, top-1 5.32%.

The next test predictions are george (2.98%), was (2.70%), 1950 (2.37%), 1986 (2.19%), and and (2.01%). Several of those have precision 0. The model is not a literal one-class classifier, but it is close.

A constant embedding equal to the mean test direction, scored with the same prototypes, gets top-1 5.79%, top-5 18.26%, and MRR 0.124. That is the majority-class top-1 and a higher MRR than the trained model (0.110). Shuffling the real embeddings across trials gives top-1 4.90% and MRR 0.104. The trained model is slightly above a shuffle and below its own mean direction.

The roll-1 cosine gap is +0.00132 (true cosine 0.05720, rolled-word cosine 0.05588). The constant embedding’s roll-1 gap is about 0, because a roll permutes the same label multiset. The small positive gap is the only quantity on which the trained model clearly beats a constant vector. It is not word classification. Mean cosine to all other vocabulary entries is 0.00136, so the gap against that baseline is 0.056. That larger gap is what a vector aimed at the frequent-word cluster produces even when it ignores the trial, and it is not the metric E1 saved.

### Cause, given the evidence

Confirmed:

- Class imbalance in the contrastive pair distribution, not a broken inverse-square-root cross-entropy weight.
- Prototype geometry: the frequent-word centroid is “the”.
- Embedding collapse, with pairwise cosine about 0.90.
- A variance penalty whose weighted magnitude is negligible.
- Loss values that barely move across 20 epochs.

Rejected:

- Swapped class indices, unfrozen prototypes, non-finite outputs, validation or test leakage into the vocabulary, the normalisation statistics, or the checkpoint choice.

Not established by the audit alone, and left to the E1_v2 ablations:

- How much of the collapse disappears if the contrastive term is removed, if batches are rebalanced, or if the frequency-weighted prototype mean is removed.
- Whether any remaining failure is lack of word-locked information in these 250 samples.

## E. Checkpoint selection

Validation history has top-1, top-5, balanced accuracy, macro-F1, and the roll-1 cosine gap. It does not have MRR, so the original run cannot show whether the gap tracked MRR.

| Validation metric | Best epoch | Value at that epoch | Value at the selected epoch 17 |
|---|---:|---:|---:|
| Cosine gap | 17 | +0.001963 | +0.001963 |
| Top-1 | 1 | 0.05742 | 0.05324 |
| Top-5 | 1 | 0.1533 | 0.1387 |
| Balanced accuracy | 5 | 0.001893 | 0.001740 |
| Macro-F1 | 16 | 0.000359 | 0.000337 |

Correlation of the gap with validation top-1 across the 20 epochs is −0.92. Correlation with top-5 is −0.72. Correlation with balanced accuracy is +0.48. Correlation with macro-F1 is +0.88, on a macro-F1 that stays below 0.0004.

Epoch-1 top-1 equals the validation frequency of “the” (0.05742). Later epochs raise the gap and lower top-1. The field `best_validation_balanced_accuracy` in the JSON is the balanced accuracy at the gap-selected epoch, not the best balanced accuracy.

The roll-1 gap is a reasonable probe of trial-specific alignment, because a constant embedding scores about zero. It is a poor checkpoint rule for this run: the differences it ranks are around 0.001, it moves against top-1, and the selected model is worse than predicting from its own mean embedding. With two validation participants, the gap is also a noisy subject-level statistic.

## Source drift

`scripts/04_train_baseline.py` now drops closed-class trials from the loss and selects the checkpoint by validation content-candidate top-1. The reference JSON does neither. Its `rows` field is `train / validation / test`, not `train_content`. Patience in the checkpoint is 6 and `min_epochs` is 8; the current script defaults to 8 and 15. The reference run still completed 20 epochs because the gap last improved at epoch 17.

Running the current script would not reproduce E1. The E1 files were not edited or overwritten by this audit. E1_v2 is a new code path.

## Augmentation, exactly

Applied in training only, on `(batch, time, channel)`:

- One integer shift drawn from −4…+4 for the whole batch. Non-zero shifts use `torch.roll`, so the epoch is circular.
- One start index for a 12-sample zero span, shared by the batch.
- Independent channel dropout with keep probability 0.95.
- One gain per trial, uniform on [0.9, 1.1].
- Additive Gaussian noise with standard deviation 0.02, after the z-score.

## What remains a hypothesis

The EEG may not contain a linearly readable word identity at this epoch length. The audit shows that the training objective and the prototype geometry are sufficient to explain a collapse onto “the” even before that scientific question is asked. E1_v2 changes one training choice at a time, keeps this split and this vocabulary, and does not replace these E1 numbers.
