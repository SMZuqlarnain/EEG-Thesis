# E3 methodology

## Research objective

E3 asks whether trial-wise weighting of four fixed normalized-frequency regions improves word-level semantic retrieval, and whether it reduces representation collapse, relative to a broadband EEG Transformer (E1) and to fixed fusion of the same regions (E2).

The question is not whether validation MRR can be increased by itself. E1 and E2 already showed that MRR can look moderate while predictions collapse onto one word.

## Relationship to E1 and E2

E1 encodes the broadband epoch with one spatial-temporal stem, 31 learned positional tokens, a 128-dimensional pre-norm Transformer with 4 heads and 3 layers, and a linear projection to a 300-dimensional L2-normalised embedding.

E2 applies that same trunk, with shared weights, to four inverse-FFT reconstructions. A linear layer then maps the concatenated 512-dimensional state to 128 dimensions before the same style of 300-dimensional projection.

E3 keeps E2's partition and shared trunk. It replaces the 512-to-128 fusion layer with a gate. No other capacity change was made: the hidden size, head count, and layer count stay at 128, 4, and 3.

## Dataset

The file is `data/zuco_eeg_dataset.h5`. The established counts are 79,509 epochs, 105 channels, 250 samples, 18 participants, and 2,386 non-empty word strings, with 27 empty labels. The preflight loader checks the in-vocabulary counts rather than trusting this paragraph.

The file does not contain enough timing metadata to recover an effective sampling rate or an epoch duration. Regions are therefore intervals of cycles per sample. They are not named as physiological bands, and no rate in physical frequency units is used.

## Participant split

Training (14): YAC, YAG, YAK, YDG, YDR, YFR, YFS, YHS, YIS, YLS, YMD, YMS, YRH, YRK.

Validation (2): YRP, YSD.

Test (2): YSL, YTL.

Expected in-vocabulary trials: 38,217 train, 6,217 validation, 7,548 test. The loader stops if these counts change.

Every test sentence identifier also occurs in training. The evaluation is unseen-participant performance on overlapping sentence material. It is not a test of unseen sentences. Two test participants are not a population sample.

## Vocabulary and prototypes

The vocabulary is the stored 629-word list from the E1 protocol:

- lowercase labels
- leading and trailing punctuation removed
- at least 20 training trials
- a 300-dimensional fastText vector must exist
- eligibility uses training rows only

The fastText vectors stay frozen. E3 uses the same preparation as E1 and E2: subtract the unweighted mean of the 629 retained vectors, L2-normalise each vector, and use those vectors as prototypes. They are not retrained. The model has no class-bias head. Logits are cosine similarities divided by temperature 0.1.

## Preprocessing

The cache stores per-trial, per-channel time demeaning. Non-finite source values are replaced by zero before that demean. When a split is loaded, each trial and channel is divided by its own time-axis standard deviation, with a floor of 1e-3, and clipped to [-8, 8]. There is no second normalisation after the inverse FFT. There is no extra filter.

## Normalized-frequency partition

The epoch has 250 samples. The real FFT is float32. The rectangular window is a vector of ones. A tapered cosine window was previously rejected because a one-cycle cosine then peaks on the excluded DC bin; E3 does not use it.

| Region | Interval in cycles per sample | FFT bins | Count |
|---|---|---|---:|
| R0 | (0, 0.125] | 1–31 | 31 |
| R1 | (0.125, 0.25] | 32–62 | 31 |
| R2 | (0.25, 0.375] | 63–93 | 31 |
| R3 | (0.375, 0.5] | 94–125 | 32 |

DC, bin 0, is excluded. The Nyquist bin, bin 125, is in R3. Each selected complex coefficient keeps its magnitude and phase. The inverse real FFT returns a 105 by 250 series for each region. The region masks are checked against the E2 function before training.

## Adaptive fusion

One `SharedBroadbandEncoder` is applied to all four regions. It is not four separate encoders. Each region yields a 128-dimensional state, the same state E2 concatenates. Those states are not L2-normalised before fusion. Their magnitudes can therefore influence the sum; the gate can down-weight a region, and the later projection can rescale the result.

For a trial, the gate input is the concatenation `[h0; h1; h2; h3]` in that order. One linear layer, including a bias, maps 512 dimensions to four scores. Softmax is computed in float32:

`w_i = exp(s_i) / sum_j exp(s_j)`

`h = sum_i w_i h_i`

The trunk's existing linear layer maps `h` from 128 to 300 dimensions. The embedding is then L2-normalised. The gate does not receive labels, prototypes, participant identifiers, or split indicators. It is not four learned scalars: the scores are a function of the trial's regional states. Preflight checks that identical inputs receive identical weights and that different inputs do not, and that each region's gradient is nonzero.

This design was fixed before test evaluation. No alternative gate was trained and compared on the test set.

The gate has 2,052 parameters (512 × 4 + 4). E2's fusion layer has 65,664 parameters (512 × 128 + 128). E1 has 682,604 trainable parameters. E3's trunk matches that count, so E3 has 684,656 trainable parameters if the preflight count agrees. E3 is smaller than E2. An improvement would not be explained by a larger fusion block. A deterioration is also not a pure test of weighting, because a convex combination is a more constrained mixer than E2's linear layer.

## Loss

`L = L_CE + 1.0 * L_contrastive + 0.1 * L_variance`

Cross-entropy uses the original inverse-square-root class weights. The contrastive term is the E1/E2 same-word loss. The variance term is the original hinge toward `1 / sqrt(300)`. Inverse-frequency weighting and balanced sampling are not used.

## Training

- Seed 42
- 20 epochs, no early stopping
- AdamW
- Base learning rate 3e-4, with the E1/E2 schedule: linear warmup over 2 epochs, then cosine decay
- Weight decay 0.01
- Batch size 256
- Gradient clipping 1.0
- Dropout 0.15 inside the trunk, matching the reference implementation

Training augmentation, applied only to training batches and before the FFT, matches E1 and E2: one circular shift shared by the batch, drawn from −4 to +4 samples; one shared 12-sample zero span; independent channel dropout at 5%; per-trial gain in [0.9, 1.1]; Gaussian noise with standard deviation 0.02.

The FFT and inverse FFT run in float32 with autocast disabled. The trunk may use autocast. Each regional trunk call is activation-checkpointed during training, as in E2.

cuDNN benchmark mode is on and deterministic mode is off, matching E1 and E2. Bitwise reproducibility is not claimed. Eval-mode forwards are still checked for agreement with the logged validation scores.

## Checkpoint selection

The primary checkpoint is the epoch with the highest validation MRR on all 629 classes. Ties keep the earliest epoch, because a later epoch replaces the checkpoint only when the score is strictly larger. The secondary checkpoint maximises the validation cosine gap, defined as the mean cosine of the true word minus the mean cosine of the rolled label. Neither rule reads the test split. Region-weight statistics are logged and are not selection metrics. Validation loss is logged in eval mode and is not a selection metric.

## Evaluation

After both checkpoints are on disk, validation MRR and the cosine gap are recomputed from the saved weights. A mismatch stops the run before the test split is scored. The test evaluation then runs once, on both selected checkpoints, using one float32 score matrix per checkpoint for every ranking metric.

Reported quantities are Top-1, Top-5, MRR, macro-F1 over all 629 classes, balanced accuracy, true-word and rolled-word cosine, prediction collapse, complete-ranking agreement, true-word ranks by training-frequency tertile, participant scores for YSL and YTL, and the gate diagnostics listed in the experiment prompt.

Baselines are the majority word, a uniform ranking, the original E1 cosine-gap run, the E1 validation-MRR and validation-gap checkpoints, and the E2 validation-MRR and validation-gap checkpoints. Those comparison numbers are read from the existing result files. E1 and E2 are not retrained.

## Limitations

The sampling rate and epoch duration are unknown. Only two participants are held out. Sentence material overlaps between training and test. The gate is one linear softmax, so a negative result applies to this gate, not to every possible adaptive rule. CUDA nondeterminism remains. Macro-F1 and balanced accuracy stay hard to move when almost every trial receives the same prediction, which is why those collapse diagnostics are part of the result rather than a footnote.
