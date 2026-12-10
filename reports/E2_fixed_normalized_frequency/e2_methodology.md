# E2 methodology

## Question

Does a fixed normalized-frequency representation of these 250-sample EEG epochs improve word-level semantic retrieval, relative to the broadband E1 model, when both models are trained and selected under the same participant split and the same objective?

The comparison is restricted to the two held-out participants, YSL and YTL. It is an unseen-participant evaluation on sentence material that also occurs in training. It is not an unseen-sentence evaluation, and two participants are not a basis for a population claim.

## Why the frequency axis is normalized

The sampling-rate audit in `reports/E2_sampling_rate_provenance/` classified the effective rate of `data/zuco_eeg_dataset.h5` as unverified. The arrays contain 79,509 epochs of 105 channels by 250 samples and do not store a sampling rate, timestamps, or filter settings. E2 therefore does not convert bin indices to Hertz and does not name physiological rhythms.

For a 250-sample epoch the one-sided discrete Fourier grid is

\[
f_k = k / 250, \qquad k = 0, 1, \ldots, 125
\]

in cycles per sample. The spacing is 0.004 cycles per sample. The same grid can be written as a fraction of the Nyquist rate by dividing by 0.5. A value of 1 on that scale is the Nyquist bin of this 250-sample window. It is not a frequency in Hertz.

Because the operation that produced the fixed length of 250 samples is not in this repository, the same bin need not be the same physical frequency in every trial. E2 tests normalized spectral structure inside these fixed-length epochs. It does not test isolation of a common physiological rhythm.

## Fixed partition

The four regions are the split already implemented by `e2.pipeline.cycles_per_sample_split` and recorded, unused for training, in `results/E2_frequency_metadata.json`. For 250 samples that split is exactly the set of positive FFT bins falling in four equal intervals of \((0, 0.5]\):

| Region | Interval (cycles per sample) | Interval (fraction of Nyquist) | Bins \(k\) | Bin centers (cycles per sample) | Bins |
|---|---|---|---|---|---:|
| R0 | (0, 0.125] | (0, 0.25] | 1–31 | 0.004–0.124 | 31 |
| R1 | (0.125, 0.25] | (0.25, 0.50] | 32–62 | 0.128–0.248 | 31 |
| R2 | (0.25, 0.375] | (0.50, 0.75] | 63–93 | 0.252–0.372 | 31 |
| R3 | (0.375, 0.5] | (0.75, 1] | 94–125 | 0.376–0.500 | 32 |

The last region has 32 bins because 125 positive bins are not divisible by 4 and the Nyquist bin is included. The boundaries are FFT-bin aligned: every cut falls between bin centers. They are identical for every participant and for training, validation, and test. They were not adjusted after looking at accuracy.

The DC bin, \(k = 0\), is excluded from every region. The Nyquist bin, \(k = 125\), belongs to R3. Details and the excluded-DC rationale are in `e2_frequency_partition.md`.

## Signal processing

1. The input is the existing per-trial, per-channel z-scored epoch, shape `(trial, 250, 105)`. No new statistic is estimated from validation or test participants.
2. The time axis is multiplied by a rectangular window of ones. A symmetric Hann window was measured and not used: a cosine at one cycle per epoch then has its largest coefficient on the excluded DC bin (magnitude about 62.62 there, against about 62.33 at bin 1), so the taper would discard the peak of the lowest positive bin. The rectangular window keeps an on-grid tone inside a single bin, which makes the fixed partition exact for those tones. Off-grid energy still leaks through the Dirichlet kernel of the rectangular window. That leakage is a property of the DFT of a finite epoch, and it is documented rather than removed by a taper that breaks the lowest bin.
3. A one-sided real FFT is applied independently to each channel, in float32, with automatic mixed precision disabled for this step.
4. The complex bins of one region are kept and every other bin, including DC, is set to zero. Magnitude and phase inside the region are both retained. The representation is not a power spectrum and it is not log-transformed.
5. The inverse real FFT returns a 250-sample time series for that region. The sum of the four time series equals the rectangular-windowed epoch with its DC coefficient removed.
6. The four time series are not z-scored again. Relative amplitude between regions is left as the inverse FFT produced it. There is no learned preprocessing parameter.

Each positive bin is given to exactly one region. This is a partition of DFT bins. It is not a claim about ideal band isolation.

## Model

Each region time series, shape `(batch, 105, 250)`, is passed through one shared copy of the E1 trunk:

- temporal convolution, kernel 25 and stride 2, then a depthwise spatial convolution across 105 channels;
- the same pooling, which yields 31 tokens;
- a three-layer pre-norm Transformer with hidden size 128 and four heads;
- mean pooling, a layer norm, and the E1 three-window temporal bypass (`0:80`, `80:170`, `170:250`) computed on that region's time series.

The trunk weights are shared. Region identity is not given to the trunk by an extra embedding. It enters through the region signal and through the fusion layer, whose input is the concatenation of the four 128-dimensional states in the fixed order R0, R1, R2, R3. A linear map reduces 512 dimensions to 128. A linear map then produces a 300-dimensional vector, which is L2-normalized. Logits are cosine similarities to the 629 frozen prototypes, divided by temperature 0.1. There is no class-bias head.

Under seed 42 the shared trunk and the 300-dimensional embedding are initialised identically to a fresh `BroadbandEEGTransformer`. The fusion layer is created after that initialisation. It has \(512 \times 128 + 128 = 65{,}664\) parameters. The E1 trunk has 682,604 trainable parameters, so E2 has 748,268. The added fraction is the fusion layer, about 9.6% of the E1 count. No other layer widths were changed.

During training, each region trunk is recomputed on the backward pass (activation checkpointing) so that a batch of 256 can be kept. Checkpointing restores the random-number state used by dropout, so the parameter gradient matches an ordinary forward of the same batch. This is an implementation device, not a change to the loss.

## Objective and training

The objective is the original E1 objective, including closed-class trials:

- inverse-square-root weighted cross-entropy, with weights rescaled so the 629 positive weights sum to 629;
- same-word InfoNCE at weight 1, diagonal removed, averaged over trials that have another trial of the same word in the batch;
- variance hinge at weight 0.1, pushing each embedding dimension's batch standard deviation up to \(1/\sqrt{300}\).

Training uses seed 42, 20 epochs, AdamW, learning rate \(3 \times 10^{-4}\), weight decay 0.01, batch size 256, and gradient clipping at 1. The schedule is a linear warmup over the first two epochs and then a cosine decay to zero. Early stopping is not used, so every epoch is a candidate. The same choice was made in the E1 checkpoint-selection comparison so that the selection rule would see the whole schedule.

Augmentation is applied to the broadband epoch before the FFT, and only on training batches: one shared circular shift in \(-4 \ldots 4\), one shared 12-sample zero span, channel dropout 0.05, per-trial gain in \([0.9, 1.1]\), and Gaussian noise with standard deviation 0.02.

The dataloader shuffle uses a generator seeded with 42, separate from the parameter-initialisation stream. That keeps the shuffle from moving when the fusion layer consumes extra initialisation draws. It is a procedural difference from the E1 script, which shuffled with the global generator after initialisation.

cuDNN benchmark mode is on, deterministic mode is off, and TF32 is allowed. Those are the reference runtime settings. The run is seeded and is not bitwise identical across hardware.

## Data

| Split | Participants | In-vocabulary trials |
|---|---|---:|
| Train | YAC, YAG, YAK, YDG, YDR, YFR, YFS, YHS, YIS, YLS, YMD, YMS, YRH, YRK | 38,217 |
| Validation | YRP, YSD | 6,217 |
| Test | YSL, YTL | 7,548 |

The vocabulary has 629 words, the minimum training count is 20, and the frozen prototypes are the saved 300-dimensional vectors with their unweighted mean removed and each vector L2-normalized. The index of "the" is 553 and its training count is 2,269. Validation and test each contain every vocabulary class. No trial is moved between participants.

## Checkpoint selection and metrics

After every epoch the full validation set is scored against all 629 prototypes. Top-1, top-5, MRR, the roll-1 cosine gap, macro-F1, and the collapse diagnostics are computed from one float32 logit matrix. Ranks use a stable argsort, so a tied score keeps the lower class index. A tied epoch would keep the earlier epoch.

The primary checkpoint is the highest validation MRR. The highest validation roll-1 cosine gap is saved and reported, and it is not the primary result. The earlier E1 comparison found that these two rules select different epochs and that the gap was negatively correlated with MRR.

The test set is loaded only after both checkpoints have been saved. Test metrics do not affect training, the partition, or the selected epoch.

Primary retrieval metrics use the full vocabulary: top-1, top-5, MRR, mean cosine of the labelled word, mean cosine of the rolled-word control, and their difference. Class metrics are macro-F1 over all 629 classes, balanced accuracy (mean recall of classes present in the labels), per-class recall, and the number of distinct predicted words. Collapse metrics are the most frequent prediction and its share, prediction entropy, the number of classes predicted, the number of classes with a correct prediction, the mean pairwise cosine of the EEG embeddings, and the norm of the mean embedding direction.

The same test trials are compared with the original E1 reference run (`E1_broadband_20261207_110759`, selected by validation cosine gap), with the later E1 checkpoint that was selected by validation MRR, with the always-predict-majority-class baseline, and with the expectation of a uniform random ranking. Content-word-only candidate sets are not the primary result.

## Deviations from the original E1 configuration

These are the differences. Nothing else in the objective was changed.

1. Four fixed normalized-frequency time series replace the single broadband input.
2. One linear fusion layer adds 65,664 parameters.
3. The primary checkpoint is validation MRR. The original E1 run selected validation cosine gap. The gap checkpoint is still saved.
4. Activation checkpointing recomputes the shared trunk on the backward pass.
5. The FFT path is float32. The trunk may run under CUDA autocast, as in E1.
6. Shuffle uses a dedicated generator seeded with 42.

The current `scripts/04_train_baseline.py` was not used. It drops closed-class trials and selects a content-word top-1 checkpoint. That is not the E1 reference.
