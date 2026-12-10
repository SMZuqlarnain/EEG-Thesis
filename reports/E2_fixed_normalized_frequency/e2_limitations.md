# E2 limitations

## Sampling rate and epoch length

The effective sampling rate of `data/zuco_eeg_dataset.h5` is unverified. The file has no sampling-rate attribute, no timestamps, and no event markers. The published acquisition rate of the ZuCo recordings is therefore not assigned to these 250-sample arrays. Epoch duration cannot be recovered from the sample count. No E2 result should be restated in Hertz.

## Unknown resampling

Official word-level ZuCo epochs have a variable number of samples per fixation. Every row in this file has 250 samples. This repository does not contain the script that cropped, padded, or resampled those rows. A normalized-frequency bin is a bin of that equalized axis. If different fixations were resampled from different durations, the same bin is not the same physical frequency in every trial.

## No physiological reading

The four regions are equal intervals of the normalized DFT grid. They were not designed as brain rhythms, and a difference among them is not evidence of a difference in oscillatory activity. The rectangular window does not suppress the Dirichlet leakage of off-grid energy, so a region is not an isolated band. A symmetric Hann taper was rejected because it moved the peak of a one-cycle cosine onto the excluded DC bin.

High normalized-frequency regions can have little energy. Their inverse-FFT signals remain in the model at that low amplitude because E2 does not re-scale each region. The shared trunk's normalization layers can still change the scale of the learned features. Relative region power should not be described as a quantity the network is guaranteed to preserve.

## Evaluation sample

The test set is two participants, YSL and YTL. Metrics for those two readers, and the pooled metrics, do not support a population-level generalization claim. Validation uses two other participants, YRP and YSD.

Sentence identifiers overlap between the training participants and the held-out participants. The evaluation is unseen-participant decoding of sentence material that the training participants also read. It is not a test of unseen sentences.

## Objective and architecture

The retrieval objective can look better on MRR while the argmax remains concentrated on a frequent word. Macro-F1, balanced accuracy, the number of classes with any correct prediction, prediction entropy, and the embedding-collapse statistics are reported for that reason. An increase in the number of distinct predicted strings is not, by itself, better decoding.

E2 adds a 65,664-parameter fusion layer to the E1 trunk. A gain that appears only in E2 is not attributed to the frequency partition alone without that caveat. The shared trunk is otherwise the E1 trunk, including the three temporal-window bypass, which is applied inside each region.

The original E1 reference checkpoint was selected by validation cosine gap. E2's primary checkpoint is selected by validation MRR. Both numbers are reported against the E1 reference, and the E1 run that used MRR selection is the selection-matched comparison. The gap and MRR rules are not interchangeable: in the E1 comparison they selected different epochs, and the gap was negatively correlated with MRR.

## Numerical and software limits

The full run uses CUDA autocast, TF32, and cuDNN benchmark mode because that is the E1 reference runtime. It is seeded and not bitwise deterministic. Activation checkpointing is mathematically matched to an ordinary backward pass only when dropout's random state is restored; the implementation asks PyTorch to restore it.

The pre-training checks cover shapes, the DFT identity, bin coverage, the split, the vocabulary, gradients, and a one-batch CUDA forward and backward. They do not prove that the selected checkpoint decodes word meaning.

## What the run showed about selection

Validation MRR selected epoch 1. At that epoch every validation prediction is "the", and the same is true on the test set. The rule was applied as specified. It prefers the ranking produced by a single collapsed direction over later epochs that predict more words and have a larger cosine gap. A higher MRR in this run is therefore not evidence that the frequency partition separated word classes. The epoch-16 gap checkpoint is reported so that this trade-off can be inspected, and it is not a second chance to pick a better-looking test score.
