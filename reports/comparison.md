# Comparison: E1, E1_v2, and E2

The comparison uses one test set: the in-vocabulary epochs of YSL (3,876) and YTL (3,672), 7,548 trials, 629 words. Every model is scored on those same trials. Checkpoints were chosen on YRP and YSD only.

E2 was not trained. There is no E1-versus-E2 accuracy comparison.

## What can be compared

| Experiment | Status | Role |
|---|---|---|
| E1 `20261207_110759` | Completed reference | Broadband Transformer, original objective, original checkpoint. |
| E1_v2 | Six controlled reruns | Same encoder and data. One training choice changed at a time. |
| E2 | Prepared, not run | Named frequency bands were refused because this file has no verified sampling rate. |

`E1_broadband_20261207_113401` trained on content words only and selected by a different metric. It is not E1 and it is not one of the controlled ablations.

## E1 against the majority predictor

E1 top-1 is 5.11% against a majority top-1 of 5.79%. E1 top-5 is 15.70% against 18.46%. Balanced accuracy is 0.00193 against 0.00159. MRR is 0.110 against about 0.010 for a uniform ranking and against 0.124 for a constant embedding equal to the mean E1 direction.

The constant-embedding comparison matters for interpretation. Most of E1's MRR is available without using the trial. The part that is trial-specific is the roll-1 cosine gap of +0.00132. That is a weak alignment, not classification.

YSL top-1 is 4.70% and YTL top-1 is 5.56%. Two readers cannot support a claim about readers in general.

## E1_v2 against E1 and against the majority class

Primary numbers are in `reports/E1v2_ablations.md`. The paired tests resample trials inside each reader. They do not treat 7,548 epochs as 7,548 participants.

| Candidate | Versus E1 top-1 | Versus majority top-1 | Retrieval |
|---|---|---|---|
| replicate | Intervals include 0 for both readers | Below majority for both readers | Same collapse as E1. MRR 0.108. |
| select by balanced accuracy | Intervals include 0 for both readers | Below majority for both readers | Still about 82% predicted "the". |
| class contrastive | YTL +0.44 points; YSL no clear difference | Below majority for both | Still collapsed. MRR 0.111. |
| frequency-weighted centre | YSL worse; YTL no clear difference | Below majority for both | Still about 76% predicted "the". |
| classification only | Worse for both readers | Worse for both readers | Collapse reduced. MRR falls to 0.059. |
| inverse frequency | Worse for both readers | Worse for both readers | MRR 0.009, near a uniform ranking. |
| balanced batch | Worse for both readers | Worse for both readers | MRR 0.006, below a uniform ranking. |

Where a trial-level sign-flip test excludes zero, the usual direction is a loss of top-1 accuracy. Statistical separation from E1 is not an improvement. Balanced accuracy can rise while top-1 falls, because a model that sometimes hits a rare class scores above a one-class predictor on that metric and still identifies almost no words.

Effect sizes on top-1 are about half a percentage point among the collapsed models, and 2 to 6 percentage points downward for the runs that abandon the "the" prediction. None of those shifts crosses the majority-class top-1.

## E2

`results/E2_frequency_metadata.json` records the decision. The HDF5 file has no sampling rate, no time stamps, and no filter description. ZuCo 1.0 was recorded at 500 Hz with 128 channels, and the paper's example fixation epoch is 1,600 ms (800 samples). ZuCo 2.0 also used 128 channels at 500 Hz and has 18 participants, which matches the participant count only. This array is 105 channels by 250 samples. The published rate was not assigned to it.

A sharp spectral peak at 0.1 cycles per sample is compatible with 50 Hz line noise if the rate were 500 Hz. It is also compatible with other explanations. It was not used as a sampling-rate measurement.

The E2 code can build a zero-phase Butterworth band-pass once a rate is supplied with evidence that the rate belongs to this array. It refuses names such as alpha unless that evidence is set deliberately. A four-way partition of positive FFT bins in cycles per sample is written in the metadata file as a description. It was not applied, and it is not a delta, theta, alpha, beta, or gamma decomposition.

Until that metadata exists, a comparison cannot say whether frequency-specific representations improve on the broadband Transformer. E1 does not answer that question either.

## Conclusion

On this split, the broadband model does not beat a majority-class guess at top-1 or top-5. The ablations show that the concentration of predictions on "the" can be removed by changing the loss or the batch, and that removing it makes ranking worse. They do not show a corrected broadband objective that decodes the word. They also do not test frequency-specific learning.
