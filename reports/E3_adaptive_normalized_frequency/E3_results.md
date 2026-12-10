# E3 results

The primary checkpoint maximises validation MRR. It is epoch 1. The secondary checkpoint maximises validation cosine gap. It is epoch 20. Test scores were computed after that choice. The candidate set is the 629-word vocabulary.

## Primary test result

| Metric | E3 validation-MRR | Majority word | E2 validation-MRR | E1 validation-MRR |
|---|---:|---:|---:|---:|
| Top-1 | 5.790% | 5.790% | 5.790% | 5.776% |
| Top-5 | 18.256% | 18.455% | 18.230% | 18.177% |
| MRR | 0.1230 | 0.1057 | 0.1229 | 0.1220 |
| Macro-F1 | 0.000174 | 0.000174 | 0.000174 | 0.000450 |
| Balanced accuracy | 0.001590 | 0.001590 | 0.001590 | 0.002245 |
| Predictions equal to "the" | 100.00% | 100% | 100.00% | 90.05% |
| Unique predicted classes | 1 | 1 | 1 | 11 |
| Classes with nonzero recall | 1 | 1 | 1 | 5 |

Mean pairwise embedding cosine is 0.9968. Mean embedding direction norm is 0.9984. Mean per-dimension embedding variance is 0.000011.

The secondary cosine-gap checkpoint, which is not the primary claim, has Top-1 5.299%, Top-5 15.673%, MRR 0.1109, macro-F1 0.000393, 80.39% predictions equal to "the", and 41 unique predictions.

Uniform-ranking expectations are Top-1 0.159%, Top-5 0.795%, and MRR 0.0112.

## Participants

There are two held-out participants. These rows are descriptions of those people, not a population interval.

| Participant | Trials | Top-1 | Top-5 | MRR | Macro-F1 | Balanced accuracy | "the" predictions | Unique classes | Mean pairwise cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YSL | 3876 | 5.341% | 18.344% | 0.1214 | 0.000161 | 0.001597 | 100.00% | 1 | 0.9971 |
| YTL | 3672 | 6.264% | 18.164% | 0.1248 | 0.000187 | 0.001603 | 100.00% | 1 | 0.9969 |

Macro-F1 on a participant averages all 629 classes, so a word the participant never produced contributes zero. Balanced accuracy in this table averages recall over classes present in that participant's labels. The all-629 balanced accuracies are 0.001590 for YSL and 0.001590 for YTL.

No trial bootstrap is reported. Trials from the same participant and the same sentences are dependent, so a trial bootstrap would not be a participant-level confidence interval.

## Ranking consistency

The primary test checkpoint has 7545 distinct complete rankings. 0.03% of trials share the single most common ranking. The fraction of trial pairs with exactly the same ranking is 0.0000. Mean pairwise Spearman correlation of the rank positions is 0.9899.

The first 20 words of the modal ranking are: the, and, was, of, his, in, to, a, for, from, first, that, became, he, as, american, himself, with, also, wife.

Spearman correlation between that modal order and training-frequency order is 0.5681.

## Trial-specific retrieval

Mean true-word rank is 159.52. The median is 72.0. Pearson correlation between true-word rank and the log training count of the true word is -0.7569.

Training-count tertiles, ranked against the full vocabulary:

| Group | Trials | Top-1 | Top-5 | MRR |
|---|---:|---:|---:|---:|
| Low | 812 | 0.000% | 0.000% | 0.0030 |
| Middle | 1165 | 0.000% | 0.000% | 0.0042 |
| High | 5571 | 7.844% | 24.735% | 0.1654 |

## Adaptive gate

Mean weights on the primary test checkpoint are R0 0.1794, R1 0.3223, R2 0.3446, R3 0.1536. Mean within-region standard deviations are R0 0.0137, R1 0.0167, R2 0.0166, R3 0.0100. Mean gate entropy is 1.3264 nats, compared with 1.3863 nats for a uniform gate.

Trials in which one region exceeds half of the weight: 0.00%. Trials in which one region exceeds three quarters: 0.00%.

YSL mean weights are 0.178, 0.318, 0.348, and 0.156. YTL mean weights are 0.181, 0.327, 0.341, and 0.152.

The secondary epoch-20 checkpoint does not keep this diffuse gate. On the test trials its mean weights are 0.993, 0.004, 0.002, and 0.001. Every test trial assigns more than 75% of the weight to R0. The validation log shows the same pattern: the mean weight on R0 is 0.181 at epoch 1, 0.684 at epoch 2, and above 0.94 from epoch 3 onward, staying near 0.99 at the end of training. The checkpoint with the more input-sensitive early gate is also the one that predicts only "the". The later gate, which has collapsed onto one region, still leaves 80.39% of predictions as "the".

## Capacity

E3 has 684656 trainable parameters: 643904 in the shared regional encoder, 38700 in the 300-dimensional projection, and 2052 in the gate. E1 has 682,604. E2 has 748,268. E3 therefore has 2,052 more parameters than E1 and 63,612 fewer than E2. The trunk width, depth, and head count match E1 and E2. The capacity difference is the fusion block: E2 uses a 512-to-128 linear layer (65,664 parameters) and E3 uses a 512-to-4 linear gate (2,052 parameters). A gain cannot be attributed only to extra capacity, because E3 has the smaller fusion block. A loss also cannot be attributed only to the weighting rule, because the fusion family itself changed from an unconstrained linear mix to a convex combination.

## Files

The numerical sources are `results/test_metrics.json`, `results/participant_metrics.json`, `results/prediction_distribution.json`, `results/ranking_consistency.json`, `results/trial_specific_retrieval.json`, `results/adaptive_gate_statistics.json`, and `results/baseline_comparison.csv`.
