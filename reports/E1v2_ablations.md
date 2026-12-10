# E1_v2 broadband ablations

E1_v2 asks whether the E1 failure is an optimisation problem in the broadband objective. It uses the same `BroadbandEEGTransformer`, the same 14/2/2 participant split, the same 629-word vocabulary, and the same frozen fastText prototypes. Test participants YSL and YTL were not used for vocabulary construction, normalisation, or checkpoint selection.

These runs do not replace `E1_broadband_20261207_110759`. The reference numbers stay the ones in that JSON file.

## Shared setup

| Setting | Value |
|---|---|
| Seed | 42 |
| Epochs | 20, all of them kept |
| Batch size | 256 |
| Optimiser | AdamW, learning rate 3e-4, weight decay 0.01, gradient clip 1 |
| Temperature | 0.1 |
| Trainable parameters | 682,604 |
| Prototypes | Frozen buffer |
| Selection rule | Highest validation roll-1 cosine gap, the E1 rule |
| Device | NVIDIA GeForce RTX 4060 Laptop GPU |
| Git commit | None. The project directory is not a git repository. |

The roll-1 gap is the mean cosine to the true word minus the mean cosine to the next trial's word. It is the quantity E1 maximised. It is not the mean cosine to the rest of the vocabulary.

Each ablation changes one choice.

| Run | The one change |
|---|---|
| `replicate` | None. Control for the new code path. |
| `replicate_select_balanced_accuracy` | Same trajectory as `replicate`. The saved epoch is the one with the highest validation balanced accuracy. |
| `classification_only` | Contrastive weight 0 and variance weight 0. |
| `inverse_frequency` | Class weights proportional to `1/count` instead of `1/sqrt(count)`. |
| `balanced_batch` | Trials drawn with probability inverse to their class count. Inverse-square-root weights are unchanged. |
| `class_contrastive` | Contrastive loss averaged once per class in the batch, instead of once per trial. |
| `frequency_weighted_center` | The training-count-weighted mean is removed from the prototypes before L2 normalisation. |

## Test results

Majority predictor on this test set: top-1 5.79%, top-5 18.46%, balanced accuracy 0.00159, macro-F1 0.000174. The majority word is "the". A uniform ranking over 629 words has MRR about 0.0102. E1's published test scores are top-1 5.11%, top-5 15.70%, balanced accuracy 0.00193, macro-F1 0.000407, MRR 0.110, roll-1 gap +0.00132, with 81.5% of predictions equal to "the".

| Run | Epoch | Top-1 | Top-5 | Balanced accuracy | Macro-F1 | Weighted-F1 | MRR | Roll-1 gap | Predicted "the" | Unique classes | Mean pairwise cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 reference | 17 | 5.11% | 15.70% | 0.00193 | 0.000407 | — | 0.110 | +0.00132 | 81.5% | 44 | 0.896 |
| replicate | 20 | 4.99% | 15.58% | 0.00148 | 0.000385 | 0.0101 | 0.108 | +0.00139 | 78.9% | 48 | 0.897 |
| replicate, select by balanced accuracy | 17 | 5.18% | 15.69% | 0.00152 | 0.000374 | 0.0100 | 0.109 | +0.00134 | 82.4% | 40 | 0.906 |
| class contrastive | 19 | 5.27% | 16.12% | 0.00155 | 0.000328 | 0.0101 | 0.111 | +0.00058 | 73.7% | 22 | 0.913 |
| frequency-weighted centre | 20 | 4.92% | 14.94% | 0.00169 | 0.000402 | 0.0086 | 0.103 | +0.00107 | 76.2% | 42 | 0.888 |
| classification only | 19 | 2.53% | 7.74% | 0.00180 | 0.00110 | 0.0141 | 0.059 | +0.00146 | 24.9% | 344 | 0.163 |
| inverse frequency | 19 | 0.13% | 0.57% | 0.00293 | 0.00081 | 0.0005 | 0.009 | +0.00077 | 0.0% | 303 | 0.883 |
| balanced batch | 19 | 0.09% | 0.36% | 0.00291 | 0.00025 | 0.0001 | 0.006 | +0.00082 | 0.0% | 270 | 0.777 |

Macro-F1 is the mean over all 629 classes. Weighted-F1 is dominated by frequent words, so it moves with predictions of "the" and is not evidence of broad classification. No run exceeds the majority predictor on top-1 or top-5.

## What each change did

`replicate` recovers the E1 failure mode: loss near 11.8, a roll-1 gap near +0.0014, embeddings with mean pairwise cosine 0.90, and about 80% of predictions equal to "the". It is not a bitwise copy. cuDNN benchmark mode was left as in E1, and the selected epoch is 20 rather than 17. Trial-level accuracy differences against E1 have 95% intervals that include zero in both YSL and YTL.

On that same trajectory, validation cosine gap correlates −0.93 with validation MRR and −0.91 with validation top-1. The best validation MRR is epoch 1. Selecting the epoch with the best validation balanced accuracy instead of the best gap changes test top-1 from 4.99% to 5.18%. Both subjects' intervals against E1 include zero. The checkpoint rule is not the cause of the collapse, and the gap is a poor proxy for retrieval in this training run.

Removing the contrastive term and the variance hinge (`classification_only`) is the change that actually spreads the embeddings. Mean pairwise cosine falls from 0.90 to 0.16, 344 classes are predicted, and only 24.9% of predictions are "the". Accuracy and MRR get worse, not better: top-1 2.53%, MRR 0.059. Both subjects are below E1 and below the majority predictor, with trial-bootstrap intervals that exclude zero. The variance term was not what had been preventing collapse; removing the contrastive attractor was. The remaining roll-1 gap, +0.00146, is still a weak alignment. It does not rank the true word well. Validation MRR was highest at epoch 1 and the gap was negatively correlated with MRR (−0.92), so the selection rule kept a late, more spread-out, lower-retrieval checkpoint.

Inverse-frequency weights and balanced batches both stop the model from predicting "the" (0% of test predictions). They do not produce a decoder. Top-1 is 0.13% and 0.09%. MRR is 0.009 and 0.006, at or below a uniform ranking. Balanced accuracy rises to about 0.0029 because a few rare classes receive an occasional hit, against a majority baseline of 0.00159. That increase is not usable word identification. Both subjects agree, and the trial-level intervals against the majority predictor lie entirely below zero. Those intervals resample trials inside one reader. They are not a population confidence interval, and the trials are dependent, so the sign-flip p-values are anti-conservative. The practical direction is still clear: both readers get worse top-1.

Averaging the contrastive loss once per class does not remove the collapse (pairwise cosine 0.91, 73.7% predicted "the"). YTL's top-1 is 0.44 points above E1 and YSL's is 0.10 points below. YTL's interval excludes zero and YSL's does not. Both remain below their own majority-class top-1. This is not a subject-replicated gain.

Removing the frequency-weighted prototype mean leaves 76.2% of predictions on "the" and pairwise cosine at 0.89. YSL is worse than E1; YTL is not distinguishable from E1 at trial level. Both are below the majority predictor.

## Content-word slice

There are 3,970 content-word test trials and 555 content classes. This is a scoring restriction, not a separate training run, except that it describes the same checkpoints.

Restricted-candidate top-1, with function words removed from the candidate list: E1 0.98%, replicate 0.93%, class-contrastive 0.81%, frequency-weighted centre 1.29%, classification-only 0.38%, inverse-frequency 0.23%, balanced batch 0.18%. Full-candidate top-1 on the same trials stays at or below 0.25% except where noted in `results/E1v2_*.json`. None of these figures is word-level decoding.

## Reading

The broadband encoder's published failure is reproducible. The particular collapse onto "the" is largely an objective effect: the sample-averaged contrastive term, acting on a frequency-skewed batch, pulls embeddings into the frequent-word region, and the argmax of that region is "the". Taking that term away, reweighting classes, or rebalancing batches removes the "the" shortcut and leaves top-1 and MRR worse. No ablation here shows that a corrected loss turns these 250-sample broadband epochs into a word classifier. A weak roll-1 cosine gap can coexist with poor ranking. A higher MRR under collapse is not, by itself, evidence of trial-specific retrieval.

Files for each run: `configs/E1v2_*.json`, `logs/E1v2_*.jsonl`, `checkpoints/E1v2_*.pt`, `results/E1v2_*.json`, `results/predictions/E1v2_*.npz`, `results/confusion/E1v2_*.npz`. The E1 confusion matrix is `results/confusion/E1_broadband_20261207_110759.npz`. Paired calculations are in `reports/e1_v2_comparison_stats.json`.
