# Word-level EEG decoding: methodology and results

## Question

### Revised primary question

On the established subject-disjoint split, do individual or joint normalized-frequency-region representations, adaptive fusion, or adversarial suppression of training-subject identity improve 629-word semantic retrieval over a broadband EEG Transformer for the two held-out participants, YSL and YTL?

This is a deliberate scope adjustment. The HDF5 file does not document its effective sampling rate, timestamps, epoch duration, or filtering provenance. Its 250-sample axis therefore cannot support claims about theta, alpha, beta, gamma, or neural oscillations in physical frequency units. The current data also do not support a 2,407-class result: there are 2,386 non-empty label strings, and the established training-only vocabulary contains 629 words after frequency and fastText-availability rules.

The earlier approximately 40.34% result is not used as a baseline here because its split and possible subject leakage have not been established against this protocol.

### Scope-adjusted research questions and hypotheses

- **RQ1:** How do the four equal normalized-frequency regions perform individually and jointly for word retrieval? **H1:** At least one individual region or joint-region model improves top-1 and top-5 over E1 and the majority baseline without collapsing to one predicted word.
- **RQ2:** Does E3's trial-wise adaptive gate improve retrieval over E2's concatenation followed by learned linear fusion? **H2:** E3 improves retrieval while retaining non-collapsed predictions.
- **RQ3:** Does a subject-adversarial objective improve unseen-participant decoding over adaptive fusion alone? **H3:** E5 improves top-1 over E3 and the participant-specific majority rate for both YSL and YTL.

This is a deliberate scope adjustment: the regions are normalized DFT intervals, not verified physiological bands, because the file lacks a sampling rate and epoch timing. RQ1/H1 therefore cover normalized regions rather than theta/alpha/beta/gamma. RQ3/H3 cover this DANN implementation and this fixed pair of held-out participants, not all subject-invariant methods or a population effect. E5 uses a subject adversary, but it does not include an independent subject-identity probe.

## Data

The experiments use `EEG_Thesis/data/zuco_eeg_dataset.h5`. The file contains 79,509 word-locked epochs, 105 channels, and 250 samples. Eighteen participants are stored as contiguous blocks. There are 2,386 non-empty word strings, 27 empty labels, and no duplicate subject–sentence–word keys. The file does not record a sampling rate, a filter, or time stamps, so the four E2/E3 inputs are described only as equal normalized-frequency regions in cycles per sample, not physiological bands.

Words are lower-cased and stripped of leading and trailing punctuation. A word enters the vocabulary if it has at least 20 trials among the training participants and a 300-dimensional fastText vector in `wiki-news-300d-1M.vec`. That rule yields 629 words. Twenty-six otherwise eligible words have no vector and are excluded. Validation and test trials do not affect this list. Each included vector has the unweighted mean of the 629 vectors removed and is then L2-normalised. The vectors are a frozen buffer.

EEG preprocessing is a per-trial, per-channel z-score over the 250 samples, with non-finite values replaced by zero before the cache is written. There is no shared scale and no frequency filter. Validation and test participants do not contribute normalisation statistics.

## Split

Participants are sorted alphabetically. The last four are held out: YRP and YSD for validation, YSL and YTL for test. The other fourteen train. Every epoch from a participant stays in that participant's partition. In-vocabulary counts are 38,217 training, 6,217 validation, and 7,548 test trials.

Every test row has a sentence ID that also appears in training. The split measures generalisation to two unseen participants reading material that the training participants also saw. It does not measure generalisation to unseen sentences. Two test participants are not a sample from which a population effect can be estimated.

## E1 model and objective

The encoder is a broadband spatial-temporal convolution followed by a three-layer pre-norm Transformer with hidden size 128, four heads, and 31 learned positional tokens. A linear layer maps the pooled representation to 300 dimensions and L2-normalises it. Logits are the cosine similarity to the 629 prototypes divided by 0.1. There is no class-bias head. There are 682,604 trainable parameters.

The loss is inverse-square-root weighted cross-entropy, plus a same-word contrastive term of weight 1, plus a per-dimension variance hinge of weight 0.1. The contrastive term averages trials that have another example of the same word in the batch. Frequent words supply most of those pairs: "the" alone is 38% of possible same-word pair slots. The weighted variance term contributes about 0.004 to a loss near 11.8. Training uses a circular time shift of at most four samples, a 12-sample zero span, 5% channel dropout, mild gain noise, and Gaussian noise of standard deviation 0.02. The checkpoint is the epoch with the largest validation roll-1 cosine gap. For the reference run that epoch is 17 of 20. The seed is 42.

## E1 result

On the test participants, top-1 accuracy is 5.11% and top-5 accuracy is 15.70%. The majority word, "the", scores 5.79% and 18.46%. Balanced accuracy is 0.00193 against 0.00159 for the majority predictor, and macro-F1 is 0.000407 against 0.000174. Mean cosine to the true word is 0.0572 and mean cosine to the next trial's word is 0.0559, a gap of +0.00132. MRR is 0.110, against about 0.010 for a uniform ranking.

YSL scores 4.70% top-1 and YTL scores 5.56%. Of 7,548 predictions, 81.5% are "the", spread over only 44 distinct classes. Test embeddings have mean pairwise cosine 0.90. Replacing every test embedding by their mean direction raises top-1 to the majority rate, 5.79%, and raises MRR to 0.124. The trained model is therefore slightly worse, on both accuracy and MRR, than ignoring the trial and using the collapsed direction. The small positive cosine gap is the quantity that a constant embedding does not explain.

On 3,970 content-word trials, top-1 is 0.08% if every vocabulary word remains a legal answer, and 0.98% if function words are removed from the candidate list. The second figure is not the full-vocabulary result.

Across the 20 validation epochs, the cosine gap correlates −0.92 with top-1. The gap is a weak trial-specific probe. In this run it does not track classification, and the selected model is not a word decoder.

No participant, label, or sentence from the test set entered vocabulary construction, normalisation, or checkpoint selection. The later script `scripts/04_train_baseline.py` no longer matches this run: it drops closed-class trials and selects by content-word top-1. The reference artifacts were left unchanged.

## E1_v2

E1_v2 repeats the broadband training from a separate code path and changes one factor at a time. The test set is scored after selection. Full tables, per-reader intervals, and file paths are in `reports/E1v2_ablations.md` and `reports/comparison.md`.

The untouched objective reproduces the collapse (about 79% of predictions are "the", MRR 0.108, top-1 4.99%). Choosing the epoch by validation balanced accuracy instead of the cosine gap does not change that conclusion. Removing the contrastive term spreads the embeddings (pairwise cosine 0.16) and lowers top-1 to 2.53% and MRR to 0.059. Inverse-frequency weights and balanced batches eliminate predictions of "the" and leave MRR at or below a uniform ranking. Class-balanced contrastive reduction and frequency-weighted prototype centring leave the collapse in place. No variant exceeds the majority predictor on top-1 or top-5. Where trial-level tests separate a variant from E1, the variant is usually less accurate. With two readers, that statement is a description of YSL and YTL, not a population estimate. Trial-level intervals are dependent and are reported as such.

## Frequency and subject-adversarial experiments (E2–E5)

E2 decomposes each epoch into four equal positive-FFT regions, runs the same shared E1 trunk on each region, concatenates the four states, and learns a linear fusion layer. E3 uses the same regions and shared trunk, replacing that fusion layer with a trial-wise softmax gate. These are normalized-frequency regions; no Hertz filters or canonical EEG bands were applied. The four single-region models have now been run separately; their procedures and results are in `reports/E2_individual_normalized_regions/E2_individual_results.md`. Full E2/E3 methods and integrity checks are in their corresponding report folders.

### Results on the fixed test split

All percentages below are on the same 7,548 test trials and 629-word candidate set. The original E1 reference selected by validation cosine gap is shown for context; the validation-MRR-selected E1 checkpoint is the selection-matched comparison for E2/E3.

- **Majority-word baseline:** top-1 5.790%, top-5 18.455%, MRR 0.1057, macro-F1 0.000174, balanced accuracy 0.001590.
- **Original E1 reference (cosine-gap selection):** top-1 5.114%, top-5 15.700%, MRR 0.1097, macro-F1 0.000407, balanced accuracy 0.001927; 81.5% of predictions are “the.”
- **E1 validation-MRR checkpoint (selection-matched):** top-1 5.776%, top-5 18.177%, MRR 0.1220, macro-F1 0.000450, balanced accuracy 0.002245; 90.05% of predictions are “the,” across 11 predicted words.
- **E2 fixed normalized-frequency fusion:** top-1 5.790%, top-5 18.230%, MRR 0.1229, macro-F1 0.000174, balanced accuracy 0.001590; every prediction is “the.”
- **E3 adaptive fusion:** top-1 5.790%, top-5 18.256%, MRR 0.1230, macro-F1 0.000174, balanced accuracy 0.001590; every prediction is “the.”

E3 versus E2 changes top-1 by 0.000 percentage points, top-5 by about +0.027 percentage points, and MRR by +0.00018. Both models remain single-word predictors; their top-5 scores are below the majority-word baseline. The small ranking differences do not demonstrate word-level decoding.

The missing single-region ablations have now been run as four matched 20-epoch models, one per normalized region. Checkpoints were selected by validation MRR before test tensors were materialized. Test results are: R0 top-1 5.790%, top-5 18.151%, MRR 0.12290; R1 5.790%, 18.270%, 0.12292; R2 5.763%, 18.111%, 0.12255; R3 5.790%, 18.309%, 0.12332. R0 and R1 predict only “the”; R2 predicts four words and assigns 96.91% to “the”; R3 predicts five words and assigns 98.73% to “the.” Every region's top-5 is below the 18.455% majority baseline, and no region beats the participant-specific majority top-1. R3 has the highest MRR, but it is still nearly a one-word predictor. Detailed participant results are in `experiments/E2_individual_normalized_regions/results/region_test_metrics.json` and `reports/E2_individual_normalized_regions/E2_individual_results.md`.

E5 has now been run on the same split. It adds a gradient-reversal subject classifier over the adaptive model's fused state, using only the 14 training-participant IDs. The primary checkpoint is validation MRR epoch 1. On test it scores top-1 5.790%, top-5 18.230%, MRR 0.12296, macro-F1 0.000174, and balanced accuracy 0.001590; it predicts “the” on every trial. Compared with E3, top-1 is unchanged, top-5 is lower by 0.027 percentage points, and MRR is lower by 0.000080. YSL and YTL are each still predicted entirely as “the.” The training adversary's identity accuracy was 7.6% in epoch 1 (14-class chance is 7.1%) and 13.0% at epoch 20; these are training accuracies, not an independent probe of subject information. E5 does not show improved unseen-participant decoding. Its config, training history, test metrics, and integrity manifest are in `experiments/E5_subject_invariant_adaptive/`.

For E3, participant top-1 is 5.341% for YSL and 6.264% for YTL, exactly each participant's “the” rate. E1's selection-matched top-1 is 5.031% for YSL and 6.563% for YTL, so the change is not in the same direction for both participants. E2 and E3 predict only “the” for both. These are descriptive results for two people; no significance test or population-level estimate is available.

### Hypothesis decisions

- **H1: not supported under the revised wording.** No individual region or joint-region model beats the majority baseline on both top-1 and top-5 while avoiding collapse. The original claim about complementary physiological bands remains outside scope because no region can be mapped to Hertz or a canonical rhythm.
- **H2: not supported.** E3 has only a very small numerical MRR increase over E2, with identical top-1 and the same single-word collapse. No inferential test was performed.
- **H3: not supported under the revised wording.** E5 does not improve over E3; both models tie each participant's majority-word top-1 and predict only “the.” E5's training adversary is not an independent demonstration that subject information was removed.

## Boundaries on the claim

The completed evidence supports a narrow negative conclusion: the tested single-region, concatenation, adaptive-gate, and subject-adversarial models did not demonstrate better word-level semantic decoding than the majority baseline on this split. The test measures transfer to two unseen participants on sentence material that also occurs in training; it does not measure unseen-sentence generalization or population-level performance. No result identifies physiological band contributions. There is one seed and one fixed split, and no inferential test was performed. The E1, E1_v2, E2, E3, E2 individual-region, and E5 reports retain the detailed procedures and diagnostics.
