# E5 subject-invariant adaptive-fusion results

## Design

E5 adds a gradient-reversal subject classifier to the E3 adaptive normalized-frequency model. The classifier predicts the 14 training-participant IDs from the fused 128-dimensional state. Its loss is weighted 0.1; subject labels are balanced by inverse training counts. Validation and test participant IDs are not used by the adversarial loss or the classifier. All other primary settings follow E3: seed 42, 20 epochs, the same objective and augmentation, and checkpoint selection by validation MRR. The test split was scored after the selected checkpoint was reloaded and its validation MRR reproduced.

The representation uses the same four normalized DFT regions in cycles per sample. It does not test canonical physiological bands. The primary checkpoint is epoch 1, selected on validation MRR 0.11035.

## Test results

On 7,548 trials and 629 candidate words, E5 scores top-1 5.790%, top-5 18.230%, MRR 0.12296, macro-F1 0.000174, and balanced accuracy 0.001590. It predicts “the” on 100% of trials, has one unique predicted class, and only one class with nonzero recall.

E3 without the subject adversary scores top-1 5.790%, top-5 18.256%, and MRR 0.12304, also predicting only “the.” E5 therefore ties E3 on top-1, is 0.027 percentage points lower on top-5, and is 0.000080 lower on MRR. The test top-1 scores for E5 are 5.341% for YSL and 6.264% for YTL, exactly their respective “the” rates. Both participants are predicted entirely as “the.”

The training subject head's accuracy is 7.6% at epoch 1 and 13.0% at epoch 20, against 7.1% chance for 14 classes. These are training-set diagnostics; no independent subject-identity probe was run. They do not prove that E5 removed subject information.

## Interpretation

H3 is not supported under the revised question. The adversarial model does not improve decoding over E3 or beat the participant-specific majority baseline. The available evidence is limited to one seed and one fixed split with two unseen test participants. Sentence IDs overlap training, so this is not unseen-sentence generalization or a population-level estimate.

The numerical source is `experiments/E5_subject_invariant_adaptive/results/test_metrics.json`. `run_manifest.json` records the training configuration, subject mapping, selected epoch, and unchanged reference-file hashes.
