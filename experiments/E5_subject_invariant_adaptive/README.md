# E5 subject-invariant adaptive fusion

E5 extends the existing E3 adaptive normalized-frequency model with a domain-adversarial subject classifier. The classifier predicts the 14 training-participant IDs from the fused 128-dimensional state. A gradient-reversal layer trains the classifier to identify those training subjects while encouraging the EEG representation to remove that information. Validation and test participant IDs are never used as adversarial labels. The word decoder, optimizer, augmentation, participant split, and validation-MRR checkpoint rule otherwise match E3.

The frequency inputs are the existing four equal normalized-frequency regions in cycles per sample. They cannot be interpreted as theta/alpha/beta/gamma because the HDF5 file has no verified effective sampling rate.

Run from `EEG_Thesis` after a CUDA-enabled PyTorch environment is available:

```text
python experiments/E5_subject_invariant_adaptive/train_e5.py
```

The test split is materialized only after validation checkpoint selection. Results compare E5 with the stored E3 checkpoint and the majority baseline. The experiment tests performance on YSL and YTL; with only two test participants it cannot establish a population-level benefit or prove subject invariance for new participants.
