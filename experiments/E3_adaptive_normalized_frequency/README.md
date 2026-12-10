# E3: adaptive normalized-frequency EEG representation

This experiment asks whether trial-wise weighting of four fixed normalized-frequency regions improves word-level retrieval relative to the broadband E1 model and the fixed fusion used by E2.

Frequencies are cycles per sample. The regions are not physiological EEG bands. The code does not assign a sampling rate.

## Command order

From `EEG_Thesis`:

```text
python experiments/E3_adaptive_normalized_frequency/audit_e3.py
python experiments/E3_adaptive_normalized_frequency/train_e3.py
```

`train_e3.py` runs the audit again and stops if any check fails. It also stops if `checkpoints/best_validation_mrr.pt` already exists. After the validation checkpoints are saved, it runs `evaluate_e3.py` once.

`evaluate_e3.py` refuses to run if `results/test_metrics.json` already exists. It does not choose a new checkpoint.

## Selection

The primary checkpoint maximises validation MRR against all 629 vocabulary words. A validation cosine-gap checkpoint is stored only as a diagnostic. The test participants, YSL and YTL, are scored after both checkpoints have been chosen.

## What differs from E2

The shared trunk is the E2 `SharedBroadbandEncoder`. Each of the four inverse-FFT region signals passes through that trunk with the same weights. E2 then applies a linear map from 512 to 128 dimensions. E3 instead uses one linear map from the same 512-dimensional concatenation to four scores, applies a softmax, and forms the weighted sum of the four 128-dimensional states. The existing projection then maps that sum to 300 dimensions and L2-normalises it.

The loss, augmentation, optimiser, seed, participant split, and vocabulary match E2, which itself matches the original E1 reference.
