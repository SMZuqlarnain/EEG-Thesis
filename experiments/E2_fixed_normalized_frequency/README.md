# E2: fixed normalized-frequency EEG representation

This experiment asks whether four fixed regions of the normalized-frequency axis improve word-level semantic retrieval relative to the broadband E1 model.

Frequencies are cycles per sample. The regions are not physiological EEG bands, and the code does not assign a sampling rate.

## Command order

From `EEG_Thesis`:

```text
python experiments/E2_fixed_normalized_frequency/validate_pretrain.py
python experiments/E2_fixed_normalized_frequency/train.py
```

`train.py` runs the validation script again and stops if any check fails. It also stops if `checkpoints/best_validation_mrr.pt` already exists.

After training, test metrics can be recomputed without selecting a new checkpoint:

```text
python experiments/E2_fixed_normalized_frequency/evaluate.py
```

## Selection

The primary checkpoint maximises validation MRR against all 629 vocabulary words. A validation cosine-gap checkpoint is stored only as a diagnostic. The test participants, YSL and YTL, are scored after both checkpoints have been chosen.

## What differs from E1

The shared trunk matches `BroadbandEEGTransformer`. Each of the four inverse-FFT region signals passes through that trunk with the same weights. A linear layer then maps the concatenated 512-dimensional state to 128 dimensions. The loss, augmentation, optimiser, seed, and participant split match the original E1 reference as reproduced by `experiments/E1_checkpoint_selection_comparison/train_compare.py`.
