# E2 individual normalized-frequency regions

This experiment trains one broadband-sized encoder per normalized-frequency region (R0–R3), using the same fixed participant split, vocabulary, objective, optimizer, and validation-MRR checkpoint rule as the established E1/E2 runs. Each model receives only one inverse-FFT region reconstruction. All regions are defined in cycles per sample because the dataset has no verified sampling rate; they are not theta/alpha/beta/gamma bands.

Run from `EEG_Thesis` after a CUDA-enabled PyTorch environment is available:

```text
python experiments/E2_individual_normalized_regions/train_regions.py
```

All four validation-selected checkpoints are saved before test trials are materialized. Results and participant-level metrics are written to `results/region_test_metrics.json`; training histories and the run manifest record the configuration and reference-file hashes.
