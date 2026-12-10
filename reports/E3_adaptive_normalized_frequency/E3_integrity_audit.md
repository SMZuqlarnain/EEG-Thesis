# E3 integrity audit

## Dataset, split, and vocabulary

The loader is the E2 `load_verified_data` function, which checks the following against the stored E1 files:

- 629 vocabulary words, with `the` at index 553 and 2,269 training occurrences.
- Training, validation, and test participants listed in the E3 methodology.
- In-vocabulary row counts 38,217, 6,217, and 7,548.
- Inverse-square-root class weight of `the` equal to the reference value.
- Cache processing: per-trial, per-channel time demean, with the per-trial per-channel standard deviation applied when a split is materialized. Non-finite values in the source are set to zero before the demean. Values are clipped to [-8, 8].

Preflight status: **passed**.

## Frequency partition

- Bin coverage matches E2: True.
- DC excluded: True.
- Nyquist bin in R3: True.
- FFT round-trip maximum absolute error: 1.430511474609375e-06.
- Sum of regions versus the DC-removed signal, maximum absolute error: 1.430511474609375e-06.
- Constant-epoch leakage: 2.4689240873954077e-08.
- On-grid tones at the region edges stayed inside the assigned region. The rectangular window was retained.

## Model and gradients

- Shared trunk parameters, including the projection: 682604.
- Regional encoder excluding the projection: 643904.
- Projection: 38700.
- Gate: 2052.
- E3 total: 684656.
- Difference versus E1: 2052.
- Difference versus E2: -63612.
- Seed 42 reproduced the E1 trunk initialisation, including the projection.
- One encoder module is called for every region.
- Region weights summed to one, were identical for identical inputs, and differed across different inputs at initialisation.
- Perturbing each region changed the embedding.
- Gradients reached the gate, the projection, the stem, the positional tokens, and all four region inputs.
- Seeded CPU forward losses matched (9.256119728088379).
- CUDA overfit loss moved from 10.0287446975708 to 2.808668613433838 on 32 training rows for 30 steps. This was an implementation check.
- Determinism: cuDNN benchmark is enabled and deterministic mode is off, matching E1/E2. Bitwise reproducibility is not claimed.

## Hashes

- Files compared: 39.
- Unchanged: True.
- Changed files: [].
- Git head before: None.
- Git head after: None.

Dataset, vocabulary, split, and prototype hashes are in `integrity_before.json` and `results/preflight_audit.json`.

## Test isolation

- Selection record says test was used for selection: False.
- Validation-MRR epoch: 1.
- Validation-gap epoch: 20.
- `evaluate_e3.py` recomputes validation MRR from the saved checkpoint and stops if it disagrees with the selection record. The test arrays are materialized after that check.
- The gate, loss weights, frequency edges, vocabulary, and epoch count were fixed in `config.json` before training.
- The first call to `evaluate_e3.py`, launched immediately after training, stopped during the validation recheck and did not load the test split. The error message did not record the numeric difference. A repeated recheck then matched the stored validation MRR and validation cosine gap exactly. `evaluate_e3.py` was run again and wrote the test files once. No model, loss, gate, or checkpoint choice was changed between those launches.
- This directory is not a git repository, so there is no commit hash. The file hashes above are the version record.
