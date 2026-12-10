# E2 pre-training validation

All checks passed before the training loop started. `train.py` ran this script and stopped the launch unless the exit code was zero. The same checks passed a second time at the start of the training process.

Overall result: **passed**. CUDA training was allowed.

## Checks

| Check | Result |
|---|---|
| No physical-frequency labels in the implementation | Passed |
| Four-region partition matches `e2.pipeline.cycles_per_sample_split` and `frequency_partition.json` | Passed |
| Positive bins 1–125 are covered once; DC is excluded; Nyquist bin 125 is in R3 | Passed |
| Reference-file hashes, including the HDF5 | Passed |
| Split, vocabulary, and cache | Passed. Train 38,217, validation 6,217, test 7,548. Vocabulary 629. Index of "the" is 553. |
| FFT identity on eight training epochs | Passed |
| Seed-42 trunk matches a fresh E1 model | Passed |
| Gradients and a repeated seeded forward | Passed |
| CUDA forward and backward at batch 256 | Passed |

## Signal

The window is rectangular. On eight z-scored training epochs the real FFT round trip and the sum of the four regions both matched the DC-removed epoch to a maximum absolute error of \(1.43 \times 10^{-6}\). A constant epoch produced a maximum absolute value of \(2.47 \times 10^{-8}\) inside the regions, so the excluded DC bin is not leaking into them.

On-grid cosines at bins 1, 31, 32, 62, 63, 93, 94, and 125 each placed all of their positive-frequency energy in the assigned region.

A symmetric Hann window was measured and rejected. A cosine at bin 1, after that window, peaked at bin 0. The DC magnitude was 62.619 and the bin-1 magnitude was 62.334. That peak would have been discarded with the DC bin. The rejection is recorded in `results/pretrain_validation.json`.

## Model

| Quantity | Value |
|---|---:|
| E1 trunk parameters | 682,604 |
| Fusion parameters | 65,664 |
| E2 trainable parameters | 748,268 |
| Tokens per region | 31 |
| Region input | 4 × 105 × 250 |
| Logits | batch × 629 |

Under seed 42 every shared E1 parameter, including the 300-dimensional embedding, matched a freshly constructed `BroadbandEEGTransformer`. Prototypes are frozen. A CPU forward returned finite L2-normalized embeddings.

## Gradients and reproducibility

Two CPU constructions with seed 42 produced identical embedding weights and the same first-batch loss, 9.365556716918945. Two AdamW steps on 16 training trials kept every parameter gradient finite. The fusion layer, the embedding, the temporal convolution, and the positional tokens all received a nonzero gradient.

The CUDA probe used the training batch size of 256 on an NVIDIA GeForce RTX 4060 Laptop GPU. The probe's evaluation forward used 256 rows because that was the probe tensor. The training run itself evaluated with batch size 512.

## Software

- Python 3.11.9
- PyTorch 2.5.1+cu121
- NumPy 2.4.6
- CUDA 12.1

The HDF5 SHA-256 is `cf05608d04da4ca42e0c81711d0175fe7a4858464f1f02932d3af0df53c43a23`, the same digest as the sampling-rate audit.
