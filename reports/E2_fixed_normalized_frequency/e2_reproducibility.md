# E2 reproducibility

## Commands

From `EEG_Thesis`:

```text
python experiments/E2_fixed_normalized_frequency/validate_pretrain.py
python experiments/E2_fixed_normalized_frequency/train.py
```

`train.py` runs the validation script itself and refuses to train if that script exits nonzero. It also refuses to start if `checkpoints/best_validation_mrr.pt` already exists.

To recompute the primary test metrics from the saved checkpoint, without training or selecting a new epoch:

```text
python experiments/E2_fixed_normalized_frequency/evaluate.py
```

## Configuration

The declared configuration is `experiments/E2_fixed_normalized_frequency/config.json`. The executed copy is `run_manifest.json`.

| Setting | Value |
|---|---|
| Seed | 42 for NumPy, PyTorch, and CUDA |
| Epochs | 20, no early stopping |
| Batch size | 256 train, 512 evaluation |
| Optimiser | AdamW, learning rate 3e-4, weight decay 0.01, fused CUDA kernel |
| Schedule | Linear warmup for 2 epochs, then cosine decay to zero |
| Gradient clip | 1 |
| Loss | Inverse-square-root weighted cross-entropy, contrastive weight 1, variance weight 0.1, temperature 0.1 |
| Dropout | 0.15 |
| Augmentation | E1 time shift, 12-sample zero span, channel dropout 0.05, gain in [0.9, 1.1], noise standard deviation 0.02, training batches only |
| Shuffle | Dedicated generator seeded with 42 |
| Runtime flags | cuDNN benchmark on, deterministic mode off, TF32 allowed |
| Primary selection | Highest validation MRR. Exact ties would keep the earlier epoch. No tie occurred. |
| Selected epoch | 1 |
| Secondary checkpoint | Highest validation cosine gap, epoch 16 |
| Test used for selection | No |

## Software and hardware

- Windows 10.0.26300
- Python 3.11.9
- PyTorch 2.5.1+cu121
- NumPy 2.4.6
- CUDA 12.1
- NVIDIA GeForce RTX 4060 Laptop GPU
- Wall clock recorded in the manifest: 1,429 seconds for the training and evaluation body. The process, including the pre-training checks, ran for about 24.4 minutes.

The run is seeded. It is not bitwise deterministic, because cuDNN benchmark mode and TF32 match the E1 reference runtime.

## Inputs

| File | SHA-256 |
|---|---|
| `data/zuco_eeg_dataset.h5` | `cf05608d04da4ca42e0c81711d0175fe7a4858464f1f02932d3af0df53c43a23` |
| `results/vocabulary.json` | `59ea575f03c9fdaef9923f746a0332f200058de74155384c8a76ea035ff0bf94` |
| `results/subject_split.json` | `901b2dc3560c65f4d324a7063cf0179d0d3eb19bf23d66f9c1fd0fc593cc5586` |
| `data/word_semantic_vectors.npz` | `79c030d19a0be4132645f0237e9765aceed9f99bc6c83fa91fb4e90db3dd4bd9` |
| `e2/pipeline.py` | `74285fceac9b5f3ec95376d5267bc66d1b6091ba86a35ec8eaf2271790b85a74` |
| `results/E1_broadband_20261207_110759.json` | `21b7c70de9106e820d987651231f54abe3bca88e41512157b142cfdeed2b26e3` |
| `checkpoints/E1_broadband_20261207_110759.pt` | `473817d0997d7fdbec54e35f1c2f193128b3f4198c36eb84d73257c3b7b2db94` |

The HDF5 digest matches the sampling-rate audit. The same hashes were recorded before training and after evaluation. `reference_files_unchanged` is true.

## Outputs

- `experiments/E2_fixed_normalized_frequency/checkpoints/best_validation_mrr.pt` — primary, epoch 1
- `experiments/E2_fixed_normalized_frequency/checkpoints/best_validation_gap.pt` — diagnostic, epoch 16
- `experiments/E2_fixed_normalized_frequency/checkpoints/final_epoch_model.pt` — epoch 20
- `experiments/E2_fixed_normalized_frequency/checkpoints/final_epoch_optimizer.pt` — optimiser state at epoch 20, not at the selected epoch
- `experiments/E2_fixed_normalized_frequency/logs/training_history.csv`
- `experiments/E2_fixed_normalized_frequency/results/validation_metrics.json`
- `experiments/E2_fixed_normalized_frequency/results/test_metrics.json`
- `experiments/E2_fixed_normalized_frequency/results/prediction_diagnostics.json`
- `experiments/E2_fixed_normalized_frequency/results/test_per_class_recall_validation_mrr.csv`
- `experiments/E2_fixed_normalized_frequency/results/test_per_class_recall_validation_cosine_gap.csv`
- `experiments/E2_fixed_normalized_frequency/results/pretrain_validation.json`
- `experiments/E2_fixed_normalized_frequency/plots/training_curves.png`
- `experiments/E2_fixed_normalized_frequency/run_manifest.json`

## Checkpoint selection

After every epoch, all 6,217 validation trials were scored against all 629 prototypes. MRR, top-1, top-5, the rolled-word cosine gap, macro-F1, and the collapse statistics were read from one float32 logit matrix. The reloaded epoch-1 and epoch-16 validation scores matched the logged scores before the test set was loaded.
