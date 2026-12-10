# Experiment log

Git commit is unavailable: neither `EEG_Thesis` nor its duplicate snapshot is a Git repository. Every entry records `git_commit: unavailable`; exact scripts, configs, and JSON metrics are saved under `experiments_v2/`.

| Run | Config / seed | Git commit | Key metrics | Interpretation |
|---|---|---|---|---|
| S1 attempt 1 (runner failure) | `s1_overfit_tiny.py`; seed 42 | unavailable | Stopped before training: active venv did not have scikit-learn | Replaced the metric helper with a NumPy implementation; no model result was produced. |
| S1 attempt 2 (artifact failure) | Same config; seed 42 | unavailable | Reached 98.83% training top-1 at epoch 18; checkpoint write then failed because the new artifact directory did not exist | Created the output directory and reran; the failed attempt did not change legacy files. |
| S1 final | `experiments_v2/sanity/configs/S1_overfit_tiny.json`; seed 42 | unavailable | 256 trials, 24 words; top-1 98.83%, top-5 100%, MRR 0.9941; epoch 18 | S1 gate passed; the network can memorize a tiny subset. |
| S2 alignment audit | `s2_alignment_audit.py`; sampling seed 42 | unavailable | 20 inspected examples; 0 duplicate keys; 0 word-index-order violations; all 51,982 in-vocabulary stored labels match vocabulary words | Internal row/text mapping is consistent; upstream fixation alignment cannot be independently verified from this HDF5. |
| S3 shuffled labels (validation) | `s3_shuffled_labels.py`; seed 42; 6 epochs | unavailable | Validation top-1 5.742%, majority top-1 5.742%; 1 unique predicted word | Destroying EEG/label pairing reproduces the prior-only validation behavior. |
| S3 shuffled labels (held-out test) | `experiments_v2/sanity/s3_shuffled_labels_test.py`; seed 42; 6 epochs; checkpoint selected by validation MRR | unavailable | Test top-1 5.790% vs majority 5.790%; top-5 18.442% vs 18.455%; MRR 12.521% vs 12.578%; predicted “the” on all 7,548 trials | Shuffling only training labels reproduces the majority result on the original subject-disjoint test set; no test tuning. |
| S4 ridge regression | `s4_simple_baselines.py`; seed 42; alpha 1.0 | unavailable | Validation top-1 3.442%, top-5 9.217%, MRR 0.0695 | Composite simple features do not beat validation majority. |
| S4 logistic regression | Same script; seed 42; 10 epochs | unavailable | Validation top-1 1.287%, top-5 5.614%, MRR 0.0440 | Summary features do not beat validation majority. |
| S5 within-subject | `s5_within_subject.py`; seeds 42/43, 52/53, 62/63, 72/73; 4 subjects × 2 splits | unavailable | Top-1 by run: YAC .000/.0123, YAG .0044/.0015, YAK .0191/.0149, YDG .0122/.0066 (random / sentence-disjoint); all below own majority | No above-majority within-subject decoding was found with this logistic feature baseline. |
| S6 E1 logit diagnostic | `s6_logit_variability.py`; saved E1 checkpoint; validation only | unavailable | 32 predicted words; “the” share 87.31%; mean class-wise logit SD 0.261; argmax entropy 0.690 nats | E1 is strongly prior-dominated, though logits vary more than E3. |
| S6 E3 logit diagnostic | Same script; validation-MRR E3 checkpoint; validation only | unavailable | 1 predicted word; “the” share 100%; mean class-wise logit SD 0.0327; argmax entropy 0 nats | E3 is trial-independent at the argmax level on validation. |

## Reproducibility notes

- Environment: `EEG_Thesis/.research-venv`, Python 3.12.16, PyTorch 2.5.1+cu121, CUDA on NVIDIA GeForce RTX 4060 Laptop GPU. Scikit-learn is not installed; the baselines use NumPy features and a PyTorch multinomial linear classifier.
- Global train/validation/test participant disjointness is asserted by `experiments_v2/sanity/common.py` before every check. S3 has a separate final test control whose checkpoint is selected on validation only; S4 and S6 use validation only. S5 is intentionally within-subject and is reported as a separate diagnostic split.
- No test metrics were calculated for Phase 1. Existing legacy test results were not used to select Phase 1 settings.
- Normalized DFT intervals remain labeled by cycles per sample / normalized interval. The effective rate of the fixed 250-sample epochs is not verified.

## Phase 2: validation-only recipe sweep

All runs below used seed 42, the E1 BroadbandEEGTransformer, an eight-epoch schedule, 629 candidates, and validation-MRR checkpoint selection. The global test partition was not loaded. Each run's full config, epoch metrics, and selected checkpoint are in its run directory under `experiments_v2/phase2/`. `git_commit: null` in the configs because no Git repository exists.

| Run | Config / seed | Git commit | Best validation metrics | One-line interpretation |
|---|---|---|---|---|
| Plain CE, initial run | `plain_ce_seed42_20261210T094530Z`; 42 | unavailable | MRR .11103, top-1 .05742, top-5 .15506, 3 unique | Prior collapse; successful metrics, but the first saved curve lacked gradient-norm instrumentation. |
| Plain CE, instrumented repeat | `plain_ce_seed42_20261210T094758Z`; 42 | unavailable | MRR .11103, top-1 .05742, top-5 .15506, 3 unique; best-epoch pre-clip gradient norm mean .842 | Reproduced the first run and added gradient diagnostics; no numerical instability was observed. |
| Inverse-square-root weighted CE | `inverse_sqrt_weighted_ce_seed42_20261210T095021Z`; 42 | unavailable | MRR .11042, top-1 .05742, 1 unique; selected epoch 1 | Weighting did not improve retrieval; later epochs diversified predictions while lowering MRR. |
| Inverse-frequency CE | `inverse_frequency_ce_seed42_20261210T095226Z`; 42 | unavailable | MRR .01003, top-1 .00145, top-5 .00643, 118 unique | More diverse predictions were far worse than majority retrieval and near uniform-ranking MRR. |
| Label smoothing 0.1 | `label_smoothing_0p1_seed42_20261210T095446Z`; 42 | unavailable | MRR .11117, top-1 .05742, 3 unique | Small MRR gain over plain CE did not alter the majority prediction. |
| Prototype InfoNCE temperature 0.05 | `prototype_infonce_t0p05_seed42_20261210T095702Z`; 42 | unavailable | MRR .11167, top-1 .05742, top-5 .15538, 2 unique, “the” .99952 | Best validation MRR; still collapsed. Selected as the fixed Phase 3 recipe by the predeclared validation rule. |
| Prototype InfoNCE temperature 0.2 | `prototype_infonce_t0p2_seed42_20261210T095917Z`; 42 | unavailable | MRR .10788, top-1 .05742, 1 unique | Higher temperature lowered MRR and retained one-word collapse. |
| MSE to fastText prototype | `mse_to_prototype_seed42_20261210T100140Z`; 42 | unavailable | MRR .09885, top-1 .05742, top-5 .13318, 1 unique | Regression did not improve retrieval and remained collapsed. |
| Square-root-frequency sampling | `sqrt_frequency_sampling_seed42_20261210T100356Z`; 42 | unavailable | MRR .10775, top-1 .05163, 3 unique | Sampling changed output frequencies but lowered MRR and top-1. |
| Learning rate 1e-5 | `lr_1e5_seed42_20261210T100611Z`; 42 | unavailable | MRR .11103, top-1 .05742, 1 unique | Low learning rate did not change the prior solution. |
| Learning rate 1e-3 | `lr_1e3_seed42_20261210T100833Z`; 42 | unavailable | MRR .11077, top-1 .05742, 2 unique | High learning rate did not fix collapse. |
| Weight decay 0 | `weight_decay_0_seed42_20261210T101047Z`; 42 | unavailable | MRR .11103, top-1 .05742, 3 unique | Removing weight decay reproduced plain CE. |
| Global training-channel z-score | `global_channel_zscore_seed42_20261210T101304Z`; 42 | unavailable | MRR .11052, top-1 .05710, 11 unique, “the” .99485 | Train-only channel statistics did not prevent collapse; finite inputs and channel scales were logged. |
| Original combined objective | `current_combined_seed42_20261210T101524Z`; 42 | unavailable | MRR .11017, top-1 .05742, 2 unique | Weighted CE plus same-word contrastive and variance losses remains collapsed. |

The class-weighting, loss, temperature, sampling, optimizer, and normalization variants are individually recorded in their JSON configs. The prototype CE objective is a one-positive softmax/InfoNCE objective over frozen class prototypes; changing its temperature is the tested InfoNCE change. Every recipe used gradient clipping at 1.0 and a two-epoch warmup followed by cosine decay. The pre-clip norms remained finite; no exploding gradients were observed. The MSE run had substantially smaller gradient norms than the CE runs, but still not a non-finite or clipped-gradient failure.

### Phase 3 fold_01/E1/seed 42 (completed pilot)

- Status: complete; existing metrics retained.
- Validation MRR: 0.108145; best epoch 6. Test top-1/top-5/MRR: 0.060078/0.155664/0.113386; unique predictions 3; most-common prediction share 0.999190.
- Model was selected by validation MRR; these are final test metrics, reported without test-based tuning.

### Phase 3 fold_01/E2/seed 42

- Status: complete; runtime 525.3s; config and metrics are in `experiments_v2/phase3/runs/fold_01/E2/seed_42/`.
- Validation MRR: 0.108743; best epoch 4. Test top-1/top-5/MRR: 0.060078/0.155529/0.114370; training-majority baseline: 0.060078/0.155664/0.114750; one unique prediction, most-common share 1.0.
- Interpretation: E2 did not exceed the majority baseline and fully collapsed on this fold; this single-fold pilot is not a cross-validation estimate.

### Phase 3 fold_01/R0/seed 42 (interrupted)

- The suite was stopped before epoch 1 after observing E2's 525-second runtime. No checkpoint, test metric, or partial run directory was written for R0.
- The full prespecified matrix contains 111 jobs; continuation was paused because the runtime is several hours and runtimes for most models are not yet measured.

### Phase 3 orchestration failure (before the CV matrix)

- The first suite-launch attempt stopped before starting fold_01/E2 because the launcher referenced its per-run log path before assigning it. No model output or metrics were produced by that failed launch.
- Fixed the log-path initialization and removed a stale post-read write. The already completed fold_01/E1 pilot remains unchanged.

### Phase 3 fold_01/E1/seed 42 (completed pilot)

- Status: complete; existing metrics retained.
- Validation MRR: 0.108145; best epoch 6. Test top-1/top-5/MRR: 0.060078/0.155664/0.113386; unique predictions 3; most-common prediction share 0.999190.
- Model was selected by validation MRR; these are final test metrics, reported without test-based tuning.

### Phase 3 fold_01/E2/seed 42

- Status: complete (exit 0); runtime 529.9s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model E2 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\002_fold_01_E2_s42.txt`.
- Validation MRR: 0.108743; best epoch 4. Test top-1/top-5/MRR: 0.060078/0.155529/0.114370; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/E1/seed 42 (previously completed)

- Status: complete; existing metrics retained.
- Validation MRR: 0.108145; best epoch 6. Test top-1/top-5/MRR: 0.060078/0.155664/0.113386; unique predictions 3; most-common prediction share 0.999190.
- Model was selected by validation MRR; these are final test metrics, reported without test-based tuning.

### Phase 3 fold_01/E2/seed 42 (previously completed)

- Status: complete; existing metrics retained.
- Validation MRR: 0.108743; best epoch 4. Test top-1/top-5/MRR: 0.060078/0.155529/0.114370; unique predictions 1; most-common prediction share 1.000000.
- Model was selected by validation MRR; these are final test metrics, reported without test-based tuning.

### Phase 3 fold_01/R0/seed 42 (previously completed)

- Status: complete; existing metrics retained.
- Validation MRR: 0.108061; best epoch 4. Test top-1/top-5/MRR: 0.060078/0.154719/0.114328; unique predictions 1; most-common prediction share 1.000000.
- Model was selected by validation MRR; these are final test metrics, reported without test-based tuning.

### Phase 3 fold_01/R1/seed 42

- Status: complete (exit 0); runtime 113.0s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model R1 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\004_fold_01_R1_s42.txt`.
- Validation MRR: 0.108211; best epoch 4. Test top-1/top-5/MRR: 0.060078/0.155934/0.113474; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/R2/seed 42

- Status: complete (exit 0); runtime 113.9s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model R2 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\005_fold_01_R2_s42.txt`.
- Validation MRR: 0.108236; best epoch 5. Test top-1/top-5/MRR: 0.060078/0.158094/0.114233; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/R3/seed 42

- Status: complete (exit 0); runtime 115.9s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model R3 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\006_fold_01_R3_s42.txt`.
- Validation MRR: 0.107984; best epoch 5. Test top-1/top-5/MRR: 0.060078/0.155934/0.113967; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/E3/seed 42

- Status: complete (exit 0); runtime 479.1s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model E3 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\007_fold_01_E3_s42.txt`.
- Validation MRR: 0.108246; best epoch 6. Test top-1/top-5/MRR: 0.060078/0.155664/0.113311; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/E5/seed 42

- Status: complete (exit 0); runtime 459.9s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model E5 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\008_fold_01_E5_s42.txt`.
- Validation MRR: 0.108012; best epoch 6. Test top-1/top-5/MRR: 0.060078/0.156339/0.113164; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/E1/seed 42

- Status: complete (exit 0); runtime 106.2s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model E1 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\009_fold_02_E1_s42.txt`.
- Validation MRR: 0.113709; best epoch 4. Test top-1/top-5/MRR: 0.059291/0.165403/0.117019; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/E2/seed 42

- Status: complete (exit 0); runtime 418.2s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model E2 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\010_fold_02_E2_s42.txt`.
- Validation MRR: 0.113614; best epoch 6. Test top-1/top-5/MRR: 0.059169/0.165281/0.117195; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/R0/seed 42

- Status: complete (exit 0); runtime 110.9s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model R0 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\011_fold_02_R0_s42.txt`.
- Validation MRR: 0.113631; best epoch 4. Test top-1/top-5/MRR: 0.059291/0.165281/0.117158; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/R1/seed 42

- Status: complete (exit 0); runtime 104.8s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model R1 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\012_fold_02_R1_s42.txt`.
- Validation MRR: 0.112992; best epoch 7. Test top-1/top-5/MRR: 0.059046/0.164059/0.117571; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/R2/seed 42

- Status: complete (exit 0); runtime 100.6s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model R2 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\013_fold_02_R2_s42.txt`.
- Validation MRR: 0.113124; best epoch 6. Test top-1/top-5/MRR: 0.059169/0.167848/0.117223; unique predictions 3.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/R3/seed 42

- Status: complete (exit 0); runtime 98.8s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model R3 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\014_fold_02_R3_s42.txt`.
- Validation MRR: 0.112665; best epoch 2. Test top-1/top-5/MRR: 0.059169/0.164425/0.117353; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/E3/seed 42

- Status: complete (exit 0); runtime 406.9s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model E3 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\015_fold_02_E3_s42.txt`.
- Validation MRR: 0.113570; best epoch 7. Test top-1/top-5/MRR: 0.059291/0.165037/0.117315; unique predictions 3.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/E5/seed 42

- Status: complete (exit 0); runtime 414.5s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model E5 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\016_fold_02_E5_s42.txt`.
- Validation MRR: 0.113604; best epoch 6. Test top-1/top-5/MRR: 0.059291/0.164548/0.117030; unique predictions 3.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/E1/seed 42

- Status: complete (exit 0); runtime 92.1s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model E1 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\017_fold_03_E1_s42.txt`.
- Validation MRR: 0.126163; best epoch 4. Test top-1/top-5/MRR: 0.049531/0.135762/0.097127; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/E2/seed 42

- Status: complete (exit 0); runtime 378.7s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model E2 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\018_fold_03_E2_s42.txt`.
- Validation MRR: 0.126674; best epoch 4. Test top-1/top-5/MRR: 0.049393/0.136727/0.096681; unique predictions 3.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/R0/seed 42

- Status: complete (exit 0); runtime 117.2s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model R0 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\019_fold_03_R0_s42.txt`.
- Validation MRR: 0.126214; best epoch 4. Test top-1/top-5/MRR: 0.049531/0.136175/0.097066; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/R1/seed 42

- Status: complete (exit 0); runtime 152.5s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model R1 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\020_fold_03_R1_s42.txt`.
- Validation MRR: 0.126197; best epoch 4. Test top-1/top-5/MRR: 0.049393/0.136038/0.096796; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/R2/seed 42

- Status: complete (exit 0); runtime 154.7s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model R2 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\021_fold_03_R2_s42.txt`.
- Validation MRR: 0.126177; best epoch 4. Test top-1/top-5/MRR: 0.049393/0.136451/0.096622; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/R3/seed 42

- Status: complete (exit 0); runtime 97.2s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model R3 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\022_fold_03_R3_s42.txt`.
- Validation MRR: 0.126252; best epoch 4. Test top-1/top-5/MRR: 0.049393/0.136727/0.096572; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/E3/seed 42

- Status: complete (exit 0); runtime 396.5s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model E3 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\023_fold_03_E3_s42.txt`.
- Validation MRR: 0.126042; best epoch 4. Test top-1/top-5/MRR: 0.049393/0.135900/0.097115; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/E5/seed 42

- Status: complete (exit 0); runtime 405.8s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model E5 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\024_fold_03_E5_s42.txt`.
- Validation MRR: 0.126438; best epoch 4. Test top-1/top-5/MRR: 0.049531/0.135762/0.096887; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_04/E1/seed 42

- Status: complete (exit 0); runtime 96.2s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_04 --model E1 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\025_fold_04_E1_s42.txt`.
- Validation MRR: 0.110114; best epoch 5. Test top-1/top-5/MRR: 0.064321/0.178970/0.125845; unique predictions 3.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_04/E2/seed 42

- Status: complete (exit 0); runtime 347.0s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_04 --model E2 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\026_fold_04_E2_s42.txt`.
- Validation MRR: 0.109360; best epoch 4. Test top-1/top-5/MRR: 0.064425/0.180641/0.125831; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_04/R0/seed 42

- Status: complete (exit 0); runtime 92.8s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_04 --model R0 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\027_fold_04_R0_s42.txt`.
- Validation MRR: 0.110161; best epoch 5. Test top-1/top-5/MRR: 0.064321/0.178970/0.125958; unique predictions 3.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_04/R1/seed 42

- Status: complete (exit 0); runtime 93.1s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_04 --model R1 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\028_fold_04_R1_s42.txt`.
- Validation MRR: 0.109216; best epoch 5. Test top-1/top-5/MRR: 0.064321/0.179910/0.124937; unique predictions 3.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_04/R2/seed 42

- Status: complete (exit 0); runtime 92.5s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_04 --model R2 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\029_fold_04_R2_s42.txt`.
- Validation MRR: 0.109333; best epoch 2. Test top-1/top-5/MRR: 0.064425/0.178240/0.125939; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_04/R3/seed 42

- Status: complete (exit 0); runtime 92.5s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_04 --model R3 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\030_fold_04_R3_s42.txt`.
- Validation MRR: 0.109621; best epoch 5. Test top-1/top-5/MRR: 0.064425/0.182103/0.125720; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_04/E3/seed 42

- Status: complete (exit 0); runtime 376.0s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_04 --model E3 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\031_fold_04_E3_s42.txt`.
- Validation MRR: 0.109952; best epoch 6. Test top-1/top-5/MRR: 0.064425/0.176464/0.125258; unique predictions 7.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_04/E5/seed 42

- Status: complete (exit 0); runtime 376.2s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_04 --model E5 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\032_fold_04_E5_s42.txt`.
- Validation MRR: 0.110110; best epoch 6. Test top-1/top-5/MRR: 0.064321/0.176360/0.125604; unique predictions 3.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_05/E1/seed 42

- Status: complete (exit 0); runtime 84.8s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_05 --model E1 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\033_fold_05_E1_s42.txt`.
- Validation MRR: 0.103029; best epoch 5. Test top-1/top-5/MRR: 0.065471/0.172418/0.123965; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_05/E2/seed 42

- Status: complete (exit 0); runtime 330.0s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_05 --model E2 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\034_fold_05_E2_s42.txt`.
- Validation MRR: 0.102682; best epoch 4. Test top-1/top-5/MRR: 0.065471/0.173218/0.124585; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_05/R0/seed 42

- Status: complete (exit 0); runtime 90.9s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_05 --model R0 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\035_fold_05_R0_s42.txt`.
- Validation MRR: 0.103017; best epoch 4. Test top-1/top-5/MRR: 0.065471/0.172532/0.124205; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_05/R1/seed 42

- Status: complete (exit 0); runtime 90.8s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_05 --model R1 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\036_fold_05_R1_s42.txt`.
- Validation MRR: 0.102421; best epoch 4. Test top-1/top-5/MRR: 0.065356/0.172303/0.124049; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_05/R2/seed 42

- Status: complete (exit 0); runtime 90.8s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_05 --model R2 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\037_fold_05_R2_s42.txt`.
- Validation MRR: 0.102517; best epoch 5. Test top-1/top-5/MRR: 0.065471/0.171618/0.123888; unique predictions 3.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_05/R3/seed 42

- Status: complete (exit 0); runtime 91.0s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_05 --model R3 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\038_fold_05_R3_s42.txt`.
- Validation MRR: 0.103137; best epoch 5. Test top-1/top-5/MRR: 0.065471/0.172303/0.124130; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_05/E3/seed 42

- Status: complete (exit 0); runtime 368.7s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_05 --model E3 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\039_fold_05_E3_s42.txt`.
- Validation MRR: 0.103174; best epoch 4. Test top-1/top-5/MRR: 0.065585/0.172532/0.124284; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_05/E5/seed 42

- Status: complete (exit 0); runtime 379.1s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_05 --model E5 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\040_fold_05_E5_s42.txt`.
- Validation MRR: 0.102923; best epoch 5. Test top-1/top-5/MRR: 0.065471/0.171047/0.124199; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_06/E1/seed 42

- Status: complete (exit 0); runtime 79.7s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_06 --model E1 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\041_fold_06_E1_s42.txt`.
- Validation MRR: 0.133994; best epoch 1. Test top-1/top-5/MRR: 0.057294/0.177747/0.121892; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_06/E2/seed 42

- Status: complete (exit 0); runtime 308.5s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_06 --model E2 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\042_fold_06_E2_s42.txt`.
- Validation MRR: 0.134162; best epoch 5. Test top-1/top-5/MRR: 0.057294/0.176867/0.122126; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_06/R0/seed 42

- Status: complete (exit 0); runtime 85.2s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_06 --model R0 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\043_fold_06_R0_s42.txt`.
- Validation MRR: 0.133858; best epoch 1. Test top-1/top-5/MRR: 0.057294/0.177747/0.121912; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_06/R1/seed 42

- Status: complete (exit 0); runtime 85.1s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_06 --model R1 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\044_fold_06_R1_s42.txt`.
- Validation MRR: 0.133846; best epoch 1. Test top-1/top-5/MRR: 0.057294/0.177454/0.121963; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_06/R2/seed 42

- Status: complete (exit 0); runtime 85.3s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_06 --model R2 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\045_fold_06_R2_s42.txt`.
- Validation MRR: 0.134244; best epoch 2. Test top-1/top-5/MRR: 0.057294/0.177454/0.122115; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_06/R3/seed 42

- Status: complete (exit 0); runtime 85.7s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_06 --model R3 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\046_fold_06_R3_s42.txt`.
- Validation MRR: 0.134619; best epoch 6. Test top-1/top-5/MRR: 0.057294/0.177454/0.122505; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_06/E3/seed 42

- Status: complete (exit 0); runtime 338.0s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_06 --model E3 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\047_fold_06_E3_s42.txt`.
- Validation MRR: 0.134363; best epoch 1. Test top-1/top-5/MRR: 0.057294/0.177943/0.122077; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_06/E5/seed 42

- Status: complete (exit 0); runtime 351.7s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_06 --model E5 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\048_fold_06_E5_s42.txt`.
- Validation MRR: 0.134205; best epoch 1. Test top-1/top-5/MRR: 0.057294/0.177943/0.122073; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/E1/seed 43

- Status: complete (exit 0); runtime 93.4s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model E1 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\049_fold_01_E1_s43.txt`.
- Validation MRR: 0.108010; best epoch 6. Test top-1/top-5/MRR: 0.056298/0.155799/0.112025; unique predictions 5.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/E2/seed 43 (previously completed)

- Status: complete; existing metrics retained.
- Validation MRR: 0.108592; best epoch 6. Test top-1/top-5/MRR: 0.059538/0.158229/0.114109; unique predictions 9; most-common prediction share 0.979884.
- Model was selected by validation MRR; these are final test metrics, reported without test-based tuning.

### Phase 3 fold_01/R0/seed 43

- Status: complete (exit 0); runtime 98.6s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model R0 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\051_fold_01_R0_s43.txt`.
- Validation MRR: 0.107793; best epoch 5. Test top-1/top-5/MRR: 0.059943/0.155529/0.114284; unique predictions 4.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/R1/seed 43

- Status: complete (exit 0); runtime 99.1s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model R1 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\052_fold_01_R1_s43.txt`.
- Validation MRR: 0.108530; best epoch 5. Test top-1/top-5/MRR: 0.060078/0.155934/0.113680; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/R2/seed 43

- Status: complete (exit 0); runtime 98.9s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model R2 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\053_fold_01_R2_s43.txt`.
- Validation MRR: 0.108855; best epoch 5. Test top-1/top-5/MRR: 0.060078/0.155799/0.113869; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/R3/seed 43

- Status: complete (exit 0); runtime 99.0s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model R3 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\054_fold_01_R3_s43.txt`.
- Validation MRR: 0.108282; best epoch 5. Test top-1/top-5/MRR: 0.060078/0.155664/0.113589; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/E3/seed 43

- Status: complete (exit 0); runtime 406.3s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model E3 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\055_fold_01_E3_s43.txt`.
- Validation MRR: 0.108236; best epoch 5. Test top-1/top-5/MRR: 0.060078/0.157014/0.114109; unique predictions 3.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/E5/seed 43

- Status: complete (exit 0); runtime 405.0s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model E5 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\056_fold_01_E5_s43.txt`.
- Validation MRR: 0.108455; best epoch 5. Test top-1/top-5/MRR: 0.060078/0.155664/0.114190; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/E1/seed 44

- Status: complete (exit 0); runtime 91.9s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model E1 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\057_fold_01_E1_s44.txt`.
- Validation MRR: 0.108123; best epoch 4. Test top-1/top-5/MRR: 0.059808/0.159849/0.114258; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/E2/seed 44 (previously completed)

- Status: complete; existing metrics retained.
- Validation MRR: 0.107762; best epoch 2. Test top-1/top-5/MRR: 0.060078/0.153368/0.113702; unique predictions 1; most-common prediction share 1.000000.
- Model was selected by validation MRR; these are final test metrics, reported without test-based tuning.

### Phase 3 fold_01/R0/seed 44

- Status: complete (exit 0); runtime 98.7s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model R0 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\059_fold_01_R0_s44.txt`.
- Validation MRR: 0.107988; best epoch 6. Test top-1/top-5/MRR: 0.060078/0.158499/0.114641; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/R1/seed 44

- Status: complete (exit 0); runtime 98.5s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model R1 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\060_fold_01_R1_s44.txt`.
- Validation MRR: 0.108048; best epoch 7. Test top-1/top-5/MRR: 0.060078/0.155259/0.113657; unique predictions 3.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/R2/seed 44

- Status: complete (exit 0); runtime 98.3s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model R2 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\061_fold_01_R2_s44.txt`.
- Validation MRR: 0.107951; best epoch 6. Test top-1/top-5/MRR: 0.060213/0.155394/0.113754; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/R3/seed 44

- Status: complete (exit 0); runtime 98.7s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model R3 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\062_fold_01_R3_s44.txt`.
- Validation MRR: 0.107947; best epoch 7. Test top-1/top-5/MRR: 0.060078/0.154989/0.113151; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/E3/seed 44

- Status: complete (exit 0); runtime 403.8s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model E3 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\063_fold_01_E3_s44.txt`.
- Validation MRR: 0.108181; best epoch 7. Test top-1/top-5/MRR: 0.059943/0.157284/0.114024; unique predictions 3.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/E5/seed 44

- Status: complete (exit 0); runtime 404.7s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model E5 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\064_fold_01_E5_s44.txt`.
- Validation MRR: 0.108458; best epoch 6. Test top-1/top-5/MRR: 0.060078/0.158499/0.114144; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/E1/seed 43

- Status: complete (exit 0); runtime 92.5s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model E1 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\065_fold_02_E1_s43.txt`.
- Validation MRR: 0.112967; best epoch 7. Test top-1/top-5/MRR: 0.059413/0.166748/0.117373; unique predictions 6.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/E2/seed 43

- Status: complete (exit 0); runtime 365.5s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model E2 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\066_fold_02_E2_s43.txt`.
- Validation MRR: 0.113278; best epoch 2. Test top-1/top-5/MRR: 0.059046/0.171027/0.117168; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/R0/seed 43

- Status: complete (exit 0); runtime 99.1s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model R0 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\067_fold_02_R0_s43.txt`.
- Validation MRR: 0.112968; best epoch 5. Test top-1/top-5/MRR: 0.059169/0.166504/0.117017; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/R1/seed 43

- Status: complete (exit 0); runtime 99.2s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model R1 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\068_fold_02_R1_s43.txt`.
- Validation MRR: 0.112801; best epoch 2. Test top-1/top-5/MRR: 0.059169/0.171149/0.116702; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/R2/seed 43

- Status: complete (exit 0); runtime 99.3s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model R2 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\069_fold_02_R2_s43.txt`.
- Validation MRR: 0.112946; best epoch 5. Test top-1/top-5/MRR: 0.059169/0.169927/0.117708; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/R3/seed 43

- Status: complete (exit 0); runtime 98.5s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model R3 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\070_fold_02_R3_s43.txt`.
- Validation MRR: 0.112893; best epoch 5. Test top-1/top-5/MRR: 0.059291/0.168704/0.117773; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/E3/seed 43

- Status: complete (exit 0); runtime 406.4s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model E3 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\071_fold_02_E3_s43.txt`.
- Validation MRR: 0.112956; best epoch 5. Test top-1/top-5/MRR: 0.059291/0.164303/0.116321; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/E5/seed 43

- Status: complete (exit 0); runtime 408.8s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model E5 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\072_fold_02_E5_s43.txt`.
- Validation MRR: 0.112937; best epoch 5. Test top-1/top-5/MRR: 0.059291/0.166381/0.117178; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/E1/seed 44

- Status: complete (exit 0); runtime 93.1s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model E1 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\073_fold_02_E1_s44.txt`.
- Validation MRR: 0.113968; best epoch 6. Test top-1/top-5/MRR: 0.059169/0.167482/0.117723; unique predictions 4.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/E2/seed 44

- Status: complete (exit 0); runtime 366.6s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model E2 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\074_fold_02_E2_s44.txt`.
- Validation MRR: 0.113468; best epoch 2. Test top-1/top-5/MRR: 0.059169/0.170905/0.117452; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/R0/seed 44

- Status: complete (exit 0); runtime 99.3s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model R0 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\075_fold_02_R0_s44.txt`.
- Validation MRR: 0.113862; best epoch 5. Test top-1/top-5/MRR: 0.059291/0.168704/0.117899; unique predictions 4.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/R1/seed 44

- Status: complete (exit 0); runtime 98.8s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model R1 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\076_fold_02_R1_s44.txt`.
- Validation MRR: 0.112936; best epoch 4. Test top-1/top-5/MRR: 0.059169/0.170782/0.117889; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/R2/seed 44

- Status: complete (exit 0); runtime 99.3s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model R2 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\077_fold_02_R2_s44.txt`.
- Validation MRR: 0.113188; best epoch 2. Test top-1/top-5/MRR: 0.059169/0.170905/0.117540; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/R3/seed 44

- Status: complete (exit 0); runtime 99.3s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model R3 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\078_fold_02_R3_s44.txt`.
- Validation MRR: 0.113069; best epoch 1. Test top-1/top-5/MRR: 0.057090/0.168704/0.115897; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/E3/seed 44

- Status: complete (exit 0); runtime 408.0s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model E3 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\079_fold_02_E3_s44.txt`.
- Validation MRR: 0.113679; best epoch 5. Test top-1/top-5/MRR: 0.059291/0.170416/0.117911; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_02/E5/seed 44

- Status: complete (exit 0); runtime 408.5s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model E5 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\080_fold_02_E5_s44.txt`.
- Validation MRR: 0.113738; best epoch 5. Test top-1/top-5/MRR: 0.059169/0.167726/0.117824; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/E1/seed 43

- Status: complete (exit 0); runtime 91.9s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model E1 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\081_fold_03_E1_s43.txt`.
- Validation MRR: 0.125018; best epoch 5. Test top-1/top-5/MRR: 0.049393/0.135072/0.097364; unique predictions 5.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/E2/seed 43

- Status: complete (exit 0); runtime 363.6s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model E2 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\082_fold_03_E2_s43.txt`.
- Validation MRR: 0.125257; best epoch 3. Test top-1/top-5/MRR: 0.049393/0.132450/0.096451; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/R0/seed 43

- Status: complete (exit 0); runtime 99.1s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model R0 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\083_fold_03_R0_s43.txt`.
- Validation MRR: 0.125164; best epoch 5. Test top-1/top-5/MRR: 0.049393/0.135486/0.097195; unique predictions 4.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/R1/seed 43

- Status: complete (exit 0); runtime 99.2s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model R1 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\084_fold_03_R1_s43.txt`.
- Validation MRR: 0.125528; best epoch 3. Test top-1/top-5/MRR: 0.049393/0.133830/0.096316; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/R2/seed 43

- Status: complete (exit 0); runtime 98.5s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model R2 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\085_fold_03_R2_s43.txt`.
- Validation MRR: 0.126311; best epoch 4. Test top-1/top-5/MRR: 0.049393/0.133968/0.096906; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/R3/seed 43

- Status: complete (exit 0); runtime 99.1s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model R3 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\086_fold_03_R3_s43.txt`.
- Validation MRR: 0.126144; best epoch 5. Test top-1/top-5/MRR: 0.049393/0.135762/0.097480; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/E3/seed 43

- Status: complete (exit 0); runtime 404.4s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model E3 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\087_fold_03_E3_s43.txt`.
- Validation MRR: 0.125292; best epoch 6. Test top-1/top-5/MRR: 0.049255/0.133278/0.096974; unique predictions 5.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/E5/seed 43

- Status: complete (exit 0); runtime 405.3s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model E5 --seed 43 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\088_fold_03_E5_s43.txt`.
- Validation MRR: 0.125609; best epoch 6. Test top-1/top-5/MRR: 0.049393/0.133416/0.097679; unique predictions 7.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/E1/seed 44

- Status: complete (exit 0); runtime 92.9s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model E1 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\089_fold_03_E1_s44.txt`.
- Validation MRR: 0.125735; best epoch 1. Test top-1/top-5/MRR: 0.049393/0.136038/0.096003; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/E2/seed 44

- Status: complete (exit 0); runtime 363.4s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model E2 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\090_fold_03_E2_s44.txt`.
- Validation MRR: 0.125847; best epoch 1. Test top-1/top-5/MRR: 0.049393/0.137555/0.096682; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/R0/seed 44

- Status: complete (exit 0); runtime 98.4s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model R0 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\091_fold_03_R0_s44.txt`.
- Validation MRR: 0.125780; best epoch 1. Test top-1/top-5/MRR: 0.049393/0.134520/0.095961; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/R1/seed 44

- Status: complete (exit 0); runtime 98.9s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model R1 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\092_fold_03_R1_s44.txt`.
- Validation MRR: 0.125646; best epoch 1. Test top-1/top-5/MRR: 0.049393/0.136175/0.096088; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/R2/seed 44

- Status: complete (exit 0); runtime 99.1s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model R2 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\093_fold_03_R2_s44.txt`.
- Validation MRR: 0.125779; best epoch 1. Test top-1/top-5/MRR: 0.049393/0.136865/0.096248; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/R3/seed 44

- Status: complete (exit 0); runtime 98.9s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model R3 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\094_fold_03_R3_s44.txt`.
- Validation MRR: 0.126227; best epoch 5. Test top-1/top-5/MRR: 0.049393/0.136589/0.096700; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/E3/seed 44

- Status: complete (exit 0); runtime 404.0s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model E3 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\095_fold_03_E3_s44.txt`.
- Validation MRR: 0.125683; best epoch 1. Test top-1/top-5/MRR: 0.049393/0.136313/0.096184; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_03/E5/seed 44

- Status: complete (exit 0); runtime 404.6s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model E5 --seed 44 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\096_fold_03_E5_s44.txt`.
- Validation MRR: 0.125667; best epoch 1. Test top-1/top-5/MRR: 0.049393/0.136175/0.096143; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 unseen_sentence/E1/seed 42

- Status: complete (exit 0); runtime 71.2s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split unseen_sentence --model E1 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\097_unseen_sentence_E1_s42.txt`.
- Validation MRR: 0.113248; best epoch 3. Test top-1/top-5/MRR: 0.080035/0.209323/0.151007; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 unseen_sentence/E2/seed 42

- Status: complete (exit 0); runtime 281.5s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split unseen_sentence --model E2 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\098_unseen_sentence_E2_s42.txt`.
- Validation MRR: 0.113181; best epoch 7. Test top-1/top-5/MRR: 0.078276/0.224274/0.151860; unique predictions 4.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 unseen_sentence/R0/seed 42

- Status: complete (exit 0); runtime 75.8s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split unseen_sentence --model R0 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\099_unseen_sentence_R0_s42.txt`.
- Validation MRR: 0.113375; best epoch 6. Test top-1/top-5/MRR: 0.080035/0.214600/0.153646; unique predictions 3.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 unseen_sentence/R1/seed 42

- Status: complete (exit 0); runtime 75.8s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split unseen_sentence --model R1 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\100_unseen_sentence_R1_s42.txt`.
- Validation MRR: 0.113903; best epoch 7. Test top-1/top-5/MRR: 0.080035/0.210202/0.151992; unique predictions 3.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 unseen_sentence/R2/seed 42

- Status: complete (exit 0); runtime 75.8s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split unseen_sentence --model R2 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\101_unseen_sentence_R2_s42.txt`.
- Validation MRR: 0.113826; best epoch 6. Test top-1/top-5/MRR: 0.080035/0.207564/0.151853; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 unseen_sentence/R3/seed 42

- Status: complete (exit 0); runtime 75.2s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split unseen_sentence --model R3 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\102_unseen_sentence_R3_s42.txt`.
- Validation MRR: 0.113987; best epoch 7. Test top-1/top-5/MRR: 0.080035/0.209323/0.150009; unique predictions 1.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 unseen_sentence/E3/seed 42

- Status: complete (exit 0); runtime 311.5s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split unseen_sentence --model E3 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\103_unseen_sentence_E3_s42.txt`.
- Validation MRR: 0.112944; best epoch 6. Test top-1/top-5/MRR: 0.080035/0.215479/0.153746; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 unseen_sentence/E5/seed 42

- Status: complete (exit 0); runtime 311.7s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split unseen_sentence --model E5 --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\104_unseen_sentence_E5_s42.txt`.
- Validation MRR: 0.113345; best epoch 7. Test top-1/top-5/MRR: 0.080035/0.217238/0.154776; unique predictions 2.
- Interpretation: final evaluation of the checkpoint selected by validation MRR; no test-based tuning.

### Phase 3 fold_01/ridge/seed 42

- Status: complete (exit 0); runtime 29.1s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_01 --model ridge --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\105_fold_01_ridge_s42.txt`.
- Validation MRR: 0.065344; best epoch None. Test top-1/top-5/MRR: 0.032942/0.092750/0.068338; unique predictions 268.
- Interpretation: alpha=1.0 was fixed before test evaluation; validation MRR was recorded but not used for selection. This pilot is superseded in the final table by the validation-selected ridge run.

### Phase 3 fold_02/ridge/seed 42

- Status: complete (exit 0); runtime 29.8s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_02 --model ridge --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\106_fold_02_ridge_s42.txt`.
- Validation MRR: 0.062664; best epoch None. Test top-1/top-5/MRR: 0.032518/0.094743/0.068999; unique predictions 300.
- Interpretation: alpha=1.0 was fixed before test evaluation; validation MRR was recorded but not used for selection. This pilot is superseded in the final table by the validation-selected ridge run.

### Phase 3 fold_03/ridge/seed 42

- Status: complete (exit 0); runtime 29.6s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_03 --model ridge --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\107_fold_03_ridge_s42.txt`.
- Validation MRR: 0.073904; best epoch None. Test top-1/top-5/MRR: 0.023179/0.071054/0.052944; unique predictions 311.
- Interpretation: alpha=1.0 was fixed before test evaluation; validation MRR was recorded but not used for selection. This pilot is superseded in the final table by the validation-selected ridge run.

### Phase 3 fold_04/ridge/seed 42

- Status: complete (exit 0); runtime 29.4s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_04 --model ridge --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\108_fold_04_ridge_s42.txt`.
- Validation MRR: 0.062059; best epoch None. Test top-1/top-5/MRR: 0.030281/0.091469/0.067090; unique predictions 338.
- Interpretation: alpha=1.0 was fixed before test evaluation; validation MRR was recorded but not used for selection. This pilot is superseded in the final table by the validation-selected ridge run.

### Phase 3 fold_05/ridge/seed 42

- Status: complete (exit 0); runtime 28.9s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_05 --model ridge --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\109_fold_05_ridge_s42.txt`.
- Validation MRR: 0.055643; best epoch None. Test top-1/top-5/MRR: 0.038048/0.105462/0.077836; unique predictions 302.
- Interpretation: alpha=1.0 was fixed before test evaluation; validation MRR was recorded but not used for selection. This pilot is superseded in the final table by the validation-selected ridge run.

### Phase 3 fold_06/ridge/seed 42

- Status: complete (exit 0); runtime 29.0s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split fold_06 --model ridge --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\110_fold_06_ridge_s42.txt`.
- Validation MRR: 0.065379; best epoch None. Test top-1/top-5/MRR: 0.029038/0.085158/0.065250; unique predictions 353.
- Interpretation: alpha=1.0 was fixed before test evaluation; validation MRR was recorded but not used for selection. This pilot is superseded in the final table by the validation-selected ridge run.

### Phase 3 unseen_sentence/ridge/seed 42

- Status: complete (exit 0); runtime 21.2s.
- Command: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv\Scripts\python.exe experiments_v2/phase3/train_cv_model.py --split unseen_sentence --model ridge --seed 42 --epochs 8`
- Launcher output: `experiments_v2\phase3\launcher_logs\111_unseen_sentence_ridge_s42.txt`.
- Validation MRR: 0.069422; best epoch None. Test top-1/top-5/MRR: 0.043975/0.124890/0.089206; unique predictions 128.
- Interpretation: alpha=1.0 was fixed before test evaluation; validation MRR was recorded but not used for selection. This pilot is superseded in the final table by the validation-selected ridge run.

### Phase 3 validation-selected ridge fold_01/seed 42

- Status: complete; alpha candidates [0.1, 1.0, 10.0]; selected alpha 10.0; validation MRR 0.065545.
- Test top-1/top-5/MRR: 0.032807/0.092615/0.068690; unique predictions 260; most-common share 0.395572.
- Config/metrics: `experiments_v2\phase3\ridge_validation_selected\fold_01\ridge\seed_42`; seed 42; git commit unavailable.
- Interpretation: alpha selected on validation MRR before final test evaluation.

### Phase 3 validation-selected ridge fold_02/seed 42

- Status: complete; alpha candidates [0.1, 1.0, 10.0]; selected alpha 10.0; validation MRR 0.063696.
- Test top-1/top-5/MRR: 0.031907/0.094988/0.069028; unique predictions 294; most-common share 0.371149.
- Config/metrics: `experiments_v2\phase3\ridge_validation_selected\fold_02\ridge\seed_42`; seed 42; git commit unavailable.
- Interpretation: alpha selected on validation MRR before final test evaluation.

### Phase 3 validation-selected ridge fold_03/seed 42

- Status: complete; alpha candidates [0.1, 1.0, 10.0]; selected alpha 10.0; validation MRR 0.075029.
- Test top-1/top-5/MRR: 0.024558/0.072848/0.054144; unique predictions 307; most-common share 0.309189.
- Config/metrics: `experiments_v2\phase3\ridge_validation_selected\fold_03\ridge\seed_42`; seed 42; git commit unavailable.
- Interpretation: alpha selected on validation MRR before final test evaluation.

### Phase 3 validation-selected ridge fold_04/seed 42

- Status: complete; alpha candidates [0.1, 1.0, 10.0]; selected alpha 10.0; validation MRR 0.062606.
- Test top-1/top-5/MRR: 0.030281/0.093140/0.067573; unique predictions 325; most-common share 0.308969.
- Config/metrics: `experiments_v2\phase3\ridge_validation_selected\fold_04\ridge\seed_42`; seed 42; git commit unavailable.
- Interpretation: alpha selected on validation MRR before final test evaluation.

### Phase 3 validation-selected ridge fold_05/seed 42

- Status: complete; alpha candidates [0.1, 1.0, 10.0]; selected alpha 10.0; validation MRR 0.056187.
- Test top-1/top-5/MRR: 0.038848/0.108204/0.079064; unique predictions 287; most-common share 0.384141.
- Config/metrics: `experiments_v2\phase3\ridge_validation_selected\fold_05\ridge\seed_42`; seed 42; git commit unavailable.
- Interpretation: alpha selected on validation MRR before final test evaluation.

### Phase 3 validation-selected ridge fold_06/seed 42

- Status: complete; alpha candidates [0.1, 1.0, 10.0]; selected alpha 10.0; validation MRR 0.066374.
- Test top-1/top-5/MRR: 0.028647/0.087603/0.065608; unique predictions 338; most-common share 0.302992.
- Config/metrics: `experiments_v2\phase3\ridge_validation_selected\fold_06\ridge\seed_42`; seed 42; git commit unavailable.
- Interpretation: alpha selected on validation MRR before final test evaluation.

### Phase 3 validation-selected ridge unseen_sentence/seed 42

- Status: complete; alpha candidates [0.1, 1.0, 10.0]; selected alpha 1.0; validation MRR 0.069422.
- Test top-1/top-5/MRR: 0.043975/0.124890/0.089206; unique predictions 128; most-common share 0.336851.
- Config/metrics: `experiments_v2\phase3\ridge_validation_selected\unseen_sentence\ridge\seed_42`; seed 42; git commit unavailable.
- Interpretation: alpha selected on validation MRR before final test evaluation.


## Additional controls, corrections, and engineering runs

| Run | Config / seed | Git commit | Key metrics / outcome | Interpretation |
|---|---|---|---|---|
| S3 shuffled-label held-out test | `experiments_v2/sanity/s3_shuffled_labels_test.py`; seed 42; six epochs; validation-MRR checkpoint | unavailable | Test top-1 .057896 vs majority .057896; top-5 .184420 vs .184552; MRR .125210 vs .125783; one output word, “the” | Shuffling only training labels reproduced the prior baseline on the original held-out YSL/YTL partition; test was not used for selection. JSON: `experiments_v2/sanity/results/S3_shuffled_labels_test.json`. |
| Ridge alpha-1 pilots | `train_cv_model.py --model ridge`; seed 42; six subject folds + unseen split | unavailable | Alpha 1 was fixed before test; later validation-selected alpha grid chose 10 in the six CV folds and 1 for unseen sentences | Retained as pilot results and excluded from the final ridge table; see `experiments_v2/phase3/ridge_validation_selected/`. |
| Ridge validation selection | `experiments_v2/phase3/tune_ridge_validation.py`; seed 42; alpha grid [.1, 1, 10] | unavailable | Alpha selected by validation MRR in each of seven splits; selected alpha 10 for folds 1–6 and 1 for unseen sentence | Final ridge results use validation-only regularization selection; test metrics computed after alpha was fixed. |
| E2 region vectorization equivalence | `verify_e2_vectorization.py`; seed 42; batch 512 | unavailable | Logit max abs diff 2.74e-6; gradient relative L2 diff 8.67e-6; forward speedup 1.96x | Vectorized implementation retained with numerically close outputs/gradients; dropout draw ordering differs by batch. Results in `experiments_v2/phase3/diagnostics/e2_vectorized_validation.json`. |
| Precision and checkpoint benchmarks | `benchmark_precision_modes.py`, `benchmark_checkpointing.py`, `benchmark_amp.py`; seed 42 | unavailable | FP16 speedup 1.09x; TF32 1.01x; BF16 0.71x; no-checkpoint 1.12x; finite losses/gradients | Kept FP32 without activation checkpointing for final runs; benchmark configs/results are under `experiments_v2/phase3/diagnostics/`. |
| Interrupted Phase 3 attempts | launcher; E2 fold_01 seed 44 was interrupted after epoch 3; R0 fold_01 seed 42 stopped before epoch 1 | unavailable | No final metrics from either interrupted attempt; both jobs later completed in the 111-job suite (E2 seed 44 from a fresh run) | Failed attempts are retained in launcher logs; final values come only from complete run JSONs. |
| Content-word metric correction | `recompute_content_word_metrics.py`; no model seed (post-hoc output correction) | unavailable | Recomputed content-only target metrics in 118 JSONs; stopword list SHA256 `f792529288b5cd5c4edd19834ebd25feb12a224299253527a76f35f2ec00c2d7` | Found literal `\n` separators in the first stopword file; corrected to 115 real lines. Predictions, checkpoints, and primary metrics were unchanged. |
| Legacy 40.34% search | Read-only text/config/code search in both workspace copies | unavailable | Found report/protocol prose references only; no producing code, config, saved predictions, or auditable split | Not reproduced and not classified as leakage; excluded from results. |
| Archived Phase 2.5 controls inspected | `experiments_v2/phase2_5_controls_extended/positive_controls.json`; seeds 42/43/44; read-only artifacts | unavailable | Metadata reports subject-ID probes, near-zero/unstable word-length and position regressions, and single-word ERP averages across channel-index groups | Output arrays/JSON/plot are preserved, but their runner source is absent; not used as primary reproducible evidence. |

