# ZuCo 2.0 EEG retrieval v2 reproduction

This folder describes the verified v2 negative-results evaluation. The analysis scripts and all run configs/metrics live under `experiments_v2/`. The workspace was not a Git checkout, so no commit hash exists; individual JSON configs have `git_commit: null`.

## Inputs and environment

- Python 3.12.16
- PyTorch 2.5.1+cu121 (CUDA 12.1 runtime; the recorded run used an RTX 4060 Laptop GPU)
- NumPy 1.26.4; h5py 3.11.0
- `data/zuco_eeg_dataset.h5` (79,509 epochs), `data/cache/` generated from it, and the 300-d fastText `.vec` file.
- The vector file can be supplied through `EEG_VEC`; the code also checks `data/wiki-news-300d-1M.vec` and the project parent directory.

On PowerShell from the project root:

```powershell
py -3.12 -m venv .research-venv
.\.research-venv\Scripts\Activate.ps1
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r reports_v2\requirements.txt
$env:EEG_VEC = (Resolve-Path ..\Bisma_Research_Copy\wiki-news-300d-1M.vec).Path
```

Adjust `EEG_VEC` if the file is elsewhere. The HDF5 is expected at `data/zuco_eeg_dataset.h5` (the path constant is in `models/paths.py`). To build the float16 cache if it does not exist:

```powershell
python -c "from models.data import ensure_eeg_cache; ensure_eeg_cache()"
```

## Reproduction order

Run these commands from a clean copy with input data in place. The fold preparer and run scripts refuse to overwrite existing outputs; keep previous runs and start a fresh project copy for a complete rerun.

```powershell
python experiments_v2\sanity\s1_overfit_tiny.py
python experiments_v2\sanity\s2_alignment_audit.py
python experiments_v2\sanity\s3_shuffled_labels.py
python experiments_v2\sanity\s3_shuffled_labels_test.py
python experiments_v2\sanity\s4_simple_baselines.py
python experiments_v2\sanity\s5_within_subject.py
python experiments_v2\sanity\s6_logit_variability.py
python experiments_v2\phase2\run_suite.py
python experiments_v2\phase3\prepare_folds.py
python experiments_v2\phase3\run_phase3_suite.py
python experiments_v2\phase3\tune_ridge_validation.py
python experiments_v2\phase4\recompute_content_word_metrics.py
python experiments_v2\phase4\analyze_results.py
python experiments_v2\phase4\write_reports_v2.py
```

`run_phase3_suite.py` runs the 111 planned jobs: all eight neural models in six folds with seed 42, seeds 43/44 on folds 1–3, all eight models on the sentence holdout with seed 42, and fixed-alpha ridge pilots. `tune_ridge_validation.py` then writes the final ridge results to `experiments_v2/phase3/ridge_validation_selected/`; these are selected from alpha [0.1, 1, 10] by validation MRR and are the ridge results used in the final report. `recompute_content_word_metrics.py` applies the saved 115-word stopword list to saved test predictions without changing model outputs. `analyze_results.py` writes the JSON summary and four SVG figures; `write_reports_v2.py` renders the Markdown reports from that summary.

The final run used 8 epochs, batch size 256, learning rate 3e-4, weight decay .01, two warmup epochs, clip norm 1.0, seed 42 in all folds and seeds 43/44 in the first three folds. The unseen-sentence split has one seed. Alpha for ridge is selected separately on validation data for each split. Checkpoints and test outputs are retained per run.

## Files

- `sanity_summary.md`, `phase2_status.md`, `phase3_status.md`, `phase4_status.md`
- `experiment_log.md`, `final_results.md`, `claims_vs_evidence.md`
- `figures/`: per-subject performance, unique predictions, frequency trend, and Phase 2 curves
- `requirements.txt`: pinned runtime dependencies
- `sampling_rate_audit.md`: verified and unverified timing metadata
- `experiments_v2/phase2_5_controls_extended/`: archived supplementary outputs; original runner source is missing, so these are not reproduced by the commands above

## Reproducibility limits

The HDF5 and cache do not contain sample-rate/epoch-window provenance or independent fixation event times. The official paper reports original acquisition at 500 Hz, but that does not establish the effective rate of this 250-sample cache. The reports therefore retain normalized DFT interval labels. The six main folds reuse sentence IDs across participants; only the separate 70-sentence split is sentence-disjoint. No Git commit hash is available for this workspace.
