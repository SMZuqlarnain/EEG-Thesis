# ZuCo 2.0 EEG retrieval v2 reproduction

This folder describes the verified v2 negative-results evaluation. The analysis scripts and all run configs/metrics live under `experiments_v2/`. The v2 experiments predate Git initialization and their JSON configs retain `git_commit: null`. The code/reports baseline was committed as `5d9a399ee5d56b5d493d4f8d6dc50632a05ac221`.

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

The HDF5 and cache do not contain sample-rate/epoch-window provenance or independent fixation event times. The official paper reports original acquisition at 500 Hz, but that does not establish the effective rate of this 250-sample cache. The reports therefore retain normalized DFT interval labels. The six main folds reuse sentence IDs across participants; only the separate 70-sentence split is sentence-disjoint. The code/reports baseline commit is `5d9a399ee5d56b5d493d4f8d6dc50632a05ac221`; earlier v2 experiment runs retain `git_commit: null`.
## Stage 1 entry

Baseline Git commit: `5d9a399ee5d56b5d493d4f8d6dc50632a05ac221`. Stage 1 implementation and report commit: `a2fb7f721f7d07c26929edd9602fbeca05e8f04f`. Earlier runs have `git_commit: null` because they predate Git initialization. Stage 1 uses Python 3.11.9 from `.research-venv311`; the recorded original runtime was Python 3.12.16. The fold 01 checkpoint and training-frequency-prior comparison matched top-1, top-5, and MRR to four decimals. See `stage1/README_stage1.md` and `stage1/reproducibility_check/metrics.json`.

Reproduce the completed Stage 1 controls from the project root:

```powershell
& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\verify_reproducibility.py
& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\run_controls.py --control C1
& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\diagnose_c3_setup.py
& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\run_c4.py
& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\run_sentence_disjoint_controls.py --control C2
& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\run_sentence_disjoint_controls.py --control C3b
& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\run_sentence_disjoint_controls.py --control C3b_lastword
& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\run_sentence_disjoint_controls.py --control C3
& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\multiple_comparisons_and_offset_tests.py
& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\plot_redesigned_controls.py
& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\run_c5_first_word.py --feature-set summary_plus_10_windows
& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\run_c5_first_word.py --feature-set summary_plus_every_10th
& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\audit_sentence_level_permutations.py --permutations 200 --n-subjects 8
```

The apparent C3 k=−1 relative-position result is not significant after Holm correction (p_adj=.231); paired C3b first-word comparisons do not identify an offset. C3b first/last-word curves peak numerically at k=0. C5 Gaussian noise and temporal shuffling reached chance. The earlier 53.2% training-row-only label permutation was invalid; the corrected full-pipeline sentence-level null averaged 50.12%/50.15%, while matched first-word real scores were 56.40%/55.30% on eight subjects. The evidence supports a weak sentence-boundary effect but does not verify word-level fixation alignment. `data/source_pilot/` was empty, so the source pilot was not run. Read `stage1/controls_results.md`, `stage1/adjusted_pvalues.md`, and `stage1/C5_permutation_audit/audit.md` for results and decision details.

The source pilot scaffold is not run. After a single source MAT file is placed in `data/source_pilot/` and the user confirms readiness, its guarded inventory command is `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\source_pilot.py --subject <SUBJECT_ID> --user-confirmed`. The schema-specific join must be verified before computing counts or epoch matches. No data is downloaded.

The corrected C5 sentence-level permutation audit is run with `audit_sentence_level_permutations.py --permutations 200 --n-subjects 8`. Every null replicate assigns one pseudo-boundary word per sentence and uses those permuted labels for training, validation-based alpha selection, and test scoring. Eight subjects were used because the all-18 benchmark extrapolated to about 49 GPU minutes, above the prior 30-minute run limit. The prior training-row-only permutation result is invalid for null inference; see `stage1/C5_permutation_audit/audit.md`.

The first C2 attempt stalled and was interrupted; its successful rerun and all other runs, including corrected/superseded C4 attempts, are recorded in `stage1/experiment_log.md`. Python 3.11.9 replaces the unavailable original Python 3.12.16 runtime; the cross-version check is limited to the single fold 01 checkpoint and prior noted above.
