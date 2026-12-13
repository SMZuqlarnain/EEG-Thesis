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

Baseline Git commit: `5d9a399ee5d56b5d493d4f8d6dc50632a05ac221`. Stage 1 implementation and report commit: `a2fb7f721f7d07c26929edd9602fbeca05e8f04f`. YAC source pilot and final report update commit: `6cd0a16cc243a0795d2eaa50e7f84ed37999c277`. Earlier runs have `git_commit: null` because they predate Git initialization. Stage 1 uses Python 3.11.9 from `.research-venv311b\Scripts\python.exe`; the earlier 3.12.16 Codex runtime is unavailable. The single-fold checkpoint/prior reproducibility check matched top-1, top-5, and MRR to four decimals.

The YAC source pilot used OSF node-file ID `5dd7ee02fbde36000c8f5645` (download ID `6g23c`, 1,340,390,157 bytes; SHA-256 `0fbe472ed81fd80697c051e89d2af72ec12ebd2b4ec25f65ce47460aec26d8f5`). It returned Case 1 for YAC: all 3,269 cache rows match same-key source rawEEG, best offset k=0, 100% above-null match rate, and mean best-segment r=1.0000 under first-250-sample crop/end-zero-pad. Sampling rate, physical window, and the other 17 participants remain unverified. See `stage1/pilot/YAC/report.md`, `stage1/stage1_summary.md`, and `stage1/paper_decision.md`.

Reproduce the completed Stage 1 controls and source pilot from the project root with the exact interpreter:

```powershell
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage1\verify_reproducibility.py
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage1\run_controls.py --control C1
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage1\diagnose_c3_setup.py
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage1\run_c4.py
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage1\run_sentence_disjoint_controls.py --control C2
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage1\run_sentence_disjoint_controls.py --control C3b
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage1\run_sentence_disjoint_controls.py --control C3b_lastword
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage1\run_sentence_disjoint_controls.py --control C3
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage1\multiple_comparisons_and_offset_tests.py
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage1\plot_redesigned_controls.py
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage1\run_c5_first_word.py --feature-set summary_plus_10_windows
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage1\run_c5_first_word.py --feature-set summary_plus_every_10th
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage1\audit_sentence_level_permutations.py --permutations 200 --n-subjects 8
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage1\source_pilot_crossmatch.py --null-draws 1000
```

The source pilot script reads source/cache HDF5 inputs only and writes `stage1/pilot/YAC/config.json` and `metrics.json`. No additional source files were downloaded and no neural training was run. The corrected C5 null is near 50%; C3b remains a weak sentence-boundary effect. The study-wide word-identity result is conditional on whether the same YAC source-to-cache conversion applies to the other participants.

## Stage 2: timing, padding, cross-match, and official band fields

**Superseded by Stage 4:** the four-subject status below is historical. Stage 4 cross-matched all 18 subjects and verified 500 Hz / a 500 ms allocated axis; see the Stage 4 section at the end.

Stage 2 used `.research-venv311b\Scripts\python.exe`, Python 3.11.9 (patch 3.11.9), torch 2.5.1+cu121 with CUDA available, and h5py 3.11.0. It directly verified source-to-cache alignment for YAC, YSL, YTL, and YDR. The apparent sample rate is estimated near 1 kHz from FFD and source segment lengths; no source MAT records an explicit rate or time vector. The other 14 subjects remain unverified and conclusions that include them remain conditional. YMS was permanently dropped after a partial transfer; its file was moved to `data/source_pilot_incomplete/`, marked not analyzed in the manifest, and was not retried. No neural grid was run.

Reproduce the four-subject timing/cross-match and padding summary from the project root:

```powershell
& .\.research-venv311b\Scripts\python.exe -c "import sys, torch, h5py; print(sys.version); print(torch.__version__, torch.cuda.is_available(), h5py.__version__)"
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage2\audit_timing_padding.py --subjects YAC YSL YTL YDR --null-draws 1000
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage2\investigate_offset_ties.py
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage2\duration_only_baseline.py
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage2\inspect_band_fields.py
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage2\band_features_probe.py
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage2\summarize_stage2.py
```

These commands read source MAT and cached HDF5 files only, and write per-run configs and metrics under `reports_v2/stage2/`. The band probe is exploratory (four participants, one fixed sentence split); the matched-frequency eight-band pair test ran 200 full-pipeline label permutations per subject, and none had p<.05. See `stage2/timing_report.md`, `stage2/padding_audit.md`, `stage2/crossmatch_all.md`, `stage2/band_features_probe.md`, `stage2/band_features_plan.md`, and `stage2/download_manifest.md`. Stage 2 analysis/code/report commit: `291a124` (`Complete four-subject Stage 2 alignment and padding audits`). Prior experiment JSONs retain their original commit metadata.

## Stage 3: sampling-rate audit and matched-frequency pairwise test

**Superseded by Stage 4:** Stage 3 had four verified subjects and unresolved sampling rate at that point. Stage 4 verified all 18 source/cache alignments and the 500 Hz sampling rate; the Stage 3 performance values remain historical and unchanged.

Stage 3 used `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv311b\Scripts\python.exe`, Python **3.11.9** (patch version confirmed), torch `2.5.1+cu121` with CUDA available, h5py `3.11.0`, and NumPy `1.26.4`. No source or external files were downloaded. The sampling rate remains unresolved; do not interpret cache DFT intervals as physiological bands.

Reproduce from the project root (PowerShell):

```powershell
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage3\resolve_sampling_rate.py
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage3\prepare_pairwise_design.py
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage3\run_pairwise.py
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage3\summarize_pairwise.py
```

`prepare_pairwise_design.py` writes the candidate and pair inventory, split plan, permutation scheme and pre-fit power calculation to `reports_v2/stage3/pairwise_design.md`/`.json`. The complete analysis run saves `pairwise_config.json` and `pairwise_metrics.json`; the deterministic participant summaries are in `pairwise_summary.json`. The 200 permutations use permuted train and validation labels for alpha selection and fitting, with untouched test labels used only for scoring. One interrupted experimental implementation reached pair fits but failed during aggregation; the completed repeat used the final linear-ridge implementation and saved all 243 pair-fold results and controls. No neural model or E1 check was run because L-only was numerically higher than EEG.

The complete fixed-seed pairwise pass was duplicated after a post-fit aggregation error; no interim test scores were inspected or used to alter settings, but this is a deviation from literal single-use test reporting. Held-out participant z-scoring used their unlabeled candidate-word epoch distribution (transductive) because subject-disjoint folds contain no per-test-subject training epochs; it is not strict own-training-EEG-only scaling. These limitations are recorded in `stage3/experiment_log.md` and the paper-evidence reports.

Stage 3 reports: `stage3/sampling_rate_resolution.md`, `stage3/pairwise_design.md`, `stage3/remaining_subjects_manifest.md`, `stage3/paper_tables.md`, `stage3/claims_final.md`, `stage3/stage3_summary.md`, and `stage3/experiment_log.md`. All-18 Stage 3 pairwise outcomes and all-cohort historical retrieval results are conditional on consistent cache construction for the 14 unverified subjects. YMS is permanently dropped and not analyzed. Stage 3 code/report source commit: `6e4209c8461274bae8cdf06d958bd2dc4513b7a2` (`Complete Stage 3 alignment and pairwise audit`); the final README/config hash-recording commit follows.

## Stage 4 all-subject verification and band pairwise test

Stage 4 used Python 3.11.9 from `.research-venv311b\Scripts\python.exe`. Authoritative documentation and in-file evidence verify 500 Hz and a 500 ms allocated 250-sample axis. All 18 source/cache alignments are Case 1. Primary all-eight official band features were 50.137% BA (null 50.048%, p=.398, MDE=.731 pp), below L-only 50.809%. Stage 4's cache feature result (50.969%) did not exceed L-only; no neural run was warranted. Full reports, configs and hashes are in `stage4/`.

Reproduction commands from the project root (PowerShell; data files must already be available):

```powershell
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\crossmatch_subject.py YAG --null-draws 1000 --seed 20261213
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\crossmatch_subject.py YAK --null-draws 1000 --seed 20261213
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\crossmatch_subject.py YDG --null-draws 1000 --seed 20261213
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\crossmatch_subject.py YFR --null-draws 1000 --seed 20261213
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\crossmatch_subject.py YFS --null-draws 1000 --seed 20261213
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\crossmatch_subject.py YHS --null-draws 1000 --seed 20261213
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\crossmatch_subject.py YIS --null-draws 1000 --seed 20261213
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\crossmatch_subject.py YLS --null-draws 1000 --seed 20261213
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\crossmatch_subject.py YMD --null-draws 1000 --seed 20261213
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\crossmatch_subject.py YMS --null-draws 1000 --seed 20261213
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\crossmatch_subject.py YRH --null-draws 1000 --seed 20261213
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\crossmatch_subject.py YRK --null-draws 1000 --seed 20261213
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\crossmatch_subject.py YRP --null-draws 1000 --seed 20261213
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\crossmatch_subject.py YSD --null-draws 1000 --seed 20261213
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\summarize_crossmatches.py
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\freeze_band_design.py
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\run_band_pairwise.py --pilot-attempt1
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\run_band_pairwise.py --pilot
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\run_band_pairwise.py --full
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\derive_pairwise_summaries.py
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\write_results_report.py
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage4\finalize_stage4_docs.py
```

The first pilot command intentionally reproduces the logged overbroad scope attempt and should be used only to reproduce that failure; the corrected `--pilot` is the prespecified 3-subject/10-permutation check. The single full run has already completed; do not repeat it merely to regenerate reports. The authorized download inventory, OSF IDs, sizes, checksums, pre-download free space, interruptions/resumes, and sequential transfer history are in `stage4/download_manifest.md`. The exact `curl.exe --fail --location -C - --retry 5 --retry-delay 10` transfer procedure is recorded there; Stage 4 downloaded only the 14 allowed subject files. Earlier runs retain `git_commit: null`; Stage 4 commit hash is recorded below.

The authorized sequential download command form was `curl.exe --fail --location -C - --retry 5 --retry-delay 10 https://osf.io/<download-id>/download/ --output data/source_pilot/results<subject>_NR.mat`. The permitted download IDs and byte sizes are in `stage4/download_manifest.md`; no other files were requested. Example PowerShell loop (run only when deliberately reconstructing this authorized download step):

```powershell
$files = @(
  @{Subject='YAG'; Id='vn74p'}, @{Subject='YAK'; Id='8r94t'},
  @{Subject='YDG'; Id='g7cnq'}, @{Subject='YFR'; Id='4yfb9'},
  @{Subject='YFS'; Id='zwqjc'}, @{Subject='YHS'; Id='kypmc'},
  @{Subject='YIS'; Id='m85z9'}, @{Subject='YLS'; Id='p9nme'},
  @{Subject='YMD'; Id='3zk8s'}, @{Subject='YMS'; Id='wczfg'},
  @{Subject='YRH'; Id='25edz'}, @{Subject='YRK'; Id='mjbhw'},
  @{Subject='YRP'; Id='dhjnk'}, @{Subject='YSD'; Id='rjhze'}
)
foreach ($f in $files) {
  curl.exe --fail --location -C - --retry 5 --retry-delay 10 `
    "https://osf.io/$($f.Id)/download/" `
    --output "data/source_pilot/results$($f.Subject)_NR.mat"
}
```

Stage 4 deliverables: `stage4/sampling_rate_final.md`, `stage4/crossmatch_all.md`, `stage4/band_pairwise_design.md`, `stage4/band_pairwise_results.md`, `stage4/stage4_summary.md`, `stage4/paper_tables.md`, `stage4/claims_final.md`, `stage4/paper_outline.md`, and `stage4/experiment_log.md`.

Stage 4 analysis/report commit: 25470820f078ac06eadf484a62964601566d3de8 (Complete Stage 4 alignment and band audit). The final README hash-recording commit follows.
