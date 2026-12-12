# Stage 1

Baseline code/report commit: `5d9a399ee5d56b5d493d4f8d6dc50632a05ac221`. Stage 1 follow-up implementation and reports: `a2fb7f721f7d07c26929edd9602fbeca05e8f04f`. Earlier runs have `git_commit: null` because they predate Git initialization.

## Environment and reproducibility

The active interpreter is `.research-venv311b\Scripts\python.exe` (Python 3.11.9, patch version 3.11.9). The prior `.research-venv311` venv referenced a moved Windows Store Python and no longer launches. Earlier v2 work recorded Python 3.12.16 from a Codex-bundled runtime that no longer exists. The fold 01 E1 checkpoint and training-frequency prior were reevaluated with the supplied interpreter; top-1, top-5, and MRR match the saved values to four decimals. The venv's `pip freeze` is saved at `reports_v2/requirements.txt`. This single-fold check does not guarantee bitwise identity across versions for every run. See `reproducibility_check/metrics.json`.

## Current gate status

C1 passed. C2 remains weak for word length within subjects; C3b shows sentence-boundary decodability numerically peaking at k=0. The apparent C3 k=−1 result is not significant after Holm correction (p_adj=.231), and paired C3b first-word comparisons do not identify an offset. C5 Gaussian noise and temporal shuffling reached chance. The earlier 53.2% row-label shuffle was invalid because real validation labels chose alpha and real test labels scored it. The corrected 200-permutation sentence-level null averaged 50.12%/50.15%; matched real first-word BA was 56.40%/55.30% on eight subjects. This remains weak sentence-boundary evidence. The YAC source pilot returned Case 1: 3,269/3,269 cached rows match same-key source rawEEG, all best at k=0, 100% above-null match rate, and mean best-segment r=1.0000. Sampling rate and physical window remain unverified, and other participants were not cross-matched.

Exact commands from the project root:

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

The YAC source pilot returned Case 1 for YAC: 3,269 same-key EEG matches, best offset k=0, 100% above-null match rate, and first-250 crop/end-zero-pad mean correlation 1.0000. Physical sample rate/window and the other 17 participants remain unverified. The C5 permutation audit uses a fixed-seed subset of eight subjects: the 18-subject benchmark projected above the 30-minute GPU run limit. The first C2 run stalled and was interrupted; the successful rerun used one BLAS thread. See `experiment_log.md` for failures and superseded outputs.

## Stage 1 files

- [Controls results and gate outcome](controls_results.md)
- [Multiplicity-adjusted p-values](adjusted_pvalues.md)
- [C3 setup diagnosis](c3_setup_diagnosis.md)
- [Provenance report](provenance_report.md)
- [HDF5 inventory](hdf5_inventory.md)
- [Rebuild plan](rebuild_plan.md)
- [YAC source pilot report](pilot/YAC/report.md)
- [Source pilot summary](pilot_report.md)
- [Rebuild plan update](rebuild_plan_update.md)
- [Consolidated Stage 1 summary](stage1_summary.md)
- [Paper decision](paper_decision.md)
- [C5 permutation audit](C5_permutation_audit/audit.md)
- [Experiment log](experiment_log.md)
- [Code bundle map](code_bundle/CODE_MAP.md)


## YAC source pilot

Exact command from the project root:

```powershell
& .\.research-venv311b\Scripts\python.exe experiments_v2\stage1\source_pilot_crossmatch.py --null-draws 1000
```

The OSF source file is YAC NR, node-file ID `5dd7ee02fbde36000c8f5645`, download ID `6g23c`, size 1,340,390,157 bytes, SHA-256 `0fbe472ed81fd80697c051e89d2af72ec12ebd2b4ec25f65ce47460aec26d8f5`. YAC returned Case 1: 3,269/3,269 same-key matches, all best at k=0, 100% match rate above random-segment null, and first-250 crop/end-zero-pad mean correlation 1.0000. Physical sample rate/window and the other 17 participants remain unverified. See `pilot/YAC/report.md`; the source MAT file is excluded from Git.


The original Stage 1 implementation commit is `a2fb7f721f7d07c26929edd9602fbeca05e8f04f`; the current YAC pilot/report updates will be committed separately and recorded here after commit. Earlier runs have `git_commit: null`.
