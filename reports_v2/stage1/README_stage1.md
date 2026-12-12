# Stage 1

Baseline code/report commit: `5d9a399ee5d56b5d493d4f8d6dc50632a05ac221`. Stage 1 follow-up files are committed separately; their commit hash is recorded in `reports_v2/README_v2.md`. Earlier runs have `git_commit: null` because they predate Git initialization.

## Environment and reproducibility

The supplied `.research-venv311\Scripts\python.exe` is Python 3.11.9. Earlier v2 work recorded Python 3.12.16 from a Codex-bundled runtime that no longer exists. The fold 01 E1 checkpoint and training-frequency prior were reevaluated with the supplied interpreter; top-1, top-5, and MRR match the saved values to four decimals. The venv's `pip freeze` is saved at `reports_v2/requirements.txt`. This single-fold check does not guarantee bitwise identity across versions for every run. See `reproducibility_check/metrics.json`.

## Current gate status

C1 passed. C2 remains weak for word length within subjects; C3b shows sentence-boundary decodability numerically peaking at k=0. The apparent C3 k=−1 result is not significant after Holm correction (p_adj=.231), and paired C3b first-word comparisons do not identify an offset. C5 Gaussian noise and temporal shuffling reached chance. The earlier 53.2% row-label shuffle was invalid because real validation labels chose alpha and real test labels scored it. The corrected 200-permutation sentence-level null averaged 50.12%/50.15%; matched real first-word BA was 56.40%/55.30% on eight subjects. This is weak sentence-boundary evidence, not verified word-level alignment. The source pilot was not run because `data/source_pilot/` was empty.

Exact commands from the project root:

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

The source pilot was not run because `data/source_pilot/` was empty. The C5 permutation audit uses a fixed-seed subset of eight subjects: the 18-subject benchmark projected above the 30-minute GPU run limit. The first C2 run stalled and was interrupted; the successful rerun used one BLAS thread. See `experiment_log.md` for failures and superseded outputs.

## Stage 1 files

- [Controls results and gate outcome](controls_results.md)
- [Multiplicity-adjusted p-values](adjusted_pvalues.md)
- [C3 setup diagnosis](c3_setup_diagnosis.md)
- [Provenance report](provenance_report.md)
- [HDF5 inventory](hdf5_inventory.md)
- [Rebuild plan](rebuild_plan.md)
- [Pending source pilot report](pilot_report.md)
- [Consolidated Stage 1 summary](stage1_summary.md)
- [Paper decision](paper_decision.md)
- [C5 permutation audit](C5_permutation_audit/audit.md)
- [Experiment log](experiment_log.md)
- [Code bundle map](code_bundle/CODE_MAP.md)
