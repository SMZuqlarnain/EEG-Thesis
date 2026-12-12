# Stage 1 experiment log

## Step 0 — housekeeping

- Status: completed 2026-12-11.
- Action: initialized Git, added `.gitignore`, and committed the current code/reports as `5d9a399ee5d56b5d493d4f8d6dc50632a05ac221` (`Baseline current EEG thesis code and reports`).
- Exclusions: `data/`, cache directories, checkpoint directories/files, `.research-venv/`, Python bytecode, NumPy archives, and run-log directories.
- Earlier runs remain honestly identified by `git_commit: null`.
- Code bundle created at `reports_v2/stage1/code_bundle/` with `CODE_MAP.md`.

## Step 0 status (5 lines)

- Git initialization and baseline commit completed.
- Commit hash: `5d9a399ee5d56b5d493d4f8d6dc50632a05ac221`.
- Code bundle contains the model, losses/training, metrics/evaluation, data, and split sources.
- No training or tests ran.
- Next: provenance search and HDF5 inventory; no blocker.
## Step 1 — provenance search and HDF5 inventory

- Status: completed from saved prior read-only metadata and workspace search on 2026-12-11.
- Search result: no converter for the cached `data/zuco_eeg_dataset.h5` found. The only source writer candidate is the later verified-band exporter in the read-only research copy, which requires a different continuous/event-aligned HDF5 format.
- HDF5 inventory: 5 datasets, no groups, no root or dataset attributes; 79,509 × 105 × 250 EEG rows, 18 subject blocks, and no timing or fixation event table. See `hdf5_inventory.md`.
- Internal audit (previous S2 result): 0 duplicate subject/sentence/word keys; 0 sentence groups with non-increasing word IDs. Original EEG-to-fixation alignment is unverified.
- No source data downloaded. Exact per-subject OSF filenames and sizes are not available in local docs.

### Initial Step 2 environment blocker (resolved on 2026-12-11)

At that point C1/C3 had not run. The original project venv launcher failed because its configured base interpreter path under `C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime...` is unavailable. `py -3.12` also failed because its WindowsApps alias could not start. No other Python interpreter, h5dump, or local HDF5 Node package was found. Therefore no new model results or claims were produced. Restore a usable Python 3.12 environment with the repository dependencies before attempting C1; stop before C2/C4/C5 and before report updates until C1/C3 results are available.

## Step 2 — diagnostic start blocked (no C1/C3 result)

- Status: blocked before C1 on 2026-12-11; no diagnostic model was fit and no test participants were accessed.
- Failed command: `@' import h5py ... '@ | .\\.research-venv\\Scripts\\python.exe -`; the venv reports that its configured Python executable under the Codex WindowsApps runtime does not exist.
- Failed command: `py -3.12 -c "import sys, h5py; print(sys.executable); print(h5py.__version__)"`; the WindowsApps `py.exe` alias could not start.
- Environment discovery found no usable `h5dump`, and Node package checks found no local `h5wasm`/`hdf5` module; no new Stage 1 controls script can be validated or run here.
- Next: user action needed to restore or identify a working Python 3.12 interpreter and required dependencies; after that, resume with C1, then C3, and stop for the alignment gate before C2/C4/C5.

## Environment verification and reproducibility check

- Supplied interpreter: `.research-venv311\Scripts\python.exe` (Python 3.11.9); torch 2.5.1+cu121 with CUDA available; numpy 1.26.4, h5py 3.11.0, scikit-learn 1.9.1, scipy 1.17.1, matplotlib 3.11.2, pandas 3.0.6.
- HDF5 check passed: `data/zuco_eeg_dataset.h5` opened read-only; keys are `eeg`, `sentence_id`, `subject`, `word`, `word_id`; EEG shape `(79509, 105, 250)`.
- Reproducibility check: fold 01, E1, seed 42; loaded `best_validation_mrr.pt` (epoch 6, selected on validation only), evaluated once on its existing held-out test rows, and recomputed the training-frequency prior from fold training labels.
- E1 saved/recomputed: top-1 `0.0601/0.0601`; top-5 `0.1557/0.1557`; MRR `0.1134/0.1134`.
- Prior saved/recomputed: top-1 `0.0601/0.0601`; top-5 `0.1557/0.1557`; MRR `0.1148/0.1148`; majority class index 555. All comparisons match at four decimals.
- The first extraction attempt failed after E1 inference because the script used a helper that has no MRR field for the prior. The script was corrected to use the Phase 3 ranked-prior metric function; the successful verification is saved under `reports_v2/stage1/reproducibility_check/`.
- Limitation: original reports recorded Python 3.12.16; Stage 1 now uses 3.11.9. The requested cross-version check matches for this checkpoint/fold, but that does not guarantee bitwise identity for all experiments.

## C1 — subject identity

- Command: `& .\\.research-venv311\\Scripts\\python.exe experiments_v2\\stage1\\run_controls.py --control C1`
- Status: completed 2026-12-11 on CUDA; train participants only; 80/20 random trial split within each of 14 training subjects; 1,000 trial-bootstrap replicates.
- Summary feature set (105 channels × six summaries): held-out top-1/accuracy 0.7125 (95% CI 0.7049–0.7207), top-5 0.8738, MRR 0.7866; 14-class chance 0.0714. Gate threshold predeclared in config as accuracy ≥0.50 and CI lower bound > chance; passed.
- Summary plus every 10th time sample: accuracy 0.7759 (95% CI 0.7685–0.7835), top-5 0.9051, MRR 0.8358.
- Outputs: `reports_v2/stage1/C1/config.json` and `metrics.json`. Next: C3 alignment sweep; no failure.

## C3 — cross-subject alignment sweep

- Command: `& .\\.research-venv311\\Scripts\\python.exe experiments_v2\\stage1\\run_controls.py --control C3`
- Status: completed 2026-12-11 on CUDA; offsets −2, −1, 0, +1, +2; exact word_id pairing within subject and sentence; 1,000 trial-bootstrap replicates; alpha chosen on validation k=0 only and held fixed across offsets.
- Test word-length R² was below the training-mean baseline at every offset for both feature sets. Highest (least negative) R² occurred at k=−1 for summary features (−0.0305, 95% CI −0.0456 to −0.0181; baseline −0.0061) and k=0 for summary+every-10th (−0.1278, CI −0.1794 to −0.0934; baseline −0.0140).
- Test relative-position R² was below baseline at every offset; highest occurred at k=−2 for both summary (−0.0487, CI −0.0986 to −0.0167; baseline −0.0034) and summary+every-10th (−0.2121, CI −0.2676 to −0.1709; baseline −0.0034). The nonzero maxima disagree across targets/features and all are below baseline, so they do not establish an offset or detectable signal.
- Gate: stop before C2/C4/C5 and wait for user decision because some C3 maxima are at k≠0. Full validation/test table and intervals are in `C3/metrics.json`; plot is `C3/alignment_sweep.png`.

## User-requested environment and reproducibility check (2026-12-11)

- Exact interpreter for every Python command below: `.research-venv311\Scripts\python.exe`, Python 3.11.9. The supplied venv opens the HDF5; package versions and CUDA are recorded in `reproducibility_check/metrics.json`.
- E1 fold 01, seed 42 was loaded from the saved validation-selected checkpoint and evaluated on its existing test rows. Top-1/top-5/MRR matched saved metrics to four decimals. The training-frequency prior was recomputed and also matched at four decimals. Full values: `reproducibility_check/metrics.json`.
- `reports_v2/requirements.txt` was regenerated with `pip freeze` from this interpreter. Earlier runs remain `git_commit: null`; the code/report baseline commit remains `5d9a399ee5d56b5d493d4f8d6dc50632a05ac221`.

## C3 setup diagnosis

- Command: `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\diagnose_c3_setup.py`.
- Status: completed; output `c3_diagnosis/metrics.json`. Per-trial demeaning makes the channel-mean feature nearly zero but not exactly constant after float16 storage and normalize/clip. Old alpha=100 was the edge of the original grid for all combinations; all four extended validation-only searches selected alpha=1e6, also the grid edge. Strong regularization brought word-length validation R² to approximately the training-mean baseline.
- Feature variance comparison and all subject-level values are saved in JSON; interpretation is in `c3_setup_diagnosis.md`.

## C4 — ERP same-word and null controls

- Command: `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\run_c4.py`.
- The first output in `C4/` had a denominator bug in a descriptive p-value and was superseded. A first correction in `C4_corrected/` still had a mislabeled count field. Both are retained for audit and must not be used as results.
- The final corrected output is `C4_final/metrics.json` with 1,000 within-subject word-label permutations, 1,000 circular time-shift permutations, 153 subject pairs, and Holm correction across five stored-order channel groups. Same-word correlations did not beat label-permuted nulls after correction; all five beat the time-shift null. Different-word correlations were close to same-word correlations. `controls_results.md` contains the summary and plot path.

## Redesigned C2 — within-subject, sentence-disjoint

- First command attempt: `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\run_sentence_disjoint_controls.py --control C2`. It produced no metrics and was manually interrupted after the initial CPU/solver setup stalled without useful progress; this incomplete attempt is logged as a failed run and did not access test labels for model selection.
- Successful command: same command after setting BLAS thread limit to one and reducing LSQR tolerance/iteration cap. Status: completed for all 18 subjects, with 244/52/53 globally disjoint train/validation/test sentences. Runtime 465.1 seconds. Output `C2_sentence_disjoint/config.json` and `metrics.json`.
- All continuous word-length/relative-position subject-level intervals include no clear improvement over each participant's training-mean baseline. Binned word-length accuracy is below the training-majority baseline for all three feature sets. Cross-subject comparison is included; its held-out participant count is two.

## Redesigned C3b — first-word target

- Command: `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\run_sentence_disjoint_controls.py --control C3b`.
- Status: completed for all 18 subjects; runtime 174.8 seconds. Alpha was selected separately by offset on validation sentences only. Output `C3b_sentence_disjoint/config.json` and `metrics.json`.
- 10-window and every-10th features show above-chance balanced accuracy peaking at k=0; summary-only is near chance. Positive target classes do not exist for k=+1/+2 by sentence-boundary construction, so those offsets are marked not estimable.

## Redesigned C3 — word length and relative-position sweep

- Command: `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\run_sentence_disjoint_controls.py --control C3`.
- Status: completed for all 18 subjects; runtime 367.0 seconds. Alpha is selected on validation sentences at k=0 and held fixed over offsets. Output `C3_sentence_disjoint/config.json` and `metrics.json`; figure is `C3_sentence_disjoint/alignment_sweep_subject_ci.png`.
- Word-length decoding has no statistically clear above-baseline result. Relative position with summary+every-10th features has an apparent k=−1 result: mean ΔR² +0.0057, subject-bootstrap CI [+0.0014,+0.0114], sign-flip p=.0077; k=0 ΔR² −0.0029, CI [−0.0378,+0.0189]. Because this nonzero-offset result triggers the user's stop rule, C5 was not run. C3b's aligned onset result makes the overall evidence mixed rather than an all-target failure.

## Reporting and plotting

- Command: `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\plot_redesigned_controls.py`.
- Status: completed using saved metrics only; no model was fit and no new test evaluation was performed. Config/metrics are `plotting_config.json` and `plotting_metrics.json`.
- Current summary and gate: `controls_results.md`. C5 remains paused pending the user's decision on the apparent k=−1 relative-position effect.

## Step 4 status — report updates (5 lines)

- Added the original C3 setup diagnosis, C1-C4 results, C5 status, and redesigned decision-rule outcome to `controls_results.md`.
- Added the source-data rebuild requirements and the unresolved file-size/timing limitations to `rebuild_plan.md`.
- Updated `README_stage1.md`, `reports_v2/README_v2.md`, `claims_vs_evidence.md`, and `final_results.md`; prior numerical results were not edited.
- The headline neural retrieval claim is now explicitly conditional on unverified cache provenance/alignment; the apparent k=−1 effect and aligned C3b onset response are both stated.
- At this report-update point, C5 was paused on the original nonzero-offset gate. The user's later steering reclassified k=−1 as exploratory and authorized C5 on C3b first-word only; see the follow-up section below. No source data download occurred.

## User decision and follow-up (2026-12-11)

- User classified k=−1 as exploratory due to 30 unadjusted C3 tests, overlapping/autocorrelated epochs, and similar targets; subsequent analyses proceeded without treating it as an offset.

### Holm correction and paired C3b offset tests

- Command: `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\multiple_comparisons_and_offset_tests.py`.
- Final analysis output: `multiple_comparison_adjustments_final/config.json` and `metrics.json`; C3 family has 30 tests; C3b family has 30 tests after adding the optional last-word task (18 estimable chance tests and 12 paired offset tests).
- C3 k=−1 relative-position raw p=.00770, Holm p=.23098. No C3 test survives Holm.
- C3b first-word paired k=0 vs. −1/−2 bootstrap comparisons (100,000 subject resamples) have no adjusted significant differences. Last-word k=0 is higher than +1/+2 in selected feature sets; details are in `adjusted_pvalues.md`.
- The earlier `multiple_comparison_adjustments/` output was an interim first-word-only family and is superseded by `_final/`.

### Optional C3b last-word task

- Command: `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\run_sentence_disjoint_controls.py --control C3b_lastword`.
- Metrics were written successfully for all 18 subjects (runtime 185.3 seconds), but the process exited with a `KeyError` when printing the final path because the new control name was missing from the summary mapping. The mapping was fixed afterward; the saved metrics are usable and the run was not repeated to avoid overwriting.
- Last-word balanced accuracy numerically peaks at k=0 for all features: 54.21% summary, 55.34% 10 windows, 55.74% every 10th sample. Negative offsets are structurally non-estimable.
- Figure: `C3b_sentence_disjoint/first_last_word_offsets_subject_ci.png`.

### C5 first-word noise-input control

- First attempt: `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\run_c5_first_word.py` failed during channel shuffling because of a NumPy axis/broadcasting mismatch; no metrics were written.
- Second attempt fixed channel permutation and completed, but used unnormalized inverse-class sample weights unlike the C3b model. Its output `C5_first_word_noise_controls/` is superseded and not used for conclusions.
- Final corrected command: same command, with class weights normalized to mean one to match C3b. Completed all 18 subjects in 406.2 seconds. Saved `C5_first_word_noise_controls_corrected/config.json` and `metrics.json`.
- Mean BA [95% subject-bootstrap CI]: real 57.73% [54.40, 61.00]; matched Gaussian 49.74% [48.41, 51.21]; temporal shuffle 51.16% [48.33, 54.50]; channel shuffle 54.50% [51.48, 57.40]; label permutation 53.23% [50.82, 55.54]. Gaussian and temporal-shuffle controls reached chance; channel/label shuffle retained modest residual BA.
- Scope was only C3b first-word at k=0 with summary+10-window features; no C1, word-identity, or other neural control was run.

### Source pilot preparation (not run)

- Created `experiments_v2/stage1/source_pilot.py` with an explicit `--user-confirmed` guard, MAT/HDF5 field inventory, rate/EEG/fixation field candidates, and demean/resample/correlation primitives.
- Created `pilot_report.md`. The source schema-specific event/word join and match-rate loop remain pending because no source file has been supplied or confirmed. No downloads or source-file inspection occurred.

## Updated follow-up status (5 lines)

- Holm correction removes significance from the C3 k=−1 result; first-word C3b paired tests do not identify an offset.
- Optional last-word decoding peaks at k=0 and selected paired comparisons favor k=0 over positive offsets.
- C5 first-word real EEG reproduces 57.7% BA; Gaussian and temporal shuffle collapse to chance, while channel/label shuffle retain modest residuals.
- Claims/results and Stage 1 summaries were updated; source MATLAB pilot remains unrun pending file placement and user confirmation.
- Next: await the single source MAT file and confirmation; do not download anything.

### C5 feature-set coverage update

The user explicitly referenced both the 57.8% 10-window and 56.2% every-10th C3b results, so C5 was rerun under the saved feature-set interface for each recipe. These outputs supersede the earlier single-feature C5 summaries above.

- 10-window command: `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\run_c5_first_word.py --feature-set summary_plus_10_windows`; completed for 18 subjects in 406.3 seconds; output `C5_first_word_noise_controls_windows/`.
- Every-10th command: `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\run_c5_first_word.py --feature-set summary_plus_every_10th`; completed for 18 subjects in 703.5 seconds; output `C5_first_word_noise_controls_every_10th/`.
- Real/noise/temporal/channel/label BA for the 10-window features: 57.73/49.74/51.16/54.50/53.23%; for every-10th features: 55.90/50.04/48.68/52.04/52.14%.
- Gaussian and temporal shuffles reach approximately 50% for both feature sets. Channel/label shuffle retain modest residual accuracy for 10-window features and are near chance for every-10th features.
- The 10-window run reproduces the earlier C3b result; both feature set runs have separate saved configs and metrics JSON.

### Interpreter command note

- One non-elevated JSON-summary shell call resolved to the WindowsApps Python instead of the requested venv and failed because the every-10th output was still running. No result from that call was used. Subsequent Python analysis again used `.research-venv311\Scripts\python.exe` with the approved exact-path command prefix.

### Current follow-up: sentence-level C5 permutation audit and source pilot check

- Checked `data/source_pilot/`; it is empty, so no source MATLAB file was read. Parts B and C are skipped under the task's explicit empty-folder rule. See `pilot_report.md`.
- Audited `run_c5_first_word.py`: the previous label-permutation control shuffled only training row labels; validation and test labels remained real, and real validation labels selected alpha. Its 53.2% is not a valid permutation null.
- Added `experiments_v2/stage1/audit_sentence_level_permutations.py`, which creates one randomized pseudo-positive word within each sentence in train/validation/test and uses only pseudo-labels for alpha selection and test scoring.
- Smoke run command: `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\audit_sentence_level_permutations.py --smoke-test`; interrupted after 17/18 subjects in the first feature set due to expected duration. It wrote no metrics and is not used for inference.
- Batched benchmark command: `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\audit_sentence_level_permutations.py --permutations 8`; completed on CUDA for 18 subjects in 117.4 seconds. Projecting to 200 for 18 subjects would take about 49 minutes, above the previously stated 30-minute GPU approval limit.
- Final permutation command: `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\audit_sentence_level_permutations.py --permutations 200 --n-subjects 8`; fixed-seed subject sample, same sentence-disjoint split and full validation-selected alpha pipeline. Run is in progress; no corrected-null result has been recorded yet.
- The first full-run implementation was stopped after four subjects when review found that its real-score comparison referenced previously saved metrics with a different class-weight scale. It wrote no usable final output. The runner was corrected to refit the real first- and last-word tasks using the identical weighted Ridge implementation used for every null replicate.
- Corrected smoke check: `& .\.research-venv311\Scripts\python.exe -m py_compile experiments_v2\stage1\audit_sentence_level_permutations.py; & .\.research-venv311\Scripts\python.exe experiments_v2\stage1\audit_sentence_level_permutations.py --smoke-test --n-subjects 1`; passed, runtime 7.0 seconds; smoke metrics are not used for inference.
- Corrected 200-replicate command restarted: `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\audit_sentence_level_permutations.py --permutations 200 --n-subjects 8`; pending completion.
- That run was stopped after two subjects when a final review found its alpha tie-break chose the larger alpha; C3b chooses the smaller alpha on validation-score ties. It wrote no final metrics. The runner and audit note were corrected to match the established tie-break, and a post-correction smoke check is required before restarting the 200-permutation run.
- Post-correction smoke command: `& .\.research-venv311\Scripts\python.exe -m py_compile experiments_v2\stage1\audit_sentence_level_permutations.py; & .\.research-venv311\Scripts\python.exe experiments_v2\stage1\audit_sentence_level_permutations.py --smoke-test --n-subjects 1`; passed, runtime 7.8 seconds; smoke metrics are not used for inference.
- Final corrected command restarted: `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\audit_sentence_level_permutations.py --permutations 200 --n-subjects 8`; pending completion.
- That run completed the 10-window feature recipe for all eight sampled participants but terminated with Windows process code `1073807364` in the every-10th recipe. The redirected run log contained no Python traceback, and the previous metrics remained the smoke JSON; no partial score was used. The every-10th GPU batch was reduced from 8 to 2 and per-subject checkpoints were added.
- New batch-policy smoke command: compile the script and run `audit_sentence_level_permutations.py --smoke-test --n-subjects 1` with the exact venv; both feature recipes completed successfully. The next full run uses the same requested 200 permutations and eight fixed-seed subjects, with stdout/stderr captured in `C5_permutation_audit/run.log`.
- Final run command: `& .\.research-venv311\Scripts\python.exe experiments_v2\stage1\audit_sentence_level_permutations.py --permutations 200 --n-subjects 8 *> reports_v2\stage1\C5_permutation_audit\run.log`; completed on CUDA in 841.4 seconds. It wrote `config.json`, `metrics.json`, `partial_metrics.json`, and `run.log`.
- Final null means: 50.12% (10 windows), 50.15% (every 10th); replicate 95% ranges 47.97–52.47% and 48.27–52.34%. Matched real scores: first-word 56.40%/55.30%; last-word 54.94%/52.00%. Corrected empirical upper-tail p=.00498 for first-word both sets and last-word windows; .05970 for last-word every-10th.
- Corrected nulls' bootstrap intervals for their means include 50%; the slight +0.12–0.15 pp finite-sample excess is consistent with Monte Carlo/test-sample variation. The earlier 53.23%/52.14% label-permutation outputs are invalid because real validation labels selected alpha and real test labels were scored.

### Part A status (5 lines)

- Completed 200 sentence-level full-pipeline permutations for first- and last-word tasks, both feature sets, on eight fixed-seed participants.
- Corrected null means are 50.12% (10 windows) and 50.15% (every 10th), and their 95% ranges include 50%.
- Matched real first-word scores are 56.40%/55.30%; matched last-word scores are 54.94%/52.00%.
- The previous 53.2% training-row-only label shuffle was invalid; real validation labels selected alpha and real test labels scored it.
- Next: source-folder check found no file; Part B and dependent Part C are skipped, then finalize reports.

### Part B status (5 lines)

- Checked `data/source_pilot/`, including hidden entries; it contains no files.
- No MATLAB input was readable or available, and no source file was opened or modified.
- No struct inventory, sample rate, channels, fixation counts, sentence keys, word-string comparison, or EEG cross-match could be reported.
- `pilot_report.md` records the missing inputs and unverified items.
- Part B is skipped under the explicit empty-folder rule; no download was attempted.

### Part C status (5 lines)

- Part C was skipped because there is no source-file alignment verdict to act on.
- No corrected key map or pilot extraction was created.
- The prior cache-only rebuild requirements remain in `rebuild_plan.md`.
- Source-verified bands and fixation-timed word features remain unavailable from this cache.
- Alignment verdict remains unverified, not Case 1–4.

### Part D status (5 lines)

- Wrote `stage1_summary.md` and `paper_decision.md`; recommendation is a different, controlled design after alignment verification.
- Updated `controls_results.md`, `adjusted_pvalues.md`, `claims_vs_evidence.md`, and `final_results.md` with the corrected permutation audit and empty-pilot outcome.
- Updated `README_v2.md` and `README_stage1.md` with the interpreter and exact permutation command.
- No old neural retrieval metrics were changed; no source data was downloaded and no neural grid was run.
- Remaining: commit the new Stage 1 code and reports, then record the implementation commit hash.



### Part B run record — YAC source pilot (2026-12-12)

- Verified interpreter `.research-venv311b\Scripts\python.exe`: Python 3.11.9, torch 2.5.1+cu121, CUDA available; h5py opened the cache HDF5 and YAC MAT read-only.
- Source file identity: OSF node-file `5dd7ee02fbde36000c8f5645`, download `6g23c`, 1,340,390,157 bytes; SHA-256 `0fbe472ed81fd80697c051e89d2af72ec12ebd2b4ec25f65ce47460aec26d8f5`.
- Superseded attempt 1 was interrupted after single-row HDF5 reads repeatedly decompressed cache chunks and produced no result. Superseded attempt 2 completed inventory but an axis check yielded zero candidate correlations; the orientation check was corrected before any interpretation.
- Final successful command: `& .\.research-venv311b\Scripts\python.exe experiments_v2\stage1\source_pilot_crossmatch.py --null-draws 1000`. This ran 1,000 within-sentence other-word and 1,000 other-sentence source-segment null draws; outputs are saved under `pilot/YAC/`.
- Key results: 3,269/3,269 source/cache keys and word strings match; crop/pad k=0 mean r=.99999994 [epoch-bootstrap 95% CI .99999994–.99999995], best offset k=0 for 3,269/3,269, match rate 100% above pooled null r99=.3798.

### Part B status (5 lines)

- Read-only h5py inventory found 349 source sentences, 4,951 words, 105 channels, and variable-length per-word rawEEG.
- All 3,269 cached YAC keys/string labels matched source exactly after documented normalization; 99 source sentence IDs (201–299) have no cache rows.
- Source rule counts are 3,274 for nFixations>0, FFD>0, GD>0, and rawEEG-present; five eligible source keys are absent from cache.
- First-250 crop/end-zero-pad reproduced 3,269 same-word cache epochs; all best offsets are k=0 and match rate is 100% above source-random null.
- Verdict is Case 1 for YAC only; fs/physical window and consistency for other participants remain unverified.

### Part C status (5 lines)

- Case 1 applies to same-word key/data alignment for YAC; no corrected key map or model rerun was needed.
- Wrote `rebuild_plan_update.md` with the subject-level scope and remaining metadata checks.
- The sample transform is first 250 samples and end zero-padding for shorter rawEEG; physical duration and sample rate are not established.
- Official word-level band/difference fields and variable-length fixation rawEEG are present in the MAT file.
- Next provenance step is cross-matching additional participants and resolving five missing keys plus sentence IDs 201–299.

### Part D status (5 lines)

- Updated `stage1_summary.md`, `paper_decision.md`, `claims_vs_evidence.md`, `final_results.md`, and both READMEs with Case 1 for YAC and the remaining limits.
- `pilot_report.md` now links the detailed B1–B4 report; `pilot/YAC/config.json` and `metrics.json` preserve the run.
- The paper recommendation is a different design until source conversion is checked beyond YAC; the study-wide headline stays conditional.
- No previously reported model metric was changed; no neural training or further source download occurred.
- Committed script and report bundle as `6cd0a16cc243a0795d2eaa50e7f84ed37999c277`; this hash is recorded in both READMEs.
