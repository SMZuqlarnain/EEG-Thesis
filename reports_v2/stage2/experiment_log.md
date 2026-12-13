# Stage 2 experiment log

Interpreter: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv311b\Scripts\python.exe`, Python 3.11.9. Environment check passed: torch 2.5.1+cu121, CUDA available, h5py 3.11.0, NumPy 1.26.4, SciPy 1.17.1, scikit-learn 1.9.1. Cache and YAC MAT opened read-only.

## Setup and inventory

- Initial report-reading command failed while writing a Unicode en dash to the PowerShell CP949 output stream: `UnicodeEncodeError: 'cp949' codec can't encode character '\u2013'`. Retried after `sys.stdout.reconfigure(encoding='utf-8')`; the interpreter and files were healthy.
- An unprivileged OSF API request failed DNS resolution (`No such host is known`); retried read-only with network access. A folder-listing request to the file object endpoint returned OSF `Not found`; corrected to the OSF folder's related-files endpoint and read both listing pages successfully.
- Verified only the four authorized filenames in OSF pages 1–2. C: free space before download was 268,251,348,992 bytes; requested files total 8,839,633,855 bytes. Manifest was written before downloading. YSL, YTL, and YDR matched listed sizes; YMS failed incompletely (details below).

## Part A status (5 lines)

- Read-only YAC audit completed with `audit_timing_padding.py --subjects YAC --null-draws 1000` using the exact venv interpreter.
- FFD paired with the first rawEEG segment gives 3,269 pairs; every segment length equals FFD milliseconds + one sample and the linear slope is 1 sample/ms.
- The implied rate is estimated at 1,000 Hz; the MAT has no explicit rate/time vector, so it is not verified.
- First-fixation source segments reproduce all 3,269 cache rows at k=0; on 833 multi-fixation rows, first r=1.000, last mean r≈0, and concatenation mean r=.697.
- `timing_report.md` records the estimate, pairing failures, and physical-time limitation; YAC padding audit is complete below.

## Part B initial YAC status (5 lines)

- 94.71% of YAC epochs are zero-padded, 5.26% truncated, and mean padded fraction is 54.53%; estimated average pad duration is 136 ms.
- True segment length has YAC correlations rho=.060 with word length, rho=−.154 with log training frequency, and point-biserial r=.130 with content/function status.
- Loader normalization includes padded tail in both demeaning and standard deviation; valid-region SD/full-row SD averages 1.453 and normalized padded-tail magnitude averages .255.
- YAC non-padded 10-window first-word BA is .563 vs the earlier full-250 .518; C2 remains at or below train-mean R², and adding log L changes little. Single-subject results are exploratory.
- Duration-only predictions on the fixed subject-disjoint test split are deferred until source lengths for test subjects YSL/YTL are available; next: Part C sequential downloads, then repeat Part B across subjects.

## Part C status (5 lines)

- Sequential OSF downloads are restricted to the four files in `download_manifest.md`; no extra files were requested.
- YSL completed: local size exactly 2,356,341,298 bytes; SHA-256 `DD006115A6817DF048BB816E95F748F42583687ECCB47CFD12F44999A1353CE2`.
- YTL completed: local size exactly 2,495,299,295 bytes; SHA-256 `B168D543A8F66F50276645FDBD662FCEC6EE01370D986315FEA1B12AA8CB8B73`. YDR completed at 1,541,159,278 bytes; SHA-256 `5143ECD17A1942AED705DA78D857E1551D1A211FC1A0827DE098B6CCE06840F5`.
- YSL and YTL audit metrics completed; YDR analysis was interrupted when YMS download failed. Summary and exact stop condition follow.
- YMS failed short by 549,894,464 bytes; no additional downloads or analyses continued after the failure.

## Additional subject audit run log

- First multi-subject invocation: `& .\.research-venv311b\Scripts\python.exe experiments_v2\stage2\audit_timing_padding.py --subjects YSL YTL YDR --null-draws 1000`.
- YSL completed: 5,641 cache rows; implied rate estimate 1,000 Hz; same-key correlation 1.000; best offset k=0 for 5,638 rows and k=−1 for 3; 100% above null threshold.
- The invocation failed while reading YTL due to a MATLAB sentence group missing a band dataset that appeared in the first word's field list (`KeyError: object 'SFD_t1' doesn't exist`).
- Corrected Stage 2 loader to treat sentence-level omitted band datasets as missing (no source data were modified); this is an implementation failure, not a source-file failure.
- After fixing the loader, a second invocation completed YSL and YTL, then began YDR.
- YTL completed: 5,437/5,437 keys and normalized word strings match; same-key r=1.000; all 5,437 best offsets are k=0; 100% exceeded the pooled null 99th percentile.
- YSL completed: 5,641/5,641 keys and normalized word strings match; same-key r≈1.000; best offsets k=0 for 5,638 and k=−1 for 3 (all three still have exact same-key correlation); 100% exceeded the pooled null 99th percentile.
- YDR reading reached sentence 300/349 when the YMS download failed; its metrics did not complete.
- A short metrics-summary helper initially raised `KeyError: 'rows'` because the stored key is `n_cache_rows`; rerun with the correct key succeeded and did not alter saved metrics.

## Part C stop condition

- OSF download of the authorized `resultsYMS_NR.mat` failed with the exact curl error: `curl: (18) end of response with 549894464 bytes missing`.
- Expected OSF size was 2,446,833,984 bytes; partial local length is 1,896,939,520 bytes (short by 549,894,464 bytes). No hash is claimed for this incomplete file.
- YSL and YTL finished the audit before the failure; their key-level matches were exact with r=1 at k=0. YDR reading was interrupted at sentence 300/349 and has no completed metrics.
- Per the task stop rule, no further analyses or narrative deliverables were run after this download failure. The requested four-subject Part C, multi-subject padding reruns, Part D band probe, and Part E consolidation remain incomplete.
- Next action needed: restore/retry the YMS transfer outside this run or proceed without YMS by revising the requested subject set.

## User-directed resume: YMS permanently dropped

- The user permanently dropped YMS; its 1,896,939,520-byte partial file was moved to `data/source_pilot_incomplete/resultsYMS_NR.mat`, recorded as not analyzed in `download_manifest.md`, and not retried. No other files were downloaded.
- Interpreter rechecked: `.research-venv311b\Scripts\python.exe` reports Python 3.11.9, torch 2.5.1+cu121 with CUDA available, and h5py 3.11.0. The HDF5 cache and source MAT files for YAC, YSL, YTL, and YDR opened read-only.
- Re-ran YDR from scratch using `audit_timing_padding.py --subjects YDR --null-draws 1000`; then re-ran all four subjects with the k=0 tie-preference rule. All four yield same-key correlation 1.0 and 100% above the pooled random-segment null threshold.
- Investigated six previously reported k=−1 rows with `investigate_offset_ties.py`: each k=−1 candidate is an exact duplicate of k=0 (r=1), with one constant channel but nonconstant remaining channels; none is an undefined all-constant correlation. Offset ties now prefer k=0.
- Corrected the MATLAB v7.3 loader to treat `MATLAB_empty` shape markers as missing values and to tolerate sentence groups that omit a band dataset; these are software handling fixes and do not alter source files.

## Part A status (5 lines; four subjects)

- Re-ran source timing and segment-length audit for YAC/YSL/YTL/YDR; all four use the first raw fixation segment, first-250 crop, and zero extension for shorter segments.
- FFD-to-segment-length slopes are 1.000, 1.000, 1.000, and 0.9985 samples/ms; implied rates are approximately 1,000, 1,000, 1,000, and 998.5 Hz.
- No source MAT contains an explicit sampling rate or time vector; report the approximately 1 kHz rate as an estimate, not verified metadata.
- Padding fractions are 94.71%, 96.28%, 93.95%, and 99.45%; mean padded fractions are .545, .504, .462, and .590, respectively.
- Outputs: `subjects/*/{config,metrics}.json`, `timing_report.md`, and `summary_metrics.json`; next: padding/duration controls and final cross-match summary.

## Part B status (5 lines; four subjects)

- Ran `duration_only_baseline.py` on the fixed 14/2/2 subject split; duration-only identity top-1 is .03945, equal to the training-frequency prior, and top-5/MRR differ only slightly (.12638/.08613 vs .12575/.08597).
- Last-nonzero-sample duration proxy exactly equals min(source L, 250) for all four verified subjects; it is right-censored for segments longer than 250.
- Reran sentence-disjoint C2/C3b on full padded and nonpadded features, with and without log L, using validation-only alpha; all 24 target-feature Holm-adjusted p-values are 1.0, with n=4 subject sign-flip minimum p=.125.
- Nonpadded 10-window first-word BA averages .589 (subject-bootstrap 95% CI [.563,.615]); length R² stays close to the train-mean baseline. These four-subject results remain exploratory.
- Outputs: `duration_only/config.json`, `duration_only/metrics.json`, `padding_aggregate.json`, and `padding_audit.md`; padding supplies a visible duration cue, but evidence does not show a word-identity gain from that cue alone.

## Part C status (5 lines; user-directed YMS disposition)

- YMS is permanently dropped and not analyzed; its partial download remains outside `data/source_pilot/` under `data/source_pilot_incomplete/` and is explicitly documented in the manifest.
- YDR cross-match was rerun from scratch and its per-subject config/metrics were refreshed; YDR has 3,666 cache rows, all exact same-key matches, with two eligible source keys absent from cache.
- YAC/YSL/YTL/YDR all have 100% same-key matches above their pooled null 99th percentile, zero cached-key/word-string mismatches, and final best offset k=0 for every row.
- Six YSL/YTL apparent −1 offsets are exact duplicate-segment ties, not true offsets; the assignment now prefers k=0.
- No download was retried or added; next: inspect official band features and consolidate reports.

## Part D status (5 lines)

- Inspected all EEG-related source fields: five fixation measures × eight suffixes, with direct 105-electrode vectors and `_diff` 48-vectors; empty MATLAB markers and sparse numeric NaNs/zeros are documented in `band_inventory.json`.
- MAT files do not state band Hz limits or `_diff` semantics; those remain unverified, and the labels are not assigned physiological frequency ranges.
- Ran the cheap within-subject band probe on YAC/YSL/YTL/YDR with validation-only alpha and a fixed sentence split; 200 full-pipeline partition-stratified label permutations were run per subject for the matched-frequency pair.
- No matched-frequency pair result beats its permutation null at p<.05; YTL's BA=.900 has broad null [.100,.900], p=.104. Other band-wise results are exploratory and uncorrected.
- Outputs: `band_inventory.json`, `band_features_probe/`, `band_features_probe.md`, and `band_features_plan.md`; next: update project-level claims, README, then commit.

## Part E status (5 lines)

- Updated Stage 1 summary and paper decision, plus `claims_vs_evidence.md` and `final_results.md`, to state the four-subject alignment verdict, approximate rate estimate, padding audit, and conditional status for the other 14 subjects.
- YMS is excluded from all analysis; the source manifest preserves its failed partial-download record and notes permanent drop/no retry.
- Stage 2 config/metrics JSON and scripts accompany the timing, padding, cross-match, and band-feature reports; the exact commands are being added to `reports_v2/README_v2.md`.
- No neural training grid was launched; Stage 2 used source inspections, correlations, ridge/logistic models, and bootstrap/permutation summaries only.
- Stage 2 analysis/code/reports committed as `291a124` (`Complete four-subject Stage 2 alignment and padding audits`); `reports_v2/README_v2.md` records this hash and the exact commands.
- Final read-only environment smoke check passed for Python 3.11.9, torch 2.5.1+cu121/CUDA, h5py 3.11.0, the cached HDF5, and all four verified source MAT files.
- `git diff --check` passed before commit; the incomplete YMS file remains ignored under `data/source_pilot_incomplete/` and was not staged.
- No download was retried, no source file was modified, and no neural grid was launched.
- Stage 2 deliverables are committed; the final status reports four verified subjects and remaining cohort/timing limitations.
