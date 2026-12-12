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
