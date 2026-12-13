## Part A — completed
- Read official paper §3.5–3.6 and OSF Data format wiki; both support 500 Hz and 2 ms/sample duration units.
- In-file evidence: one-fixation raw segment length is stored FFD + 1; Stage 2 exact cross-match identifies the first raw fixation segment.
- Timing verdict for the four already verified subjects: 500 Hz and 250-sample allocated axis = 500 ms verified; actual signal duration varies with padding/cropping.
- Preprocessing filter details remain incomplete; no physiological interpretation of DFT intervals is added.
- Next: sequentially download authorized NR files and run each source/cache cross-match.
## Part C — frozen design complete (no model fit yet)
- Reused Stage 3 six folds and asserted the existing pair inventory has exactly 243 pair-folds.
- Froze FFD direct fields, feature sets, training-only scaling, alpha grid, primary comparison, pilot/full permutation counts, controls, and interpretation rule in band_pairwise_design.md and .json.
- No Stage 4 band models have been fit; pilot and full run remain pending verified source availability.
- Next: finish sequential downloads and cross-matches, then run the 3-subject/10-permutation schema pilot before the single full analysis.
- Part B download status: YAG transfer in progress; no new source file verified yet.
## Part B — per-subject completed runs so far
- Download+SHA check+cross-match YAG: success; 5,212 rows; r0=1.000000; match rate 1.000; k0=5,212; Case 1.
- Download+SHA check+cross-match YAK: success; 2,954 rows; r0=1.000000; match rate 1.000; k0=2,954; Case 1.
- Download+SHA check+cross-match YDG: success; 4,281 rows; r0=1.000000; match rate 1.000; k0=4,281; Case 1.
- Download+SHA check+cross-match YFR: success; 4,534 rows; r0=1.000000; match rate 1.000; k0=4,534; Case 1.
- Download+SHA check+cross-match YFS: success; 3,623 rows; r0=1.000000; match rate 1.000; k0=3,623; Case 1.
- Download+SHA check+cross-match YHS: success; 3,332 rows; r0=1.000000; match rate 1.000; k0=3,332; Case 1.
- Download+SHA check+cross-match YIS: success; 4,627 rows; r0=0.999999999987; match rate 1.000; k0=4,627; Case 1.
- Download+SHA check+cross-match YLS: success; 4,395 rows; r0=0.999999999986; match rate 1.000; k0=4,395; Case 1.
- Download YMD: in progress; no cross-match run yet.
- Next: finish remaining authorized source downloads and cross-matches; no other analyses run.
- YMD transfer attempt 1 failed: curl exit 18, “end of response with 775661400 bytes missing”; partial file retained at 1,531,969,536 bytes. Resuming same file with `-C -`; no analysis attempted.
- YMD resume succeeded after the single interrupted attempt; hash/size verified. Cross-match: 5,302 rows, r0=1.000000, match rate 1.000, all k=0; Case 1.
- YMS resume succeeded; 2,446,833,984 bytes and SHA-256 verified, then cross-match completed: 4,869 rows, r0=1.000000, match rate 1.000, all k=0; Case 1.
- YRH download/hash/cross-match success: 3,790 rows, same-key r=1.000000, all above null 99th, all best offsets k=0; Case 1.
- YRK download/hash/cross-match success: 5,040 rows, same-key r=1.000000, match rate 1.000, all k=0; Case 1.
- YRP download/hash/cross-match success: 4,679 rows, same-key r=1.000000, match rate 1.000, all k=0; Case 1.
- Script syntax check attempt failed because PowerShell passed the literal wildcard `experiments_v2\\stage4\\*.py` to Python (`[Errno 22] Invalid argument`); the subsequent `--help` invocation succeeded. Retrying py_compile with explicit file paths.
- YSD final authorized download/hash/cross-match success: 4,858 rows, same-key r=1.000000, match rate 1.000, all k=0; Case 1.
- All 14 authorized subject files are complete and checksum-verified; all 14 cross-matches return Case 1. Next: consolidate 18-subject verdict and begin the 3-subject/10-permutation schema pilot.
## Part B — complete
- Completed all 14 authorized OSF NR downloads sequentially; verified listed byte size and SHA-256 after each; YMD resumed after one curl-18 interruption and YMS resumed from the old partial, with no further files requested.
- Cross-matched all 14 new subjects with source struct/key/string inspection, offsets -2..+2, 1,000 null draws per null group, and tie preference for k=0. All 14 are Case 1; no key/string mismatches, all best offsets k=0, match rate above null 99th percentile=1.000.
- Combined with the four Stage 2 source checks: 18/18 verified Case 1; total cached rows are in `crossmatch_all.md`.
- No alignment correction is indicated; direct same-key segment match is exact within numerical precision.
- Next: run the frozen 3-subject/10-permutation band-pairwise schema pilot, then (if it passes) one full analysis.
- Band pilot attempt 1 completed but failed the prespecified scope check after test scoring began: it selected folds containing YAC/YSL/YTL yet scored all six held-out subjects in those folds (not only 3), and included 4 pair-folds. Its 10-draw permutation outputs are retained in `band_pairwise_pilot_attempt1_metrics.json` and are not used for inference.
- Fix: select exactly one held-out subject from each of the first three distinct folds and restrict test scoring to those three participants; use the same train/validation/test fold assignments, 2 pairs per selected fold, and 10 permutations. Rerun saved as attempt 2; do not overwrite attempt 1.
- Corrected band pilot attempt 2 passed schema/scope checks: exactly 3 held-out subjects (YAC, YDG, YFS), 6 pair-folds, 10 full-pipeline permutations; metrics saved separately. Pilot means: all-eight BA=.4751, null mean=.5124 (10-draw interval .4520-.5470); cache BA=.4881, L-only=.5072. Exploratory only; 10 permutations and 3 subjects do not support inference. No schema/aggregation bugs in attempt 2.
- Proceeding to the one frozen full run: 243 pair-folds, all 18 subjects, 200 permutations for all-eight and cache primary, validation-only alpha; test scored once within this run.
- Full-run pre-score design correction: MDE formula now explicitly uses the SD of the null statistic already averaged over 18 held-out participants, with no second division by sqrt(18). The running process had loaded the pair inventory but had not begun scoring; implementation uses the corrected aggregate-null formula.
## Part C — complete (single full run)
- Corrected pilot attempt 2 passed: 3 subjects (YAC/YDG/YFS), 6 pair-folds, 10 permutations; no schema/aggregation errors.
- Full analysis completed once: 243/243 pair-folds; 18 held-out subjects; all eight-band mean BA=50.137% (subject bootstrap 95% CI 49.575–50.702), permutation mean=50.048%, 95% null range 49.536–50.491, real percentile=60.5%, p=.3980, MDE=0.731 pp.
- L-only=50.809% (CI 50.349–51.308), higher than bands; paired all8−L difference −0.671 pp (95% CI −1.472 to +0.098; sign-flip p=.123). All eight-band fields present for every matched candidate row; no missing vectors/scalars.
- Cache primary under training-only scaling=50.969% (CI 50.313–51.605), null mean=50.018%, p=.00498, MDE=.774 pp; L-only=50.809%; paired cache−L=+.160 pp (CI −.795 to +1.090; p=.745), so no result beyond duration.
- Post-fit group aggregation: lower-frequency subgroup survives its exploratory Holm group correction (BA=51.048%, p=.0149, Holm=.0448) but L-only is 52.172% and paired all8−L=−1.124 pp (CI −3.270 to +.684; p=.319). No individual pair survives Holm.
- Full metrics and config are `band_pairwise_metrics.json`/`band_pairwise_config.json`; post-fit aggregation (no refit/rescore) is `derived_pairwise_summaries.json`. Next: write the final tables, claims, outline, and update README.

## Part D — complete (no rescore)
- Ran deterministic post-fit subgroup/ablation aggregation from the saved single full-run metrics; no model fitting or test rescoring.
- Corrected report wording to participant-aggregated for subgroup statistics.
- Cache strict-scaling result clears its label-permutation null but does not beat L-only; no individual word pair survives Holm.
- Stage 3 duplicate scoring and transductive scaling remain disclosed; Stage 4 uses training-only group scaling.
- Next: consolidate final tables, claims, outline, README and commit.

## Part E — complete
- Wrote Stage 4 summary, final evidence tables, claims map, paper outline, and sampling/alignment/band results package.
- Added Stage 4 superseding updates to the historical Stage 3, final-results, claims, paper-decision, and README reports without replacing historical numbers.
- Recorded all-subject Case 1 alignment (18/18), verified 500 Hz / allocated 500 ms axis, and the duration-controlled null result.
- No further downloads, training or test scoring were run during report consolidation.
- A summary check first read UTF-8 Markdown with the console default and failed with `UnicodeDecodeError: 'cp949' codec can't decode byte 0xe2`; a second check hit `UnicodeEncodeError: 'cp949' codec can't encode character '\\u2212' in position 133`. Retrying with explicit UTF-8 file reads completed the count; these were console/file-encoding issues only and did not affect the interpreter, model runs, or saved metrics.
- Next: commit the Stage 4 code and reports and record the commit hash.
