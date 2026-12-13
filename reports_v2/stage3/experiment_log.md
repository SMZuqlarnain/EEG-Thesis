# Stage 3 experiment log

Interpreter: `C:\Users\syeds\Desktop\Files\Bisma\EEG_Thesis\.research-venv311b\Scripts\python.exe`; checked exact Python patch `3.11.9`, torch `2.5.1+cu121` with CUDA available, h5py `3.11.0`, NumPy `1.26.4`. The cached HDF5 opened read-only and exposed `eeg`, `sentence_id`, `subject`, `word`, and `word_id`. No downloads were made.

## Run record and corrections

- Read the required Stage 2 and Stage 1 reports before work began.
- Environment check passed; exact command: `& .\.research-venv311b\Scripts\python.exe -c "import sys, torch, h5py, numpy as np; print(sys.version); print(torch.__version__, torch.cuda.is_available(), h5py.__version__, np.__version__)"`.
- A metadata preflight command initially failed with `AttributeError: 'int' object has no attribute 'shape'` because `read_tables()` also returns scalar metadata. Corrected the read-only summary to inspect array-shaped items separately; no data were changed.
- A JSON inspection helper initially failed with `TypeError: unhashable type: 'slice'` when it tried to slice the stored quantile dictionary; corrected the helper.
- The first sampling audit's recursive object-name search produced false positives such as `#refs#/#a/FS` (MATLAB internal reference names, not documented sample-rate fields). The script was corrected to inspect actual MATLAB struct field names and attributes; the corrected search found no explicit rate/time fields.
- An exploratory zero-based lookup from `fixPositions` into the sentence `allFixations.duration` array matched only a minority of one-fixation FFD values (subject counts are in `sampling_rate_metrics.json`). Index semantics are not specified in the MAT files; this lookup is not treated as a valid event alignment.
- A first `py_compile` of `prepare_pairwise_design.py` failed with a dictionary-comprehension syntax error; corrected the comprehension before generating the design. The generator wrote the initial candidate/pair inventory before the first classifier attempt. After the iterative fit was interrupted, the model implementation was changed to linear ridge for a tractable full permutation run; no outcomes from that partial attempt were inspected.
- First `run_pairwise.py` invocation was manually interrupted before model fitting because row-wise HDF5 reads ignored the 2,485-row gzip chunk shape and repeatedly decompressed chunks. It produced no metrics/output file. Reworked the reader to batch-load only the prespecified 15,650 candidate-word rows; the design, pair set, and seeds were not changed. Corrected command is rerunning.
- Batched-reader invocation reached feature preparation, then failed before fitting with `KeyError: 'split_name'` because the frozen design JSON uses `fold`/`partitions` keys. Updated the consumer to the saved schema; no classifier metrics were generated and the design itself was not changed.
- The first iterative pair-classifier implementation exceeded the practical run budget; it was interrupted before a full evaluation. No complete metrics were saved or examined from that attempt. For the final analysis the classifier was changed to exact linear ridge on ±1 labels with a cached spectral solve, retaining the prespecified alpha grid, participants, pair inventory, feature sets, and balanced-accuracy selection. The model change and reason are disclosed in the frozen design.
- The first complete spectral-ridge pass finished all 243 pair-folds and 200 permutations per pair but exited at aggregate reporting with `NameError: cannot access free variable 'v' where it is not associated with a value in enclosing scope`. Pair-level rows were saved, but no aggregate was accepted. After fixing the list handling, the entire fixed-seed pipeline was repeated, which duplicated test scoring; no choices or model settings were made after inspecting test outcomes. This is logged as a procedural deviation from a literal single test evaluation.
- The completed second spectral-ridge pass ran 243 pair-folds, 200 validation-selected full-pipeline label permutations per pair, and Gaussian/time/channel-shuffle controls. Command: `& .\.research-venv311b\Scripts\python.exe experiments_v2\stage3\run_pairwise.py`. Elapsed 676.6 seconds; final run status complete. The postprocessor command is `& .\.research-venv311b\Scripts\python.exe experiments_v2\stage3\summarize_pairwise.py`.
- One more design constraint is disclosed: the leave-subject-group-out folds provide no subject-specific train epochs for held-out people. To retain per-subject scaling, features were standardized from each participant's unlabeled candidate-word epochs, including held-out participants (transductive). This does not expose labels, but does not meet a strict train-only scaling interpretation.

## Part A status (5 lines)

- Inspected all five stored fixation-duration measures for exactly-one-fixation words in YAC/YSL/YTL/YDR, paired to the sole rawEEG segment where its 105-electrode shape was valid.
- For FFD/SFD/GD/TRT, segment length is exactly FFD+1; median stored FFD is 103/115/129/93 and median sample-per-unit ratio is 1.0078–1.0108.
- GPT differs from the one fixation's segment length and is not used as a sample-rate calibration; raw-data median values are in `sampling_rate_metrics.json`.
- No explicit source rate, EEG time axis, absolute timestamp, or EEG sample endpoint was found; the 500 Hz interpretation is plausible but the physical rate remains unresolved.
- `sampling_rate_resolution.md` and `sampling_rate_metrics.json` are complete; next: execute the preregistered Stage 3 pairwise design.

## Part B pre-run design status (5 lines)

- Existing Phase 3 six-fold assignments and training-only label normalization were inspected; all 18 subjects are held out exactly once.
- The pre-fit inventory found 243 pair-fold evaluations after training count ≥150, frequency ratio <1.5, character-length difference ≤1, and ≥50 held-out trials per word.
- Pair counts, per-word/per-subject support, validation-only alpha selection, normalization, permutation scheme, and interpretation rule were frozen in `pairwise_design.md`/`.json` before the complete spectral-ridge run. Earlier interrupted implementation and duplicate complete scoring are documented above.
- Prior four-subject single-pair permutation SD=.218 gives a conservative preliminary MDE of 14.4 BA points; ideal independent pair averaging projects 3.9 points and is explicitly optimistic.
- Next: fit the primary non-padded EEG model and compare it with L-added/L-only and noise/shuffle controls; recompute MDE from the observed null.

## Part B completed status (5 lines)

- Completed 243 matched-frequency, character-length-matched pair-folds with ≥50 held-out trials per word; 18 participants were each held out once.
- Primary non-padded EEG BA was 50.64% (subject-bootstrap 95% CI 50.07–51.22%) versus permutation mean 50.03%, range 49.58–50.63%, percentile 98%, p=.0249.
- The observed +0.64-point effect is below the null-spread 80%-power MDE of 0.76 points; L-only scored 50.92%, while EEG+L scored 50.61%.
- Gaussian/time/channel-shuffled controls scored 50.38%/50.18%/50.87%; channel shuffle is an imperfect negative control. One exploratory lower-frequency subgroup survived the three-group Holm family, but L-only was higher and no pair survived Holm.
- No E1 check was run because the primary effect was not independent of the duration baseline; next: manifest (completed), consolidated reporting and commit.

## Part C completed status (5 lines)

- Listed all 14 unverified filenames, including permanently dropped YMS; no download or transfer request was made.
- Local OSF manifest metadata preserved IDs/sizes for YMS only among these 14; YMS listed size is 2,446,833,984 bytes and it remains not analyzed.
- The other 13 IDs/sizes and total cohort transfer size are unavailable in the locally preserved listing and are marked unverified, not estimated.
- C: free space at check was 256,934,031,360 bytes; transfer-time estimate for known YMS size alone is ~12.4 minutes at 3.3 MB/s.
- Cross-matching the other 13 could generalize or limit source-alignment claims; next: final evidence tables, decision and commit.

## Part D completed status (5 lines)

- Wrote `paper_tables.md`, `claims_final.md`, `stage3_summary.md`, and updated Stage 1 paper decision, Stage 1 summary pointer, `claims_vs_evidence.md`, `final_results.md`, and `README_v2.md`.
- Final alignment status is Case 1 for YAC/YSL/YTL/YDR only; physical sampling rate remains unresolved, plausibly 500–1,000 Hz.
- The pairwise primary is weakly above its 200-draw null but below its estimated MDE and below the L-only score; all-18 claims remain conditional and transductive scaling is disclosed.
- No data were downloaded and no neural training was run; the source manifest total size remains unverified.
- Next: verify files/diff, commit all Stage 3 scripts and reports plus explicitly requested report updates, then record the final commit hash.
