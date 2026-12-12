# C5/C3b sentence-level permutation audit

## Why the previous label-permutation result was invalid

The earlier `run_c5_first_word.py` implementation used `np.random.default_rng(...).permutation(ytr)` on training word rows only. It did not permute labels within sentences. Validation and test labels stayed real. Ridge alpha was selected by balanced accuracy against the real validation labels, and the reported test balanced accuracy was scored against real test labels. Thus both tuning and evaluation could retain the real sentence-boundary target; the 53.2% result is not a valid null and must not be compared to 50% as if it were. No classification threshold was selected in that or the corrected pipeline; predictions use argmax over the two Ridge output scores.

## Corrected procedure

`experiments_v2/stage1/audit_sentence_level_permutations.py` assigns exactly one pseudo-positive word row uniformly within every sentence. Assignments are independent across sentence, subject, task, partition, and permutation. This preserves one positive per sentence while breaking the actual first/last-word location. It uses the fixed 70/15/15 sentence-disjoint split, the same train-only per-subject feature z-scoring, the existing inverse-frequency class weights, the same Ridge LSQR model and alpha grid, and validation balanced accuracy to select alpha. Crucially, train, validation, and test labels all come from the sentence-level pseudo-labels during every null pipeline. Real labels are read only after all fits, to compare the real test score with the null distribution.

Targets are first-word and last-word detection at k=0, each evaluated with summary-plus-10-window and summary-plus-every-10th-sample features. The pseudo-boundary labels have the same null distribution for the two targets, so each sentence-level permutation pipeline is fitted once and its null score is used for both comparisons. The run uses 200 permutations and a fixed-seed sample of eight participants. The null percentile is calculated from each replicate's mean test balanced accuracy across those same eight participants; real scores are recomputed as the mean for that identical participant sample. Subject-level permutation scores and selected-alpha counts are retained in JSON.

An eight-permutation benchmark across all 18 participants took 117.4 seconds. Linear extrapolation to 200 across all 18 was approximately 49 minutes, exceeding the prior 30-minute GPU approval limit. The 200-permutation audit therefore uses eight subjects, selected uniformly without replacement with seed `SEED + 777` (the exact IDs are saved in `config.json`). The sentence split, alpha grid, feature construction, class weights, and fitting/selection procedure are unchanged.

## Results

The final run completed 200 sentence-level pipelines on eight fixed-seed participants (`YAC, YIS, YMD, YRH, YRK, YSD, YSL, YTL`) in 841.4 seconds on CUDA. The real-label comparison was refit on those same participants with the same feature normalization, class weighting, alpha grid, and smaller-alpha tie-break. The empirical 95% range below is the 2.5th–97.5th percentile of the 200 replicate-level means across the eight subjects. Empirical upper-tail p is `(1 + null replicates >= real) / 201`.

| Task | Features | Null mean BA | 95% null range | Matched real BA | Real percentile | Empirical upper-tail p |
|---|---|---:|---:|---:|---:|---:|
| First word | Summary + 10 windows | 50.12% | 47.97–52.47% | 56.40% | 100% | .00498 |
| First word | Summary + every 10th | 50.15% | 48.27–52.34% | 55.30% | 100% | .00498 |
| Last word | Summary + 10 windows | 50.12% | 47.97–52.47% | 54.94% | 100% | .00498 |
| Last word | Summary + every 10th | 50.15% | 48.27–52.34% | 52.00% | 94.5% | .05970 |

The null means are 0.12–0.15 percentage points above 50%, while the bootstrap 95% intervals for the null mean are 49.96–50.29% and 50.00–50.30%, respectively. Both include 50%, and both replicate-level 95% ranges span 50%. This small excess is consistent with finite Monte Carlo/test-sample variation; it is not a persistent above-chance null. The old 53.23%/52.14% figures were inflated by real-label validation selection and real-label test scoring in the prior training-only shuffle. The corrected label-permutation null collapses to approximately 50%.

The matched real first-word results remain above the corrected null for both feature sets on this eight-subject subset. They are smaller than the original 18-subject results (57.73% and 55.90% in the saved C5 runs), which are reported separately and are not compared directly to the eight-subject null. The every-10th last-word result is not clearly separated from the null (p=.0597). These results support only a modest sentence-boundary signal; they do not establish word-level EEG alignment. The empirical p-values are descriptive for this audit and were not added to the prior Holm family.

## Run history

Several interim versions were stopped before writing final metrics: an early smoke run, a version that compared against saved scores with a different class-weight scale, and a version whose alpha tie-break selected the larger rather than smaller alpha. A later run completed all eight sampled subjects for the 10-window recipe but exited with Windows code `1073807364` during the wider every-10th recipe; the log had no Python traceback. The final runner uses batch 2 for feature vectors wider than 2,400 dimensions (batch 8 otherwise), saves configuration before fitting, and writes `partial_metrics.json` after each completed subject. The post-correction smoke test passed both feature recipes. The successful run command and full outputs are in `config.json`, `metrics.json`, `partial_metrics.json`, and `run.log`.

## Stage 1 status (5 lines)

- Ran the corrected C5 sentence-level audit with 200 permutations, both requested feature sets, and both first/last-word comparisons on eight fixed-seed subjects.
- Null means were 50.12% (10 windows) and 50.15% (every 10th); both 95% ranges include chance.
- Matched real BA was 56.40%/55.30% for first word and 54.94%/52.00% for last word; last-word every-10th p=.0597.
- The old 53.2% label-shuffle result was invalid because validation and test labels remained real; the corrected null returns to approximately 50%.
- Next: use the corrected null and empty source-folder finding in final reports; no source alignment verdict is possible.
