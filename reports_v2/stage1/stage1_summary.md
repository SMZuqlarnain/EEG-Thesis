# Stage 1 summary

## Scope and verdict

Stage 1 tested whether cached ZuCo 2.0 epochs contain participant-specific structure, word-related signal, reliable sentence-boundary signal, and shared evoked structure. The original source-file cross-match could not run: `data/source_pilot/` was empty. The final alignment verdict is therefore **unverified**. The cache cannot be certified as fixation-locked to its word labels, and the main word-identity null remains conditional on that limitation.

## Evidence table

| Control | Result | Interpretation |
|---|---|---|
| C1 subject identity | Passed; held-out trials classified at 71.25% with summary features (chance 7.14%). | Subject-specific structure is present; the cache is not featureless. |
| C2 word length | No improvement over train-mean R² in within-subject sentence-disjoint tests; binned accuracy below per-subject majority. | No detectable word-length signal under this design. |
| C3 alignment sweep | No test survived Holm correction; exploratory relative-position k=−1 p_adj=.231. | No offset is established. |
| C3b first/last word | Weak sentence-boundary decoding. First-word 10-window k=0 survived prior Holm correction; no first-word k=0 vs. −1/−2 difference survived. Curves peak numerically at k=0. | Sentence-level effect; not a verified word-locked response. |
| C4 ERP | Same-word correlation was close to different-word and did not exceed label-permutation nulls after correction; time-shift nulls were lower. | Shared time-locked structure, without convincing word-specific ERP structure. |
| C5 noise/shuffle | Gaussian noise and temporal shuffles reached chance. The old 53.2% row-label shuffle was invalid. | Noise controls support real temporal structure; old label-shuffle value was not a valid null. |
| Corrected C5 permutation | 200 sentence-level full-pipeline permutations on 8 fixed-seed subjects. Null means: 50.12% (10 windows) and 50.15% (every 10th), with ranges 47.97–52.47% and 48.27–52.34%. Matched real first-word scores: 56.40% and 55.30%, each at the 100th null percentile. | Corrected null is approximately 50%; the matched first-word result remains a weak sentence-boundary effect. |
| Source pilot | Not run: no files were present in `data/source_pilot/`. | No source timing, word-key match, physical epoch window, or word offset can be determined. |

The slight corrected-null means above 50% (0.12–0.15 percentage points) are within the permutation uncertainty: the bootstrap intervals for the null means include 50%, and the replicate-level 95% ranges span 50%. The prior 53.23%/52.14% row-shuffle outputs remain documented as invalid, not as null estimates. See [`controls_results.md`](controls_results.md), [`adjusted_pvalues.md`](adjusted_pvalues.md), and [`C5_permutation_audit/audit.md`](C5_permutation_audit/audit.md) for full outputs.

## Alignment decision

**Unverified; source pilot not run because the folder is empty.** No case in the source-match decision tree can be assigned. The HDF5 remains without verified sample rate, epoch bounds, fixation events, or source correspondence. Do not interpret the neural word-identity null as a result under verified alignment. No source data was downloaded and no neural training was run in this follow-up.
