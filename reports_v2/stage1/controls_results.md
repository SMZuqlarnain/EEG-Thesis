# Stage 1 controls and alignment gate

## Design and decision rule

The redesigned C2/C3/C3b controls use all 18 subjects and a fixed, globally applied sentence split (244 train / 52 validation / 53 test sentences; seed 20261211). This prevents sentence overlap across partitions and subjects. Within-subject models are fit separately per participant; features are z-scored from that participant's training-sentence EEG only, without labels. Alpha is selected from `[0.1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6]` using validation sentences only. Test sentences are evaluated once. Subject CIs bootstrap participants, and sign-flip tests operate on participant-level differences. Features are summary statistics, summary plus ten 25-sample window means per channel, and summary plus every tenth sample.

Decision rule declared before interpretation: C1 must pass. Aligned decoding is plausible if C2 or C3 has above-baseline performance with a clear peak at k=0. A nonzero C3 peak is reported as an apparent offset and halts further fitting pending the user's decision. If C2/C3 and the easy first-word C3b target show no detectable signal, recommend rebuilding epochs from source files.

## C1 — subject identity sanity check

Among the 14 training participants, held-out random trials were classified at 71.25% with summary features (95% trial-bootstrap CI 70.49–72.07%; chance 7.14%) and 77.59% with summary plus every tenth sample (76.85–78.35%). The predeclared C1 gate passed. See `C1/metrics.json` and `C1/config.json`.

## C2 — within-subject, sentence-disjoint targets

| Feature set | Word length mean test R² [95% subject CI] | ΔR² vs train-mean [95% subject CI], p | Relative position mean test R² [95% subject CI] | ΔR² vs train-mean [95% subject CI], p |
|---|---:|---:|---:|---:|
| Summary | −0.0021 [−0.0038, −0.0003] | +0.0003 [−0.0015, +0.0019], .753 | −0.0187 [−0.0594, +0.0036] | −0.0183 [−0.0587, +0.0039], .617 |
| Summary + 10 windows | −0.0029 [−0.0136, +0.0051] | −0.0005 [−0.0114, +0.0075], .944 | −0.0047 [−0.0434, +0.0203] | −0.0043 [−0.0427, +0.0205], .978 |
| Summary + every 10th sample | +0.0003 [−0.0038, +0.0049] | +0.0027 [−0.0015, +0.0072], .264 | −0.0033 [−0.0387, +0.0186] | −0.0029 [−0.0378, +0.0189], 1.000 |

All continuous-target intervals include no improvement over the train-mean predictor. Binned word-length accuracy was 24.67% (summary), 25.38% (10 windows), and 25.87% (every 10th sample); the corresponding mean per-subject training-majority accuracy was 34.58%. Subject-level accuracy differences were −9.91 pp [−12.34, −7.30], −9.20 pp [−11.31, −7.13], and −8.71 pp [−10.76, −6.67], respectively (two-sided sign-flip p=.0001 for each). Thus the cached epochs did not support word-length decoding under this design.

Cross-subject versions were also run with each participant's own unlabeled training-sentence EEG used for z-scoring. The existing subject split has only two test participants (YSL, YTL); treat these estimates as a comparison, not population inference.

| Feature set | Word-length pooled test R² / pooled training-mean R² | Relative-position pooled test R² / pooled training-mean R² |
|---|---:|---:|
| Summary | −0.0001 / −0.0032 | −0.0047 / −0.0045 |
| Summary + 10 windows | +0.0053 / −0.0032 | −0.0079 / −0.0045 |
| Summary + every 10th sample | +0.0072 / −0.0032 | −0.0067 / −0.0045 |

Full per-subject, validation-alpha, cross-subject, and binned results: `C2_sentence_disjoint/metrics.json`.

## C3 — word-length and relative-position alignment sweep

Word-length predictions showed no statistically clear improvement over their train-mean baselines at any tested offset and feature set. Relative position showed an exploratory nonzero effect for summary plus every-10th-sample features at k=−1: mean ΔR² +0.0057, 95% subject-bootstrap CI [+0.0014, +0.0114], raw sign-flip p=.0077. At k=0 its ΔR² was −0.0029 [−0.0378, +0.0189]. The k=−1 mean test R² was +0.0015; the corresponding train-mean baseline R² was −0.0042. After Holm correction over all 30 target × feature × offset tests, no C3 result survived; k=−1 adjusted p=.231. This is not evidence of a real offset.

![Sentence-disjoint C3 offset results](C3_sentence_disjoint/alignment_sweep_subject_ci.png)

In the cross-subject comparison, word-length pooled test R² at k=0 was +0.0053 for 10-window and +0.0072 for every-10th features, above pooled train-mean R² −0.0032; both adjacent offsets were near or below baseline. This k=0 pattern is consistent with alignment, but is based on only two test participants. Relative-position cross-subject estimates were below baseline. The within-subject k=−1 relative-position result above is the nonzero-offset stop-gate result.

All per-subject R², train-mean baselines, validation-selected alpha values, bootstrap intervals, and cross-subject comparison are in `C3_sentence_disjoint/metrics.json`.

### Multiple-comparison correction

Holm correction was applied across all 30 C3 subject-level sign-flip tests (2 targets × 3 feature sets × 5 offsets). No C3 test survived. Full adjusted C3/C3b results and paired-bootstrap comparisons are in [adjusted p-values](adjusted_pvalues.md) and `multiple_comparison_adjustments_final/metrics.json`.

## C3b — sentence-initial word classification

Balanced accuracy with summary features was 52.04% at k=0 (95% subject-bootstrap CI 49.38–54.66%). With 10-window features it was 57.79% at k=0 (54.87–60.55%), compared with 55.78% at k=−2 and 56.63% at k=−1. With every-10th-sample features it was 56.19% at k=0 (52.94–59.52%), compared with 53.50% at k=−2 and 55.00% at k=−1. Among the first-word chance tests in the combined first/last-word C3b family, only the 10-window k=0 test remained significant after Holm correction (adjusted p=.0028); every-10th k=0 adjusted p=.0552. Subject-level paired bootstrap comparisons found no significant first-word k=0 vs. k=−1 or k=−2 difference after correction (all adjusted p=1.000). k=+1/+2 are not estimable for first-word detection because a target at sentence position zero cannot occur after source word n when k is positive.

![C3b first-word offset results](C3b_sentence_disjoint/first_word_offsets_subject_ci.png)

See `C3b_sentence_disjoint/metrics.json` for all subject-level values and validation-only alpha choices.

An optional last-word target was also run. Its numeric peak was k=0 for every feature set: 54.21% (summary; Holm p=.030 vs. chance), 55.34% (10 windows; p=.031), and 55.74% (every 10th sample; p=.0028). The testable offsets for last-word detection are k=0,+1,+2; negative offsets lack positive examples. The combined first/last-word curves are shown below.

![C3b first- and last-word offset curves](C3b_sentence_disjoint/first_last_word_offsets_subject_ci.png)

Holm correction covered 30 estimable C3b tests: 18 chance comparisons (first/last word × 3 features × 3 estimable offsets) and 12 paired subject-bootstrap offset comparisons. For last-word detection, k=0 exceeded k=+1 for summary features (paired mean ΔBA +.053, 95% subject-bootstrap CI +.029 to +.078; adjusted p=.00087) and k=+2 for summary and every-10th features (ΔBA +.038 [+.015, +.059], adjusted p=.028; and +.056 [+.035, +.078], adjusted p=.00030). No first-word offset difference was significant after correction. These results put the last-word peak at k=0 rather than at a symmetric nonzero offset. The complete family and paired-bootstrap tests are in `multiple_comparison_adjustments_final/metrics.json`; last-word per-subject data are in `C3b_lastword_sentence_disjoint/metrics.json`.

## C4 — word-averaged ERP correlations and nulls

The five most frequent cached labels were `the`, `was`, `and`, `in`, and `of`. Each of 18 participants contributed word averages; 153 cross-subject pairs were available. Channels were grouped in contiguous blocks of 21 in stored channel order; these are not anatomical groups because channel identities/order are not verified.

| Stored channel group | Same-word mean r | Different-word mean r | Label permutation p (raw; Holm) | Time shift p (raw; Holm) |
|---|---:|---:|---:|---:|
| 1 | .0205 | .0214 | .5025; .6024 | .0010; .0050 |
| 2 | .1042 | .1002 | .2008; .6024 | .0010; .0050 |
| 3 | .3175 | .3119 | .0669; .3347 | .0010; .0050 |
| 4 | .3163 | .3062 | .0110; .0550 | .0010; .0050 |
| 5 | .0506 | .0470 | .2747; .6024 | .0010; .0050 |

There were 1,000 within-subject word-label permutations and 1,000 circular time-shift null permutations. Same-word averages did not exceed the label-permutation null after Holm correction in any channel group; same-word correlations exceeded the time-shift null in every group. Different-word correlations were close to same-word values. The data therefore show shared time-locked structure but no convincing word-specific ERP correlation beyond label permutation. Grand averages for “the” and all rows are in `C4_final/grand_average.png`; full null distributions and permutation values are in `C4_final/metrics.json`.

## C5 — noise-input control and decision

C5 was run only on the C3b first-word target at k=0, with the same subject/sentence split and validation-only alpha selection.

| Feature set | Real EEG | Matched Gaussian | Temporal shuffle | Channel shuffle | Invalid prior train-row label shuffle |
|---|---:|---:|---:|---:|---:|
| Summary + 10 windows | 57.73% [54.40, 61.00] | 49.74% [48.41, 51.21] | 51.16% [48.33, 54.50] | 54.50% [51.48, 57.40] | 53.23% [50.82, 55.54] |
| Summary + every 10th | 55.90% [52.95, 58.87] | 50.04% [48.99, 51.05] | 48.68% [47.22, 50.13] | 52.04% [49.36, 54.79] | 52.14% [49.97, 54.30] |

Values are balanced accuracy with 95% subject-bootstrap intervals. Both Gaussian-noise conditions and both temporal-shuffle conditions are near 50%, so the 57.8% and 56.2% real-EEG results collapse under those controls. Channel shuffles are near chance for every-10th features and retain modest residual accuracy for 10-window features. **The old label-shuffle values (53.23% and 52.14%) are invalid as null estimates:** only training-row labels were shuffled; real validation labels selected alpha and real test labels scored the model. They are retained here only to document the superseded result. The corrected sentence-level permutation audit is recorded in [`C5_permutation_audit/audit.md`](C5_permutation_audit/audit.md) and its JSON; it permutes pseudo-boundary labels in train, validation, and test and refits the validation-selection pipeline. Treat the C3b result as weak sentence-level decodability, not evidence of word identity. Per-subject metrics/configs are in `C5_first_word_noise_controls_windows/` and `C5_first_word_noise_controls_every_10th/`. Earlier C5 outputs were superseded: the first attempt failed on channel-shuffle shape, and the next used unnormalized class weights.

### Corrected C5 sentence-level permutation audit

The complete pipeline was rerun with 200 sentence-level permutations, one pseudo-positive word per sentence, validation-only alpha selection, and balanced-accuracy scoring. The null draw is shared between first- and last-word comparisons because their randomized-boundary null distributions are identical. The comparison uses eight fixed-seed participants, selected uniformly from the 18 available; real-label fits were recomputed on the same subset using the same model and class weighting. Values are not part of the earlier Holm families.

| Target | Features | Permutation null mean BA [95% range] | Matched real BA | Real percentile | Empirical p |
|---|---|---:|---:|---:|---:|
| First word | Summary + 10 windows | 50.12% [47.97, 52.47] | 56.40% | 100% | .00498 |
| First word | Summary + every 10th | 50.15% [48.27, 52.34] | 55.30% | 100% | .00498 |
| Last word | Summary + 10 windows | 50.12% [47.97, 52.47] | 54.94% | 100% | .00498 |
| Last word | Summary + every 10th | 50.15% [48.27, 52.34] | 52.00% | 94.5% | .05970 |

The null means exceed 50% by only 0.12–0.15 pp; bootstrap intervals for the null mean include 50%, and each 95% permutation range spans chance. This is consistent with finite Monte Carlo/test-sample variation, not a biased above-chance null. The matched first-word scores remain above the corrected null for both features, supporting a weak sentence-boundary effect. The last-word every-10th result is not clearly separated from null. Full per-subject scores, selected alpha counts, and configs are in `C5_permutation_audit/metrics.json` and `config.json`.

### Decision-rule outcome

C1 passed. C2 word length remains weak within subjects; the two-participant cross-subject comparison and C3b show k=0 sentence-boundary results, but first-word offset-pair tests do not distinguish k=0 from k=−1/−2. C3's apparent k=−1 relative-position result is not significant after Holm correction (p_adj=.231). C4 shows consistent time-locked structure but no word-specific structure beyond label-permutation nulls. The corrected sentence-level null means are 50.12%/50.15%; matched real first-word results are 56.40%/55.30% on eight participants. The evidence is a weak sentence-boundary result and does not verify word-level fixation alignment. The main retrieval conclusion remains conditional on unverified cache provenance/alignment. No data was downloaded. `data/source_pilot/` was empty, so the pilot was not run.

## C2/C3/C3b status (5 lines)

- Ran sentence-disjoint within-subject C2, C3, and C3b on all 18 participants; C2/C3 also include the existing cross-subject participant split.
- C2 word-length regression was indistinguishable from train-mean; binned accuracy fell below the per-subject majority baseline.
- C3b first-word balanced accuracy peaked numerically at k=0 for both time-resolved features; Holm correction gives C3 k=−1 p=.231, and paired first-word tests do not identify an offset.
- C5 Gaussian and temporal shuffles reached chance; corrected 200-permutation sentence-level label nulls averaged 50.12%/50.15%, while matched first-word real BA was 56.40%/55.30% on eight participants.
- Source pilot folder was empty, so B/C were skipped; alignment remains unverified. No downloads or neural training were run.
