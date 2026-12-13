# Paper decision after Stage 2

## Recommendation: (b) a band-feature study using the official word-level features

The Stage 2 source match verifies the cache transformation for four participants, including both held-out test participants YSL/YTL, plus YAC and YDR. Fourteen participants—including the validation participants—remain unverified, so the earlier 18-participant neural word-identity null is not yet a fully source-verified negative result. The effective sample rate is estimated near 1,000 Hz from fixation duration and segment length, but no explicit sampling-rate/time-vector metadata is present.

The four-subject official band-feature probe is not itself publication-ready: it uses one sentence split per subject, several subject-level scores vary widely, and no matched-frequency pair beats its full-pipeline permutation null at p<.05 (the highest result is YTL BA=.90, p=.104). Still, the source exposes direct author-provided word-level vectors that avoid cache padding and can support a carefully preregistered study. Prefer this as the next paper direction; keep the neural retrieval null and C4 findings as context, with all claims about the 14 unverified participants explicitly conditional. A negative-results paper on verified alignment should wait for broader source verification and validation-participant cross-matches.

## Three main remaining threats to validity

1. **Participant coverage:** four of 18 participants are directly cross-matched. The other 14, including validation participants, remain unverified; held-out test matches alone cannot establish that model selection and training used consistent conversions.
2. **Feature meaning and data quality:** the source does not document sampling-rate/time units, suffix frequency ranges, or `_diff` semantics. Numeric band vectors contain sparse NaNs/zeros and MATLAB-empty entries; a confirmatory study needs authoritative definitions and fixed missing-value handling.
3. **Power and design dependence:** the probe includes four participants and one sentence-disjoint split. Matched pairs and test support are small, subject scores vary, and some labels may covary with fixation duration or sentence position. Larger subject coverage, preregistered splits, and duration/position controls are needed.

## Recommended next study design

Prioritize matched-frequency pairwise discrimination and coarse targets (word length, relative position, and POS only if verified labels exist), with direct band-by-band and combined-feature ablations. Use validation-only selection, participant-level intervals, full-pipeline label permutations, and duration-only/prior controls. The concrete design is in [`../stage2/band_features_plan.md`](../stage2/band_features_plan.md). YMS is permanently dropped and not analyzed; the current Stage 2 conclusions apply only to YAC, YSL, YTL, and YDR.

## Stage 3 revision

### Recommendation: (c) a different task design

Do not submit the current word-identity retrieval null as a verified-alignment negative-results paper: sample-domain alignment is confirmed for four participants, but the physical sampling rate is unresolved and 14 participants remain unverified. The Stage 3 pairwise test gives a small nominal primary excess (50.64% vs. null 50.03%, p=.0249), but it is below the estimated 0.76-point MDE, the duration-only model is higher at 50.92%, and the combined EEG+L model is 50.61%. The lower-frequency pair subgroup's corrected p=.0149 is exploratory; L-only is also higher in that subgroup and no individual pair survives Holm. Do not run the optional E1 check because the signal is not shown to be independent of L. The Stage 2 band probe remains underpowered and exploratory, so it should not be bundled as a confirmatory band-feature study.

The next study should use official source word-level band features with a matched-frequency pair task, verified word-level keys, duration-only and sentence-position baselines, fixed subject/sentence splits, and a larger independently held-out cohort. Avoid physiological interpretations of cache DFT intervals until timing metadata are resolved. Stage 3 evidence is summarized in [`../stage3/stage3_summary.md`](../stage3/stage3_summary.md) and [`../stage3/paper_tables.md`](../stage3/paper_tables.md).

Three main remaining threats are: (1) only four source files cross-matched, with the 14-subject all-cohort evidence conditional on uniform conversion; (2) sampling rate and the epoch's physical duration are unresolved despite exact sample-domain matching; and (3) severe zero padding creates a duration cue, while the pairwise primary's weak excess is not above L-only and the cohort is small with overlapping word-pair comparisons.

## Stage 4 decision update

### Recommendation: (a) negative-results paper on verified alignment

Stage 4 removes the main provenance obstacle: all 18 source files are now cross-matched to the cache (Case 1), and timing is verified at 500 Hz/2 ms per sample with a 500 ms allocated cache axis. The six-fold neural retrieval results remain at the training-frequency prior. The powered 243-pair-fold official-band analysis is within its permutation null (50.137% vs null 50.048%, p=.398, MDE=.731 points) and below L-only (50.809%). Cache-derived features clear their label null but do not outperform duration-only. This supports a carefully scoped negative-results paper about the tested word-retrieval designs on verified source alignment. Do not frame it as proof that EEG lacks lexical information. The band-feature results are useful as a preregistered secondary analysis rather than a separate confirmatory study. Evidence: `../stage4/stage4_summary.md`, `../stage4/paper_tables.md` (if consolidated copy is prepared), and `../stage4/band_pairwise_results.md`.

Three main threats remain: (1) no strong positive control demonstrates sensitivity to an easy lexical identity target; (2) linear models and hand-engineered representations may miss nonlinear or subject-specific information, while candidate pairs overlap; (3) single-corpus evidence, prevalent padding/no pre-fixation baseline, 200-permutation resolution, and undocumented numeric Hz ranges for official suffixes limit generalization and physiological interpretation.
