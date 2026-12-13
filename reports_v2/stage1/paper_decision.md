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
