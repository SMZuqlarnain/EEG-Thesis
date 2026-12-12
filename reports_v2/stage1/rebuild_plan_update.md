# Rebuild plan update after the YAC source match

The YAC pilot is **Case 1**: all 3,269 cached YAC epochs match the same-key source rawEEG with best offset k=0, a 100% match rate above the pooled random-segment threshold, and near-unit mean correlation after retaining the first 250 samples and zero-padding shorter segments. The YAC label-to-source correspondence and sample-domain crop/pad operation are verified. The C2/C3/C3b nulls are therefore credible for YAC under the tested labels and cached signal.

This result does not by itself certify the full 18-subject analysis. The same conversion across all participants is plausible but unverified until source files from other subjects are matched. The file does not provide a sampling rate, physical EEG units, channel names/order, filter history, or onset time origin; therefore neither milliseconds nor physiological bands can be assigned to the 250 samples. Five fixation-positive YAC keys are missing from the cache, and source sentence IDs 201–299 are absent from its cached rows.

## Remaining steps

1. Cross-match at least one source MAT file for each remaining participant, or a documented random subset spanning acquisition/session variation, using the same key audit and first-250 crop/pad comparison.
2. Resolve the five missing YAC keys and determine why source sentence IDs 201–299 are absent before treating source counts as complete coverage.
3. Obtain the official acquisition/preprocessing documentation (sampling rate, units, filter chain, channel labels/order, and event timing) before describing physical epoch bounds or physiological frequency bands.
4. If consistency is confirmed across subjects, update the neural retrieval conclusion to say the word-identity null is evaluated under verified word-key alignment. If source matches differ by subject, rebuild/cache corrected samples and rerun only the affected diagnostic controls before making a cross-subject claim.

The verified source structure also makes available analyses not recoverable from the cache alone: author-provided word-level t1/t2/a1/a2/b1/b2/g1/g2 features and their difference measures; fixation-indexed variable-length rawEEG for sample-domain fixation analyses; fixation duration and pupil measures; and sentence-level rawData. The current MAT supports sample-indexed fixation segments, but does not by itself establish absolute fixation times or milliseconds. Acquisition documentation is still needed for physically timed fixation epochs and for interpreting the named feature groups as physiological bands.
