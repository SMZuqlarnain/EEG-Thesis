# Stage 2 timing audit — YAC

## Result and status

The effective sampling rate is **estimated at 1,000 Hz**, not verified. The YAC v7.3 file has no explicit sample-rate field, time vector, time-unit annotation, or channel/EEG metadata. The estimate comes from paired word-level FFD and the first rawEEG fixation segment, and is consistent with the measured sample-count relation; there is no in-file value against which to independently verify it.

## Pairing and sample-rate evidence

The source has word-level numeric measures `FFD`, `SFD`, `GD`, `GPT`, and `TRT`. For each word with positive FFD and a 105-channel segment, the documented pairing is the word's FFD (milliseconds) with the first segment in that word's `rawEEG` cell. The first-segment choice is independently verified below by matching it against the cache. Among 4,951 source word entries, 3,269 yielded a positive FFD plus a valid first segment; 1,677 had missing/nonpositive FFD and five had no valid first segment.

| Pairing | n | Samples/ms median | 5th–95th percentile | Linear fit: samples = slope × ms + intercept | Implied rate |
|---|---:|---:|---:|---|---:|
| FFD with first rawEEG segment | 3,269 | 1.0098 | 1.0039–1.0175 | slope 1.0000, intercept 1.0000 samples, R²=1.0000 | 1,000 Hz estimate |
| GD with first segment, single-fixation words only | 2,436 | 1.0097 | 1.0038–1.0167 | Not used for rate inference; on single-fixation words GD is the sole fixation duration. | Consistent with 1,000 Hz estimate |
| TRT with sum of all rawEEG segments when segment count equals `nFixations` | 3,269 | 1.0096 | 1.0039–1.0161 | slope 1.0034, intercept 0.7730 samples, R²=0.999988 | 1,003 Hz estimate |

All FFD-paired ratios are within 5% of their median. For every valid FFD pair, the first rawEEG segment length is exactly FFD in milliseconds plus one sample, consistent with an inclusive endpoint at an estimated 1 kHz. For TRT, five words could not be paired because the count of valid channel-matrix segments did not equal `nFixations`; the remaining pairs support a similar rate estimate. GD is paired only for single-fixation words. Multi-fixation gaze duration is not assigned to an arbitrary segment subset because the file does not mark which segments belong to the first pass.

## Fixation selection and cache operation

For all 3,269 cached YAC rows, the first source rawEEG segment gives mean channel correlation r=1.0000 and every row has r≥.99. On the 833 multi-fixation rows, first-segment r=1.0000 for all rows; the last segment has mean r=−.0008 and none reach .99; concatenating all segments has mean r=.6970 and only 5.0% reach .99. Thus the cache uses the **first fixation segment**, not the last or concatenation. The cache then takes its first 250 samples or zero-pads shorter segments; longer segments are truncated at sample 250.

## Physical-time limitation

If the 1,000 Hz estimate is correct, 250 samples correspond to about 250 ms. This remains an estimate: the MAT file contains no explicit sampling rate, sample-time vector, or documented time origin. Do not report 250 ms as a verified epoch window or assign physiological frequency ranges from this file alone.

Reproducible source structures, file identity, correlations, nulls, and per-word pair data are saved in `subjects/YAC/metrics.json`; config and command are in `subjects/YAC/config.json`. The runner is `experiments_v2/stage2/audit_timing_padding.py`.
