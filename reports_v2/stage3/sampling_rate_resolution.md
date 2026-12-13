# Stage 3 Part A — Sampling-rate resolution

## Verdict

**Sampling rate remains unresolved; 500 Hz is the better-supported interpretation, not a verified cache rate.** The four source MAT files have no explicit EEG rate, physical time vector, sample timestamps, or per-word EEG start/end indices. The segment-length/duration relation is nearly exact, but the raw duration unit is not identified in the MAT fields. Two interpretations remain: (1) duration values are native 500 Hz sample/tick counts (2 ms each), giving 500 EEG samples/s; or (2) duration values are milliseconds and the segments were resampled to approximately 1 kHz. The paper reports 500 Hz acquisition for EEG and eye tracking, and its fixation measures are described in ms; separate dataset documentation describes the released eye-tracking durations as 500 Hz sample counts converted to ms. Together these favor 500 Hz plus unconverted source tick counts, but they do not prove the unit or preprocessing history of these exact MAT arrays. The 250-sample cache length is therefore either about 500 ms at 500 Hz or about 250 ms at 1 kHz; neither is verified.

## One-fixation duration and segment audit

Pairing rule: keep words with `nFixations == 1` and exactly one rawEEG segment whose shape has a 105-electrode axis; take the other axis as samples. Pair that segment with every positive word-level duration field on the same word record. The exact-one-fixation totals and valid segment matches are shown below. The small excluded remainder had no unique compatible raw segment shape.

For words with one fixation, FFD (first fixation), SFD (single fixation), GD (gaze duration), and TRT (total reading time) are identical in these MAT files. Their duration distributions are therefore summarized together. GPT (go-past time) is included separately, but it is not the duration of the one raw fixation: it can include later regressions/progression time, so its broad ratio is not evidence about the EEG sample rate.

| Subject | Exact one-fixation words / usable segments | FFD=SFD=GD=TRT stored duration, median (p05–p95) | Segment samples / stored unit, median (p05–p95) | L on that segment, median (p05–p95) | samples-on-duration fit (slope; intercept; R²) | GPT stored duration, median (p05–p95); ratio median |
|---|---:|---:|---:|---:|---|---|
| YAC | 2,441 / 2,436 | 103 (60–260) | 1.0097 (1.0038–1.0167) | 104 (61–261) | 1.000; 1.000; 1.000 | 107 (63–404); 1.0093 |
| YSL | 3,716 / 3,713 | 115 (67–233) | 1.0087 (1.0043–1.0149) | 116 (68–234) | 1.000; 1.000; 1.000 | 121 (69–300); 1.0083 |
| YTL | 3,563 / 3,562 | 129 (63–264) | 1.0078 (1.0038–1.0159) | 130 (64–265) | 1.000; 1.000; 1.000 | 140 (66–359); 1.0071 |
| YDR | 2,442 / 2,441 | 93 (58–172) | 1.0108 (1.0058–1.0172) | 94 (59–173) | 1.000; 1.000; 1.000 | 112 (60–482); 1.0089 |

For the usable FFD pairs, the segment length is exactly `FFD + 1 sample` in each subject. This verifies a one-sample boundary convention and a one-to-one relation to the stored FFD numeric unit. It does not identify the duration unit in seconds. Under the 500 Hz tick interpretation, the FFD medians correspond to estimated physical medians of 206, 230, 258, and 186 ms; under the millisecond interpretation they remain 93–129 ms. The former is closer to the typical 200–250 ms range given in the task, but YDR and the long tails show why that plausibility check is not a calibration.

## Timing fields and event structures searched

The four v7.3 MAT files were traversed read-only. No root/sentence/word MATLAB field, relevant attribute, or explicit field name indicated a sampling rate, EEG time axis, sample timestamp, or EEG start/end sample. The sentence struct has `rawData`, `allFixations`, and `wordbounds`; `allFixations` has `x`, `y`, `duration`, and `pupilsize`; word records have `fixPositions` and, where present, `rawET`. These establish continuous EEG arrays and eye-tracking event/position data, but the searched structures do not supply absolute timestamps or an unambiguous EEG-sample-to-fixation clock. The event-index semantics needed to connect `fixPositions` to the fixation array are not documented by these files. See `sampling_rate_metrics.json` for the per-subject field and quantile output.

## Competing explanations

| Explanation | Evidence for | Evidence against / unresolved | Check that would settle it |
|---|---|---|---|
| Raw durations are 500 Hz eye-tracker/EEG sample ticks (2 ms per unit), EEG kept at 500 Hz | Official ZuCo 2.0 paper specifies 500 Hz for both EEG and eye tracking; raw values have medians 93–129 and segment length is FFD+1; multiplying by 2 ms yields plausible fixation durations. REPLICA's ZuCo 2.0 documentation says released 500 Hz sample counts are converted to ms by its loader. | These MAT files do not declare raw duration units or the conversion; this project has no preprocessing script or calibrated time axis. | Inspect author recording/preprocessing scripts or original continuous data with event timestamps and verify sample counts against the first fixation.
| Durations are milliseconds and rawEEG was resampled to about 1 kHz | Segment sample count is exactly FFD+1; interpreting stored units as ms gives approximately 1,000 samples/s. | Conflicts with the reported 500 Hz recording rate; no resampling field or script was found. The stored FFD medians would be 93–129 ms. | Find the exact preprocessing script or an explicit 1 kHz sampling-rate/time field for these arrays.
| An inclusive/exclusive boundary explains the +1 sample | The fitted intercept is exactly one sample for all four subjects. | Boundary convention explains the intercept only; it cannot distinguish 500 from 1,000 Hz. | Source code showing segment indexing endpoints.
| Different fixation selection or concatenation explains the scale | Stage 2 direct matching identifies the first rawEEG segment as the cached segment for all four subjects. | Last-fixation and concatenated-segment alternatives fail the correlation match; this does not calibrate seconds. | Existing Stage 2 row-level cross-match already tests the selection rule; timing still needs source clocks/scripts.

## Sources and scope

- The ZuCo 2.0 paper states EEG and eye-tracking acquisition at 500 Hz and describes FFD/SFD/GD/TRT/GPT as reading-time measures in milliseconds: [Hollenstein et al., 2020, methods and preprocessing](https://aclanthology.org/2020.lrec-1.18.pdf).
- Dataset documentation for the REPLICA ZuCo 2.0 loader says released 500 Hz eye-tracking sample counts are converted to milliseconds: [REPLICA ZuCo 2.0 reference](https://replicaverse.org/reference/dataset.eye_tracking.zuco.zuco2). This is a third-party loader description, not a verified author specification for the MAT fields used here.
- Directly inspected local files: `resultsYAC_NR.mat`, `resultsYSL_NR.mat`, `resultsYTL_NR.mat`, and `resultsYDR_NR.mat`; no other subject is claimed verified.

Do not interpret normalized DFT intervals as physiological frequency bands from the cached epochs until the effective sample rate and filtering/resampling path are documented.
