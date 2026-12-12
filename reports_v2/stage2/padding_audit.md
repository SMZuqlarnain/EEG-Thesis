# Stage 2 padding audit — initial YAC results

## YAC segment lengths

Lengths are measured on the first source rawEEG segment that exactly matches each cache row. Of 3,269 matched YAC rows, 3,096 (94.71%) have fewer than 250 samples and are zero-padded; 172 (5.26%) exceed 250 and are truncated; one row is exactly 250. The median true length is 103 samples (5th–95th percentile 58–255; range 51–1,117). The mean padded fraction of the 250-sample row is 54.53%.

Using the **estimated** 1,000 Hz rate from [`timing_report.md`](timing_report.md), the mean zero-padded tail corresponds to about 136.3 ms and the mean true first-segment length to about 120.2 ms. For truncated rows, the mean discarded tail is 123.8 samples. These are time estimates, not verified physical durations.

## Association with word properties (YAC only)

| Association with true segment length L | Statistic | YAC estimate |
|---|---|---:|
| Word length in characters | Spearman rho | .060 |
| log(1 + training frequency) | Spearman rho | −.154 |
| Content-word indicator (1=not in saved stopword list) | Point-biserial r | .130 |

These are single-subject descriptive associations; no across-subject interval or population inference is available yet. The saved stopword list is `reports_v2/stopwords_english.txt`; training frequency is counted from the fixed train participants only.

## Padding-aware controls (YAC only)

All models used the existing global sentence-disjoint 70/15/15 sentence split, within-subject fitting, and validation-only selection from alpha `[0.1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6]`. The original Stage 1 full-250 test results for YAC are shown beside non-padded features and the same features with log(1+L) added. With one subject, these are descriptive comparisons only; no Holm or subject-level inferential result is reported at this stage.

| Features | Earlier full-250 C2 test R² (train-mean R² −.00162) | Non-padded C2 test R² | Non-padded + log L C2 R² | Earlier full-250 C3b BA | Non-padded C3b BA | Non-padded + log L C3b BA |
|---|---:|---:|---:|---:|---:|---:|
| Summary | −.00263 | −.00790 | −.00790 | .490 | .433 | .433 |
| Summary + 10 windows | −.00016 | −.00167 | −.00167 | .518 | .563 | .562 |
| Summary + every 10th sample | −.00016 | −.00278 | −.00278 | .517 | .509 | .509 |

For C2, every variant remains at or below the training-mean baseline; adding L barely changes R². For C3b, non-padded 10-window balanced accuracy is 56.3% on YAC, about 4.5 percentage points above the earlier full-250 result, while the other feature sets are at or below chance. This one-subject increase is exploratory and must be checked across the four requested additional subjects with Holm correction and subject-level intervals. Duration-only test baselines and word-identity ranking on the fixed subject-disjoint test split are deferred until source lengths for test subjects YSL and YTL are available; their cached rows alone do not identify true L.

## How padding enters the EEG loader

`models.data.ensure_eeg_cache` subtracts the per-channel mean over all 250 samples, including the padded tail. `materialize` then divides by that full-row per-channel standard deviation and clips to [−8, 8]. Consequently, padded zeros are generally shifted to the negative full-row mean rather than remaining exact zeros. If the source segment is near zero-mean, the full-row standard deviation is reduced by the padded fraction, and valid samples are amplified approximately by `sqrt(250/L)`.

On YAC, for the 3,096 padded rows, the average ratio of valid-sample SD to full-row SD was 1.453 (median 1.453); the mean absolute normalized tail value was .255. This confirms that padding changes amplitude statistics for short segments. Since L is recoverable from the pad boundary, the signal representation also contains a duration cue.

## Padding confound conclusion

Padding can provide a model with fixation-duration information and can rescale the observed EEG amplitudes. YAC segment length has weak association with word length (rho=.060), stronger association with training frequency (rho=−.154), and modest association with content/function status (r=.130). The YAC duration-only subject-disjoint test is not estimable before source files for YSL and YTL are available. The data therefore establish a plausible confound channel, but do not yet show that padding helped the neural word-identity models. Their original scores remain results on the cached source segments; no neural retraining was run.

Full per-row lengths, controls, selection-rule metrics, and config are saved under `reports_v2/stage2/subjects/YAC/`. The report will be updated after YSL, YTL, YDR, and YMS are cross-matched.
