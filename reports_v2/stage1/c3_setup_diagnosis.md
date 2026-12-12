# Diagnosis of the original cross-subject C3 setup

The original C3 did not support interpreting the largest R² offset. The user correctly identified that all reported values were below the training-mean baseline; differences among those sub-baseline values are not evidence of alignment.

## (a) Is the channel-mean feature constant?

No. The data loader demeans each trial in time, separately per channel, before float16 caching. As a result, the per-channel mean feature is near zero and has very low variance, but it is not exactly constant: float16 rounding leaves nonzero values and the later normalization/clipping changes the means slightly. Across the cache, the mean absolute pre-normalization channel/time mean was about `7.37e-5`, with maximum absolute value `0.00497`; after the existing normalize-and-clip step, mean absolute channel mean was about `2.80e-5`. The median across-epoch standard deviation of this feature was on the order of `4e-5`. Therefore it should be treated as nearly degenerate, not as a constant feature. Exact subject-wise detail is in `c3_diagnosis/metrics.json`.

## (b) Alpha selection

In the original C3 the selected alpha was `100` for all four target/feature combinations: summary × word length, summary × relative position, summary+every-10th × word length, and summary+every-10th × relative position. `100` was the maximum of the old grid, so all four selections were at its edge. On the extended validation-only grid `[0.1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6]`, all four again selected `1e6`, the new grid maximum. The original alpha search was therefore truncated and the added range did not find an interior optimum.

At alpha `1e6`, validation R² was +0.00217 for summary word length against a train-mean baseline of −0.000044; +0.00471 for summary+every-10th word length against the same near-zero baseline; −0.00354 for summary relative position against −0.00270; and −0.00364 for summary+every-10th relative position against −0.00270. Strong regularization reduces word-length predictions to approximately the constant baseline. Relative-position results also remain close to zero, though slightly below their baseline. The selected endpoint itself reinforces that the original maxima cannot be interpreted as an offset.

## (c) Between-subject and within-subject feature variance

The summary feature set has mean within-subject variance across features `0.2163` and median `0.0001715`; the mean between-subject variance of subject feature means is `0.00577` (median `5.11e-6`). The median between/within variance ratio by feature is `0.00632` (10th/50th/90th percentiles `0.00020/0.00632/0.0391`). For summary+every-10th, mean within-subject variance is `0.8704` (median `0.3851`), mean between-subject variance is `0.00583` (median `0.000871`), and the median ratio is `0.00204` (10th/50th/90th percentiles `0.00058/0.00204/0.01396`). These summaries indicate substantial trial-level variability and comparatively smaller between-subject mean variation for most features. They do not measure word-alignment quality.

Mean within-subject feature variance by participant (summary / summary+every-10th):

| Subject | Summary | Summary + every 10th |
|---|---:|---:|
| YAC | 0.2411 | 0.8842 |
| YAG | 0.2056 | 0.8741 |
| YAK | 0.2138 | 0.8621 |
| YDG | 0.2071 | 0.8543 |
| YDR | 0.2160 | 0.8755 |
| YFR | 0.2570 | 0.8854 |
| YFS | 0.2300 | 0.8798 |
| YHS | 0.2145 | 0.8455 |
| YIS | 0.2331 | 0.8821 |
| YLS | 0.2002 | 0.8714 |
| YMD | 0.2092 | 0.8737 |
| YMS | 0.1996 | 0.8646 |
| YRH | 0.2098 | 0.8709 |
| YRK | 0.2201 | 0.8714 |
| YRP | 0.2155 | 0.8767 |
| YSD | 0.2113 | 0.8743 |
| YSL | 0.1953 | 0.8606 |
| YTL | 0.2137 | 0.8614 |

## Correct interpretation

The original C3 maxima are invalid as an alignment diagnostic under the user's stated rule. The redesigned sentence-disjoint tests are reported separately in `controls_results.md`; their C3 relative-position k=−1 effect triggers the stop gate and is not evidence that the upstream physical epoch onset is exactly one word late.
