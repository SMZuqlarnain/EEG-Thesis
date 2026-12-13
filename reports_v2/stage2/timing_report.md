# Timing and segment-length audit

Pairing rule: word-level FFD (first fixation duration, milliseconds) with the first rawEEG segment for the same (sentence, word) key. Fit sample count = slope × FFD + intercept; segments were source arrays before cache padding/cropping. All in-file sampling-rate/time-vector searches were empty. Therefore sampling rates below are **estimates**, not verified metadata.

| Subject | Pairs | Median samples/ms | Linear slope (samples/ms) | Intercept (samples) | R² | Within 5% of median | Implied rate estimate (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|
| YAC | 3269 | 1.00980 | 1.000000 | 1.000 | 1.000000 | 1.0000 | 1000.00 |
| YSL | 5641 | 1.00893 | 1.000000 | 1.000 | 1.000000 | 1.0000 | 1000.00 |
| YTL | 5437 | 1.00813 | 1.000000 | 1.000 | 1.000000 | 1.0000 | 1000.00 |
| YDR | 3667 | 1.01064 | 0.998505 | 1.130 | 0.998611 | 0.9997 | 998.50 |

The four fitted slopes imply a pooled estimate near 1,000 Hz (1,000 Hz in YAC/YSL/YTL; 998.5 Hz in YDR). Every paired segment length is near fixation duration in milliseconds plus one sample, supporting the approximate rate inference. The source does not contain an explicit sampling rate or time vector, so 250 samples corresponds to **about** 250 ms only under the estimated 1 kHz rate. Cache operation is first-250-sample crop with zero extension for shorter segments; this is not a fixed-duration epoch for short fixations. The number of raw fixation arrays can exceed or differ from `nFixations`; matching confirms the cache selects the first rawEEG segment even for multi-fixation words. See per-subject JSON for full quantiles and failure counts.
