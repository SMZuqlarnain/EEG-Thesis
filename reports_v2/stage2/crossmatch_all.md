# Source/cache cross-match: four verified subjects

The same-key target was the first source rawEEG segment cropped/padded to 250 samples. For each offset the procedure took the maximum correlation across that word's available fixation segments. The null used ≥1,000 random source segments from other words/sentences/subjects. Offset ties now prefer k=0.

| Subject | Cache rows | Key matches | Word mismatches | Best offset counts (−2,−1,0,+1,+2) | Same-key mean r | Pooled null 99th pct | Match rate above null 99th |
|---|---:|---:|---:|---|---:|---:|---:|
| YAC | 3269 | 3269 | 0 | (0, 0, 3269, 0, 0) | 1.000000 | 0.3944 | 1.000 |
| YSL | 5641 | 5641 | 0 | (0, 0, 5641, 0, 0) | 1.000000 | 0.4283 | 1.000 |
| YTL | 5437 | 5437 | 0 | (0, 0, 5437, 0, 0) | 1.000000 | 0.3382 | 1.000 |
| YDR | 3666 | 3666 | 0 | (0, 0, 3666, 0, 0) | 1.000000 | 0.3540 | 1.000 |

All four subjects are Case 1: every cached row with a matched key has same-key correlation at numerical precision 1.0; word strings match after lowercasing and stripping edge punctuation. YDR has 3,668 source words satisfying nFixations>0 / FFD>0 / GD>0 / rawEEG present, but 3,666 cached rows; the two source keys absent from cache are (sentence 326, word 1) and (sentence 327, word 5). No cached keys lack a source match. Source segment comparisons show the cache uses the first raw fixation segment, with 250-sample crop and zero padding when short. Random null details and row-level metrics are in each subject's JSON.

## Fixation-selection rule

Tested first segment, last segment, and concatenation of all raw fixation segments after cache crop/pad. On words with multiple fixation segments, the first segment matched every cache row at r≥0.99; the last and concatenated alternatives did not.

| Subject | Multi-fixation rows | First mean r / ≥.99 | Last mean r / ≥.99 | Concatenated mean r / ≥.99 |
| YAC | 833 | 1.000 / 1.000 | -0.001 / 0.000 | 0.697 / 0.050 |
| YSL | 1923 | 1.000 / 1.000 | 0.011 / 0.000 | 0.721 / 0.036 |
| YTL | 1875 | 1.000 / 1.000 | 0.028 / 0.000 | 0.723 / 0.052 |
| YDR | 1224 | 1.000 / 1.000 | 0.015 / 0.000 | 0.671 / 0.003 |

## Six initially reported −1 rows

All six have both k=−1 and k=0 correlations exactly 1.0. This is a tie caused by the same raw segment being attached to adjacent words, not a zero/constant segment. The k=−1 candidate was an identical later fixation segment for YSL sentence 14 word 20 (`James` → `F.`) and YTL sentence 313 word 3 (`was` → `awarded`); the first fixation segment itself is shared for YSL sentence 28 word 49 (`(whom` → `she`), YSL sentence 93 word 22 (`to` → `say`), YTL sentence 70 word 15 (`and` → `passed`), and YTL sentence 168 word 2 (`the` → `1970s,`). Every segment contained nonzero/nonconstant data; one channel was constant, while the other channels yielded exact correlations. Offset assignment was changed to prefer k=0 on ties and all four subjects were rerun; the final table therefore reports only k=0 best offsets.
