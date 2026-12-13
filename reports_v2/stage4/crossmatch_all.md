# Stage 4 all-subject alignment verification

Source/cache cross-match metrics combine the four Stage 2 reports and new Stage 4 per-subject reports. Correlation uses per-channel temporal demeaning and Pearson correlation; offsets −2…+2; exact ties prefer k=0. Nulls use 1,000 draws per group and the subject-specific protocol in each metrics JSON.

| Subject | Cache rows | Matched source keys | Word mismatches | Same-key mean r | Match rate above null 99th | Best offset counts (−2,−1,0,+1,+2) | Verdict | Metrics source |
|---|---:|---:|---:|---:|---:|---|---|---|
| YAC | 3269 | 3269 | 0 | 1.000000 | 1.000 | (0, 0, 3269, 0, 0) | Case 1 | `reports_v2/stage2/subjects/YAC/metrics.json` |
| YSL | 5641 | 5641 | 0 | 1.000000 | 1.000 | (0, 0, 5641, 0, 0) | Case 1 | `reports_v2/stage2/subjects/YSL/metrics.json` |
| YTL | 5437 | 5437 | 0 | 1.000000 | 1.000 | (0, 0, 5437, 0, 0) | Case 1 | `reports_v2/stage2/subjects/YTL/metrics.json` |
| YDR | 3666 | 3666 | 0 | 1.000000 | 1.000 | (0, 0, 3666, 0, 0) | Case 1 | `reports_v2/stage2/subjects/YDR/metrics.json` |
| YAG | 5212 | 5212 | 0 | 1.000000 | 1.000 | (0, 0, 5212, 0, 0) | Case 1 | `reports_v2/stage4/crossmatch/YAG/metrics.json` |
| YAK | 2954 | 2954 | 0 | 1.000000 | 1.000 | (0, 0, 2954, 0, 0) | Case 1 | `reports_v2/stage4/crossmatch/YAK/metrics.json` |
| YDG | 4281 | 4281 | 0 | 1.000000 | 1.000 | (0, 0, 4281, 0, 0) | Case 1 | `reports_v2/stage4/crossmatch/YDG/metrics.json` |
| YFR | 4534 | 4534 | 0 | 1.000000 | 1.000 | (0, 0, 4534, 0, 0) | Case 1 | `reports_v2/stage4/crossmatch/YFR/metrics.json` |
| YFS | 3623 | 3623 | 0 | 1.000000 | 1.000 | (0, 0, 3623, 0, 0) | Case 1 | `reports_v2/stage4/crossmatch/YFS/metrics.json` |
| YHS | 3332 | 3332 | 0 | 1.000000 | 1.000 | (0, 0, 3332, 0, 0) | Case 1 | `reports_v2/stage4/crossmatch/YHS/metrics.json` |
| YIS | 4627 | 4627 | 0 | 1.000000 | 1.000 | (0, 0, 4627, 0, 0) | Case 1 | `reports_v2/stage4/crossmatch/YIS/metrics.json` |
| YLS | 4395 | 4395 | 0 | 1.000000 | 1.000 | (0, 0, 4395, 0, 0) | Case 1 | `reports_v2/stage4/crossmatch/YLS/metrics.json` |
| YMD | 5302 | 5302 | 0 | 1.000000 | 1.000 | (0, 0, 5302, 0, 0) | Case 1 | `reports_v2/stage4/crossmatch/YMD/metrics.json` |
| YMS | 4869 | 4869 | 0 | 1.000000 | 1.000 | (0, 0, 4869, 0, 0) | Case 1 | `reports_v2/stage4/crossmatch/YMS/metrics.json` |
| YRH | 3790 | 3790 | 0 | 1.000000 | 1.000 | (0, 0, 3790, 0, 0) | Case 1 | `reports_v2/stage4/crossmatch/YRH/metrics.json` |
| YRK | 5040 | 5040 | 0 | 1.000000 | 1.000 | (0, 0, 5040, 0, 0) | Case 1 | `reports_v2/stage4/crossmatch/YRK/metrics.json` |
| YRP | 4679 | 4679 | 0 | 1.000000 | 1.000 | (0, 0, 4679, 0, 0) | Case 1 | `reports_v2/stage4/crossmatch/YRP/metrics.json` |
| YSD | 4858 | 4858 | 0 | 1.000000 | 1.000 | (0, 0, 4858, 0, 0) | Case 1 | `reports_v2/stage4/crossmatch/YSD/metrics.json` |

**Verified Case 1: 18/18** (YAC, YSL, YTL, YDR, YAG, YAK, YDG, YFR, YFS, YHS, YIS, YLS, YMD, YMS, YRH, YRK, YRP, YSD).

All 18 subjects have cross-match metrics.

A Case 1 classification requires all cache keys to match source keys, no normalized word-string mismatch, same-key matching above the pooled null 99th percentile for all matched epochs, and k=0 preferred for all rows. Detailed sentence-key differences, word mismatches, null distributions, fixation-selection comparisons, and file checksums are retained in per-subject JSON and `download_manifest.md`.
