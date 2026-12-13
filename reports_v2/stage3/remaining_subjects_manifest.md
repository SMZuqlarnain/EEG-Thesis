# Remaining-subject source manifest (no downloads)

The requested source is the ZuCo 2.0 OSF project, `task1 - NR/Matlab files/` under project node `2urht`. The prior Stage 2 manifest preserved OSF IDs and listed sizes only for the four specifically authorized files (YSL, YTL, YDR, YMS), not for the other 14. I did not download or query transfer URLs in Stage 3. The YMS entry is included because it is one of the 14 cache-unverified participants; the user permanently dropped it after an incomplete transfer, so it remains not analyzed and must not be retried.

| Subject | Expected NR filename | OSF file ID | Listed size (bytes) | Status |
|---|---|---|---:|---|
| YAG | `resultsYAG_NR.mat` | Unverified in locally preserved listing | Unverified | Not downloaded |
| YAK | `resultsYAK_NR.mat` | Unverified in locally preserved listing | Unverified | Not downloaded |
| YDG | `resultsYDG_NR.mat` | Unverified in locally preserved listing | Unverified | Not downloaded |
| YFR | `resultsYFR_NR.mat` | Unverified in locally preserved listing | Unverified | Not downloaded |
| YFS | `resultsYFS_NR.mat` | Unverified in locally preserved listing | Unverified | Not downloaded |
| YHS | `resultsYHS_NR.mat` | Unverified in locally preserved listing | Unverified | Not downloaded |
| YIS | `resultsYIS_NR.mat` | Unverified in locally preserved listing | Unverified | Not downloaded |
| YLS | `resultsYLS_NR.mat` | Unverified in locally preserved listing | Unverified | Not downloaded |
| YMD | `resultsYMD_NR.mat` | Unverified in locally preserved listing | Unverified | Not downloaded |
| YMS | `resultsYMS_NR.mat` | `5dd7da66215a8f000a4d029f` | 2,446,833,984 | Dropped permanently; partial file not analyzed |
| YRH | `resultsYRH_NR.mat` | Unverified in locally preserved listing | Unverified | Not downloaded |
| YRK | `resultsYRK_NR.mat` | Unverified in locally preserved listing | Unverified | Not downloaded |
| YRP | `resultsYRP_NR.mat` | Unverified in locally preserved listing | Unverified | Not downloaded |
| YSD | `resultsYSD_NR.mat` | Unverified in locally preserved listing | Unverified | Not downloaded |

**Total listed size for all 14: unverified; cannot be summed from the locally preserved OSF listing.** The known YMS subtotal alone is 2,446,833,984 bytes (~2.45 GB decimal), not a valid estimate of the complete 14-file total. Drive C: had **256,934,031,360 bytes free** at the Stage 3 check. At the previously measured 3.3 MB/s, transfer time for the known YMS size alone would be about 12.4 minutes; full transfer time is unverified and would be `sum(listed bytes)/3,300,000` seconds. No file was fetched in this task. If a future authorized transfer is interrupted, `curl.exe -C -` can resume it when the server supports range requests.

Cross-matching the remaining 13 participants (excluding permanently dropped YMS) would establish whether the exact first-segment crop/pad cache construction generalizes beyond YAC/YSL/YTL/YDR, and would turn currently conditional all-18 decoding conclusions into source-verified cohort-level conclusions if all pass. It would not resolve the physical sampling rate without an explicit source timing reference, or fix the cache's severe short-segment zero padding.
