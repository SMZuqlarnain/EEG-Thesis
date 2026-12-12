# Stage 2 source download manifest

OSF project: <https://osf.io/2urht/>. Folder checked: `task1 - NR/Matlab files/` (node `2urht`, folder file ID `5ddea2baab905e0009e77b0d`). Listing was read from OSF API pages 1 and 2 on 2026-12-12. Only the four user-authorized files are listed below.

Before download, C: had **268,251,348,992 bytes free**. The four OSF sizes total **8,839,633,855 bytes (8.84 GB decimal; 8.23 GiB)**, leaving ample space. Existing YAC file size is 1,340,390,157 bytes.

| File | OSF file ID | OSF download ID | Listed size (bytes) | Download status | Local size (bytes) | SHA-256 |
|---|---|---|---:|---|---:|---|
| `resultsYSL_NR.mat` | `5dd7df016fc769000cd4df63` | `st5nw` | 2,356,341,298 | Verified | 2,356,341,298 | `DD006115A6817DF048BB816E95F748F42583687ECCB47CFD12F44999A1353CE2` |
| `resultsYTL_NR.mat` | `5dd7e0cf215a8f000b4d14de` | `6ab98` | 2,495,299,295 | Verified | 2,495,299,295 | `B168D543A8F66F50276645FDBD662FCEC6EE01370D986315FEA1B12AA8CB8B73` |
| `resultsYDR_NR.mat` | `5dd7f10f6fc7690009d4d85c` | `wpn38` | 1,541,159,278 | Verified | 1,541,159,278 | `5143ECD17A1942AED705DA78D857E1551D1A211FC1A0827DE098B6CCE06840F5` |
| `resultsYMS_NR.mat` | `5dd7da66215a8f000a4d029f` | `wczfg` | 2,446,833,984 | **Failed: incomplete response** | 1,896,939,520 | Not recorded (incomplete file) |

Download URLs are the OSF file endpoints `https://osf.io/download/<download ID>/`. Files are downloaded sequentially to `data/source_pilot/`, then local byte size and SHA-256 are recorded here. YSL, YTL, and YDR matched their listed sizes. YMS failed: `curl: (18) end of response with 549894464 bytes missing`; its partial length is 1,896,939,520 bytes, which is 549,894,464 bytes short. The incomplete file was not analyzed; the workflow stopped at this download failure. No other source files were downloaded.
