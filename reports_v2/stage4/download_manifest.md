# Stage 4 authorized source-file manifest

**Pre-download listing snapshot:** OSF project `2urht`, `task1 - NR/Matlab files/`, folder ID `5ddea2baab905e0009e77b0d`; API pages read 2026-12-13. Free disk on C: immediately before downloads: **257,018,015,744 bytes**. Requested total for the 14 not-yet-verified subject files: **26,857,919,491 bytes (26.86 GB decimal / 25.02 GiB)**. This is below free space. YMS already has an incomplete local transfer of 1,896,939,520 bytes under `data/source_pilot_incomplete/resultsYMS_NR.mat`; it will be resumed in place and moved to `data/source_pilot/` only after size verification.

| Subject | OSF filename | OSF file ID | Download ID | Listed size (bytes) | OSF SHA-256 |
|---|---|---|---:|---:|---|
| YAG | `resultsYAG_NR.mat` | `5dd7efc8fbde36000a8f393a` | `vn74p` | 2,426,102,526 | `aaa9ce8a8a615d3af2eafcf756f8a7fb5fc010d54d7485151b104ef585a94ce7` |
| YAK | `resultsYAK_NR.mat` | `5dd7eeecab905e000be2b16d` | `8r94t` | 1,235,552,076 | `07d877e639b899bdc9cb8f63d3250a9cbe3495eccad50a9e6226280d8fba533b` |
| YDG | `resultsYDG_NR.mat` | `5dd7f151ab905e000be2b419` | `g7cnq` | 1,748,510,042 | `e7fc40698f3c87f31100b2f3f85278b56c498d00bf162a32c9b6bbd89ac6bf09` |
| YFR | `resultsYFR_NR.mat` | `5dd7f163ab905e0009e29f30` | `4yfb9` | 1,892,890,796 | `523bb9f407de077547e658cc173b6ab9d57d5bcdb17e470cba6141d611cb259a` |
| YFS | `resultsYFS_NR.mat` | `5dd7f14bfbde36000c8f59c3` | `zwqjc` | 1,404,067,839 | `db464aa7df52464979b6346a45183b3dc203882cfa9b3caa887b5d858bc389b3` |
| YHS | `resultsYHS_NR.mat` | `5dd7d4a4ab905e000ae2a42b` | `kypmc` | 1,290,663,769 | `f92093dfcfb39ddf142d28c24644ba63379fdd123407432c8fd9d15c24576857` |
| YIS | `resultsYIS_NR.mat` | `5dd7d67dfbde36000c8f3cd0` | `m85z9` | 2,026,534,731 | `bee4253689232fb54b1780db17e7e2799e37ef5ac9ea355068e7b6a59051a3c9` |
| YLS | `resultsYLS_NR.mat` | `5dd7d6276fc769000cd4d6d2` | `p9nme` | 1,923,277,772 | `a1b2e948c3cdd5712ef86ac0509fcc4ccb58ecdeb8d727b563d52c2ddd0c5d5a` |
| YMD | `resultsYMD_NR.mat` | `5dd7d722ab905e000ae2a723` | `3zk8s` | 2,415,535,960 | `ef2933eb003d89c156db4977504336550c99f8d4a0e16dd71d8a8378e94a55af` |
| YMS | `resultsYMS_NR.mat` | `5dd7da66215a8f000a4d029f` | `wczfg` | 2,446,833,984 | `f5584c11b11b02db7ef027108d33527b5f7ffe104b1586533e2aee1584730c10` |
| YRH | `resultsYRH_NR.mat` | `5dd7d9df215a8f000c4d2e56` | `25edz` | 1,544,909,024 | `95cdcf44cd03dad9ad93a8bf74b5bfd22faf09ca59c12ffc82925548737d93a7` |
| YRK | `resultsYRK_NR.mat` | `5dd7dc78215a8f00094cf8e2` | `mjbhw` | 2,347,425,489 | `a91c4548e1caee4c6125aee5fefc25b361ca4fac2e4cb593c417ef5fc826dda6` |
| YRP | `resultsYRP_NR.mat` | `5dd7dd14fbde36000b8f32bd` | `dhjnk` | 2,319,904,154 | `729df8d66c3151b853fe820cebdfadf9ffb5b4ae9c394ff63f1d723a8ad4a849` |
| YSD | `resultsYSD_NR.mat` | `5dd7dc3cab905e000be29c96` | `rjhze` | 1,835,711,329 | `d71b0c8e78955c8768b680aa29c3ddee38dd45781456caee7566cb66b0703f13` |

The API's OSF-provided SHA-256 values are recorded for independent local verification. Downloads are authorized only for these exact NR files. Transfer command form: `curl.exe --fail --location -C - --retry 5 --retry-delay 10 https://osf.io/download/<download-id>/ --output <local-file>`. The prescribed retry policy is used; if a file fails after three transfer attempts, it is skipped and logged rather than blocking the remaining files. No other files will be downloaded.
- YAG complete: downloaded 2,426,102,526 bytes; SHA-256 matched OSF (`aaa9ce8a...a94ce7`). Cross-match: 5,212/5,212 keys/strings, mean same-key r=1.0000, match rate=1.000, best offset k=0 for all rows; Case 1. Details: `crossmatch/YAG/metrics.json`.
- YAK complete: 1,235,552,076 bytes; SHA-256 matched OSF (`07d877e6...ba533b`). Cross-match: 2,954/2,954 keys/strings, mean same-key r=1.0000, match rate=1.000, best offset k=0 for all rows; Case 1. Details: `crossmatch/YAK/metrics.json`.
- YDG complete: 1,748,510,042 bytes; SHA-256 matched OSF (`e7fc4069...ac6bf09`). Cross-match: 4,281/4,281 keys/strings, mean same-key r=1.0000, match rate=1.000, best offset k=0 for all rows; Case 1. Details: `crossmatch/YDG/metrics.json`.
- YFR complete: 1,892,890,796 bytes; SHA-256 matched OSF (`523bb9f4...1cb259a`). Cross-match: 4,534/4,534 keys/strings, mean same-key r=1.0000, match rate=1.000, best offset k=0 for all rows; Case 1. Details: `crossmatch/YFR/metrics.json`.
- YFS complete: 1,404,067,839 bytes; SHA-256 matched OSF (`db464aa7...bc389b3`). Cross-match: 3,623/3,623 keys/strings, mean same-key r=1.0000, match rate=1.000, best offset k=0 for all rows; Case 1. Details: `crossmatch/YFS/metrics.json`.
- YHS complete: 1,290,663,769 bytes; SHA-256 matched OSF (`f92093df...4576857`). Cross-match: 3,332/3,332 keys/strings, mean same-key r=1.0000, match rate=1.000, best offset k=0 for all rows; Case 1. Details: `crossmatch/YHS/metrics.json`.
- YIS complete: 2,026,534,731 bytes; SHA-256 matched OSF (`bee42536...051a3c9`). Cross-match: 4,627/4,627 keys/strings, mean same-key r=1.0000, match rate=1.000, best offset k=0 for all rows; Case 1. Details: `crossmatch/YIS/metrics.json`.
- YLS complete: 1,923,277,772 bytes; SHA-256 matched OSF (`a1b2e948...0c5d5a`). Cross-match: 4,395/4,395 keys/strings, mean same-key r=1.0000, match rate=1.000, best offset k=0 for all rows; Case 1. Details: `crossmatch/YLS/metrics.json`.
- YMD attempt 1 logged as interrupted (curl exit 18, 775,661,400 bytes missing); resumed with `-C -`, completed at listed size 2,415,535,960 bytes; SHA-256 matched OSF (`ef2933eb...94a55af`). Cross-match: 5,302/5,302 keys/strings, mean same-key r=1.0000, match rate=1.000, best offset k=0; Case 1. Details: `crossmatch/YMD/metrics.json`.
- YMS resumed transfer complete: 2,446,833,984 bytes; SHA-256 matched OSF (`f5584c11...4730c10`); moved completed file from `data/source_pilot_incomplete/` into `data/source_pilot/`. Cross-match: 4,869/4,869 keys/strings, mean same-key r=1.0000, match rate=1.000, best offset k=0; Case 1. Details: `crossmatch/YMS/metrics.json`.
- YRH complete: 1,544,909,024 bytes; SHA-256 matched OSF (`95cdcf44...37d93a7`). Cross-match: 3,790/3,790 keys/strings, mean same-key r=1.0000, match rate=1.000, best offset k=0; Case 1. Details: `crossmatch/YRH/metrics.json`.
- YRK complete: 2,347,425,489 bytes; SHA-256 matched OSF (`a91c4548...826dda6`). Cross-match: 5,040/5,040 keys/strings, mean same-key r=1.0000, match rate=1.000, best offset k=0; Case 1. Details: `crossmatch/YRK/metrics.json`.
- YRP complete: 2,319,904,154 bytes; SHA-256 matched OSF (`729df8d6...8ad4a849`). Cross-match: 4,679/4,679 keys/strings, mean same-key r=1.0000, match rate=1.000, best offset k=0; Case 1. Details: `crossmatch/YRP/metrics.json`.
- YSD complete: 1,835,711,329 bytes; SHA-256 matched OSF (`d71b0c8e...b0703f13`). Cross-match: 4,858/4,858 keys/strings, mean same-key r=1.0000, match rate=1.000, best offset k=0; Case 1. Details: `crossmatch/YSD/metrics.json`.
