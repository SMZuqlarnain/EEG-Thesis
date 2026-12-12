# Original ZuCo 2.0 source-file pilot

The YAC normal-reading source file was obtained from OSF after checking its listed size and was analyzed read-only. Full B1–B4 results, structure inventory, word-key comparison, transform/null methods, correlation intervals, and the alignment verdict are in [`pilot/YAC/report.md`](pilot/YAC/report.md). Machine-readable results are in [`pilot/YAC/metrics.json`](pilot/YAC/metrics.json), with the exact run configuration and file identity in [`pilot/YAC/config.json`](pilot/YAC/config.json).

**Verdict: Case 1 for YAC.** All 3,269 cached YAC rows match source rawEEG at their same `(sentence_id, word_id)` key with best offset k=0. Under first-250-sample crop/end-zero-pad, mean per-epoch best-segment correlation is 1.0000; all 3,269 rows exceed the pooled source-random 99th-percentile threshold r=.3798 (100% match rate). Normalized word strings also match 3,269/3,269. This establishes the source label/data correspondence for YAC only. The physical sample rate and epoch duration are unverified, and the other 17 participants were not cross-matched.

OSF node-file ID: `5dd7ee02fbde36000c8f5645`; download ID: `6g23c`; local SHA-256: `0fbe472ed81fd80697c051e89d2af72ec12ebd2b4ec25f65ce47460aec26d8f5`. No additional source files were downloaded.
