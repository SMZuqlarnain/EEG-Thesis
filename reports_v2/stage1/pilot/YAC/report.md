# YAC normal-reading source pilot

## B1. File structure and verified fields

The OSF v7.3 MATLAB file `resultsYAC_NR.mat` was opened read-only with h5py. OSF project: <https://osf.io/2urht/>. OSF node-file ID: `5dd7ee02fbde36000c8f5645`; download file ID: `6g23c`; listed and local size: 1,340,390,157 bytes. SHA-256: `0fbe472ed81fd80697c051e89d2af72ec12ebd2b4ec25f65ce47460aec26d8f5`.

| Structure | Verified contents |
|---|---|
| HDF5 root | `#refs#`, `sentenceData`; no root attributes |
| `sentenceData` | MATLAB struct, 349 × 1; fields `content`, `rawData`, `mean_t1`, `mean_t2`, `mean_a1`, `mean_a2`, `mean_b1`, `mean_b2`, `mean_g1`, `mean_g2`, their `_diff` counterparts, `word`, `omissionRate`, `allFixations`, `wordbounds` |
| `sentenceData.word` | Word-level struct fields include `content`, `fixPositions`, `nFixations`, `meanPupilSize`, `rawEEG`, `rawET`; FFD/SFD/TRT/GD/GPT measures; pupil-size measures; each of t1/t2/a1/a2/b1/b2/g1/g2 and corresponding `_diff` features for those measures |
| `sentenceData.allFixations` | Struct fields `duration`, `pupilsize`, `x`, `y`; first sentence has 22 entries |
| `sentenceData.rawData` | First sentence: float64, 4,760 × 105 |
| `sentenceData.word.rawEEG` | Word-indexed cell references to variable-length float64 matrices in samples × channels orientation. Example first word: 52 × 105. In cache-covered sentences, valid matrix segments range from 51 to 1,117 samples (median 104); five 1 × 1 placeholders were excluded from the valid channel-matrix count. |

The file contains 349 sentences and 4,951 word entries. `allFixations` contains 4,611 fixation records when counted from its `duration` arrays. The sum of word-level `nFixations` is 4,380; 3,274 word keys have `nFixations > 0` and rawEEG references. The two fixation counts differ, so the fixation table cannot be substituted for word-level fixation counts.

No explicit sample rate, time units, EEG units, filter settings, channel names/order, or onset timestamps were found in the file attributes or the inspected structures. `fixPositions`, `wordbounds`, `duration`, and `rawData` are present, but the file does not label them with a sample rate or a time origin. The 105-channel count is established from the rawEEG matrix dimensions; physical channel identities are unverified.

## B2. Comparison with cached HDF5

The cache contains 3,269 YAC rows. All 3,269 `(sentence_id, word_id)` keys exist in the source, and all 3,269 normalized word strings match exactly after lowercasing, normalizing curly apostrophes, and stripping leading/trailing ASCII punctuation. There were zero key misses and zero word-string mismatches among cached rows.

| Key set | Sentence IDs | Count |
|---|---|---:|
| Source MAT | 0–348 | 349 |
| Cached HDF5 | 0–200 and 300–348 | 250 |
| Source sentence IDs without cached rows | 201–299 | 99 |

Every cached row belongs to a source word with `nFixations > 0`, `FFD > 0`, `GD > 0`, and a rawEEG reference. Each of those four source rules selects the same 3,274 keys; the cache contains 3,269 of them and omits five: `(326,12)`, `(327,8)`, `(327,10)`, `(327,11)`, and `(327,14)`. Thus a positive-fixation/positive-duration/rawEEG inclusion rule is consistent with the cached keys, but the rule cannot be uniquely identified from these fields because their key sets are identical. No tested rule matches the cached row count exactly; five otherwise eligible keys are absent. All 1,682 omitted source word keys are not cache rows, but the majority have no qualifying fixation under these source measures.

## B3. Direct EEG cross-match

Each cache epoch was compared to source rawEEG segments for the same word and same-sentence offsets k ∈ {−2, −1, 0, +1, +2}. Channel order was kept identical; no blind channel permutation was searched. The metric is mean Pearson correlation across the 105 corresponding channels after per-channel time demeaning. The prespecified candidate transforms were: Fourier resample to 250 points; crop the first 250 samples (zero-pad at the end if shorter); and center crop/pad. The transform was selected descriptively by the highest mean k=0 cross-correlation on this one subject; it was not selected using labels or a predictive model.

| Transform | k | Cache epochs with candidate | Mean best-segment r [95% bootstrap CI] |
|---|---:|---:|---:|
| First-250 crop / end zero-pad | −2 | 1,973 | .0258 [.0179, .0333] |
| First-250 crop / end zero-pad | −1 | 1,867 | .0258 [.0176, .0335] |
| First-250 crop / end zero-pad | 0 | 3,269 | 1.0000 [1.0000, 1.0000] |
| First-250 crop / end zero-pad | +1 | 1,867 | .0221 [.0142, .0300] |
| First-250 crop / end zero-pad | +2 | 1,973 | .0235 [.0157, .0316] |

The k=0 best-segment correlation median is 1.0000; 5th percentile is 0.9999997 and the minimum is 0.9999993. The best candidate offset was k=0 for all 3,269 cache rows. Match rate was 100% (3,269/3,269) above the pooled source-random-segment 99th percentile, r=.3798. In the two separate nulls, 1,000 other-word/same-sentence draws had mean r=.0064, 95% range [−.3313, .3341], 99th percentile .4005; 1,000 other-sentence/same-subject draws had mean r=.0010, 95% range [−.2759, .2677], 99th percentile .3371. Source segments from other subjects were unavailable because only YAC was supplied. Bootstrap intervals above resample cache epochs within YAC; a one-subject file cannot provide a population-level subject interval.

The winning same-word source segment has 51–1,117 samples (median 103); 3,096/3,269 winning segments are shorter than 250 samples and 173 are at least 250. The high-correlation transform therefore supports this sample-index convention: keep the beginning of the rawEEG segment, truncate after sample 250 when longer, and zero-pad shorter segments to 250. This identifies a sample-domain operation, not a fixed physical-duration window. Sampling rate and milliseconds remain unverified. Fourier resampling and center crop do not reproduce the cache (their k=0 mean r is .0552 and −.0186, respectively).

## B4. Alignment verdict

**Case 1 for YAC: the cached EEG matches the same-word source rawEEG at k=0 with near-unit correlation and clear separation from neighboring-word and random-segment controls.** This verifies word-key alignment and the sample-domain crop/pad transform for the YAC cached rows. Best offset: k=0. Match rate: 100%. Estimated sample operation: first 250 samples, end-zero-padding shorter segments; physical epoch window and sampling rate: unverified.

This verdict applies only to YAC. The other 17 participants were not cross-matched, 99 source sentence IDs have no YAC cache rows, and five otherwise fixation-positive YAC word keys are absent from the cache. The source file does not document the physical sample rate, channel names, or onset time origin. Do not generalize the YAC verification to all subjects without checking that the same conversion was used consistently.

## Reproducible outputs

- `config.json`: input paths, OSF identifiers, SHA-256, seed, transforms, null count, and metric definition.
- `metrics.json`: complete field inventory, sentence-level counts, key/string comparisons, selection-rule comparisons, offset correlations and bootstrap intervals, null distributions, match details, and verdict inputs.
- `run_history.json`: superseded/failed attempts and the final successful run.
- Run from the project root: `& .\.research-venv311b\Scripts\python.exe experiments_v2\stage1\source_pilot_crossmatch.py --null-draws 1000`.
