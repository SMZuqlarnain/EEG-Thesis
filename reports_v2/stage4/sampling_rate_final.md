# Stage 4 timing resolution

## Verdict

**Verified for the supplied ZuCo 2.0 normal-reading MATLAB files: EEG sampling is 500 Hz (2 ms/sample), and the cache's 250-sample axis spans 500 ms.** This conclusion combines two independent documentation sources with the in-file segment-duration relation and exact source-to-cache cross-match. The physical span applies to the allocated sample axis; the stored signal portion of each row is shorter for segments below 250 samples because the cache zero-pads, and longer segments are cropped at 250 samples.

## Documentation and in-file evidence

- The ZuCo 2.0 paper, §3.5 Data acquisition, states that EEG was recorded at 500 Hz with a 0.1–100 Hz acquisition bandpass. Its §3.6 describes Automagic preprocessing, synchronization of EEG and eye tracking, fixation-onset locking, and band-feature extraction from continuous EEG. It does not report a downsampling step for the provided MATLAB fields. See [Hollenstein et al. (2020), paper, pp. 141–143 / §§3.5–3.6](https://aclanthology.org/2020.lrec-1.18.pdf).
- The OSF project's **Data format** wiki explicitly states that word-level eye-tracking durations are stored in samples at a 0.5 kHz rate (one stored unit is 2 ms). It describes `rawEEG` as pre-feature-extraction EEG and says each repeated fixation on a word contributes a separate raw segment. See [ZuCo 2.0 OSF Data format wiki](https://osf.io/s3nrk/) and the [OSF home wiki](https://osf.io/kw2df/), which identifies the MATLAB files and links the recording/preprocessing scripts.
- The paper reports FFD in milliseconds and Figure 6 shows the reading-time measures on a millisecond axis. The OSF data-format wiki clarifies that the raw MATLAB duration fields are in 2 ms sample units. The four source files confirm the mapping: for usable exactly-one-fixation words, raw segment sample count is exactly stored FFD + 1; median segment/stored-unit ratios are 1.0078–1.0108, with a fitted slope approximately 1 sample per duration unit and a one-sample intercept. This agrees with one EEG sample per 2 ms duration unit, not 1 kHz.
- Stage 2 direct cross-matches verify the cached epoch is the first rawEEG fixation segment, first-250-sample crop, zero-pad if shorter, for YAC/YSL/YTL/YDR; all 18,013 rows match at r=1.0, best offset k=0. Thus the cache time-axis has 250 samples × 2 ms = **500 ms**.

Stored one-fixation FFD medians are 103, 115, 129, and 93 units (YAC, YSL, YTL, YDR), corresponding to 206, 230, 258, and 186 ms. These are consistent with the expected reading-fixation scale; average reading fixation durations are commonly around 200–250 ms ([Rayner, 1998 review summary](https://pubmed.ncbi.nlm.nih.gov/6227700/)). This plausibility check supports, but is not needed to establish, the unit conversion documented in the OSF wiki.

## Preprocessing and remaining limits

The paper describes Automagic cleaning/artifact rejection and synchronized fixation-onset analyses. It does not state that the supplied per-word rawEEG arrays were downsampled; the official wiki's 2 ms duration tick plus exact one-sample-per-tick relation provides direct evidence that these segments retain 500 Hz sampling. The paper says the EEG acquisition bandpass was 0.1–100 Hz; this is an acquisition specification, not a complete description of every final preprocessing filter. Exact filter settings, whether any individual subject/field received a special resampling operation, voltage units in the MATLAB rawEEG arrays, and the conversion-script implementation remain undocumented locally. These do not overturn the 500 Hz conclusion for the files checked, but should remain noted.

The 250 sample dimension is a 500 ms allocated axis beginning at the first fixation segment's start. It is not a 500 ms continuous measurement for every row: short segments are zero-padded and long segments are cropped. No pre-fixation baseline is included in the cached array. Sampling rate and sample-axis duration are therefore **verified**; the fraction of each row containing actual fixation EEG varies by the true segment length.

## Reproducible evidence files

The source documentation review is summarized in `timing_documentation_metrics.json`; the local segment/duration distributions are in `../stage3/sampling_rate_metrics.json`; source/cache transformation evidence is in `../stage2/crossmatch_all.md` and per-subject `../stage2/subjects/<ID>/metrics.json`.
