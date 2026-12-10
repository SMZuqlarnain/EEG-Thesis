# Sampling-rate provenance audit

Classification: **Unverified**.

The ZuCo recordings were acquired at 500 Hz. The effective sampling rate of the 250-sample epochs in `zuco_eeg_dataset.h5` cannot be established. No filter was applied and E2 was not trained. The HDF5 file was opened read-only.

## Dataset inspection

Two copies were read:

- `EEG_Thesis/data/zuco_eeg_dataset.h5`
- `zuco_eeg_dataset.h5` at the Bisma project root

Both are 3,570,558,218 bytes and have SHA-256 `cf05608d04da4ca42e0c81711d0175fe7a4858464f1f02932d3af0df53c43a23`. They are the same file. The hierarchy is five root datasets and no groups. Root attributes are empty. Every dataset attribute dictionary is empty. There is no user block.

| Dataset | Shape | dtype | Other metadata |
|---|---|---|---|
| `eeg` | 79,509 × 105 × 250 | float32, gzip level 4, chunks (2485, 4, 8) | no dimension scale, no units, no sampling rate |
| `sentence_id` | 79,509 | int32 | values 0…348, 349 distinct |
| `word_id` | 79,509 | int32 | values 0…52, 53 distinct |
| `subject` | 79,509 | variable-length bytes | 18 IDs, each in one contiguous block |
| `word` | 79,509 | variable-length bytes | word strings, including punctuation attached to some tokens |

The 18 IDs are YAC, YAG, YAK, YDG, YDR, YFR, YFS, YHS, YIS, YLS, YMD, YMS, YRH, YRK, YRP, YSD, YSL, and YTL. Row counts are not equal. From `EEG_Thesis/results/dataset_quality.json`, YAK has 2,954 rows and YSL has 5,641. The first stored words are the opening of a Wikipedia-style sentence ("Henry Ford, with son Edsel, founded Ford Foundation in 1936").

Absent from the file: sampling rate, timestamps, event markers, epoch onsets, epoch durations, channel names, channel locations, physical units, filter settings, reference, task label, and preprocessing notes.

The first epoch is finite, with values about −11.6 to 18.9 and a standard deviation of about 1.39. That scale is compatible with EEG that has already been scaled. It does not identify the sample interval.

The 250 samples are a fixed length shared by every epoch. Because subject totals differ, the equal length is not the natural length of each fixation. The file does not say whether the axis was cropped, padded, or resampled. Duration cannot be computed from the count of samples.

## Provenance inside this project

Searched the Bisma tree for MATLAB, EEGLAB, MNE, EDF, FIF, and BrainVision files, and for `resample`, `resample_poly`, `decimate`, `Raw.resample`, `sfreq`, and `sampling_rate` in the project Python. There is no writer of `zuco_eeg_dataset.h5`. The notebooks `EEG_to_text2.ipynb`, `EEG_Fast_Training.ipynb`, `EEG_Fast_Training_v2.ipynb`, `EEG_Fast_Training_v3.ipynb`, and `EEG_E1_Adaptive_Semantic_Decoding.ipynb` open the finished file. They do not build it.

Downstream steps that do exist, and that do not set a rate:

- `EEG_Thesis/models/data.py` demeans each trial across time and later z-scores each trial and channel. The cache note in `data/cache/eeg_cache_meta.json` says "per-trial per-channel time demean; no frequency filter".
- `EEG_Thesis/scripts/01_inspect_dataset.py` records `sampling_rate_hz: null`.
- `EEG_Thesis/scripts/05_frequency_analysis.py` plots cycles per sample and states that Hertz labels are withheld.
- `EEG_Thesis/e2/pipeline.py` refuses a Hertz filter unless the caller passes a rate verified for this array. `scripts/08_prepare_e2.py` records that refusal in `results/E2_frequency_metadata.json` and does not train.

`e2/pipeline.py` stores 500 Hz only as a published acquisition fact. That assignment is explicitly not applied to this array.

## External documentation, kept separate from this file

ZuCo 2.0, Hollenstein et al., LREC 2020, https://aclanthology.org/2020.lrec-1.18.pdf:

- 18 participants. Table 1 lists the same 18 IDs as this file, including YTL.
- EEG acquired at 500 Hz, bandpass 0.1–100 Hz, 128-channel EGI HydroCel, reference Cz.
- 105 of those electrodes were kept for scalp analysis. Nine EOG channels were used for artifact removal and 14 neck and face channels were discarded.
- 739 Wikipedia sentences: 349 normal reading and 390 task-specific reading.
- Data release: https://osf.io/2urht/, raw and Automagic-preprocessed, plus the recording scripts. Those files are not in this project.
- Word-level `rawEEG` in the OSF benchmark description is preprocessed EEG during each fixation, shaped channels by a variable number of samples. It is not a fixed 250.

ZuCo 1.0, Hollenstein et al., Scientific Data 2018, doi:10.1038/sdata.2018.291, https://www.nature.com/articles/sdata2018291:

- 12 participants, so it is not this participant list.
- The same 500 Hz acquisition and the same 105-scalp-channel selection.
- Automagic 1.4.6: high-pass 0.5 Hz, notch 49–51 Hz (`pop_eegfiltnew`), EOG regression, MARA, spherical interpolation. The paper does not say this step resamples.
- One documented fixation epoch is 600 ms before onset to 1,000 ms after, which is 1,600 ms and 800 samples at 500 Hz.

The 105-channel count therefore agrees with the papers. An earlier note in this project treated 105 versus 128 as a reason to reject the ZuCo identity. That comparison used the acquisition montage rather than the analysis montage. Channel count is not the obstacle. The obstacle is the fixed 250-sample axis and the missing conversion record.

This file is consistent with a word-level extract from the ZuCo 2.0 participants. Three hundred and forty-nine sentence IDs match the normal-reading sentence count, and the opening text is a Wikipedia sentence of the kind used in that corpus. It is not the full ZuCo 2.0 word table: the paper describes 15,138 words across 739 sentences per participant, whereas this file has 79,509 rows in total, about 4,417 per participant on average. Which fixations were kept is not recorded.

A public conversion such as the Hugging Face EEG-to-text sentence export states that it keeps native length and does not resample, and it stores a `sampling_rate_hz` field. This HDF5 has neither variable length nor that field, so that export is not the file under audit. No searched source documents an operation that writes exactly these 79,509 × 105 × 250 arrays.

## Why the rate cannot be recovered from the array

There is no time stamp, onset, or event latency to divide by a sample index. Amplitude does not encode the sample interval. A fixed count of 250 samples is compatible with a 500 ms crop at 500 Hz, a 1,000 ms epoch at 250 Hz, a resampled fixation of some other duration, or a padded window. Those alternatives are not distinguishable from the dimensions. Choosing among them would be an assumption about epoch length, which this audit does not make.

The spectrum in `results/frequency_diagnostic.json` has a peak at 0.1 cycles per sample. At 500 Hz that bin would be 50 Hz. At any other rate it would be a different frequency. The same peak is also what a residual of the published 49–51 Hz notch would look like only if this axis were still 500 Hz. The diagnostic used 64 epochs per participant, and the step that forced the length to 250 is unknown. The peak is recorded as a property of the array. It is not used as a measurement of the sampling rate.

Lag-1 autocorrelation, reported in `results/dataset_quality.json`, shows that neighbouring samples are dependent. Any smoothly sampled waveform has that property. It does not identify Hertz.

## Classification

**Unverified.** The original ZuCo acquisition rate is 500 Hz, on the evidence of the two papers cited above. The effective rate of this HDF5 is not established, because the chain stops at an undocumented conversion from variable-length fixation EEG to a fixed 250-sample array, and the file itself stores no temporal metadata.

This is not "unknown": the recording rate of the identified corpus is documented. It is not "strongly supported" or "verified" for the current epochs: one missing stage is exactly the stage that could have changed the rate, and nothing independent measures the rate inside the file.

## E2 decision

Option B. Physiological frequency-band labels cannot yet be justified. E2 does not proceed with theta, alpha, beta, gamma, or any other Hertz filter. A frequency-normalized representation is technically defensible and is described in `e2_readiness_recommendation.md`. It supports statements about spectral shape on the sample grid. It does not support statements about named brain rhythms.

## Remaining information

Any one of the following would resolve the effective rate:

1. The script that created `zuco_eeg_dataset.h5`, with the resampling, cropping, or padding call and the rate before and after it.
2. The source `rawEEG` arrays for the same subject, sentence, and word, together with `EEG.srate` and the fixation sample indices or durations used to build each of the 79,509 rows.
3. Timestamps or onset indices stored for these rows.

Also still unresolved, and not required to refuse E2 but required before a strong description of the window: whether these rows are ZuCo 2.0 normal reading only, which fixations were kept, and whether the values are microvolts or an already scaled series. Channel names are not in the file; the OSF file `chanlocs105.mat` is the published map for the 105 electrodes and is not in this project.
