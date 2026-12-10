# Sampling-rate and epoch-window audit

## Finding

The ZuCo 2.0 paper reports an **original EEG acquisition rate of 500 Hz**, a 0.1–100 Hz recording bandpass, a 128-channel EGI Geodesic HydroCel system, and Cz reference. It says that 105 scalp channels were used, with nine EOG channels used for artifact removal and 14 neck/face channels discarded. The same paper describes fixation-locked analyses and reports a −600 to +1000 ms FRP window ([Hollenstein et al., 2020, *ZuCo 2.0*](https://aclanthology.org/2020.lrec-1.18.pdf), sections 3.5–3.6 and 4).

The project HDF5 has shape `(79,509, 105, 250)`, no root or dataset attributes, and no timestamps, onset/offset samples, or sample-rate field. The local preprocessing code only reads those fixed epochs, demeans each trial/channel over the stored time dimension, and writes the cache; the script that converted the source data into 250 samples is not present. The fixed 250-sample axis therefore does not identify the effective rate, crop duration, padding, or resampling used to create this file.

## Decision

The **source recording rate is verified as 500 Hz for ZuCo 2.0**, while the **effective sample rate and physical time window of this particular HDF5 remain unverified**. Do not label its four equal DFT regions theta/alpha/beta/gamma and do not run physical-Hz filters on this array. Keep the labels as normalized DFT intervals (cycles per sample / fraction of Nyquist). A physiological-band experiment requires the missing conversion record or source fixation epochs with event times and sampling-rate metadata.

The published 500 Hz acquisition rate does not resolve the HDF5 conversion gap: 250 samples could represent several different durations or a resampled/padded epoch. No conversion is inferred from array length or spectral peaks.
