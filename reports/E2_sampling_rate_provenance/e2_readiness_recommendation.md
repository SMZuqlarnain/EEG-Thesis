# E2 readiness

Decision: no-go for physiological frequency bands.

The effective sampling rate of `zuco_eeg_dataset.h5` is not verified. A filter specified in Hertz, and any label such as theta, alpha, beta, gamma, or 50 Hz line noise, would invent a time base the file does not contain. Do not assume 500 Hz. Do not design or apply those filters. Do not train E2.

## Recommended next step

Keep E2 untrained. If a frequency-aware model is still useful before the provenance gap is closed, use a frequency-normalized representation and name it that way.

The 250-sample axis has a discrete Fourier grid of `k/250` cycles per sample, for `k = 0 ... 125`. A band can be specified as a range of those bins, or as a fraction of the Nyquist rate of whatever the unknown sampling rate is. Those two descriptions are the same axis. They do not require a number in Hertz. The existing diagnostic in `EEG_Thesis/results/frequency_diagnostic.json` already uses this axis and does not label bands. A later model may take several such bands as input. The report of that model has to call them normalized bands, not brain rhythms.

That representation can support these claims:

- The epochs are not spectrally white. Neighbouring samples are dependent, and power is concentrated toward low cycles per sample.
- Participants have similar normalized spectral shapes. The existing between-subject correlation of log spectra is about 0.99 on a 64-epoch sample per participant.
- One normalized band can be compared with another inside this fixed window.

It cannot support these claims:

- That a band is theta, alpha, beta, or gamma.
- That a peak at 0.1 cycles per sample is 50 Hz, or any other Hertz value. That equality holds only if the rate is 500 Hz, which is the assumption under test.
- That the 250 samples last a known number of milliseconds.
- That the signal still contains the acquisition band of 0.1–100 Hz. The ZuCo papers already high-pass and notch-filter the public release, and the undocumented step that created the 250-sample axis may have cropped, padded, or resampled on top of that.
- That a difference between normalized bands is a difference in physiological oscillations rather than a difference in an unknown preprocessing chain.

## Limitations that remain even after a normalized analysis

Subject row counts range from 2,954 (YAK) to 5,641 (YSL). Every row still has 250 samples. The time axis was equalized by an operation this repository does not contain. A normalized spectrum describes that equalized axis. It does not recover the operation.

The sharp concentration of power near 0.1 cycles per sample, visible in `results/frequency_diagnostic.json`, is a property of these arrays. It is not a calibration tone and it is not a sampling-rate measurement.

## What would change the decision

A go decision needs one of the following, tied to these rows rather than to the ZuCo paper in general:

- The script that wrote `zuco_eeg_dataset.h5`, including the call that set the time axis to 250 and the sampling rate it used before and after that call.
- Or the source MATLAB `rawEEG` for the same subject, sentence, and word, with `EEG.srate` and the sample index or fixation duration used to build each row.
- Or timestamps, onset sample indices, or fixation durations stored with these 79,509 rows.

Until one of those exists, physiological E2 stays blocked.
