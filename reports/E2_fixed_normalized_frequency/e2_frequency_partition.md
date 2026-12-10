# E2 fixed normalized-frequency partition

These regions are not physiological EEG bands. They are not delta, theta, alpha, beta, or gamma, and they are not labelled in Hertz. The effective sampling rate of the 250-sample epochs is unverified, so a cycles-per-sample boundary is not a physical frequency.

## Axis

The real FFT of a 250-sample epoch has bins

\[
k = 0, 1, \ldots, 125, \qquad f_k = k / 250 \text{ cycles per sample}.
\]

The bin spacing is \(1/250 = 0.004\) cycles per sample. Dividing \(f_k\) by 0.5 expresses the same bin as a fraction of the Nyquist rate of this window. That fraction is not a frequency in Hertz.

## Rule

Positive frequencies are divided into four equal intervals of \((0, 0.5]\). The edges are 0, 0.125, 0.25, 0.375, and 0.5 cycles per sample, which are 0, 0.25, 0.5, 0.75, and 1 as fractions of the Nyquist rate. A bin belongs to the interval that contains its center. Every edge falls halfway between two bin centers, so the assignment does not split a bin.

This is the same assignment as `e2.pipeline.cycles_per_sample_split(250)`, which was written before this training run and was not applied to the data at the time. It was not chosen by inspecting validation or test accuracy. E3 should reuse these edges unless a later experiment writes a separate justification for changing them.

## Regions

| Region | Interval, cycles per sample | Fraction of Nyquist | Included bins | First center | Last center | Count |
|---|---|---|---|---|---|---:|
| R0 | (0, 0.125] | (0, 0.25] | 1–31 | 0.004 | 0.124 | 31 |
| R1 | (0.125, 0.25] | (0.25, 0.50] | 32–62 | 0.128 | 0.248 | 31 |
| R2 | (0.25, 0.375] | (0.50, 0.75] | 63–93 | 0.252 | 0.372 | 31 |
| R3 | (0.375, 0.5] | (0.75, 1] | 94–125 | 0.376 | 0.500 | 32 |

The counts are 31, 31, 31, and 32. The extra bin is the Nyquist bin. There is no leftover positive bin and no duplicated bin: \(31 + 31 + 31 + 32 = 125\).

## DC and Nyquist

The DC bin \(k = 0\) is not part of any region. The epochs are already time-demeaned per trial and channel. Multiplying by the Hann window can still create a DC coefficient, and that coefficient is discarded before the inverse FFT. The pre-training check compares the sum of the four region signals with the epoch after DC removal. A constant epoch stays out of every region.

The Nyquist bin \(k = 125\), at 0.5 cycles per sample and fraction 1 of the Nyquist rate, is included in R3. For an even length, that coefficient is real-valued in the one-sided FFT. The inverse FFT uses it in the usual way.

## What the model receives

The epoch is multiplied by a rectangular window of ones and then transformed with a one-sided real FFT. Each region keeps the complex FFT coefficients of its bins and sets the others to zero. The inverse real FFT produces a new 250-sample, 105-channel series. Phase inside the region is kept. No band power, log power, or second z-score is computed. The same mask is a constant tensor in the model. It does not depend on the participant or the split.

A symmetric Hann window was tried as a taper and rejected. After that taper, a cosine at bin 1 has a larger coefficient on the excluded DC bin than on bin 1, so the lowest positive bin would not keep its own peak. The rectangular window leaves each checked on-grid tone in one bin.
