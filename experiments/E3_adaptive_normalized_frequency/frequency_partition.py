"""Fixed normalized-frequency partition for 250-sample epochs.

This is the E2 partition, copied so E3 does not edit the E2 experiment.
The functions match ``experiments/E2_fixed_normalized_frequency/preprocessing.py``.
Audit checks that the bin sets are identical.

Frequencies are cycles per sample on the real FFT grid. They are not
physical frequencies, and the regions are not named EEG rhythms.

The partition reuses the four-region split already defined by
``e2.pipeline.cycles_per_sample_split``. That function was written before
this experiment and was not fit to validation or test performance. For
250 samples it is the same split as four equal intervals of the open-closed
positive axis (0, 0.5].
"""

from __future__ import annotations

import numpy as np
import torch

N_TIMES = 250
N_REGIONS = 4
BIN_SPACING = 1.0 / N_TIMES
# Equal intervals of (0, 0.5]. 0.5 is the Nyquist bin in cycles per sample.
INTERVAL_EDGES = (0.0, 0.125, 0.25, 0.375, 0.5)
NYQUIST_CYCLES_PER_SAMPLE = 0.5


def normalized_frequency_axis(n_times: int = N_TIMES) -> np.ndarray:
    """One-sided DFT grid, k / n_times, for k = 0 ... n_times // 2."""
    if n_times != N_TIMES:
        raise ValueError(f"E2 is defined for {N_TIMES} samples, received {n_times}.")
    return np.fft.rfftfreq(n_times, d=1.0).astype(np.float64)


def region_bin_indices(n_times: int = N_TIMES) -> list[np.ndarray]:
    """Return the DFT bin indices belonging to each fixed region.

    Bin 0 is the DC bin and is not assigned. The Nyquist bin is assigned
    to the last region. Every remaining positive bin is assigned once.
    """
    freqs = normalized_frequency_axis(n_times)
    regions = []
    for low, high in zip(INTERVAL_EDGES[:-1], INTERVAL_EDGES[1:]):
        # (low, high]: DC fails ``freqs > 0`` when low is 0.
        selected = np.flatnonzero((freqs > low) & (freqs <= high))
        if selected.size == 0:
            raise ValueError(f"Region ({low}, {high}] contains no FFT bins.")
        regions.append(selected.astype(np.int64))
    assigned = np.concatenate(regions)
    expected = np.arange(1, n_times // 2 + 1, dtype=np.int64)
    if assigned.size != expected.size or not np.array_equal(np.sort(assigned), expected):
        raise ValueError("Normalized-frequency regions do not cover each positive bin once.")
    if len(set(assigned.tolist())) != assigned.size:
        raise ValueError("A normalized-frequency bin was assigned twice.")
    return regions


def partition_records(n_times: int = N_TIMES) -> list[dict]:
    """Serializable description of the fixed regions."""
    freqs = normalized_frequency_axis(n_times)
    records = []
    for index, bins in enumerate(region_bin_indices(n_times)):
        low_edge = float(INTERVAL_EDGES[index])
        high_edge = float(INTERVAL_EDGES[index + 1])
        first = int(bins[0])
        last = int(bins[-1])
        records.append(
            {
                "region_id": f"R{index}",
                "legacy_name_in_e2_pipeline": f"cycles_per_sample_band_{index}",
                "physiological_name": None,
                "interval_low_exclusive_cycles_per_sample": low_edge,
                "interval_high_inclusive_cycles_per_sample": high_edge,
                "interval_low_exclusive_fraction_of_nyquist": low_edge / NYQUIST_CYCLES_PER_SAMPLE,
                "interval_high_inclusive_fraction_of_nyquist": high_edge / NYQUIST_CYCLES_PER_SAMPLE,
                "first_bin_index": first,
                "last_bin_index": last,
                "n_bins": int(bins.size),
                "bin_indices": [int(k) for k in bins.tolist()],
                "first_bin_cycles_per_sample": float(freqs[first]),
                "last_bin_cycles_per_sample": float(freqs[last]),
                "first_bin_fraction_of_nyquist": float(freqs[first] / NYQUIST_CYCLES_PER_SAMPLE),
                "last_bin_fraction_of_nyquist": float(freqs[last] / NYQUIST_CYCLES_PER_SAMPLE),
            }
        )
    return records


def region_mask_tensor(n_times: int = N_TIMES) -> torch.Tensor:
    """Float mask of shape (n_regions, n_rfft_bins). DC stays zero in every row."""
    n_freq = n_times // 2 + 1
    mask = torch.zeros(N_REGIONS, n_freq, dtype=torch.float32)
    for row, bins in enumerate(region_bin_indices(n_times)):
        mask[row, torch.as_tensor(bins, dtype=torch.long)] = 1.0
    return mask


def decompose_regions(x: torch.Tensor, n_channels: int, window: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Split a batch into fixed normalized-frequency time series.

    Parameters
    ----------
    x:
        ``(batch, time, channel)`` or ``(batch, channel, time)``.
    window:
        Length-``time`` window. E2 uses a rectangular window of ones. A
        symmetric Hann window was measured and rejected: a cosine at bin 1
        then has its largest coefficient on the excluded DC bin.
    mask:
        ``(n_regions, n_rfft_bins)`` with DC equal to zero in every row.

    Returns
    -------
    torch.Tensor
        ``(batch, n_regions, channel, time)``. Each row is the inverse real
        FFT of the complex bins retained for that region. Magnitude and phase
        inside the region are both kept. Power is not collapsed to a scalar,
        and no logarithm is applied.
    """
    if x.ndim != 3:
        raise ValueError(f"Expected a batch of epochs, received shape {tuple(x.shape)}.")
    if x.shape[-1] == n_channels and x.shape[1] != n_channels:
        x_channel_time = x.transpose(1, 2)
    elif x.shape[1] == n_channels:
        x_channel_time = x
    else:
        raise ValueError(
            f"Cannot find {n_channels} channels in shape {tuple(x.shape)}."
        )
    if x_channel_time.shape[-1] != window.numel():
        raise ValueError(
            f"Epoch length {x_channel_time.shape[-1]} does not match the window length {window.numel()}."
        )
    # The FFT stays in float32. The window and the region masks are fixed constants.
    with torch.autocast(device_type=x_channel_time.device.type, enabled=False):
        windowed = x_channel_time.float() * window.float().view(1, 1, -1)
        spectrum = torch.fft.rfft(windowed, dim=-1)
        masked = spectrum.unsqueeze(1) * mask.to(dtype=spectrum.dtype).view(1, mask.shape[0], 1, -1)
        batch, n_regions, channels, n_freq = masked.shape
        restored = torch.fft.irfft(masked.reshape(batch * n_regions * channels, n_freq), n=window.numel(), dim=-1)
        restored = restored.reshape(batch, n_regions, channels, window.numel())
    return restored
