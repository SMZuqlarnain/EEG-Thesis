"""Frequency-specific EEG pipeline with an explicit sampling-rate gate.

The HDF5 epochs do not store a sampling rate, a filter description, or
time stamps. Published ZuCo recordings were acquired at 500 Hz, but this
array is 105 channels by 250 samples from 18 participants. That shape does
not match the ZuCo 1.0 fixation epoch (128 channels, 1,600 ms, 800 samples
at 500 Hz) and it does not match the raw 128-channel ZuCo 2.0 recording.
The published rate is therefore not assigned to these epochs.

Nothing in this module labels a filter as delta, theta, alpha, beta, or gamma
unless the caller passes a verified sampling rate and sets names_are_physiological.
The default preparation script does not do that and does not train a model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

# Published acquisition facts. These describe the papers, not this HDF5 file.
PUBLISHED_ZUCO = {
    "zuco_1_2018": {
        "citation": "Hollenstein et al., Scientific Data 5:180291 (2018), doi:10.1038/sdata.2018.291",
        "participants_in_paper": 12,
        "channels_in_paper": 128,
        "sampling_rate_hz": 500,
        "acquisition_bandpass_hz": [0.1, 100],
        "example_fixation_window": "600 ms before fixation onset to 1000 ms after, 1600 ms, 800 samples at 500 Hz",
    },
    "zuco_2_2020": {
        "citation": "Hollenstein et al., LREC 2020, ZuCo 2.0",
        "participants_in_paper": 18,
        "channels_in_paper": 128,
        "sampling_rate_hz": 500,
        "note": "Participant count matches this file. Channel count and the 250-sample axis do not, so the rate is not inherited.",
    },
}

THIS_FILE = {
    "epochs": 79509,
    "channels": 105,
    "samples": 250,
    "participants": 18,
    "sampling_rate_hz_in_file": None,
    "time_stamps_in_file": False,
    "filter_description_in_file": False,
}


class SamplingRateError(RuntimeError):
    """Raised when a Hertz filter is requested without verified metadata."""


@dataclass(frozen=True)
class FilterRecord:
    representation: str
    sampling_rate_hz: float | None
    low_hz: float | None
    high_hz: float | None
    low_cycles_per_sample: float | None
    high_cycles_per_sample: float | None
    filter_type: str
    order: int
    phase: str
    edge_handling: str
    physiological_name: str | None
    names_are_physiological: bool

    def to_dict(self) -> dict:
        return asdict(self)


def assert_verified_sampling_rate(sampling_rate_hz: float | None, evidence: str | None) -> float:
    if sampling_rate_hz is None or evidence is None or not str(evidence).strip():
        raise SamplingRateError(
            "Refusing a Hertz filter. Pass a sampling rate and a short evidence string "
            "that says where that rate was verified for this array, not for the original ZuCo paper."
        )
    if sampling_rate_hz <= 0:
        raise SamplingRateError("Sampling rate must be positive.")
    return float(sampling_rate_hz)


def design_bandpass(
    low_hz: float,
    high_hz: float,
    sampling_rate_hz: float,
    evidence: str,
    order: int = 4,
    physiological_name: str | None = None,
    names_are_physiological: bool = False,
) -> tuple[np.ndarray, FilterRecord]:
    """Zero-phase Butterworth SOS. Requires verified sampling metadata.

    The physiological name is stored only when names_are_physiological is true.
    Otherwise the representation is labelled by its numeric cut-offs.
    """
    fs = assert_verified_sampling_rate(sampling_rate_hz, evidence)
    if physiological_name and not names_are_physiological:
        raise SamplingRateError(
            f"Refusing to label this filter as {physiological_name}. "
            "Set names_are_physiological only after the rate and the epoch window are verified."
        )
    if order < 1 or order % 2:
        raise SamplingRateError("Order must be a positive even integer so filtfilt sees an integer SOS order.")
    nyquist = fs / 2.0
    if not (0.0 <= low_hz < high_hz < nyquist):
        raise SamplingRateError(f"Cut-offs {low_hz}-{high_hz} Hz are outside [0, {nyquist}) at fs={fs}.")
    try:
        from scipy.signal import butter
    except ImportError as exc:
        raise SamplingRateError("scipy is required to design a Butterworth filter.") from exc
    sos = butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    record = FilterRecord(
        representation=physiological_name if names_are_physiological else f"{low_hz:g}-{high_hz:g}Hz",
        sampling_rate_hz=fs,
        low_hz=float(low_hz),
        high_hz=float(high_hz),
        low_cycles_per_sample=float(low_hz / fs),
        high_cycles_per_sample=float(high_hz / fs),
        filter_type="butterworth_sos",
        order=int(order),
        phase="zero-phase, scipy.signal.sosfiltfilt",
        edge_handling="sosfiltfilt default padding (odd reflection, padlen derived from the SOS)",
        physiological_name=physiological_name if names_are_physiological else None,
        names_are_physiological=bool(names_are_physiological),
    )
    return np.asarray(sos, dtype=np.float64), record


def apply_sos(epochs: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Apply a recorded SOS along the last axis. epochs are (trial, channel, time) or (trial, time)."""
    from scipy.signal import sosfiltfilt

    return sosfiltfilt(sos, np.asarray(epochs, dtype=np.float64), axis=-1).astype(np.float32)


def cycles_per_sample_split(n_times: int, n_bands: int = 4) -> list[FilterRecord]:
    """Document a scale-free partition. This is not a physiological filterbank.

    The records describe FFT bin ranges in cycles per sample. They are not
    applied to the training data by the preparation script, and they have no Hertz labels.
    """
    if n_times != 250:
        raise SamplingRateError(f"Expected 250 samples, found {n_times}.")
    freqs = np.fft.rfftfreq(n_times, d=1.0)
    # Drop the DC bin from the partition and split the remaining positive bins.
    positive = freqs[1:]
    edges = np.linspace(0, len(positive), n_bands + 1, dtype=int)
    records = []
    for band in range(n_bands):
        sl = positive[edges[band] : edges[band + 1]]
        records.append(
            FilterRecord(
                representation=f"cycles_per_sample_band_{band}",
                sampling_rate_hz=None,
                low_hz=None,
                high_hz=None,
                low_cycles_per_sample=float(sl[0]),
                high_cycles_per_sample=float(sl[-1]),
                filter_type="unapplied_fft_bin_partition",
                order=0,
                phase="not filtered; partition is descriptive only",
                edge_handling="not applicable",
                physiological_name=None,
                names_are_physiological=False,
            )
        )
    return records
