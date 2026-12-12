# Original ZuCo 2.0 source-file pilot

## Part B status: not run; no source file supplied

On 2026-12-11, `data/source_pilot/` was checked and contained no files (including hidden entries). Therefore there was no MATLAB file to open with `scipy.io.loadmat` or `h5py`.

No B1 structure, sampling rate, channel count, raw fixation EEG field, word/fixation count, or units/filter metadata can be reported. No cached/source sentence-key comparison, word-text match, fixation-selection rule comparison, or EEG cross-correlation was attempted. There is no match rate, offset estimate, or subject alignment verdict from a source pilot.

Per the task instruction, Parts B1–B4 and dependent Part C were skipped. The Stage 1 alignment verdict remains **unverified**, not Case 1–4. When the file is supplied, the exact subject MAT file and any associated event/fixation table, channel map, and file-level sampling-rate/protocol documentation will be needed. No data was downloaded and no file in `data/source_pilot/` was read or modified.
