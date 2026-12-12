# Rebuild plan for verified fixation-locked epochs

## Required inputs

No rebuild is possible from the files currently present in this workspace. The inventory found only the derived `data/zuco_eeg_dataset.h5`, its downstream cache, notebooks/scripts that read it, and a prospective continuous-HDF5 schema in the read-only research copy. No matching original per-subject `.mat`, `.set`, `.vhdr`, `.fif`, `.edf`, or source EEG HDF5 was found locally.

Before a rebuild, obtain and archive:

1. The exact ZuCo 2.0 normal-reading EEG source/preprocessed files for each of the 18 participants, with OSF file identifiers, names, sizes, hashes, session/task labels, sampling rate, channel order, reference, units, filters, and artifact-rejection provenance.
2. Per-run fixation/event tables with sample indices or high-resolution onset/offset times; subject/session/run IDs; sentence and word IDs/text; fixation duration; first-pass/regression flags; rejected-event flags; and a documented link from event rows to EEG samples.
3. The 105-channel location/name mapping matching those signals, and the exact sentence/token text used to create the current labels.
4. The missing historical converter/config, if recoverable, including its epoch start/end definition, resampling, padding/cropping, and edge-event policies. If it is not recoverable, pre-register the epoch window from a cited ZuCo 2.0 protocol before extracting any epochs; do not infer it from the 250-sample cache.

The project notes point to the OSF landing page `https://osf.io/2urht/` and `chanlocs105.mat`, but do not contain per-participant filenames or sizes. Exact OSF file IDs, per-subject files, and approximate download size are therefore **unverified**. The public acquisition rate of 500 Hz is mentioned in the paper/project audit, but the effective rate of the files to be downloaded must be read from and checked against the exact preprocessed files.

## Proposed extraction and alignment audit

1. Freeze the downloaded file list and SHA-256 hashes, and keep source files immutable. Record the task/session and exact file-to-subject mapping.
2. Verify each EEG matrix's shape, numeric units, sample rate, channel names/order, timebase, gaps, and preprocessing. Confirm the fixation table's clock/sample convention and any synchronization offsets.
3. Independently reconstruct event rows from the original annotations. Normalize token text only with a documented rule; retain raw text. Resolve punctuation, skipped/compound words, regressions, repeated fixations, blinks, invalid events, and missing word positions through explicit keyed joins on subject/session/run/sentence/word/fixation identifiers. Never join by row order alone.
4. Use the exact documented/pre-registered fixation-locked window in physical time. At verified sampling rate `fs`, convert bounds `t_start,t_end` to sample offsets using the documented inclusive/exclusive convention. Record both values in seconds and sample indices. Keep baseline correction, filtering, and referencing explicit. If a 250-sample tensor is required, resample only after the physical-time epoch is defined and save the resampling ratio/filter.
5. Emit one row per retained event with the source event key, source EEG file hash, onset sample, window bounds, word text/ID, sentence/task/session IDs, duration, rejection reason/status, and a mapping-audit record. Preserve auxiliary timing/event arrays in HDF5; write sampling rate, units, channel names, window, filter, and code/config hashes as attributes/sidecars.
6. Run alignment tests before model fitting: hand-check sampled joined epochs against event tables, inspect first/last-word boundaries, counts of missing/repeated/out-of-order positions, and compare adjacent event/word shifts. Have an independent reviewer reproduce a small sample from raw files.
7. Reuse the existing Phase 3 subject-disjoint participant assignments and construct vocabularies from training participants only, retaining their saved minimum-frequency and vector-availability rules. For alignment diagnostics, also reuse the fixed 70/15/15 sentence-disjoint split from Stage 1. Do not use test participants or test labels to choose windows, normalization, vocabulary, or checkpoints.

## Size and compute estimate

The workspace contains no source-file inventory or file sizes, so download size is **unverified** and cannot be estimated responsibly from the 250-sample cache. Once the OSF listing is inspected, sum the exact file sizes for the 18 matching subject/session files plus fixation/event files and channel maps; report the list and total before downloading. Do not download until the user approves.

Compute is also dependent on source format and preprocessing. The practical estimate should be made after reading the file inventory: one CPU-only pilot subject/run can measure load, filtering, epoching, resampling, and output size, then scale by the number of matching runs. No neural model grid is needed for the rebuild audit. A small verified extraction and integrity/alignment pass should precede any decoder. Stage 1 diagnostics were short CPU/GPU-light ridge runs; the source-data processing time is not measurable from the available files.

## Existing local work and approval point

The local cache can support Stage 1 controls and the structural HDF5 inventory only. It cannot regenerate timing or fixation metadata. The read-only `Bisma_Research_Copy` verified-band exporter requires a different continuous event-aligned HDF5 input and is not a converter for this cache. No files were downloaded or modified for this plan. Ask the user before downloading any OSF data.

## Step 3 status (5 lines)

- No rebuild was run and no source files were downloaded.
- The existing cache is insufficient to reconstruct fixation times or physical epoch bounds.
- Required subject files, event tables, exact sampling rate, channel mapping, and epoch convention are listed above.
- Source-download size and processing estimate remain unverified until an OSF inventory and one pilot file are reviewed.
- Next: obtain a verified file listing and ask the user before any download; current blocker is missing source timing data.
