# Provenance search and status

## Scope and method

Read-only search covered the `EEG_Thesis` project, sibling `Bisma_Research_Copy` (not modified), the rest of `C:\Users\syeds\Desktop\Files`, and likely source-data extensions in `C:\Users\syeds\Downloads`. Search terms included `h5py`, `create_dataset`, HDF5 writes, MATLAB loaders (`scipy.io`, `mat73`, `.mat`), `resample`, `decimate`, `epoch`, `fixation`, `FRP`, `ZuCo`, OSF, and source metadata terms. No data was downloaded.

## Candidate files found

| Path | What it does | Relevance |
|---|---|---|
| `EEG_Thesis/models/data.py` | Reads `/eeg`, `/subject`, `/sentence_id`, `/word_id`, `/word`; builds/loads a cache and encodes labels. | Downstream reader only; does not create the HDF5. |
| `EEG_Thesis/scripts/01_inspect_dataset.py`, `02_dataset_quality.py`, `05_frequency_analysis.py`, `08_prepare_e2.py` | Inspect the existing file, summarize signal/labels, plot cycles per sample, and guard against unverified Hz filters. | Readers/diagnostics only; no conversion from original ZuCo data. |
| `EEG_Thesis/experiments_v2/sanity/s2_alignment_audit.py` | Checks stored key uniqueness, word-ID ordering within subject/sentence groups, and vocabulary-to-word consistency. | Verifies internal label consistency; does not compare fixation events to EEG. |
| `EEG_Thesis/EEG_to_text2.ipynb` | Opens the finished root HDF5 for modeling/data exploration. | Reader only. |
| `EEG_Thesis/EEG_Fast_Training.ipynb`, `EEG_Fast_Training_v2.ipynb`, `EEG_Fast_Training_v3.ipynb`, `EEG_E1_Adaptive_Semantic_Decoding.ipynb` | Open the finished HDF5, construct datasets/caches, and train/evaluate models. | Readers only; no source `.mat` loader or HDF5 conversion code found. |
| `Bisma_Research_Copy/EEG_Thesis/scripts/12_prepare_verified_band_epochs.py` | Reads a *continuous* event-aligned source HDF5 plus SHA-bound provenance; filters and extracts declared fixed physical-time epochs, then writes a new band-epoch HDF5. | A later prospective rebuild tool, not the missing converter. It explicitly says the current 250-sample HDF5 is not acceptable as input. In the read-only copy only; not run or copied into this project. |
| `Bisma_Research_Copy/EEG_Thesis/docs/verified_source_h5_schema.md` | Defines the continuous HDF5 contract and provenance sidecar required by the preceding script. | Design/schema note, not raw-data conversion history. In the read-only copy only. |
| `Bisma_Research_Copy/EEG_Thesis/data/source_provenance_template.json` | Template for source provenance sidecar. | Empty/template metadata, not evidence for the current cached file. |
| `Bisma_Research_Copy/EEG_Thesis/reports/E2_sampling_rate_provenance/dataset_metadata_inventory.json` and `sampling_rate_audit.md` | Prior read-only inventory and timing/provenance analysis. | Useful saved audit artifacts; not a source-data writer. |

Search also found duplicate notebook copies under `Bisma_Research_Copy` and HDF5 copies at `Bisma/zuco_eeg_dataset.h5` and `Bisma_Research_Copy/zuco_eeg_dataset.h5`; the saved audit records these as byte-identical to `EEG_Thesis/data/zuco_eeg_dataset.h5`. No original `.mat`, `.set`, `.vhdr`, `.fif`, `.edf`, or source EEG `.h5/.hdf5` files were found in the searched workspace/download folder. The Downloads folder contains an EEG-to-text presentation but no source-data file matching these extensions or names.

## Verified and unverified

**Verified from the saved HDF5 inspection and internal consistency audits:** the file has 79,509 rows, 105 channels, 250 samples per row, 18 participant blocks, 349 stored sentence IDs, and no root/dataset attributes. Stored participant, sentence, word-position, and word arrays are internally aligned by row length. Duplicate subject/sentence/word-position keys: 0. Per-sentence word IDs are strictly increasing in the existing S2 audit. The 105-channel count and participant IDs agree with the prior offline ZuCo 2.0 comparison.

**Unverified:** effective sample rate; epoch duration and time origin; whether each row is a crop, pad, or resampling of fixation EEG; filtering/reference/units; task and fixation-retention criteria; exact source EEG to event mapping; whether rows are one word early/late; complete missing-word-index counts; channel identity/order; sentence text; why only these rows/fixations were retained. The available metadata cannot settle these.

The external acquisition rate of 500 Hz is reported in the prior project audit as a published ZuCo 2.0 fact. It is not verified for these fixed 250-sample arrays.

## Files needed to rebuild fixation-locked epochs

1. ZuCo 2.0 per-participant preprocessed files for the matching normal-reading sessions, with the exact source-data version/hash. The project audit identifies the OSF landing page `https://osf.io/2urht/` and the OSF channel map `chanlocs105.mat`, but no per-subject OSF filenames or file sizes are present in local documentation.
2. Per-subject/run EEG and event/fixation tables that provide word text, sentence ID, word ID, fixation onset and offset sample indices/times, task/run identity, and rejected/retained fixation markers.
3. Sampling rate from the exact preprocessed files and preprocessing documentation (filter, reference, units, artifact rejection, channel ordering/mapping).
4. The original conversion script/config or a documented, predeclared physical-time epoch start and duration, plus any resampling/padding/cropping details needed to reproduce the cached 250 samples.
5. Source sentence/token text and mapping rules for punctuation, skipped words, repeated fixations, and missing/invalid epochs.

No OSF file inventory or file sizes can be determined from the local docs; these are **unverified** until the OSF file listing and downloads metadata are inspected. No source data was downloaded.

## Step 1 status (5 lines)

- Searched the project, read-only research copy, workspace files, and Downloads for writers, source loaders, and EEG/MAT data; no converter for the cached HDF5 was found.
- Existing saved inventory: 5 datasets, 79,509 rows, 105 channels, 250 samples, 18 participant blocks, no timing/event metadata.
- Existing S2 audit: 0 duplicate keys and 0 sentence groups with non-increasing word IDs; fixation-to-label alignment remains unverified.
- No source OSF file list or sizes were available locally; no downloads were made.
- Stage 1 used the supplied Python 3.11.9 environment; C1 passed, and redesigned C2/C3/C3b plus C4 are summarized in `controls_results.md`. Rebuild plan is `rebuild_plan.md`; no download was made.
# Source-file follow-up (2026-12-12)

The original search below records that no source file was local at the time. One YAC NR OSF MATLAB file has since been added to `data/source_pilot/` and analyzed read-only. The direct cross-match verifies source/cache word-key alignment for YAC (Case 1; 3,269/3,269 rows, best k=0, 100% above-null match rate, crop/pad mean r=1.0000). It does not verify the other 17 participants, a physical sample rate, or a duration in milliseconds. See [`pilot/YAC/report.md`](pilot/YAC/report.md) and [`rebuild_plan_update.md`](rebuild_plan_update.md). The source file is ignored by Git.

