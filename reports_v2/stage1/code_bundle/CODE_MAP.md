# Code map

This bundle is a source-only review copy made from the current `EEG_Thesis` checkout at baseline commit `5d9a399ee5d56b5d493d4f8d6dc50632a05ac221`.

- `models/broadband.py`: E1 broadband EEG encoder and retrieval model.
- `models/proposed.py`: shared temporal branches, frequency/adaptive fusion blocks, and subject adversary components.
- `experiments/E2_fixed_normalized_frequency/model.py`: E2 fixed normalized-frequency model.
- `experiments/E3_adaptive_normalized_frequency/model_e3.py`: E3 adaptive normalized-frequency model.
- `experiments/E5_subject_invariant_adaptive/model_e5.py`: E5 subject-invariant adaptive model.
- `experiments_v2/phase3/cv_models.py`: model factory and R0-R3 regional variants used by the subject-disjoint CV runner.
- `e1_v2/train.py`: E1 training loop and prototype/classification training logic.
- `experiments_v2/phase2/train_e1_recipe.py`: v2 recipe loop, train-only channel normalization, and auxiliary losses.
- `experiments/E2_fixed_normalized_frequency/objective.py`: losses and training objective components.
- `models/metrics.py`: ranking metrics (including MRR and top-k), semantic metrics, subject reports, and majority/reference baselines.
- `experiments/E2_fixed_normalized_frequency/metrics.py`: v2 candidate evaluation and majority baseline helpers.
- `e1_v2/evaluate.py`: top-1/top-5, ranking, per-subject, and diagnostic evaluation.
- `experiments_v2/phase3/train_cv_model.py`: subject split candidate vocabularies, evaluation, majority baseline, normalization and ridge/neural evaluation loops.
- `models/data.py`: HDF5 table reading, cached epoch loading, vocabulary/prototype assembly, and target encoding.
- `experiments/E2_fixed_normalized_frequency/data_bundle.py`: fixed-frequency experiment data bundle and integrity checks.
- `experiments_v2/phase3/prepare_folds.py`: fold construction using participant partitions and validation-selected vocabulary/prototypes.
- `experiments_v2/sanity/common.py`: shared utility functions for the v2 sanity controls.

The bundle does not include the HDF5, checkpoints, caches, or derived `.npz` arrays.

## Added source files

- `experiments/E2_fixed_normalized_frequency/train.py`: E2 training loop.
- `experiments/E3_adaptive_normalized_frequency/train_e3.py`: E3 training loop.
- `experiments/E5_subject_invariant_adaptive/train_e5.py`: E5 training loop.
- `experiments/E2_individual_normalized_regions/train_regions.py`: R0-R3 individual-region training loop.
- `experiments_v2/phase3/run_phase3_suite.py`: v2 experiment launcher.
- `experiments_v2/phase3/tune_ridge_validation.py`: validation-only ridge alpha selection.
- `scripts/03_subject_split.py`: original participant split generation.
