# Individual normalized-frequency region results

## Design

Four independent models were trained, one for each fixed region R0–R3. Each model uses the same E1 encoder size, training objective, augmentation, optimizer schedule, 14/2/2 participant split, 629-word vocabulary, seed 42, and 20-epoch schedule. The model receives only that region's inverse-FFT reconstruction. Each checkpoint was selected by validation MRR. The test split was materialized after all four validation-selected checkpoints were saved.

The regions are equal intervals of the normalized DFT axis in cycles per sample. The file does not provide verified sampling rate or epoch duration, so they are not named theta, alpha, beta, or gamma bands.

## Test results

- **R0**, selected epoch 3: top-1 5.790%, top-5 18.151%, MRR 0.12290, macro-F1 0.000174, balanced accuracy 0.001590. It predicts only “the.”
- **R1**, selected epoch 1: top-1 5.790%, top-5 18.270%, MRR 0.12292, macro-F1 0.000174, balanced accuracy 0.001590. It predicts only “the.”
- **R2**, selected epoch 13: top-1 5.763%, top-5 18.111%, MRR 0.12255, macro-F1 0.000207, balanced accuracy 0.001592. It predicts four words; 96.91% of predictions are “the.”
- **R3**, selected epoch 13: top-1 5.790%, top-5 18.309%, MRR 0.12332, macro-F1 0.000216, balanced accuracy 0.001600. It predicts five words; 98.73% of predictions are “the.”

For reference, the majority predictor scores top-1 5.790% and top-5 18.455%. None of the four region models exceeds the majority predictor on top-1; each region's top-5 is lower than the majority top-5. The slight class diversity in R2 and R3 does not produce reliable word retrieval.

For YSL and YTL separately, R0 and R1 top-1 exactly match each participant's “the” rate. R2 is below the YSL majority rate and ties the YTL rate. R3 ties both rates. The models therefore do not show a participant-replicated gain.

## Interpretation

H1 is not supported under the scope-adjusted question. The isolated normalized regions do not demonstrate non-collapsed decoding above the majority baseline. The higher MRR values are compatible with a largely fixed ranking from a collapsed embedding, so MRR alone is not evidence that a region carries trial-specific word information.

This experiment cannot establish which physiological EEG rhythms contribute to decoding. It tests only the four normalized-frequency partitions specified in the experiment config. The detailed outputs are `results/region_test_metrics.json`, `results/region_comparison.csv`, `results/validation_metrics.json`, and the per-region training histories in `logs/`.
