# Phase 4 status

1. Ran a sentence-grouped five-fold linear subject probe on E3 and E5 embeddings from held-out subjects.
2. Probe accuracies were 81.91% for E3 and 79.45% for E5, both above 33.33% chance; E5 does not support an invariance claim.
3. Aggregated per-subject top-1 against each subject's own majority and generated a plot for all 18 participants.
4. Computed top-1 by train-frequency, target-word length, and relative sentence position; neural quartile performance follows the collapsed majority prediction.
5. Compared flattened word-averaged test epochs for five frequent words across 18 subjects; positive correlations are descriptive and have no shuffle/null control.
6. Searched both workspace copies for the 40.34% producing config/code; only report prose references were found, so it remains unverified and excluded.
7. The paper confirms original acquisition at 500 Hz, but the supplied cache does not verify effective sample rate or epoch timing; normalized DFT labels are retained.
8. Inspected supplementary Phase 2.5 identity/word-attribute/ERP outputs; preserved their JSON/data/plot, but excluded them from the reproducible primary evidence because the runner script is absent.
