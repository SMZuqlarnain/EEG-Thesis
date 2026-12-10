# Phase 2 status

1. Ran 14 E1 recipe runs (seed 42, eight epochs each); all were scored on validation participants only, with no global test metrics read.
2. Saved a config and metrics JSON per run, validation-MRR-selected checkpoint, per-epoch ranking/collapse metrics, finite-value checks, and pre-clip gradient norms where instrumented.
3. Best validation MRR was prototype CE/InfoNCE at temperature 0.05: **0.1117** at epoch 7.
4. That checkpoint still has majority top-1 (**5.742%**), only **2** unique predicted words, and “the” at **99.95%**; it is collapsed by the predeclared `<20` rule.
5. Label smoothing, learning-rate changes, zero weight decay, and train-only global channel z-scoring did not fix collapse.
6. Square-root sampling and inverse-square-root weights increased prediction diversity but lowered MRR; inverse-frequency CE produced 118 unique predictions but only **0.0100 MRR** and **0.145% top-1**.
7. Prototype MSE was worse (**0.0988 MRR**) and predicted one word; the original combined objective also remained collapsed (**0.1102 MRR**).
8. No recipe fixed the collapse. For Phase 3, use the validation-MRR winner (prototype CE at temperature 0.05) as the fixed recipe for every neural model, and report that it remains collapsed.
