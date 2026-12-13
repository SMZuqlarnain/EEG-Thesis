# Final paper evidence tables (through Stage 4)

Source paths are relative to `reports_v2/` unless stated. Stage 3 values are preserved as historical results; Stage 4 resolves the source-alignment and timing questions and supplies the strict-scaling sensitivity.

## Table 1. Neural retrieval versus the training-frequency prior

| Protocol/model | Top-1 | Top-5 | MRR |
|---|---:|---:|---:|
| Phase 3 subject-disjoint majority | 5.93% [5.48,6.32] | 16.58% [15.22,17.68] | 11.75% [10.93,12.36] |
| E1 broadband | 5.91% [5.48,6.29] | 16.47% [15.16,17.53] | 11.65% [10.78,12.31] |
| E2 fixed-region concat | 5.93% [5.48,6.31] | 16.52% [15.20,17.62] | 11.67% [10.78,12.34] |
| E3 adaptive gate | 5.93% [5.48,6.32] | 16.42% [15.11,17.47] | 11.66% [10.78,12.31] |
| E5 adaptive + adversary | 5.93% [5.49,6.32] | 16.39% [15.12,17.42] | 11.67% [10.79,12.32] |

Source: `final_results.md` Tables 1–3. Six-fold evaluation; now all source alignments verified.

## Table 2. Source/cache alignment and time base

18/18 subjects are Case 1: 79,509 rows, exact keys/normalized strings, mean same-key r≈1, all rows above random-source null 99th percentile, and k=0. Subject rows and metrics: `stage4/crossmatch_all.md` and `stage4/crossmatch/<ID>/metrics.json`; four earlier subjects: `stage2/subjects/<ID>/metrics.json`. Timing: **500 Hz verified**, one sample per 2 ms duration tick; allocated 250-sample axis=500 ms. Actual signal samples per row vary due to crop/padding. Sources: `stage4/sampling_rate_final.md`, `stage4/timing_documentation_metrics.json`.

## Table 3. C1–C5 controls

| Control | Result | Interpretation |
|---|---|---|
| C1 subject identity | 71.25% summary; 77.59% summary + every-10th vs 7.14% chance | Sanity check passes |
| C2 word length | ΔR² vs train mean +.0003 summary, −.0005 windows, +.0027 every-10th; none significant after Holm | No reliable word-length decoding |
| C3 offset sweep | No test survives Holm across 30; exploratory relative-position k=−1 adjusted p=.231 | No offset inferred |
| C3b first word | windows k=0 BA 57.79% [54.87,60.55], Holm p=.0028; every-10th 56.19% [52.94,59.52], Holm p=.0552 | Weak sentence-boundary result |
| C4 ERP | Same-word correlations do not beat label-permutation null after Holm; same-word beat circular-time null; different-word correlations similar | Shared time-locked, not word-specific structure |
| Corrected C5 label null | 200 sentence-level permutations on 8 subjects: null means 50.12%/50.15%; real first-word 56.40%/55.30% | Supports weak boundary effect; null near chance |

Source: `stage1/controls_results.md`, `stage1/adjusted_pvalues.md`, `stage1/C5_permutation_audit/audit.md`.

## Table 4. Padding audit

Among the four Stage 2 source-checked subjects, zero-padded fractions were YAC 94.71%, YSL 96.28%, YTL 93.95%, YDR 99.45%. Duration-only identity ranking: top-1 3.94%, top-5 12.64%, MRR 8.61%, versus prior 3.94%, 12.57%, 8.60%. Loader normalization included padded zeros; padding changes short-segment amplitude statistics. Padding-aware C2/C3b controls did not survive Holm. Source: `stage2/padding_audit.md`. Stage 4 cross-matching extends the exact first-segment crop/pad provenance to all 18; exact padding prevalence for the added 14 was not the focus of this audit.

## Table 5. Powered matched-frequency pairwise results

| Features | Mean BA [subject-bootstrap 95% CI] | Permutation null mean [95% range] | p / percentile | MDE |
|---|---|---|---|---|
| All eight FFD fields | 50.137% [49.575,50.702] | 50.048% [49.536,50.491] | .398 / 60.5% | .731 pp |
| Cache non-padded EEG | 50.969% [50.313,51.605] | 50.018% [49.497,50.513] | .00498 / 100% | .774 pp |
| L-only | 50.809% [50.349,51.308] | — | paired all-eight−L = −.671 pp, CI −1.472 to +.098, p=.123 | — |
| Cache EEG + L | 50.980% [50.290,51.644] | — | cache−L +.160 pp, CI −.795 to +1.090, p=.745 | — |

All-eight is within null and below L-only. Cache EEG clears its label null but does not add to L. No E1 run. Source: `stage4/band_pairwise_results.md`, `band_pairwise_metrics.json`, `derived_pairwise_summaries.json`.

## Table 6. Band ablations and input controls

No individual band or band group survives Holm; the below-chance a2 result has adjusted p=.1018. Six control variants are near chance after Holm. Lower-frequency subgroup is participant-aggregated BA 51.048%, Holm p=.0448, but L-only is 52.172%, so it is not evidence of an EEG benefit beyond duration. No individual pair survives Holm. Source: `stage4/band_pairwise_results.md`.

## Table 7. Stage 3 scaling sensitivity

Stage 3 transductive result: cache EEG 50.64% (null 50.03%, p=.0249, MDE=.76 pp), L-only 50.92%; procedure duplicated a complete test-scoring pass after aggregation failure and used unlabeled held-out epochs for per-subject scaling. Stage 4 train-only scaling: cache EEG 50.969% (null 50.018%, p=.00498), L-only 50.809%; paired cache−L is not significant. Interpretation does not change. Source: `stage3/pairwise_metrics.json`, `stage3/experiment_log.md`, `stage4/band_pairwise_results.md`.
