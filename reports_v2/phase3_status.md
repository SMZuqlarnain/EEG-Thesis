# Phase 3 status

1. Prepared six folds with 13 train, 2 validation, and 3 test participants; all 18 participants are held out exactly once.
2. Each split builds vocabulary and fastText prototypes from training participants only, with a minimum count of 20; per-split candidate sets are shared across models.
3. Completed all 111 scheduled neural, fixed-alpha ridge pilot, and unseen-sentence jobs; 8 neural models use seeds 42/43/44 on folds 1–3 and seed 42 on folds 4–6.
4. Added seven ridge regularization sweeps over alpha [.1, 1, 10], selecting alpha by validation MRR before each test evaluation; alpha 10 won in six subject folds, alpha 1 in unseen-sentence split.
5. The separate sentence holdout has zero train/test sentence-ID overlap, 70 held-out sentence IDs, three test participants, and 1,137 in-vocabulary test trials.
6. The final neural top-1 means are 5.91–5.93% versus 5.93% majority; all neural models predict only 1–3 unique words on average.
7. Fold bootstrap intervals, participant-paired tests, and the output-collapse diagnostics are in `experiments_v2/phase3/analysis_summary.json` and `reports_v2/final_results.md`.
8. Phase 3 conclusion: no robust cross-subject word-level retrieval above the frequency baseline was demonstrated. Standard CV shares sentences across participants; unseen-sentence evidence is limited to one seed and three test subjects.
