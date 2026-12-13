# Final claims mapped to evidence (through Stage 4)

## Supported claims

1. **All 18 cached subjects match their same-key source fixation EEG under a first raw segment, first-250-sample crop, end-zero-pad-if-short transform.** Evidence: 79,509 rows, exact keys/normalized strings, near-unit same-key correlations, all k=0 and above null threshold; Table 2, `stage4/crossmatch_all.md`.
2. **The physical sample rate is 500 Hz and the allocated cache axis spans 500 ms.** Supported jointly by the ZuCo 2.0 paper, OSF Data format wiki, and stored duration-to-segment relation; actual valid signal length varies by row. Table 2, `stage4/sampling_rate_final.md`.
3. **The tested neural retrieval systems did not improve over the training-frequency prior in the saved Phase 3 evaluations.** Table 1, `final_results.md`.
4. **C1 passes, while C2/C3 do not establish reliable word-length or offset decoding; C3b supports only a weak sentence-boundary result; C4 finds shared time-locked but no word-specific ERP structure.** Table 3 and `stage1/controls_results.md`.
5. **The official all-eight-band linear model does not detect matched-frequency word identity beyond duration.** BA=50.137%, permutation null mean 50.048%, p=.398, MDE=.731 pp; L-only=50.809%. Tables 5–6, `stage4/band_pairwise_results.md`.
6. **Cache EEG's above-null result does not demonstrate identity information independent of duration.** Strict-scaling cache BA=50.969%; cache−L=.160 pp, CI includes zero, p=.745. Table 5.
7. **Stage 4 strict train-only scaling preserves the Stage 3 duration-controlled conclusion.** Table 7.

## Claims not supported

- That no word-level or lexical information exists in EEG generally.
- That these results rule out nonlinear, individualized, or other EEG representations.
- That `t1`…`g2` are physiological bands with specified Hz limits; accessible source documentation did not establish the boundaries.
- That the cache contains a fixed continuous 500 ms of measured EEG per row; many segments are padded/cropped.
- That the Stage 3 nominal cache score reflects word identity beyond duration.

## Limitations

One dataset; no strong positive identity control; simple neural/linear models and hand-engineered features; many padded short segments and no pre-fixation baseline; overlapping pair comparisons; 200 permutation draws; band suffix Hz boundaries undocumented; no test that alternative tasks or nonlinear representations would succeed. Stage 3 had a duplicate complete test-scoring pass after an aggregation bug and transductive scaling; Stage 4 is a separate train-only-scaled sensitivity, not a repair or overwrite of the historical result. The four-subject padding prevalence audit remains quantified for those four even though all 18 alignment transforms are now verified.
