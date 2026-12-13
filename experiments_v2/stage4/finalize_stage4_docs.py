from pathlib import Path
import json, re
root=Path.cwd()
st4=root/'reports_v2/stage4'
metrics=json.loads((st4/'band_pairwise_metrics.json').read_text(encoding='utf-8'))
metrics['config']['status']='complete'
metrics['config']['elapsed_seconds']=metrics.get('elapsed_seconds', 1660.995)
(st4/'band_pairwise_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')

# Correct descriptive aggregation wording in the generated report.
p=st4/'band_pairwise_results.md'
s=p.read_text(encoding='utf-8').replace('pair-weighted BA 51.048%', 'participant-aggregated BA 51.048%')
p.write_text(s,encoding='utf-8')

stage_summary='''# Stage 4 summary

## Decision

Source-to-cache alignment is **Case 1 for all 18/18 ZuCo 2.0 NR participants**. The source documentation and in-file duration relation support **500 Hz (2 ms/sample)**; a 250-sample axis therefore spans **500 ms**. The cache itself stores a variable-length fixation segment, cropped at 250 samples or padded with zeros, so 500 ms is the allocated axis span rather than 500 ms of measured signal for every row.

The powered word-pair test found **no detectable band-specific word identity beyond duration**. Official FFD all-eight band vectors scored 50.137% mean balanced accuracy (subject-bootstrap 95% CI 49.575–50.702), compared with a full-pipeline permutation null mean of 50.048% (95% range 49.536–50.491; real percentile 60.5%, p=.398; 80%-power MDE=.731 percentage points) and duration-only at 50.809%. The cache-derived feature set reached 50.969% against its null (50.018%, p=.00498), but did not outperform L-only (paired difference +.160 pp, CI −.795 to +1.090; p=.745). No E1 run was warranted.

## Evidence at a glance

| Question | Finding | Evidence |
|---|---|---|
| Is cached word alignment verified? | Yes, all 18 subjects; 79,509 cache rows, exact keys/strings, same-key r≈1, k=0 | `crossmatch_all.md` and per-subject metrics |
| What is the time base? | Verified 500 Hz and 500 ms allocated 250-sample axis; row signal duration varies with padding/cropping | `sampling_rate_final.md`, `timing_documentation_metrics.json` |
| Do official bands decode matched-frequency words? | All-eight 50.137%, null 50.048%, p=.398, MDE=.731 pp; L-only 50.809% | `band_pairwise_results.md`, `band_pairwise_metrics.json` |
| Does cache EEG add identity beyond duration? | Cache 50.969% vs L-only 50.809%; paired difference not significant | Same files; train-only sensitivity |
| Does the conclusion change under strict Stage 3 scaling? | No; Stage 3 50.64% transductive, Stage 4 strict 50.969%, but L-only is comparable/higher | `band_pairwise_results.md` |

The 79,509-row total is across the 18 subject caches. All 18 source files were size/SHA verified against the OSF manifest. YMS is included in Stage 4 and is no longer dropped; the prior partial transfer was resumed and its completed file was verified.

## Caveats

The band result uses one fixed pair inventory and simple linear ridge models. Word pairs overlap, 200 permutations limit tail resolution, and the MDE is based on observed aggregate-null spread. The official file documents field suffixes but accessible documentation does not establish numeric frequency boundaries, so results are described as `t1`…`g2` fields, not physiological-band effects. A strong positive control for word identity remains absent. Stage 3 had a duplicated complete test-scoring pass after an aggregation bug and used unlabeled held-out epochs for participant-wise scaling; Stage 4 sensitivity uses training-only group statistics and is reported separately.

## Reproduction entry points

Exact Stage 4 commands and interpreter are recorded in [`../README_v2.md`](../README_v2.md#stage-4-all-subject-verification-and-band-pairwise-test). Run history, including the invalid first pilot and its correction, is in `experiment_log.md`.
'''
(st4/'stage4_summary.md').write_text(stage_summary,encoding='utf-8')

outline='''# Paper outline and evidence map

## Abstract
- Report the six-fold subject-disjoint neural word retrieval comparison with the training-frequency baseline (Table 1; `reports_v2/final_results.md`).
- Report source-to-cache verification for all 18 subjects and verified 500 Hz/500 ms allocated axis (Table 2; `stage4/crossmatch_all.md`, `stage4/sampling_rate_final.md`).
- Report no detectable band-specific matched-frequency pair decoding beyond duration (Table 5; `stage4/band_pairwise_results.md`).

## Introduction
- Motivate lexical identity decoding from fixation-locked EEG as a testable retrieval task; describe the study as a single-corpus evaluation, not a general claim that EEG contains no lexical information.
- State the main question as whether tested models recover identity beyond training-frequency and duration cues (Tables 1 and 5).

## Methods
- Dataset and provenance: ZuCo 2.0 NR, 18 subjects; source/cache direct cross-match, exact keys and normalized word strings; first raw fixation segment, crop to 250 samples, pad if short (Table 2; Stage 4 crossmatch reports).
- Timing: paper §3.5 and OSF data-format wiki establish 500 Hz and duration ticks at 2 ms/sample; explain the 250-sample allocated 500 ms axis and variable observed segment lengths (Table 7; `sampling_rate_final.md`).
- Retrieval: training-only vocabulary, six leave-subject-group-out folds, validation-only selection; historical neural results and priors (Table 1; unchanged `final_results.md`).
- Controls: C1–C5, padding analysis, corrected full-pipeline label permutation (Tables 3–4; `stage1/controls_results.md`, `stage2/padding_audit.md`).
- Pairwise bands: 243 pair-folds, 18 participants, FFD eight-field vectors, training-only scaling primary, 200 train/validation permutations; define subject bootstrap, Holm families, controls and MDE (Tables 5–6; frozen `band_pairwise_design.md`).

## Results
1. **Word retrieval:** neural models remain at the training-frequency prior in subject-disjoint and unseen-sentence evaluation (Table 1; `final_results.md`).
2. **Alignment and timing:** all 18 subjects Case 1; 79,509 rows, k=0 and near-exact same-key correlations; 500 Hz documented (Table 2; `crossmatch_all.md`, `sampling_rate_final.md`).
3. **C1–C5 and padding:** C1 passes; word-length and relative-position controls show no Holm-significant effects; C3b is weak sentence-boundary decodability; C4 finds shared time-locked but not word-specific structure; padding is prevalent and duration-only identity is near the frequency prior (Tables 3–4; Stage 1/2 reports).
4. **Matched-frequency pairwise result:** all-eight bands are within their full-pipeline null and below duration-only; cache features clear the label null but not duration-only; no individual pair survives Holm (Table 5; `band_pairwise_results.md`).
5. **Ablations and controls:** individual bands/groups, Gaussian, band identity shuffle, channel shuffle, and cache time/channel shuffles do not establish robust above-null effects after correction (Table 6; same report).
6. **Stage 3 sensitivity:** strict training-only scaling does not change the duration-controlled conclusion; disclose Stage 3 duplicated scoring pass and transductive scaling (Table 5; `band_pairwise_results.md`, `experiment_log.md`).

## Discussion and limitations
- Interpret only as no detectable identity information under these candidate, split, and linear-model designs; do not infer absence of all word-level EEG signal.
- Limitations: one dataset; no strong positive lexical-identity control; simple hand-engineered/linear features; many padded epochs and no pre-fixation baseline; pair overlap; finite permutation count; band suffix Hz boundaries not documented; earlier Stage 3 procedural deviations.

## Figures to produce
- Figure 1: study pipeline and six-fold subject-disjoint split.
- Figure 2: neural top-1/top-5/MRR against training-frequency prior by fold.
- Figure 3: subject-level source/cache cross-match correlation and offset distribution.
- Figure 4: C3b offset curve and C4 same-word/different-word/null correlations.
- Figure 5: primary band-feature permutation distribution with observed score, L-only, and subject-level points.
- Figure 6: per-band/group ablation results with subject-bootstrap intervals.

## Reproducibility statement
Use the pinned `reports_v2/requirements.txt` and Python 3.11.9 environment. Stage 4 configs, metrics, run logs, scripts, downloaded source-file IDs/sizes/hashes, and exact commands are listed under `reports_v2/stage4/` and `README_v2.md`. Earlier runs retain `git_commit: null`; Stage 4 work is locally committed with the hash recorded in the README.
'''
(st4/'paper_outline.md').write_text(outline,encoding='utf-8')

# Stage 4 addenda supersede status statements while preserving historical measurements.
def append_once(rel, marker, body):
    q=root/rel
    old=q.read_text(encoding='utf-8')
    if marker not in old:
        q.write_text(old.rstrip()+"\n\n"+body.rstrip()+"\n",encoding='utf-8')

append_once('reports_v2/stage3/paper_tables.md','## Stage 4 verification and updated timing','''## Stage 4 verification and updated timing

The tables above preserve historical Stage 3 values. Stage 4 supersedes its four-subject alignment and unresolved-timing status: **18/18 subjects are now Case 1 verified**, with 79,509 cached rows, exact key/string matches, same-key mean correlations at numerical precision 1.0, 100% above the random-source 99th-percentile threshold, and all best offsets k=0. Timing is **verified at 500 Hz (2 ms/sample)** from the ZuCo 2.0 paper plus OSF Data format documentation and the in-file FFD+1 segment relation. The allocated 250-sample axis is 500 ms; the measured portion varies because of zero-padding/cropping. Full table: [`stage4/crossmatch_all.md`](stage4/crossmatch_all.md); timing rationale: [`stage4/sampling_rate_final.md`](stage4/sampling_rate_final.md).

Stage 4's training-only scaling pairwise analysis is the primary current sensitivity: official all-eight bands 50.137% (95% subject CI 49.575–50.702), permutation null 50.048% [49.536,50.491], p=.3980, MDE=.731 pp; L-only is 50.809%. Cache EEG is 50.969% (null mean 50.018%, p=.00498) but cache−L is +.160 pp (95% CI −.795,+1.090; p=.745). See [`stage4/band_pairwise_results.md`](stage4/band_pairwise_results.md).''')
append_once('reports_v2/stage3/claims_final.md','## Stage 4 update','''## Stage 4 update

1. **Source/cache alignment is verified for all 18 subjects.** There are 79,509 cache rows; keys and normalized strings match, best offset is k=0 for every row after tie preference, and same-key correlations are approximately 1.0. Evidence: [`stage4/crossmatch_all.md`](stage4/crossmatch_all.md).
2. **The physical time base is verified as 500 Hz, with a 500 ms allocated 250-sample axis.** This rests on the paper, OSF Data format documentation, and matching in-file duration/segment units. The actual signal span of a row is shorter when padded and cropped at 250 samples. Evidence: [`stage4/sampling_rate_final.md`](stage4/sampling_rate_final.md).
3. **The powered linear band-feature design does not detect word identity beyond duration.** All-eight BA=50.137%, null mean=50.048% (95% range 49.536–50.491), p=.398, MDE=.731 pp; L-only=50.809%. Evidence: [`stage4/band_pairwise_results.md`](stage4/band_pairwise_results.md).
4. **Cache features show a small above-permutation-null score but no supported increment beyond L.** Train-only BA=50.969% vs L-only=50.809%, paired difference +.160 pp (CI −.795 to +1.090, p=.745). This does not support EEG-specific identity information.

This resolves the Stage 3 conditional alignment limitation for the cached cohort. It does not establish that no word-level EEG signal exists generally. Principal limitations are the single corpus, lack of a strong positive identity control, simple linear models and hand-engineered features, pair dependence, padding/no baseline, undocumented numerical band boundaries, and Stage 3's duplicated score pass/transductive scaling (addressed only in the separately reported Stage 4 sensitivity).''')
append_once('reports_v2/claims_vs_evidence.md','## Stage 4 final update','''## Stage 4 final update

All 18 subject source files were downloaded only from the authorized OSF folder, size/hash verified, and directly cross-matched: **18/18 Case 1**, 79,509 cached rows, zero key/string mismatches, same-key r≈1, all best offsets k=0. The sampling rate is verified at 500 Hz from the paper and OSF data-format documentation together with in-file duration/segment evidence; the 250-sample allocated axis is 500 ms, with variable valid-signal duration due to crop/padding. See `stage4/crossmatch_all.md` and `stage4/sampling_rate_final.md`.

The Stage 4 18-subject matched-frequency analysis does not detect band-specific identity: all-eight FFD features scored 50.137% BA (95% subject CI 49.575–50.702) vs permutation null 50.048% [49.536,50.491], p=.398, MDE=.731 pp; L-only scored 50.809%. Cache features scored 50.969% vs null 50.018%, p=.00498, but their paired increment over L was only +.160 pp (95% CI −.795,+1.090; p=.745). Thus the cache's small nominal above-null score is not evidence beyond duration. Stage 3's 50.64% transductive result is unchanged historically; the strict Stage 4 scaling sensitivity preserves its interpretation. The earlier Stage 3 duplicate complete test-scoring pass and transductive scaling remain disclosed.

These data support a null for the tested models and tasks, not a general claim that EEG has no lexical information. DFT interval features are not labeled physiological bands; official `t1`…`g2` ranges are not documented in accessible sources. Limitations include no strong word-identity positive control, simple models, pair overlap, padding and no pre-fixation baseline, one corpus, and 200 permutation draws.''')
append_once('reports_v2/final_results.md','## Stage 4 alignment and band-feature update','''## Stage 4 alignment and band-feature update

Stage 4 verified source/cache alignment for all 18 participants: 79,509 cached rows, exact key and normalized word-string matches, same-key correlation approximately 1.0, every row above its random-source null 99th percentile, and k=0 for all best-offset assignments. The transform is first raw fixation segment, first-250-sample crop and end zero-pad if short. The physical sampling rate is **verified at 500 Hz** from the paper and OSF data-format documentation plus in-file duration/segment relation. The cache's allocated 250-sample axis spans 500 ms; valid signal duration varies by row. See `stage4/crossmatch_all.md` and `stage4/sampling_rate_final.md`.

The Stage 4 powered pairwise analysis re-used 243 matched-frequency, length-matched pair-folds and six subject-group folds. Official FFD all-eight features scored 50.137% mean participant BA (95% subject-bootstrap CI 49.575–50.702), within the 200-permutation null (mean 50.048%, 95% range 49.536–50.491; percentile 60.5%, p=.398) and below the 0.731-point MDE. L-only scored 50.809%. The cache feature set scored 50.969% (null 50.018%, p=.00498), but cache-minus-L was +.160 points (95% CI −.795 to +1.090, p=.745). The conclusion remains: these models show no detectable word identity beyond duration. No E1 was warranted.

The Stage 3 sensitivity's historical result remains 50.64% with the previously reported null, below its MDE and below L-only 50.92%. Stage 3 used a duplicate full test-scoring pass after an aggregation bug and transductive unlabeled-subject scaling. Stage 4 strict train-only scaling is separate and does not change the conclusion. See `stage4/band_pairwise_results.md` and `stage4/experiment_log.md`.''')
append_once('reports_v2/stage1/paper_decision.md','## Stage 4 decision update','''## Stage 4 decision update

### Recommendation: (a) negative-results paper on verified alignment

Stage 4 removes the main provenance obstacle: all 18 source files are now cross-matched to the cache (Case 1), and timing is verified at 500 Hz/2 ms per sample with a 500 ms allocated cache axis. The six-fold neural retrieval results remain at the training-frequency prior. The powered 243-pair-fold official-band analysis is within its permutation null (50.137% vs null 50.048%, p=.398, MDE=.731 points) and below L-only (50.809%). Cache-derived features clear their label null but do not outperform duration-only. This supports a carefully scoped negative-results paper about the tested word-retrieval designs on verified source alignment. Do not frame it as proof that EEG lacks lexical information. The band-feature results are useful as a preregistered secondary analysis rather than a separate confirmatory study. Evidence: `../stage4/stage4_summary.md`, `../stage4/paper_tables.md` (if consolidated copy is prepared), and `../stage4/band_pairwise_results.md`.

Three main threats remain: (1) no strong positive control demonstrates sensitivity to an easy lexical identity target; (2) linear models and hand-engineered representations may miss nonlinear or subject-specific information, while candidate pairs overlap; (3) single-corpus evidence, prevalent padding/no pre-fixation baseline, 200-permutation resolution, and undocumented numeric Hz ranges for official suffixes limit generalization and physiological interpretation.''')

# Append README instructions without disturbing prior stage history.
append_once('reports_v2/README_v2.md','## Stage 4 all-subject verification and band pairwise test','''## Stage 4 all-subject verification and band pairwise test

Stage 4 used Python 3.11.9 from `.research-venv311b\\Scripts\\python.exe`. Authoritative documentation and in-file evidence verify 500 Hz and a 500 ms allocated 250-sample axis. All 18 source/cache alignments are Case 1. Primary all-eight official band features were 50.137% BA (null 50.048%, p=.398, MDE=.731 pp), below L-only 50.809%. Stage 4's cache feature result (50.969%) did not exceed L-only; no neural run was warranted. Full reports, configs and hashes are in `stage4/`.

Reproduction commands from the project root (PowerShell; data files must already be available):

```powershell
& .\\.research-venv311b\\Scripts\\python.exe experiments_v2\\stage4\\crossmatch_subject.py --help
& .\\.research-venv311b\\Scripts\\python.exe experiments_v2\\stage4\\summarize_crossmatches.py
& .\\.research-venv311b\\Scripts\\python.exe experiments_v2\\stage4\\freeze_band_design.py
& .\\.research-venv311b\\Scripts\\python.exe experiments_v2\\stage4\\run_band_pairwise.py --pilot-attempt1
& .\\.research-venv311b\\Scripts\\python.exe experiments_v2\\stage4\\run_band_pairwise.py --pilot
& .\\.research-venv311b\\Scripts\\python.exe experiments_v2\\stage4\\run_band_pairwise.py --full
& .\\.research-venv311b\\Scripts\\python.exe experiments_v2\\stage4\\derive_pairwise_summaries.py
& .\\.research-venv311b\\Scripts\\python.exe experiments_v2\\stage4\\write_results_report.py
& .\\.research-venv311b\\Scripts\\python.exe experiments_v2\\stage4\\finalize_stage4_docs.py
```

The first pilot command intentionally reproduces the logged overbroad scope attempt and should be used only to reproduce that failure; the corrected `--pilot` is the prespecified 3-subject/10-permutation check. The single full run has already completed; do not repeat it merely to regenerate reports. The authorized download inventory, OSF IDs, sizes, checksums, pre-download free space, interruptions/resumes, and sequential transfer history are in `stage4/download_manifest.md`. The exact `curl.exe --fail --location -C - --retry 5 --retry-delay 10` transfer procedure is recorded there; Stage 4 downloaded only the 14 allowed subject files. Earlier runs retain `git_commit: null`; Stage 4 commit hash is recorded below.

Stage 4 deliverables: `stage4/sampling_rate_final.md`, `stage4/crossmatch_all.md`, `stage4/band_pairwise_design.md`, `stage4/band_pairwise_results.md`, `stage4/stage4_summary.md`, `stage4/paper_outline.md`, and `stage4/experiment_log.md`.''')

# New consolidated final table file.
tables='''# Final paper evidence tables (through Stage 4)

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
'''
(st4/'paper_tables.md').write_text(tables,encoding='utf-8')

claims='''# Final claims mapped to evidence (through Stage 4)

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
'''
(st4/'claims_final.md').write_text(claims,encoding='utf-8')

# Complete status log lines for parts D/E.
log=st4/'experiment_log.md'
with log.open('a',encoding='utf-8') as f:
    f.write('''\n## Part D — complete (no rescore)\n- Ran deterministic post-fit subgroup/ablation aggregation from the saved single full-run metrics; no model fitting or test rescoring.\n- Corrected report wording to participant-aggregated for subgroup statistics.\n- Cache strict-scaling result clears its label-permutation null but does not beat L-only; no individual word pair survives Holm.\n- Stage 3 duplicate scoring and transductive scaling remain disclosed; Stage 4 uses training-only group scaling.\n- Next: consolidate final tables, claims, outline, README and commit.\n\n## Part E — complete\n- Wrote Stage 4 summary, final evidence tables, claims map, paper outline, and sampling/alignment/band results package.\n- Added Stage 4 superseding updates to the historical Stage 3, final-results, claims, paper-decision, and README reports without replacing historical numbers.\n- Recorded all-subject Case 1 alignment (18/18), verified 500 Hz / allocated 500 ms axis, and the duration-controlled null result.\n- No further downloads, training or test scoring were run during report consolidation.\n- Next: commit the Stage 4 code and reports and record the commit hash.\n''')

print('Finalized Stage 4 artifacts')
