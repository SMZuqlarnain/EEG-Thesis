"""Render frozen Stage 4 pairwise outputs into an auditable Markdown report."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
M=json.loads((ROOT/"reports_v2/stage4/band_pairwise_metrics.json").read_text(encoding="utf-8"))
Q=json.loads((ROOT/"reports_v2/stage4/derived_pairwise_summaries.json").read_text(encoding="utf-8"))
S=M["summary"]
def pct(x): return "NA" if x is None else f"{100*x:.3f}%"
def ci(x): return "NA" if not x else f"[{100*x[0]:.3f}, {100*x[1]:.3f}]"
def p(x): return "NA" if x is None else f"{x:.4f}"
def feature_row(n,label):
    x=S[n]
    holm=x.get("holm_p_secondary_family",x.get("holm_p_control_family"))
    return f"| {label} | {pct(x.get('mean_balanced_accuracy'))} | {ci(x.get('subject_bootstrap_95ci'))} | {p(x.get('signflip_p_vs_chance'))} | {p(holm)} |"
lines=["# Stage 4 band-feature pairwise results","",
"The frozen six-fold design recomputed the Stage 3 pair inventory exactly (243/243 pair-folds). The final ridge analysis ran once on all 18 held-out participants; no neural training was run. Each pair's alpha was selected on validation participants only. Primary features used training-only imputation/scaling; the participant-wise unlabeled-epoch scaling is a separately labeled transductive sensitivity.","",
"## Primary result","",
"| Feature set | Mean BA | Subject bootstrap 95% CI | Permutation null mean (95% range) | Real percentile | Upper-tail p | 80%-power MDE |","|---|---:|---:|---:|---:|---:|---:|",
f"| Official FFD all-eight bands | {pct(S['all_eight_bands']['mean_balanced_accuracy'])} | {ci(S['all_eight_bands']['subject_bootstrap_95ci'])} | {pct(S['all_eight_bands_permutation']['null_mean'])} ({ci(S['all_eight_bands_permutation']['null_95_range'])}) | {S['all_eight_bands_permutation']['real_percentile']:.1f}% | {p(S['all_eight_bands_permutation']['p_upper_plus1'])} | {S['all_eight_bands_permutation']['mde_80pct_alpha05_BA_points']:.3f} pp |",
"",
"The observed all-eight score is 0.089 percentage points above its permutation mean, within the null and far below the realized 0.731-point MDE. The participant-paired all-eight minus L-only difference is −0.671 pp (95% bootstrap CI −1.472 to +0.098; sign-flip p=.123). Thus the primary result does not establish recoverable band-specific word information.","",
"## Baselines and cache sensitivity","",
"| Analysis | Mean BA | Subject bootstrap 95% CI | Permutation null mean (95% range) | Percentile / p |",
"|---|---:|---:|---:|---:|",
f"| L-only, strict training-only scaling | {pct(S['L_only']['mean_balanced_accuracy'])} | {ci(S['L_only']['subject_bootstrap_95ci'])} | — | sign-flip p={p(S['L_only']['signflip_p_vs_chance'])}; Holm={p(S['L_only']['holm_p_secondary_family'])} |",
f"| Cache non-padded EEG, strict training-only scaling | {pct(S['cache_nonpadded_summary_plus_10_windows']['mean_balanced_accuracy'])} | {ci(S['cache_nonpadded_summary_plus_10_windows']['subject_bootstrap_95ci'])} | {pct(S['cache_nonpadded_summary_plus_10_windows_permutation']['null_mean'])} ({ci(S['cache_nonpadded_summary_plus_10_windows_permutation']['null_95_range'])}) | {S['cache_nonpadded_summary_plus_10_windows_permutation']['real_percentile']:.1f}% / p={p(S['cache_nonpadded_summary_plus_10_windows_permutation']['p_upper_plus1'])} |",
f"| Cache EEG + L | {pct(S['cache_nonpadded_summary_plus_10_windows_plus_L']['mean_balanced_accuracy'])} | {ci(S['cache_nonpadded_summary_plus_10_windows_plus_L']['subject_bootstrap_95ci'])} | — | paired vs L p={p(Q['cache_EEG_plus_L_minus_L_paired']['two_sided_signflip_p'])} |",
f"| Official bands + L | {pct(S['all_eight_plus_L']['mean_balanced_accuracy'])} | {ci(S['all_eight_plus_L']['subject_bootstrap_95ci'])} | — | Holm={p(S['all_eight_plus_L']['holm_p_secondary_family'])} |",
"",
"Stage 3's transductive cache primary was 50.64% (permutation mean 50.03%, p=.0249, MDE .76 pp); L-only was 50.92%. Under strict training-only scaling, the cache score is 50.969% (null 50.018%, p=.00498, MDE .774 pp), and L-only is 50.809%. The cache-minus-L paired difference is only +0.160 pp (95% CI −0.795 to +1.090; sign-flip p=.745); EEG+L minus L is +0.171 pp (CI −0.783 to +1.092; p=.730). The conclusion does not change: the cache result does not demonstrate an EEG-specific identity effect beyond duration. Stage 3's duplicate complete test-scoring pass after an aggregation bug and transductive per-subject scaling remain procedural deviations; this single Stage 4 sensitivity run uses strict train-only scaling and is reported separately.","",
"## Band ablations and other secondary features","",
"Two-sided subject-level sign-flip tests versus BA=.5; Holm correction over the 15 nonprimary feature sets (8 individual bands, 4 band groups, cache EEG, L-only, all-eight+L). Full per-subject results are in `band_pairwise_metrics.json`.","",
"| Feature set | Mean BA | Subject bootstrap 95% CI | Sign-flip p | Holm p |","|---|---:|---:|---:|---:|"]
ablation=[("band_t1","t1"),("band_t2","t2"),("band_a1","a1"),("band_a2","a2"),("band_b1","b1"),("band_b2","b2"),("band_g1","g1"),("band_g2","g2"),
          ("group_theta","theta pair"),("group_alpha","alpha pair"),("group_beta","beta pair"),("group_gamma","gamma pair"),
          ("cache_nonpadded_summary_plus_10_windows","cache EEG"),("L_only","L only"),("all_eight_plus_L","all eight + L")]
for name,label in ablation: lines.append(feature_row(name,label))
lines += ["","The individual alpha2 result is below chance before correction (49.176%, raw p=.0073) but does not survive Holm (p=.1018); it does not support a positive band effect. No other individual band or group survives correction.","",
"## Exploratory pair and frequency subgroups","",
"No individual pair survives Holm correction across the 243 pairs. The lower-frequency half (split at the median training-frequency geometric mean) has pair-weighted BA 51.048%, null mean 50.100%, 95% null range 49.270–50.919%, real percentile 99.0%, raw p=.0149 and Holm p=.0448 across the three subgroup tests. However, on the same pair group L-only is 52.172%; paired all-eight minus L-only is −1.124 pp (95% CI −3.270 to +0.684; p=.319). This corrected secondary result therefore does not show a band-specific benefit beyond duration. The both-content-word subgroup is 49.657% (p=.587, Holm=.677); higher-frequency pairs are 50.138% (p=.338, Holm=.677). These are exploratory groupings.","",
"## Input controls","",
"| Control feature input | Mean BA | Subject bootstrap 95% CI | Sign-flip p vs chance | Holm p in six-control family |","|---|---:|---:|---:|---:|"]
controls=[("matched_gaussian_control","Gaussian on standardized band features"),("band_identity_shuffled_control","Band identities shuffled within row"),("channel_shuffled_control","Channels shuffled within each band"),
          ("cache_matched_gaussian_control","Cache Gaussian matched by source channel marginals"),("cache_time_shuffled_control","Cache temporal shuffle"),("cache_channel_shuffled_control","Cache channel shuffle")]
for name,label in controls: lines.append(feature_row(name,label))
lines += ["","All six controls are near chance after Holm correction. Static official band vectors have no temporal axis; time shuffling is therefore not defined for those vectors. The temporal shuffle was applied only to cache epochs.","",
"## Participant-level scores","",
"| Subject | Official all-eight bands | L-only | Cache EEG |","|---|---:|---:|---:|"]
for sid in sorted(S["all_eight_bands"]["subject_balanced_accuracy"]):
    lines.append(f"| {sid} | {pct(S['all_eight_bands']['subject_balanced_accuracy'][sid])} | {pct(S['L_only']['subject_balanced_accuracy'][sid])} | {pct(S['cache_nonpadded_summary_plus_10_windows']['subject_balanced_accuracy'][sid])} |")
lines += ["","## Support, scaling, and interpretation","",
"All eight FFD direct vectors had 105 electrode values for every candidate cache row in every subject: zero rows with a wholly missing vector and zero nonfinite scalar values. The official direct FFD fields correspond to the first fixation, matching the exact cache fixation-selection rule. Unfixated words are not cached candidate rows; feature vectors are not synthesized for them. The data files and accessible documentation did not state the Hz boundaries for t1/t2/a1/a2/b1/b2/g1/g2, so no frequency ranges or physiological band labels are asserted.","",
"The primary scaler and imputation statistics were fitted on training-participant rows only. The separate unlabeled per-participant scaling sensitivity is transductive: all unlabeled epochs from each held-out participant contributed to that participant's scaler. In this sensitivity, all-eight mean BA is 50.080% (95% CI 49.465–50.752) and L-only is 50.862% (CI 50.264–51.438); the interpretation is unchanged.","",
"The all-eight primary result is within the full-pipeline permutation null and below L-only. Under the preregistered rule this supports **no detectable band-specific word-identity information beyond duration by this linear design**. The cache-derived primary clears its label-permutation null under train-only scaling, but the matched duration baseline is essentially equivalent; it is not evidence of duration-independent identity decoding. No E1 run was warranted.","",
"Reproducibility: frozen design and pair identity check are `band_pairwise_design.md`, `band_pairwise_design.json`, and `pair_identity_verification.json`; full run config/metrics and post-fit group aggregation are `band_pairwise_config.json`, `band_pairwise_metrics.json`, and `derived_pairwise_summaries.json`. The first pilot attempt is retained but invalid for the intended 3-subject pilot scope; corrected pilot attempt 2 is recorded separately. See `experiment_log.md` for deviations and run commands."]
out=ROOT/"reports_v2/stage4/band_pairwise_results.md"
out.write_text("\n".join(lines)+"\n",encoding="utf-8")
print(out)
