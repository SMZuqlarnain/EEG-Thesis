"""Aggregate saved Stage 2 audits into reproducible reports and metrics."""
from __future__ import annotations
import itertools, json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
SUBJECTS=["YAC","YSL","YTL","YDR"]
SEED=20261213

def load(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def boot_ci(x,seed=SEED,n=20000):
    x=np.asarray(x,float); rng=np.random.default_rng(seed)
    means=np.mean(x[rng.integers(0,len(x),(n,len(x)))],axis=1)
    return [float(np.quantile(means,.025)),float(np.quantile(means,.975))]
def signflip_p(d):
    d=np.asarray(d,float); obs=abs(float(d.mean())); vals=[]
    for signs in itertools.product([-1,1],repeat=len(d)): vals.append(abs(float(np.mean(d*np.asarray(signs)))))
    return float(np.mean(np.asarray(vals)>=obs-1e-12))
def holm(ps):
    ps=np.asarray(ps,float); order=np.argsort(ps); adj=np.empty(len(ps)); running=0.
    for rank,ix in enumerate(order):
        running=max(running,(len(ps)-rank)*ps[ix]); adj[ix]=min(1.,running)
    return adj.tolist()

def main():
    metrics={s:load(ROOT/f"reports_v2/stage2/subjects/{s}/metrics.json") for s in SUBJECTS}
    duration=load(ROOT/"reports_v2/stage2/duration_only/metrics.json")
    band=load(ROOT/"reports_v2/stage2/band_features_probe/metrics.json")
    tied=load(ROOT/"reports_v2/stage2/offset_tie_diagnostics.json")
    base=ROOT/"reports_v2/stage2"; base.mkdir(exist_ok=True)

    # Source cross-match summary.
    cross=[]; tim=[]; pad=[]
    for s in SUBJECTS:
        d=metrics[s]; c=d["crossmatch"]; t=d["duration_ratio"]; p=d["cache_segment_length_padding"]
        cross.append({"subject":s,"rows":c["n_cache_rows"],"matched":c["n_keys_matched"],
            "word_mismatches":c["n_word_string_mismatches"],"best_offsets":c["best_offset_counts"],
            "match_rate":c["match_rate_above_null_99th"],"same_key_mean_r":c["offset_mean_correlations"]["0"]["mean_r"],
            "null99":c["pooled_null_99th_percentile"],"missing_source_segments":p["missing_source_segments_for_cached_keys"]})
        fit=t["samples_vs_FFD_linear_fit"]
        tim.append({"subject":s,"n_pairs":t["n_pairs"],"slope_samples_per_ms":fit["slope_samples_per_ms"],
            "intercept_samples":fit["intercept_samples"],"r2":fit["r2"],"median_ratio":t["median_samples_per_ms"],
            "within5":t["fraction_within_5pct_of_median"],"estimated_hz":t["implied_sampling_rate_hz_estimate_from_linear_slope"]})
        pad.append({"subject":s,"n":p["n_rows_with_source_segment"],"zero_padded":p["fraction_zero_padded"],
            "truncated":p["fraction_truncated"],"mean_pad_fraction":p["mean_zero_padded_fraction_of_250"],
            "true_length_q":p["true_first_segment_length_samples"],
            "mean_pad_ms_estimate":p["mean_zero_padding_ms_estimate"],
            "mean_true_ms_estimate":p["mean_true_segment_duration_ms_estimate"],
            "correlations":d["padding_correlations"]})
    (base/"crossmatch_all.md").write_text(
        "# Source/cache cross-match: four verified subjects\n\n"
        "The same-key target was the first source rawEEG segment cropped/padded to 250 samples. For each offset the procedure took the maximum correlation across that word's available fixation segments. The null used ≥1,000 random source segments from other words/sentences/subjects. Offset ties now prefer k=0.\n\n"
        "| Subject | Cache rows | Key matches | Word mismatches | Best offset counts (−2,−1,0,+1,+2) | Same-key mean r | Pooled null 99th pct | Match rate above null 99th |\n|---|---:|---:|---:|---|---:|---:|---:|\n"+
        "\n".join(f"| {r['subject']} | {r['rows']} | {r['matched']} | {r['word_mismatches']} | {tuple(r['best_offsets'][str(k)] for k in [-2,-1,0,1,2])} | {r['same_key_mean_r']:.6f} | {r['null99']:.4f} | {r['match_rate']:.3f} |" for r in cross)+
        "\n\nAll four subjects are Case 1: every cached row with a matched key has same-key correlation at numerical precision 1.0; word strings match after lowercasing and stripping edge punctuation. YDR has 3,668 source words satisfying nFixations>0 / FFD>0 / GD>0 / rawEEG present, but 3,666 cached rows; the two source keys absent from cache are (sentence 326, word 1) and (sentence 327, word 5). No cached keys lack a source match. Source segment comparisons show the cache uses the first raw fixation segment, with 250-sample crop and zero padding when short. Random null details and row-level metrics are in each subject's JSON.\n",encoding="utf-8")
    crosspath=base/"crossmatch_all.md"
    cross_extra=["","## Fixation-selection rule","",
      "Tested first segment, last segment, and concatenation of all raw fixation segments after cache crop/pad. On words with multiple fixation segments, the first segment matched every cache row at r≥0.99; the last and concatenated alternatives did not.","",
      "| Subject | Multi-fixation rows | First mean r / ≥.99 | Last mean r / ≥.99 | Concatenated mean r / ≥.99 |"]
    for s in SUBJECTS:
        q=metrics[s]["segment_selection_rule"]["multiple_fixation_rows"]
        cross_extra.append(f"| {s} | {q['first']['n']} | {q['first']['mean_r']:.3f} / {q['first']['fraction_r_ge_0_99']:.3f} | {q['last']['mean_r']:.3f} / {q['last']['fraction_r_ge_0_99']:.3f} | {q['concatenated']['mean_r']:.3f} / {q['concatenated']['fraction_r_ge_0_99']:.3f} |")
    cross_extra += ["","## Six initially reported −1 rows","","All six have both k=−1 and k=0 correlations exactly 1.0. This is a tie caused by the same raw segment being attached to adjacent words, not a zero/constant segment. The k=−1 candidate was an identical later fixation segment for YSL sentence 14 word 20 (`James` → `F.`) and YTL sentence 313 word 3 (`was` → `awarded`); the first fixation segment itself is shared for YSL sentence 28 word 49 (`(whom` → `she`), YSL sentence 93 word 22 (`to` → `say`), YTL sentence 70 word 15 (`and` → `passed`), and YTL sentence 168 word 2 (`the` → `1970s,`). Every segment contained nonzero/nonconstant data; one channel was constant, while the other channels yielded exact correlations. Offset assignment was changed to prefer k=0 on ties and all four subjects were rerun; the final table therefore reports only k=0 best offsets.",""]
    crosspath.write_text(crosspath.read_text(encoding="utf-8")+"\n".join(cross_extra),encoding="utf-8")

    (base/"timing_report.md").write_text(
        "# Timing and segment-length audit\n\n"
        "Pairing rule: word-level FFD (first fixation duration, milliseconds) with the first rawEEG segment for the same (sentence, word) key. Fit sample count = slope × FFD + intercept; segments were source arrays before cache padding/cropping. All in-file sampling-rate/time-vector searches were empty. Therefore sampling rates below are **estimates**, not verified metadata.\n\n"
        "| Subject | Pairs | Median samples/ms | Linear slope (samples/ms) | Intercept (samples) | R² | Within 5% of median | Implied rate estimate (Hz) |\n|---|---:|---:|---:|---:|---:|---:|---:|\n"+
        "\n".join(f"| {r['subject']} | {r['n_pairs']} | {r['median_ratio']:.5f} | {r['slope_samples_per_ms']:.6f} | {r['intercept_samples']:.3f} | {r['r2']:.6f} | {r['within5']:.4f} | {r['estimated_hz']:.2f} |" for r in tim)+
        "\n\nThe four fitted slopes imply a pooled estimate near 1,000 Hz (1,000 Hz in YAC/YSL/YTL; 998.5 Hz in YDR). Every paired segment length is near fixation duration in milliseconds plus one sample, supporting the approximate rate inference. The source does not contain an explicit sampling rate or time vector, so 250 samples corresponds to **about** 250 ms only under the estimated 1 kHz rate. Cache operation is first-250-sample crop with zero extension for shorter segments; this is not a fixed-duration epoch for short fixations. The number of raw fixation arrays can exceed or differ from `nFixations`; matching confirms the cache selects the first rawEEG segment even for multi-fixation words. See per-subject JSON for full quantiles and failure counts.\n",encoding="utf-8")

    # Padding-aware controls, subject bootstrap and exact sign-flip tests.
    keys=list(metrics["YAC"]["padding_aware_controls"]["features"])
    tests=[]
    for feature in keys:
        for task in ("word_length_delta_r2","first_word_delta_ba"):
            vals=[]
            for s in SUBJECTS:
                q=metrics[s]["padding_aware_controls"]["features"][feature]
                if task=="word_length_delta_r2": v=q["word_length"]["test_r2"]-q["word_length"]["train_mean_baseline_r2"]
                else: v=q["first_word"]["test_balanced_accuracy"]-.5
                vals.append(float(v))
            tests.append({"feature":feature,"task":task,"subject_effects":vals,"mean_effect":float(np.mean(vals)),
                "bootstrap95":boot_ci(vals),"signflip_p":signflip_p(vals)})
    adjusted=holm([x["signflip_p"] for x in tests])
    for x,pv in zip(tests,adjusted): x["holm_p"] = pv
    padjson={"seed":SEED,"subjects":SUBJECTS,"n_subjects":len(SUBJECTS),"bootstrap_resamples":20000,
             "signflip_test":"exact two-sided sign flips over subjects","holm_family":"24 tests (12 feature variants x 2 targets)","tests":tests}
    (base/"padding_aggregate.json").write_text(json.dumps(padjson,indent=2),encoding="utf-8")
    corrs=[]
    for target in ("word_length_chars","log1p_train_frequency","content_word_indicator"):
        vals=[metrics[s]["padding_correlations"][target]["r"] for s in SUBJECTS]
        corrs.append((target,vals,float(np.mean(vals)),boot_ci(vals)))
    pad_lines=["# Padding and duration confound audit (four verified subjects)","",
      "True first-segment length L is obtained from each verified source file. Percent zero-padded is the share of cache rows whose L<250; truncated is L>250. The visible length feature uses the last nonzero cache sample and is capped at 250.","",
      "| Subject | Rows | Zero-padded | Truncated | Mean padded fraction | L quantiles (samples: min/p5/p25/p50/p75/p95/max) | Mean segment / pad duration estimate (ms) |",
      "|---|---:|---:|---:|---:|---|---:|"]
    for r in pad:
        q=r['true_length_q']; qstr=" / ".join(f"{q[k]:.0f}" for k in ('0','0.05','0.25','0.5','0.75','0.95','1'))
        pad_lines.append(f"| {r['subject']} | {r['n']} | {r['zero_padded']:.2%} | {r['truncated']:.2%} | {r['mean_pad_fraction']:.3f} | {qstr} | {r['mean_true_ms_estimate']:.1f} / {r['mean_pad_ms_estimate']:.1f} |")
    pad_lines += ["","## Length associations","","Subject-level Spearman correlations with word length and log training frequency, and point-biserial association with content/function status:","","| Target | Subject effects | Mean | Subject-bootstrap 95% CI |"]
    pad_lines += [f"| {k} | {', '.join(f'{v:.3f}' for v in vals)} | {mean:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] |" for k,vals,mean,ci in corrs]
    pad_lines += ["","## Duration-only fixed subject split","",f"Training participants: {', '.join(duration['split']['train'])}; validation: {', '.join(duration['split']['validation'])}; test: {', '.join(duration['split']['test'])}. Visible-length proxy exactly matched min(source L,250) for all verified rows (YAC, YSL, YTL, YDR); rows with L≤250 were exact. Test word-length R² was {duration['test']['word_length']['r2']:.4f} versus train-mean {duration['test']['word_length']['train_mean_baseline_r2']:.4f} (alpha {duration['test']['word_length']['selected_alpha']}). First-word balanced accuracy was {duration['test']['first_word']['balanced_accuracy']:.4f} (chance 0.5; alpha {duration['test']['first_word']['selected_alpha']}). Duration-only word-identity metrics were top-1 {duration['test']['word_identity']['ridge_duration_only']['top1']:.4f}, top-5 {duration['test']['word_identity']['ridge_duration_only']['top5']:.4f}, MRR {duration['test']['word_identity']['ridge_duration_only']['mrr']:.4f}; train-frequency prior was top-1 {duration['test']['word_identity']['training_frequency_prior']['top1']:.4f}, top-5 {duration['test']['word_identity']['training_frequency_prior']['top5']:.4f}, MRR {duration['test']['word_identity']['training_frequency_prior']['mrr']:.4f}. The identity candidate set is 2,387 training words; all test rows were in-vocabulary. L is right-censored at 250, so this tests the padding-visible cue, not true length for truncated rows.","",
      "## Padding-aware within-subject reruns","","Sentence-disjoint per-subject Ridge models used the same 70/15/15 sentence split and validation-only alpha selection as the Stage 1 controls. Feature variants: summary, 10 equal time-window channel means, every-10th-sample; each tested on the full padded 250 samples and on non-padded samples only, with and without log L. 95% intervals below resample subjects; exact two-sided sign-flip tests are over four subjects; Holm correction covers all 24 target-by-feature variants. No adjusted result crosses .05 (minimum exact sign-flip p is .125 with n=4).","",
      "| Feature / padding treatment | Mean word-length ΔR² over train-mean | 95% CI | Holm p | Mean first-word BA | 95% CI | Holm p |"]
    for i in range(0,len(tests),2):
        a,b=tests[i],tests[i+1]
        # tests are alternating task order within feature.
        pad_lines.append(f"| {a['feature']} | {a['mean_effect']:.4f} | [{a['bootstrap95'][0]:.4f}, {a['bootstrap95'][1]:.4f}] | {a['holm_p']:.3f} | {b['mean_effect']+.5:.3f} | [{b['bootstrap95'][0]+.5:.3f}, {b['bootstrap95'][1]+.5:.3f}] | {b['holm_p']:.3f} |")
    pad_lines += ["","## Interpretation","","94–99.5% of epochs are zero-padded. The loader computes each channel's mean and standard deviation over all 250 samples, including zero padding; it then subtracts that mean, divides by the full-row standard deviation (floor 0.001), and clips. Thus padding is no longer zero after demeaning (tail values equal −mean); short segments also have valid-region amplitude rescaled by the full-window standard deviation. Padding clearly provides a visible duration cue, but the duration-only identity model is nearly indistinguishable from the training-frequency prior. Word-length R² and first-word BA remain exploratory across four subjects; no padding-aware target survives Holm correction. Non-padded 10-window first-word BA averages near 0.59, but subject-bootstrap intervals/Holm tests are weak with n=4. No evidence here supports a word-identity gain from padding alone; padding may still modulate amplitude features and should be removed or explicitly controlled in future models.",""]
    old_c2=load(ROOT/"reports_v2/stage1/C2_sentence_disjoint/metrics.json")
    old_c3b=load(ROOT/"reports_v2/stage1/C3b_sentence_disjoint/metrics.json")
    pad_lines += ["","## Comparison with earlier Stage 1 values (10-window feature)","",
      "| Subject | Stage 1 C2 R² | Stage 2 padded C2 R² | Stage 2 non-padded C2 R² | Stage 1 C3b BA | Stage 2 padded C3b BA | Stage 2 non-padded C3b BA |"]
    for s in SUBJECTS:
        old_len=next(x for x in old_c2["feature_and_regression_results"] if x["within_subject"]["feature_set"]=="summary_plus_10_windows")["within_subject"]["targets"]["word_length"]["per_subject"][s]["offsets"][0]["test_r2"]
        old_ba=next(x for x in old_c3b["features"]["summary_plus_10_windows"]["per_subject"][s]["offsets"] if x.get("offset_k")==0)["test_balanced_accuracy"]
        full=metrics[s]["padding_aware_controls"]["features"]["summary_plus_10_windows|full_250"]["word_length"]
        clean=metrics[s]["padding_aware_controls"]["features"]["summary_plus_10_windows|nonpadded"]["word_length"]
        full_ba=metrics[s]["padding_aware_controls"]["features"]["summary_plus_10_windows|full_250"]["first_word"]["test_balanced_accuracy"]
        clean_ba=metrics[s]["padding_aware_controls"]["features"]["summary_plus_10_windows|nonpadded"]["first_word"]["test_balanced_accuracy"]
        pad_lines.append(f"| {s} | {old_len:.4f} | {full['test_r2']:.4f} | {clean['test_r2']:.4f} | {old_ba:.3f} | {full_ba:.3f} | {clean_ba:.3f} |")
    pad_lines += ["","These comparisons use the same stored sentence partition protocol. The non-padded 10-window first-word score rises for YAC and YDR, falls slightly for YSL and YTL, and averages .589 across the four. Word-length R² values remain close to the train-mean reference. The pattern is heterogeneous and the four-subject Holm-adjusted tests are not significant.",""]
    (base/"padding_audit.md").write_text("\n".join(pad_lines),encoding="utf-8")

    # Band probe subject aggregation and schema.
    bsubjects=band["subjects"]; fsets=list(bsubjects["YAC"]["features"])
    bandlines=["# Official band-feature feasibility probe (exploratory)","",
      "All models use within-subject sentence-disjoint 70/15/15 splits (seed 20261211), train-only median imputation/z-scoring, Ridge/RidgeClassifier, and alpha selected on validation only. Direct FFD band vectors were used for rows with nonempty 105-channel values. Four subjects only; all tests are exploratory.","",
      "| Feature | Valid rows YAC/YSL/YTL/YDR | Word length R² mean [95% CI] | First-word BA mean [95% CI] | Content/function BA mean [95% CI] | Matched pair per subject | Pair BA mean [95% CI] |"]
    bandlines += ["|---|---|---:|---:|---:|---|---:|"]
    for f in fsets:
        if not all(f in bsubjects[s]["features"] and "word_length" in bsubjects[s]["features"][f] for s in SUBJECTS): continue
        vals=[bsubjects[s]["features"][f] for s in SUBJECTS]
        r2=[q["word_length"]["test_r2"] for q in vals]
        ba=[q["first_word"]["test_balanced_accuracy"] for q in vals]
        cb=[q["content_vs_function"]["test_balanced_accuracy"] for q in vals]
        pairs=[q.get("matched_frequency_pair") for q in vals]
        pairba=[p["result"]["test_balanced_accuracy"] for p in pairs if p and "result" in p]
        ci_l,ci_f,ci_c=boot_ci(r2),boot_ci(ba),boot_ci(cb)
        ci_p=boot_ci(pairba) if pairba else [float('nan'),float('nan')]
        bandlines.append(f"| {f} | {' / '.join(str(q.get('n_rows',0)) for q in vals)} | {np.mean(r2):.4f} [{ci_l[0]:.4f},{ci_l[1]:.4f}] | {np.mean(ba):.3f} [{ci_f[0]:.3f},{ci_f[1]:.3f}] | {np.mean(cb):.3f} [{ci_c[0]:.3f},{ci_c[1]:.3f}] | {'; '.join('/'.join(p['words']) for p in pairs if p)} | {np.mean(pairba) if pairba else float('nan'):.3f} [{ci_p[0]:.3f},{ci_p[1]:.3f}] |")
    all_eight=[]
    for s in SUBJECTS:
        p=bsubjects[s]["features"]["all_eight"].get("matched_frequency_pair")
        if p: all_eight.append({"subject":s,"words":p["words"],"train_counts":p["train_counts"],
            "result":p["result"],"null":p.get("permutation_null")})
    bandlines += ["","## Matched-frequency pair and full-pipeline permutation null","","The pair for each participant was selected from training rows only: both words occurred at least five times and training-count ratio ≤1.25, minimizing log frequency ratio. The eight-band concatenated feature model was tested with 200 full-pipeline permutations per subject. For each permutation, labels were globally shuffled within train, validation, and test partitions separately (preserving each partition's class balance); alpha selection and classifier fitting were repeated, and the permuted test labels were scored. Shuffling within sentence was rejected after audit because singleton pair occurrences made the null nearly unchanged from real labels.","","| Subject | Pair | Test BA | Null mean | Null 2.5–97.5% | Real percentile | Upper-tail p |"]
    for q in all_eight:
        n=q['null']; bandlines.append(f"| {q['subject']} | {' vs '.join(q['words'])} | {q['result']['test_balanced_accuracy']:.3f} | {n['mean']:.3f} | [{n['q025']:.3f}, {n['q975']:.3f}] | {n['percentile_real']:.1f}% | {n['p_upper_plus1']:.3f} |")
    bandlines += ["","No subject's matched-frequency score has a permutation p<.05; the YTL 0.90 result has a broad null reaching 0.90 and p=.104. For the four-subject mean across the eight-band pair, observed BA is "+f"{np.mean([q['result']['test_balanced_accuracy'] for q in all_eight]):.3f}. Individual bands have small positive/negative word-length R² near zero and sometimes elevated first-word/content BA; with one held-out sentence split per subject and no corrected band-wise tests, these do not establish a replicable band effect.","","## Structure, missingness, key alignment, and band ranges","","The source exposes 80 EEG-related word fields: five fixation measures (FFD, SFD, GD, GPT, TRT) × eight suffixes (t1, t2, a1, a2, b1, b2, g1, g2), each with a direct and `_diff` variant. The direct vectors are 105×1 float64 (105 electrodes); `_diff` vectors are 48×1 float64. MATLAB encodes empty fields using the `MATLAB_empty` attribute and a two-element uint64 shape marker; these are missing values, not feature values. The direct FFD features are keyed by the word's index in each sentence and map exactly to cached `(sentence_id, word_id)` keys for the four verified subjects. Some numeric feature vectors contain NaNs and zeros; zeros are retained as stored numeric values. The source files do not provide documented Hz boundaries or units for these suffixes; no physiological band ranges are inferred. The `_diff` semantics also remain undocumented from these files.",""]
    # Direct comparison to the within-subject duration-only baseline.
    bandlines += ["","## Comparison with duration-only baselines","",
      "The baseline is the last nonzero cache sample (capped at 250), which was exactly validated against min(source length, 250) on all four subjects. This is the padding-visible duration cue; it cannot distinguish lengths above 250 samples. The matched pair is selected from the training sentences with the same frequency rule as for band models.","",
      "| Subject | Target | Eight-band BA/R² | Duration-only BA/R² | Baseline |"]
    for s in SUBJECTS:
        b=bsubjects[s]["features"]["all_eight"]
        d=duration["within_subject_duration_only"][s]
        bandlines.append(f"| {s} | Word length R² | {b['word_length']['test_r2']:.4f} | {d['word_length']['test_r2']:.4f} | train-mean R²={d['word_length']['train_mean_baseline_r2']:.4f} |")
        for task,key in (("First word","first_word"),("Content/function","content_vs_function")):
            bandlines.append(f"| {s} | {task} BA | {b[key]['test_balanced_accuracy']:.3f} | {d[key]['test_balanced_accuracy']:.3f} | chance BA=.500 |")
        bp=b.get("matched_frequency_pair")
        dp=d.get("matched_frequency_pair")
        if bp and dp:
            bandlines.append(f"| {s} | Pair {', '.join(bp['words'])} BA | {bp['result']['test_balanced_accuracy']:.3f} | {dp['test_balanced_accuracy']:.3f} | pair prior BA=.500 |")
    bandlines += ["","## Field names and missing-value counts","",
      "Field names are the full cross-product listed below. For each fixation measure, direct fields are the eight suffixes; every one also has an `_diff` form:",""]
    inv=load(base/"band_inventory.json")
    for measure in ("FFD","SFD","GD","GPT","TRT"):
        names=[f"{measure}_{b}" for b in ("t1","t2","a1","a2","b1","b2","g1","g2")]
        bandlines.append(f"- {measure}: `"+"`, `".join(names)+"`; `_diff` counterparts for all eight.")
    bandlines += ["","`MATLAB_empty=1` is used for unfixated-word FFD fields and for fixation-measure values that are undefined for that word (for example, SFD when there is no second fixation). These empty arrays are represented by a 2-element uint64 shape marker and are not feature values. Fixed-word direct arrays are 105×1 float64; fixed-word `_diff` arrays are 48×1 float64. FFD_t1 is populated for every fixated word in these files. Numeric vectors also contain sparse NaNs and zeros; these are not converted to the empty marker. The exact per-field, per-subject counts are in `band_inventory.json`.","",
      "| Subject | Source words | Fixated words | Unfixated words | Empty FFD_t1 among unfixated | Empty SFD_t1 among fixated | Numeric FFD_t1 NaN fraction | Numeric FFD_t1 zero fraction |"]
    for s in SUBJECTS:
        q=inv[s]; f=q["fields"]["FFD_t1"]; sf=q["fields"]["SFD_t1"]
        bandlines.append(f"| {s} | {q['words']} | {q['fixated_words']} | {q['unfixated_words']} | {f['empty_unfixated']} | {sf['empty_fixed']} | {f['nan_fraction_numeric_values']:.5f} | {f['zero_fraction_numeric_values']:.5f} |")
    (base/"band_features_probe.md").write_text("\n".join(bandlines),encoding="utf-8")

    # One JSON index for reproducibility/hand-off.
    report={"subjects":SUBJECTS,"crossmatch":cross,"timing":tim,"padding_subjects":pad,"padding_tests":tests,
        "duration_only":duration["test"],"band_feature_summary_source":"band_features_probe/metrics.json"}
    (base/"summary_metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    cfg={"subjects":SUBJECTS,"bootstrap_resamples":20000,"seed":SEED,"holm_family":"24 padding tests; subject sign-flip; four-subject intervals",
         "inputs":["subjects/*/metrics.json","duration_only/metrics.json","band_features_probe/metrics.json","band_inventory.json","offset_tie_diagnostics.json","Stage 1 C2 and C3b metrics"],
         "outputs":["crossmatch_all.md","timing_report.md","padding_audit.md","band_features_probe.md","summary_metrics.json"]}
    (base/"summary_config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    print("Wrote Stage 2 summary reports.")

if __name__=="__main__": main()
