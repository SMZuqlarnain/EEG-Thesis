"""Derive fixed-seed participant and verified-subject summaries from pair metrics."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports_v2" / "stage3"
SEED = 20261213
BOOT = 10000
VERIFIED = {"YAC", "YSL", "YTL", "YDR"}

def ci(x, rng):
    x = np.asarray(x, dtype=float)
    draws = x[rng.integers(0, len(x), size=(BOOT, len(x)))].mean(axis=1)
    return [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]

def main():
    metrics = json.loads((REPORT / "pairwise_metrics.json").read_text(encoding="utf-8"))
    rows = metrics["per_fold_pair_results"]
    feature_names = list(rows[0]["features"])
    by_feature = {}
    rng = np.random.default_rng(SEED + 991)
    subjects = sorted({s for r in rows for s in r["test_by_subject"]})
    for name in feature_names:
        subject = {}
        for sid in subjects:
            vals = [r["test_by_subject"][sid][name] for r in rows
                    if sid in r["test_by_subject"] and name in r["test_by_subject"][sid]]
            if vals:
                subject[sid] = float(np.mean(vals))
        vals = np.array(list(subject.values()))
        by_feature[name] = {
            "n_subjects": len(vals), "mean_subject_ba": float(vals.mean()),
            "subject_bootstrap_95ci": ci(vals, rng), "per_subject_ba": subject,
            "verified_four_mean": float(np.mean([subject[s] for s in sorted(VERIFIED) if s in subject])),
            "verified_four_bootstrap_95ci": ci([subject[s] for s in sorted(VERIFIED) if s in subject], rng),
            "conditional_all_18_uniform_cache": True,
        }
    primary_name = feature_names[0]
    # Use the analysis runner's prespecified primary bootstrap interval for the
    # primary report; this summary's bootstrap is reserved for diagnostic variants.
    by_feature[primary_name]["subject_bootstrap_95ci"] = metrics["primary"]["subject_bootstrap_95ci"]
    perm_subject = {}
    for sid in subjects:
        matching = [r for r in rows if sid in r["test_by_subject"] and primary_name in r["test_by_subject"][sid]]
        if matching:
            perm_subject[sid] = np.mean(np.array([r["primary_permutation"]["null_values"] for r in matching]), axis=0)
    all_draws = np.mean(np.stack([perm_subject[s] for s in subjects]), axis=0)
    verified_draws = np.mean(np.stack([perm_subject[s] for s in sorted(VERIFIED)]), axis=0)
    primary_real = by_feature[primary_name]["mean_subject_ba"]
    v4_real = by_feature[primary_name]["verified_four_mean"]
    summary = {
        "feature_sets": by_feature,
        "primary_verified_four_permutation": {
            "n_subjects": len(VERIFIED), "real_mean_ba": v4_real,
            "null_mean": float(verified_draws.mean()), "null_sd": float(verified_draws.std(ddof=1)),
            "null_95_range": [float(np.quantile(verified_draws,.025)),float(np.quantile(verified_draws,.975))],
            "real_percentile": float(100*np.mean(verified_draws <= v4_real)),
            "p_upper_plus1": float((1+np.sum(verified_draws >= v4_real))/(len(verified_draws)+1)),
            "subject_bootstrap_95ci": ci([by_feature[primary_name]["per_subject_ba"][s] for s in sorted(VERIFIED)], rng),
            "null_values": verified_draws.tolist(),
        },
        "primary_all18_null_sd_from_aggregate_draws": float(all_draws.std(ddof=1)),
        "primary_all18_aggregate_mde_80pct_alpha05_BA_points": float(100*2.801585*all_draws.std(ddof=1)),
        "observed_effect_vs_chance_BA_points": float(100*(primary_real-.5)),
        "warning": "All-18 summaries are conditional on uniform cache construction for the 14 source-unverified subjects.",
    }
    # Make the primary metrics JSON report MDE on the same already-aggregated
    # participant-mean statistic as its 200-draw null, not the unaggregated
    # subject/permutation scatter.
    metrics["primary"]["observed_null_based_mde_80pct_alpha05_BA_points"] = summary["primary_all18_aggregate_mde_80pct_alpha05_BA_points"]
    metrics["primary"]["mde_calculation"] = "(z0.975+z0.80) times SD of the 200 replicate-level participant-aggregated null means; 80% power, two-sided alpha .05"
    (REPORT / "pairwise_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    (REPORT / "pairwise_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps({"feature_sets":{k:{"mean":v["mean_subject_ba"],"ci":v["subject_bootstrap_95ci"],"verified4":v["verified_four_mean"]} for k,v in by_feature.items()},
        "verified4_primary_permutation":{k:v for k,v in summary["primary_verified_four_permutation"].items() if k!="null_values"},
        "all18_mde_pp":summary["primary_all18_aggregate_mde_80pct_alpha05_BA_points"]},indent=2))

if __name__ == "__main__":
    main()
