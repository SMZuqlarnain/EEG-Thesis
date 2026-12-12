"""Holm-adjust C3/C3b test families and bootstrap paired C3b offsets."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports_v2" / "stage1"
SEED = 20261212
N_BOOT = 100_000


def holm(pairs: list[tuple[str, float]]) -> dict[str, float]:
    ordered = sorted(pairs, key=lambda pair: pair[1])
    n = len(ordered)
    running = 0.0
    adjusted = {}
    for rank, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (n - rank) * p))
        adjusted[name] = running
    return adjusted


def paired_bootstrap(differences: np.ndarray, rng: np.random.Generator) -> dict:
    d = np.asarray(differences, dtype=np.float64)
    n = len(d)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot = d[idx].mean(axis=1)
    observed = float(d.mean())
    # Null-centered bootstrap distribution for a two-sided test of mean difference = 0.
    null = boot - observed
    p = float((1 + np.count_nonzero(np.abs(null) >= abs(observed))) / (N_BOOT + 1))
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"n_subjects": n, "mean_paired_difference": observed,
            "percentile_95ci_over_subjects": [float(lo), float(hi)],
            "two_sided_null_centered_subject_bootstrap_p": p,
            "n_bootstrap": N_BOOT}


def main() -> None:
    rng = np.random.default_rng(SEED)
    c3 = json.loads((REPORTS / "C3_sentence_disjoint" / "metrics.json").read_text(encoding="utf-8"))
    c3b = json.loads((REPORTS / "C3b_sentence_disjoint" / "metrics.json").read_text(encoding="utf-8"))
    c3b_last = json.loads((REPORTS / "C3b_lastword_sentence_disjoint" / "metrics.json").read_text(encoding="utf-8"))

    c3_raw: list[tuple[str, float]] = []
    for feature in c3["feature_and_target_results"]:
        fs = feature["within_subject"]["feature_set"]
        for target, target_data in feature["within_subject"]["targets"].items():
            for k, agg in target_data["aggregate_by_offset"].items():
                name = f"{target}|{fs}|k={k}"
                c3_raw.append((name, float(agg["sign_flip_p_delta_r2"])))
    c3_adj = holm(c3_raw)

    c3b_raw: list[tuple[str, float]] = []
    c3b_chance = {}
    paired = {}
    for target_name, target_payload, paired_offsets in (
        ("first_word", c3b, (-1, -2)), ("last_word", c3b_last, (1, 2))
    ):
        for feature, feature_data in target_payload["features"].items():
            estimable_offsets = ("-2", "-1", "0") if target_name == "first_word" else ("0", "1", "2")
            for k in estimable_offsets:
                agg = feature_data["aggregate_by_offset"][k]
                name = f"chance|{target_name}|{feature}|k={k}"
                rawp = float(agg["sign_flip_p_vs_chance_two_sided_10000"])
                c3b_raw.append((name, rawp))
                c3b_chance[name] = {"raw_p": rawp, "mean_balanced_accuracy": agg["mean_balanced_accuracy"],
                                    "bootstrap_95ci_over_subjects": agg["bootstrap_95ci_over_subjects"],
                                    "n_subjects": agg["n_estimable_subjects"]}
            subjects = feature_data["per_subject"]
            by_offset = {sid: {int(row["offset_k"]): row["test_balanced_accuracy"] for row in data["offsets"]}
                         for sid, data in subjects.items()}
            for k in paired_offsets:
                common = sorted(sid for sid, val in by_offset.items()
                                if by_offset[sid].get(0) is not None and by_offset[sid].get(k) is not None)
                differences = np.asarray([by_offset[sid][0] - by_offset[sid][k] for sid in common], dtype=np.float64)
                name = f"paired_k0_minus_k{k}|{target_name}|{feature}"
                result = paired_bootstrap(differences, rng)
                result["subject_ids"] = common
                paired[name] = result
                c3b_raw.append((name, result["two_sided_null_centered_subject_bootstrap_p"]))
    c3b_adj = holm(c3b_raw)

    payload = {
        "analysis": "Holm correction across all C3 sign-flip tests; C3b chance tests plus paired k=0 versus k=-1/-2 subject-bootstrap tests",
        "seed": SEED, "n_paired_bootstrap": N_BOOT,
        "C3": {"family_size": len(c3_raw), "family_definition": "2 targets x 3 feature sets x 5 offsets = 30 subject-level sign-flip tests against each training-mean baseline",
               "tests": [{"test": name, "raw_p": p, "holm_adjusted_p": c3_adj[name]} for name, p in c3_raw]},
        "C3b": {"family_size": len(c3b_raw), "family_definition": "18 estimable balanced-accuracy chance tests (9 each for first/last word) plus 12 paired subject-bootstrap comparisons (6 each); structurally unsupported opposite-direction offsets are excluded",
                "chance_tests": [{"test": name, **vals, "holm_adjusted_p": c3b_adj[name]} for name, vals in c3b_chance.items()],
                "paired_offset_tests": [{"test": name, **vals, "holm_adjusted_p": c3b_adj[name]} for name, vals in paired.items()]},
        "limitations": ["C3b paired p-values use a null-centered percentile bootstrap over subjects.",
                        "Holm families are defined above; C3b uses all estimable chance and paired-offset tests together.",
                        "C3b balanced-accuracy comparisons are subject-level; participants are the resampling units."],
        "python": sys.version,
    }
    out = REPORTS / "multiple_comparison_adjustments_final"
    out.mkdir(parents=True, exist_ok=False)
    config = {"seed": SEED, "bootstrap_resamples": N_BOOT,
              "C3_family": "30 tests: 2 targets x 3 feature sets x 5 offsets",
              "C3b_family": "18 estimable first/last-word chance tests + 12 paired-offset bootstrap tests",
              "paired_comparisons": ["first word: k=0 vs k=-1/-2", "last word: k=0 vs k=+1/+2"],
              "uses_saved_subject_level_metrics_only": True}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out / "metrics.json"), "C3_family_size": len(c3_raw), "C3b_family_size": len(c3b_raw)}, indent=2))


if __name__ == "__main__":
    main()
