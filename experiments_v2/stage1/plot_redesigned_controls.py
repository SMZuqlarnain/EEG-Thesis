"""Create figures and a compact index for the saved Stage 1 controls."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports_v2" / "stage1"


def main() -> None:
    c3 = json.loads((OUT / "C3_sentence_disjoint" / "metrics.json").read_text(encoding="utf-8"))
    c3b = json.loads((OUT / "C3b_sentence_disjoint" / "metrics.json").read_text(encoding="utf-8"))
    c3b_last = json.loads((OUT / "C3b_lastword_sentence_disjoint" / "metrics.json").read_text(encoding="utf-8"))
    labels = {
        "summary": "Summary",
        "summary_plus_10_windows": "Summary + 10 windows",
        "summary_plus_every_10th": "Summary + every 10th sample",
    }
    colors = {"word_length": "#2166ac", "relative_word_position": "#b2182b"}
    offsets = np.asarray([-2, -1, 0, 1, 2])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, entry in zip(axes, c3["feature_and_target_results"]):
        within = entry["within_subject"]
        feature = within["feature_set"]
        for target, vals in within["targets"].items():
            means, lo, hi = [], [], []
            for k in offsets:
                agg = vals["aggregate_by_offset"][str(int(k))]["delta_r2_vs_baseline"]
                means.append(agg["mean"])
                lo.append(agg["bootstrap_95ci_over_subjects"][0])
                hi.append(agg["bootstrap_95ci_over_subjects"][1])
            ax.errorbar(offsets, means, yerr=[np.asarray(means) - lo, hi - np.asarray(means)],
                        marker="o", capsize=3, color=colors[target], label=target.replace("_", " "))
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(0, color="gray", linewidth=0.7, linestyle="--")
        ax.set_title(labels[feature])
        ax.set_xlabel("Target word offset k")
        ax.set_xticks(offsets)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Test ΔR² vs. training-mean baseline")
    axes[-1].legend(fontsize=8, loc="best")
    fig.suptitle("Sentence-disjoint within-subject alignment sweep (mean ± 95% subject bootstrap CI)")
    fig.tight_layout()
    fig.savefig(OUT / "C3_sentence_disjoint" / "alignment_sweep_subject_ci.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, (feature, values) in zip(axes, c3b["features"].items()):
        ks, means, lo, hi = [], [], [], []
        for k in (-2, -1, 0, 1, 2):
            agg = values["aggregate_by_offset"][str(k)]
            if agg["n_estimable_subjects"] == 0:
                continue
            ks.append(k); means.append(agg["mean_balanced_accuracy"])
            lo.append(agg["bootstrap_95ci_over_subjects"][0]); hi.append(agg["bootstrap_95ci_over_subjects"][1])
        means = np.asarray(means)
        ax.errorbar(ks, means, yerr=[means - lo, hi - means], marker="o", capsize=3, color="#4d9221")
        ax.axhline(0.5, color="black", linewidth=0.8, linestyle="--", label="Chance")
        ax.axvline(0, color="gray", linewidth=0.7, linestyle=":")
        ax.set_title(labels[feature]); ax.set_xlabel("Target word offset k")
        ax.set_xticks((-2, -1, 0, 1, 2)); ax.grid(alpha=0.2)
    axes[0].set_ylabel("Balanced accuracy (mean ± 95% subject bootstrap CI)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("C3b: classify whether target word n+k is sentence-initial")
    fig.tight_layout()
    fig.savefig(OUT / "C3b_sentence_disjoint" / "first_word_offsets_subject_ci.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, feature in zip(axes, c3b["features"]):
        for payload, color, marker, label in ((c3b, "#2166ac", "o", "First word"),
                                               (c3b_last, "#b2182b", "s", "Last word")):
            vals = payload["features"][feature]["aggregate_by_offset"]
            xs, means, lo, hi = [], [], [], []
            for k in (-2, -1, 0, 1, 2):
                agg = vals[str(k)]
                if agg["n_estimable_subjects"] == 0:
                    continue
                xs.append(k); means.append(agg["mean_balanced_accuracy"])
                lo.append(agg["bootstrap_95ci_over_subjects"][0]); hi.append(agg["bootstrap_95ci_over_subjects"][1])
            means = np.asarray(means)
            ax.errorbar(xs, means, yerr=[means - lo, hi - means], marker=marker, capsize=3,
                        color=color, label=label)
        ax.axhline(0.5, color="black", linewidth=0.8, linestyle="--", label="Chance")
        ax.axvline(0, color="gray", linewidth=0.7, linestyle=":")
        ax.set_title(labels[feature]); ax.set_xlabel("Target word offset k")
        ax.set_xticks((-2, -1, 0, 1, 2)); ax.grid(alpha=0.2)
    axes[0].set_ylabel("Balanced accuracy (mean ± 95% subject bootstrap CI)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("C3b first-word and last-word sentence-boundary curves")
    fig.tight_layout()
    fig.savefig(OUT / "C3b_sentence_disjoint" / "first_last_word_offsets_subject_ci.png", dpi=180)
    plt.close(fig)

    metrics = {
        "script": "experiments_v2/stage1/plot_redesigned_controls.py",
        "python": sys.version,
        "figures": [
            "reports_v2/stage1/C3_sentence_disjoint/alignment_sweep_subject_ci.png",
            "reports_v2/stage1/C3b_sentence_disjoint/first_word_offsets_subject_ci.png",
            "reports_v2/stage1/C3b_sentence_disjoint/first_last_word_offsets_subject_ci.png",
        ],
        "selection_or_test_access": "No model selection or new test evaluation; plots read saved metrics only.",
        "seed": 20261211,
    }
    (OUT / "plotting_config.json").write_text(json.dumps({"seed": 20261211, "inputs": ["C3_sentence_disjoint/metrics.json", "C3b_sentence_disjoint/metrics.json"]}, indent=2), encoding="utf-8")
    (OUT / "plotting_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
