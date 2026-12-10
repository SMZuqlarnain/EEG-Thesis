import json
from pathlib import Path

rows = json.loads(Path("reports/e1_v2_comparison_stats.json").read_text(encoding="utf-8"))
for row in rows:
    c = row["classification"]
    s = row["semantic"]
    p = row["predictions"]
    print("==", row["ablation"], "epoch", row["selection"]["checkpoint_epoch"], "sec", round(row["seconds"], 1))
    print(
        " top1", round(c["top1"], 5),
        "top5", round(c["top5"], 5),
        "ba", round(c["balanced_accuracy"], 6),
        "macro", round(c["macro_f1_all_classes"], 6),
        "wF1", round(c["weighted_f1"], 5),
    )
    print(
        " mrr", round(s["semantic_mrr"], 5),
        "true", round(s["mean_cosine_true_word"], 5),
        "roll", round(s["mean_cosine_roll1_word"], 5),
        "gap", round(s["cosine_gap_roll1"], 6),
        "other", round(s["mean_cosine_other_classes"], 5),
    )
    print(
        " entropy", round(p["prediction_entropy_nats"], 3),
        "recall>0", p["n_classes_with_recall_gt_0"],
        "pair", round(row["embeddings"]["mean_pairwise_cosine"], 3),
        "corr_gap_mrr", None if row["val_corr_gap_mrr"] is None else round(row["val_corr_gap_mrr"], 3),
        "corr_gap_top1", None if row["val_corr_gap_top1"] is None else round(row["val_corr_gap_top1"], 3),
        "best_mrr_epoch", row["best_val_mrr_epoch"],
    )
    for name, block in (("e1", row["versus_e1"]), ("maj", row["versus_majority"])):
        for sub, st in block.items():
            lo, hi = st["trial_bootstrap_95ci"]
            print(
                f"  vs {name} {sub} d={st['accuracy_difference']:+.4f} ci=[{lo:+.4f},{hi:+.4f}] p={st['paired_signflip_p']:.4f}"
            )
    for subj in row["by_subject"]:
        print(
            "  subj", subj["subject"],
            "top1", round(subj["top1"], 4),
            "top5", round(subj["top5"], 4),
            "mrr", round(subj["semantic_mrr"], 4),
            "pct_the", round(subj["majority_prediction_pct"], 3),
        )
