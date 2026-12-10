"""Recompute stopword-filtered retrieval metrics from saved Phase 3 predictions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "experiments_v2" / "phase3" / "runs"
TUNED_RUNS = ROOT / "experiments_v2" / "phase3" / "ridge_validation_selected"
FOLDS = ROOT / "experiments_v2" / "phase3" / "folds"
STOPWORDS = ROOT / "reports_v2" / "stopwords_english.txt"


def main():
    raw = STOPWORDS.read_bytes()
    stopwords = {w.strip().lower() for w in raw.decode("utf-8").splitlines() if w.strip()}
    digest = hashlib.sha256(raw).hexdigest()
    updated = 0
    metric_paths = sorted(RUNS.glob("*/*/seed_*/metrics.json")) + sorted(TUNED_RUNS.glob("*/*/seed_*/metrics.json"))
    for metric_path in metric_paths:
        rel = metric_path.relative_to(RUNS if RUNS in metric_path.parents else TUNED_RUNS)
        split = rel.parts[0]
        metrics = json.loads(metric_path.read_text(encoding="utf-8"))
        output_path = metric_path.parent / metrics["test_outputs"]
        with np.load(output_path, allow_pickle=False) as data:
            y = data["y_true"].astype(np.int64)
            pred = data["y_pred"].astype(np.int64)
            rank = data["rank"].astype(np.int64)
            top5 = data["top5_hit"].astype(bool)
            words = np.char.lower(np.char.strip(data["word"].astype(str)))
        mask = np.asarray([word not in stopwords for word in words], dtype=bool)
        config = json.loads((FOLDS / split / "config.json").read_text(encoding="utf-8"))
        vocabulary = config["vocabulary"]
        if len(vocabulary) <= int(y.max()):
            raise AssertionError(f"Vocabulary/label mismatch in {metric_path}")
        n_content = int(mask.sum())
        if not n_content:
            raise AssertionError(f"No non-stopword test labels in {metric_path}")
        selected_y = y[mask]
        counts = np.asarray([config["training_counts_by_vocabulary_word"][word] for word in vocabulary], dtype=np.int64)
        order = np.argsort(-counts, kind="stable")
        inverse = np.empty(len(order), dtype=np.int64)
        inverse[order] = np.arange(len(order)) + 1
        baseline_rank = inverse[selected_y]
        metrics.setdefault("test_metrics", {})["content_word_only"] = {
            "definition": "Only non-stopword target trials; rankings remain over the identical full training-only fold vocabulary used by primary evaluation.",
            "stopword_list": "reports_v2/stopwords_english.txt",
            "stopword_list_sha256": digest,
            "n_content_trials": n_content,
            "n_stopword_trials": int(len(y) - n_content),
            "n_candidates": len(vocabulary),
            "same_candidate_set_as_primary": True,
            "model": {
                "top1": float(np.mean(pred[mask] == selected_y)),
                "top5": float(np.mean(top5[mask])),
                "mrr": float(np.mean(1.0 / rank[mask])),
            },
            "training_frequency_ranked_majority_baseline": {
                "top1": float(np.mean(selected_y == order[0])),
                "top5": float(np.mean(baseline_rank <= 5)),
                "mrr": float(np.mean(1.0 / baseline_rank)),
            },
        }
        metric_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        updated += 1
    print(json.dumps({"metrics_files_updated": updated, "stopword_count": len(stopwords), "stopword_list_sha256": digest}, indent=2))


if __name__ == "__main__":
    main()
