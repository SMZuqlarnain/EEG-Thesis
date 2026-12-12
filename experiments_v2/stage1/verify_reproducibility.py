"""Re-evaluate one saved Phase 3 E1 checkpoint and its training-prior baseline.

This is a read-only verification: it does not write to existing experiment
directories or select a checkpoint. It writes a config and metrics record to
reports_v2/stage1/reproducibility_check/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments_v2" / "phase3"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "sanity"))

from common import classification_metrics, seed_all  # noqa: E402
from cv_models import build_model, model_forward  # noqa: E402
from train_cv_model import (  # noqa: E402
    TrialDataset,
    load_cache,
    load_fold,
    majority_metrics as phase3_majority_metrics,
    normalize_batch,
)


def main() -> None:
    split_name = "fold_01"
    model_name = "E1"
    seed = 42
    run_dir = ROOT / "experiments_v2" / "phase3" / "runs" / split_name / model_name / f"seed_{seed}"
    out_dir = ROOT / "reports_v2" / "stage1" / "reproducibility_check"
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = run_dir / "best_validation_mrr.pt"
    saved_metrics_path = run_dir / "metrics.json"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved = json.loads(saved_metrics_path.read_text(encoding="utf-8"))
    folder, fold_config, prototypes, tables, parts = load_fold(split_name)
    assert folder == ROOT / "experiments_v2" / "phase3" / "folds" / split_name
    test_indices, test_y = parts["test"]
    assert saved["split"] == split_name and saved["model"] == model_name and saved["seed"] == seed
    assert len(test_y) == saved["test_metrics"]["test"]["n"]
    assert checkpoint["epoch"] == saved["best_epoch"]

    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, tables["n_channels"], tables["n_times"],
                        torch.from_numpy(prototypes), len(fold_config["subject_partitions"]["train"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    cache = load_cache()
    test_ds = TrialDataset(cache, test_indices, test_y, tables)
    loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0,
                        pin_memory=torch.cuda.is_available())
    logits_parts = []
    with torch.inference_mode():
        for x, _y, _subject in loader:
            x = normalize_batch(x.to(device, non_blocking=True))
            logits_parts.append(model_forward(model, model_name, x)[0].float().cpu().numpy())
    logits = np.concatenate(logits_parts, axis=0)
    recomputed_e1 = classification_metrics(test_y, logits, len(prototypes))
    recomputed_prior = phase3_majority_metrics(parts["train"][1], test_y, len(prototypes))
    saved_e1 = saved["test_metrics"]["test"]
    saved_prior = saved["test_metrics"]["training_frequency_ranked_majority_baseline"]
    metric_names = ("top1", "top5", "mrr")

    def compare(observed: dict, expected: dict) -> dict:
        return {
            metric: {
                "recomputed": float(observed[metric]),
                "saved": float(expected[metric]),
                "recomputed_4dp": f"{observed[metric]:.4f}",
                "saved_4dp": f"{expected[metric]:.4f}",
                "match_4dp": f"{observed[metric]:.4f}" == f"{expected[metric]:.4f}",
            }
            for metric in metric_names
        }

    e1_comparison = compare(recomputed_e1, saved_e1)
    prior_comparison = compare(recomputed_prior, saved_prior)
    payload = {
        "check": "saved_phase3_checkpoint_re_evaluation",
        "split": split_name,
        "model": model_name,
        "seed": seed,
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "metrics_file": str(saved_metrics_path.relative_to(ROOT)),
        "device": str(device),
        "test_rows": int(len(test_y)),
        "candidate_count": int(len(prototypes)),
        "checkpoint_epoch_selected_on_validation": int(checkpoint["epoch"]),
        "e1": {"comparison": e1_comparison, "all_match_4dp": all(e1_comparison[m]["match_4dp"] for m in metric_names)},
        "training_frequency_prior": {
            "comparison": prior_comparison,
            "all_match_4dp": all(prior_comparison[m]["match_4dp"] for m in metric_names),
            "recomputed_majority_class_index": int(recomputed_prior["predicted_majority_class_index"]),
            "saved_most_common_prediction_index": int(saved_prior["most_common_prediction_index"]),
        },
        "recomputed_full_metrics": {"e1": recomputed_e1, "training_frequency_prior": recomputed_prior},
        "overall_match_4dp": all(e1_comparison[m]["match_4dp"] for m in metric_names)
        and all(prior_comparison[m]["match_4dp"] for m in metric_names),
    }
    config = {
        "python": sys.version,
        "seed": seed,
        "split": split_name,
        "model": model_name,
        "test_evaluation": "one read-only re-evaluation of the saved checkpoint; no selection or tuning",
        "comparison_precision": 4,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    if not payload["overall_match_4dp"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
