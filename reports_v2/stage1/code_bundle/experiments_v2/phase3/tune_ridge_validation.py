"""Validation-select ridge regularization, then evaluate the held-out test once."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments_v2" / "sanity"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "phase3"))
from common import classification_metrics, seed_all
from s4_simple_baselines import make_features, standardize
from train_cv_model import load_cache, load_fold, result_payload

ALPHAS = [0.1, 1.0, 10.0]
SPLITS = [f"fold_{i:02d}" for i in range(1, 7)] + ["unseen_sentence"]
OUT = HERE / "ridge_validation_selected"


def tune_split(split_name: str, seed: int = 42):
    started = time.time()
    seed_all(seed)
    folder, fold_config, prototypes, tables, parts = load_fold(split_name)
    train_idx, train_y = parts["train"]
    val_idx, val_y = parts["validation"]
    test_idx, test_y = parts["test"]
    cache = load_cache()
    _, xtr = make_features(cache, train_idx)
    _, xval = make_features(cache, val_idx)
    _, xtest = make_features(cache, test_idx)
    xtr_s, xval_s, scaler = standardize(xtr, xval)
    _, xtest_s, _ = standardize(xtr, xtest)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train = torch.from_numpy(xtr_s).to(device)
    x_validation = torch.from_numpy(xval_s).to(device)
    target_vectors = torch.from_numpy(prototypes[train_y]).to(device)
    target_mean = target_vectors.mean(0, keepdim=True)
    gram = x_train.T @ x_train
    rhs = x_train.T @ (target_vectors - target_mean)
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=device)
    prototype_tensor = torch.from_numpy(prototypes).to(device)
    candidate_results = []
    candidates = []
    for alpha in ALPHAS:
        coef = torch.linalg.solve(gram + alpha * eye, rhs)
        predicted = F.normalize(x_validation @ coef + target_mean, dim=-1)
        val_logits = (predicted @ prototype_tensor.T).float().cpu().numpy()
        val_metrics = classification_metrics(val_y, val_logits, len(prototypes))
        candidate_results.append({"alpha": alpha, "validation_mrr": float(val_metrics["mrr"])})
        candidates.append((float(val_metrics["mrr"]), alpha, coef, val_metrics))
    _, selected_alpha, selected_coef, val_metrics = max(candidates, key=lambda row: (row[0], -row[1]))
    selected_val_mrr = max(row["validation_mrr"] for row in candidate_results)
    x_test = torch.from_numpy(xtest_s).to(device)
    test_embedding = F.normalize(x_test @ selected_coef + target_mean, dim=-1)
    test_logits = (test_embedding @ prototype_tensor.T).float().cpu().numpy()
    counts = np.bincount(train_y, minlength=len(prototypes))
    run_dir = OUT / split_name / "ridge" / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(run_dir / "ridge_model.npz", coef=selected_coef.float().cpu().numpy(),
                        target_mean=target_mean.float().cpu().numpy(), feature_mean=scaler["mean"],
                        feature_scale=scaler["scale"])
    config = {
        "experiment": f"phase3_{split_name}_ridge_validation_selected", "split": split_name,
        "model": "ridge_to_fastText_prototypes", "seed": seed, "git_commit": None,
        "alpha_candidates": ALPHAS, "validation_mrr_by_alpha": candidate_results,
        "alpha": selected_alpha, "checkpoint_selection": "highest validation MRR; alpha selected before held-out test evaluation",
        "training_only_scaler": True,
        "features": "per-channel mean, variance, four normalized-DFT interval powers, plus flattened every-10th-sample epoch",
        "candidate_count": len(prototypes), "candidate_vocabulary_source": fold_config["vocabulary_count_source"],
        "participants": fold_config["subject_partitions"],
        "device": str(device), "n_test_sentences_found_in_train": fold_config["n_test_sentences_found_in_train"],
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    metrics = result_payload("ridge", split_name, seed, config, fold_config["vocabulary"], train_y,
                             test_y, test_logits, None, tables, test_idx, counts, val_metrics,
                             None, [], time.time() - started, run_dir)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    test = metrics["test_metrics"]["test"]
    row = {"split": split_name, "model": "ridge", "seed": seed, "alpha": selected_alpha,
           "validation_mrr": selected_val_mrr, "test_top1": test["top1"], "test_top5": test["top5"],
           "test_mrr": test["mrr"], "unique_predictions": test["unique_predictions"],
           "run_dir": str(run_dir.relative_to(ROOT))}
    print(json.dumps(row, indent=2), flush=True)
    with (ROOT / "reports_v2" / "experiment_log.md").open("a", encoding="utf-8") as log:
        log.write(f"\n### Phase 3 validation-selected ridge {split_name}/seed {seed}\n\n")
        log.write(f"- Status: complete; alpha candidates {ALPHAS}; selected alpha {selected_alpha}; validation MRR {selected_val_mrr:.6f}.\n")
        log.write(f"- Test top-1/top-5/MRR: {test['top1']:.6f}/{test['top5']:.6f}/{test['mrr']:.6f}; unique predictions {test['unique_predictions']}; most-common share {test['most_common_prediction_share']:.6f}.\n")
        log.write(f"- Config/metrics: `{run_dir.relative_to(ROOT)}`; seed {seed}; git commit unavailable.\n")
        log.write("- Interpretation: alpha selected on validation MRR before final test evaluation.\n")
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in SPLITS:
        result_dir = OUT / split / "ridge" / "seed_42"
        if (result_dir / "metrics.json").exists():
            metrics = json.loads((result_dir / "metrics.json").read_text(encoding="utf-8"))
            test = metrics["test_metrics"]["test"]
            rows.append({"split": split, "status": "already_complete", "alpha": metrics["config"]["alpha"],
                         "validation_mrr": metrics["validation_mrr"], "test_top1": test["top1"],
                         "test_top5": test["top5"], "test_mrr": test["mrr"]})
            continue
        if result_dir.exists():
            raise RuntimeError(f"Partial output exists; inspect manually before retrying: {result_dir}")
        rows.append(tune_split(split))
    progress = {"splits": SPLITS, "alpha_candidates": ALPHAS, "rows": rows}
    (OUT / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
