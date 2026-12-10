"""Train one Phase 3 model/fold/seed, select on validation MRR, then test once."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SANITY_DIR = ROOT / "experiments_v2" / "sanity"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SANITY_DIR))
from common import classification_metrics, seed_all
from cv_models import build_model, model_forward
from models.data import read_tables
from models.paths import CACHE_META_PATH, CACHE_PATH


PHASE2_RECIPE = {
    "loss": "cross_entropy over frozen word prototypes (one-positive softmax/InfoNCE)",
    "temperature": 0.05,
    "learning_rate": 3e-4,
    "weight_decay": 0.01,
    "epochs": 8,
    "batch_size": 256,
    "warmup_epochs": 2,
    "gradient_clip_norm": 1.0,
    "augmentation": "time shift +/-4, shared 12-sample zero span, 5% channel dropout, gain 0.9-1.1, Gaussian noise sd 0.02",
    "checkpoint_selection": "highest validation MRR",
}


class TrialDataset(Dataset):
    def __init__(self, cache, indices, labels, tables, subject_to_class=None):
        self.cache = cache
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.tables = tables
        self.subject_to_class = subject_to_class or {}
        self.subject_labels = np.asarray([
            self.subject_to_class.get(str(tables["subject"][row]), -1) for row in self.indices
        ], dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        row = int(self.indices[i])
        # Keep cached fp16 data compact through collation. Normalize the full
        # batch on the training device to avoid one NumPy reduction per trial.
        x = np.asarray(self.cache[row]).copy()
        return torch.from_numpy(x), int(self.labels[i]), int(self.subject_labels[i])


def normalize_batch(x):
    """Match normalize_epochs per trial, vectorized over a batch."""
    x = x.float()
    scale = x.std(dim=1, correction=0, keepdim=True).clamp_min(1e-3)
    return (x / scale).clamp(-8.0, 8.0)


def augment(x):
    shift = int(torch.randint(-4, 5, (1,), device=x.device))
    if shift:
        x = torch.roll(x, shifts=shift, dims=1)
    width = 12
    start = int(torch.randint(0, x.shape[1] - width + 1, (1,), device=x.device))
    x = x.clone()
    x[:, start:start + width] = 0
    keep = torch.rand(x.shape[0], 1, x.shape[2], device=x.device) > 0.05
    scale = 0.9 + 0.2 * torch.rand(x.shape[0], 1, 1, device=x.device)
    return x * keep * scale + torch.randn_like(x) * 0.02


def load_fold(split_name):
    folder = ROOT / "experiments_v2" / "phase3" / "folds" / split_name
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    arrays = np.load(folder / "indices_labels.npz")
    raw = np.load(folder / "prototypes_raw.npy").astype(np.float32)
    raw -= raw.mean(axis=0, keepdims=True)
    raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-8)
    tables = read_tables()
    parts = {part: (arrays[f"{part}_indices"].astype(np.int64), arrays[f"{part}_y"].astype(np.int64))
             for part in ("train", "validation", "test")}
    subjects = config["subject_partitions"]
    assert set(subjects["train"]).isdisjoint(subjects["validation"])
    assert set(subjects["train"]).isdisjoint(subjects["test"])
    assert set(subjects["validation"]).isdisjoint(subjects["test"])
    for part, ids in subjects.items():
        observed = set(tables["subject"][parts[part][0]].tolist())
        assert observed <= set(ids), f"Participant leakage in {split_name}/{part}: {observed - set(ids)}"
    assert config["vocabulary_count_source"].startswith("fold training participants")
    return folder, config, raw, tables, parts


def load_cache():
    meta = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
    return np.memmap(CACHE_PATH, dtype=np.float16, mode="r", shape=(meta["n"], meta["n_times"], meta["n_channels"]))


@torch.no_grad()
def evaluate(model, model_name, loader, device, n_classes):
    model.eval()
    logits_parts, labels_parts = [], []
    for x, y, _subject_y in loader:
        x = normalize_batch(x.to(device, non_blocking=True))
        logits = model_forward(model, model_name, x)[0]
        logits_parts.append(logits.float().cpu().numpy())
        labels_parts.append(y.numpy())
    logits = np.concatenate(logits_parts, axis=0)
    labels = np.concatenate(labels_parts, axis=0)
    return classification_metrics(labels, logits, n_classes), logits


@torch.no_grad()
def predict_with_embeddings(model, model_name, loader, device, n_classes):
    model.eval()
    logits_parts, labels_parts, embedding_parts = [], [], []
    for x, y, _subject_y in loader:
        x = normalize_batch(x.to(device, non_blocking=True))
        logits, embedding, _subject, _weights = model_forward(model, model_name, x)
        logits_parts.append(logits.float().cpu().numpy())
        labels_parts.append(y.numpy())
        if model_name in {"E3", "E5"}:
            embedding_parts.append(embedding.float().cpu().numpy())
    logits = np.concatenate(logits_parts, axis=0)
    labels = np.concatenate(labels_parts, axis=0)
    embeddings = np.concatenate(embedding_parts, axis=0) if embedding_parts else None
    return logits, labels, embeddings


def get_predictions(logits, y_true):
    order = np.argsort(-logits, axis=1, kind="mergesort")
    positions = np.empty_like(order)
    positions[np.arange(len(order))[:, None], order] = np.arange(order.shape[1])[None, :]
    ranks = positions[np.arange(len(y_true)), y_true] + 1
    pred = order[:, 0]
    return pred, ranks, np.any(order[:, :min(5, order.shape[1])] == y_true[:, None], axis=1)


def content_metrics(y, logits, vocabulary, stopwords):
    stopwords = {str(word).strip().lower() for word in stopwords}
    content_ids = np.asarray([i for i, word in enumerate(vocabulary) if str(word).strip().lower() not in stopwords], dtype=np.int64)
    content_mask = np.isin(y, content_ids)
    if not np.any(content_mask):
        return {"n_content_trials": 0, "n_stopword_trials": int(len(y)), "n_candidates": int(len(vocabulary)),
                "candidate_set": "same fold-specific training-only vocabulary as primary evaluation", "metrics": {}}
    selected = classification_metrics(y[content_mask], logits[content_mask], len(vocabulary))
    return {
        "n_content_trials": int(content_mask.sum()),
        "n_stopword_trials": int(len(y) - content_mask.sum()),
        "n_candidates": int(len(vocabulary)),
        "candidate_set": "same fold-specific training-only vocabulary as primary evaluation",
        "metrics": selected,
    }


def frequency_metrics(y, pred, train_counts):
    order = np.argsort(train_counts, kind="mergesort")
    groups = np.array_split(order, 4)
    class_bin = np.empty(len(train_counts), dtype=np.int64)
    for i, group in enumerate(groups):
        class_bin[group] = i
    trial_bin = class_bin[y]
    rows = []
    for i, group in enumerate(groups):
        mask = trial_bin == i
        if not mask.any():
            continue
        rows.append({
            "training_frequency_quartile_low_to_high": i + 1,
            "n_trials": int(mask.sum()),
            "mean_training_count_for_true_word": float(train_counts[y[mask]].mean()),
            "top1": float(np.mean(pred[mask] == y[mask])),
        })
    return {"quartiles": rows, "frequency_balanced_accuracy": float(np.mean([r["top1"] for r in rows])) if rows else 0.0}


def majority_metrics(train_y, test_y, n_classes):
    counts = np.bincount(train_y, minlength=n_classes).astype(np.float32)
    logits = np.broadcast_to(counts, (len(test_y), n_classes))
    return {"type": "training-frequency-ranked prior; top-1 is the training majority word",
            "predicted_majority_class_index": int(np.argmax(counts)),
            **classification_metrics(test_y, logits, n_classes)}


def per_subject_metrics(test_y, pred, subjects):
    report = {}
    for sid in sorted(set(map(str, subjects))):
        mask = np.asarray(subjects).astype(str) == sid
        counts = np.bincount(test_y[mask], minlength=int(test_y.max()) + 1)
        report[sid] = {
            "n": int(mask.sum()),
            "top1": float(np.mean(pred[mask] == test_y[mask])),
            "own_test_majority_rate": float(counts.max() / mask.sum()),
            "own_test_majority_word_id": int(np.argmax(counts)),
        }
    return report


def result_payload(model_name, split_name, seed, config, vocabulary, train_y, test_y, test_logits, test_embeddings, tables, test_indices, train_counts, val_metrics, best_epoch, history, runtime_s, run_dir):
    pred, ranks, top5_hit = get_predictions(test_logits, test_y)
    test_subjects = tables["subject"][test_indices].astype(str)
    test_sentence = tables["sentence_id"][test_indices].astype(np.int32)
    test_word_id = tables["word_id"][test_indices].astype(np.int32)
    test_words = tables["word"][test_indices].astype(str)
    own_subject = per_subject_metrics(test_y, pred, test_subjects)
    vocab = vocabulary
    top_test = classification_metrics(test_y, test_logits, len(vocabulary))
    fold_counts = {word: int(train_counts[i]) for i, word in enumerate(vocabulary)}
    stopword_path = ROOT / "reports_v2" / "stopwords_english.txt"
    stopwords = set(stopword_path.read_text(encoding="utf-8").splitlines())
    metrics = {
        "test": top_test,
        "training_frequency_ranked_majority_baseline": majority_metrics(train_y, test_y, len(vocabulary)),
        "per_test_subject": own_subject,
        "content_word_only": content_metrics(test_y, test_logits, vocabulary, stopwords),
        "frequency_performance": frequency_metrics(test_y, pred, train_counts),
        "test_sentence_ids": int(len(set(test_sentence.tolist()))),
        "test_sentence_overlap_with_training": config["n_test_sentences_found_in_train"],
        "mean_true_word_character_length": float(np.mean([len(word) for word in test_words])),
        "word_length_quartiles": [],
    }
    lengths = np.asarray([len(word) for word in test_words])
    length_bins = np.array_split(np.argsort(lengths, kind="mergesort"), 4)
    for i, rows in enumerate(length_bins):
        metrics["word_length_quartiles"].append({
            "test_word_length_quartile_low_to_high": i + 1,
            "n_trials": int(len(rows)),
            "mean_char_length": float(lengths[rows].mean()) if len(rows) else None,
            "top1": float(np.mean(pred[rows] == test_y[rows])) if len(rows) else None,
        })
    max_word_by_sentence = {}
    for sid, sentence_id, wid in zip(tables["subject"], tables["sentence_id"], tables["word_id"]):
        key = (str(sid), int(sentence_id))
        max_word_by_sentence[key] = max(max_word_by_sentence.get(key, 0), int(wid))
    position = np.asarray([
        int(wid) / max(max_word_by_sentence.get((str(sid), int(sentence_id)), 1), 1)
        for sid, sentence_id, wid in zip(test_subjects, test_sentence, test_word_id)
    ], dtype=np.float64)
    position_bins = np.asarray(np.minimum((position * 4).astype(int), 3), dtype=int)
    metrics["word_position_quartiles"] = [
        {"relative_sentence_position_quartile": i + 1, "n_trials": int(np.sum(position_bins == i)),
         "mean_relative_position": float(position[position_bins == i].mean()) if np.any(position_bins == i) else None,
         "top1": float(np.mean(pred[position_bins == i] == test_y[position_bins == i])) if np.any(position_bins == i) else None}
        for i in range(4)
    ]
    np.savez_compressed(
        run_dir / "test_predictions.npz",
        y_true=test_y, y_pred=pred, rank=ranks, top5_hit=top5_hit,
        subject=test_subjects.astype(str), sentence_id=test_sentence, word_id=test_word_id,
        word=test_words.astype(str), train_word_count=train_counts[test_y],
        relative_sentence_position=position,
        embedding=test_embeddings if test_embeddings is not None else np.empty((len(test_y), 0), dtype=np.float32),
    )
    return {
        "experiment": f"phase3_{split_name}_{model_name}", "model": model_name,
        "split": split_name, "seed": seed, "git_commit": None, "config": config,
        "best_epoch": best_epoch, "validation_mrr": val_metrics["mrr"],
        "validation_metrics": val_metrics, "test_metrics": metrics,
        "per_epoch_validation": history, "runtime_seconds": runtime_s,
        "test_outputs": "test_predictions.npz", "vocabulary_size": len(vocabulary),
        "training_counts_by_vocabulary_word": fold_counts,
    }


def run_neural(split_name, model_name, seed=42, epochs=8, batch_size=256):
    started = time.time()
    seed_all(seed)
    folder, fold_config, prototypes, tables, parts = load_fold(split_name)
    vocabulary = fold_config["vocabulary"]
    n_classes = len(vocabulary)
    train_idx, train_y = parts["train"]
    val_idx, val_y = parts["validation"]
    test_idx, test_y = parts["test"]
    train_subject_names = fold_config["subject_partitions"]["train"]
    subject_to_class = {sid: i for i, sid in enumerate(train_subject_names)}
    cache = load_cache()
    train_ds = TrialDataset(cache, train_idx, train_y, tables, subject_to_class)
    val_ds = TrialDataset(cache, val_idx, val_y, tables)
    test_ds = TrialDataset(cache, test_idx, test_y, tables)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, tables["n_channels"], tables["n_times"], torch.from_numpy(prototypes), len(train_subject_names)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PHASE2_RECIPE["learning_rate"], weight_decay=PHASE2_RECIPE["weight_decay"])
    subject_y = train_ds.subject_labels
    if model_name == "E5":
        assert np.all(subject_y >= 0), "E5 adversary received a non-training participant label."
    subject_counts = np.bincount(subject_y, minlength=len(train_subject_names)).astype(np.float32)
    subject_weights = np.divide(1.0, subject_counts, out=np.zeros_like(subject_counts), where=subject_counts > 0)
    subject_weights *= len(subject_weights) / subject_weights.sum()
    subject_weight_t = torch.from_numpy(subject_weights).to(device)
    history = []
    best_mrr, best_epoch, best_metrics, best_state = -1.0, None, None, None
    for epoch in range(1, epochs + 1):
        if epoch <= 2:
            lr = PHASE2_RECIPE["learning_rate"] * epoch / 2.0
        else:
            progress = (epoch - 2) / max(1, epochs - 2)
            lr = PHASE2_RECIPE["learning_rate"] * 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        losses, grad_norms = [], []
        domain_correct, domain_seen = 0, 0
        for x, y, sub_y in train_loader:
            x, y, sub_y = normalize_batch(x.to(device, non_blocking=True)), y.to(device, non_blocking=True), sub_y.to(device, non_blocking=True)
            x = augment(x)
            if not torch.isfinite(x).all():
                raise FloatingPointError("Non-finite EEG input.")
            optimizer.zero_grad(set_to_none=True)
            logits, embedding, subject_logits, _weights = model_forward(model, model_name, x, reversal_strength=1.0 if model_name == "E5" else 0.0)
            loss = F.cross_entropy(logits, y)
            if model_name == "E5":
                subject_loss = F.cross_entropy(subject_logits.float(), sub_y, weight=subject_weight_t)
                loss = loss + 0.1 * subject_loss
                domain_correct += int((subject_logits.argmax(dim=1) == sub_y).sum().detach().cpu())
                domain_seen += len(sub_y)
            if not torch.isfinite(logits).all() or not torch.isfinite(embedding).all() or not torch.isfinite(loss):
                raise FloatingPointError("Non-finite output or loss.")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            grad_norms.append(float(norm.detach().cpu()))
            if not np.isfinite(grad_norms[-1]):
                raise FloatingPointError("Non-finite gradient norm.")
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_metrics, _val_logits = evaluate(model, model_name, val_loader, device, n_classes)
        row = {
            "epoch": epoch, "learning_rate": lr, "train_loss_mean": float(np.mean(losses)),
            "gradient_norm_preclip_mean": float(np.mean(grad_norms)),
            "gradient_norm_preclip_max": float(np.max(grad_norms)),
            "fraction_gradient_norms_above_1": float(np.mean(np.asarray(grad_norms) > 1.0)),
            "fraction_gradient_norms_below_1e-6": float(np.mean(np.asarray(grad_norms) < 1e-6)),
            "validation": {**val_metrics, "collapse_unique_predictions_below_20": val_metrics["unique_predictions"] < 20},
        }
        if model_name == "E5":
            row["train_subject_classifier_accuracy"] = domain_correct / max(1, domain_seen)
        history.append(row)
        if val_metrics["mrr"] > best_mrr:
            best_mrr, best_epoch, best_metrics = val_metrics["mrr"], epoch, val_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"{split_name}/{model_name}/s{seed} epoch={epoch}/{epochs} loss={np.mean(losses):.4f} val_mrr={val_metrics['mrr']:.4f} top1={val_metrics['top1']:.4f} unique={val_metrics['unique_predictions']}", flush=True)

    run_dir = ROOT / "experiments_v2" / "phase3" / "runs" / split_name / model_name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    model.load_state_dict(best_state)
    test_logits, test_labels, test_embeddings = predict_with_embeddings(model, model_name, test_loader, device, n_classes)
    counts = np.bincount(train_y, minlength=n_classes)
    config = {
        "experiment": f"phase3_{split_name}_{model_name}", "split": split_name, "model": model_name,
        "seed": seed, "git_commit": None, "participants": fold_config["subject_partitions"],
        "vocabulary_size": n_classes, "vocabulary_source": fold_config["vocabulary_count_source"],
        "same_candidates_for_all_models_within_split": True,
        "training_recipe": PHASE2_RECIPE, "epochs_run": epochs, "best_epoch": best_epoch,
        "input_normalization": "per-trial channel-wise std over time, eps=1e-3, clipped +/-8; vectorized over batches on device (mathematically equivalent to Phase 1 normalize_epochs)",
        "training_precision": "float32; AMP and TF32 disabled",
        "e2_region_execution": "one encoder call over the region-batched dimension with activations retained" if model_name == "E2" else "not applicable",
        "checkpoint_selection": "validation MRR only; final test evaluated after loading selected checkpoint",
        "frequency_regions": "equal normalized DFT intervals in cycles per sample; physical rate unavailable for this HDF5",
        "n_test_sentences_found_in_train": fold_config["n_test_sentences_found_in_train"],
        "device": str(device), "rows": {p: len(parts[p][0]) for p in parts},
        "subject_adversary": {"weight": 0.1, "gradient_reversal_strength": 1.0, "used_for_model": model_name == "E5", "labels": "training participant IDs only"},
        "augmentation": PHASE2_RECIPE["augmentation"],
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    torch.save({"model": best_state, "epoch": best_epoch, "validation_mrr": best_mrr, "seed": seed}, run_dir / "best_validation_mrr.pt")
    metrics = result_payload(model_name, split_name, seed, config, vocabulary, train_y, test_labels, test_logits, test_embeddings, tables, test_idx, counts, best_metrics, best_epoch, history, time.time() - started, run_dir)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return {"split": split_name, "model": model_name, "seed": seed, "best_epoch": best_epoch, "validation_mrr": best_mrr, "test_top1": metrics["test_metrics"]["test"]["top1"], "test_top5": metrics["test_metrics"]["test"]["top5"], "test_mrr": metrics["test_metrics"]["test"]["mrr"], "unique_predictions": metrics["test_metrics"]["test"]["unique_predictions"], "run_dir": str(run_dir.relative_to(ROOT))}


def run_ridge(split_name, seed=42, alpha=1.0):
    started = time.time()
    seed_all(seed)
    folder, fold_config, prototypes, tables, parts = load_fold(split_name)
    from s4_simple_baselines import make_features, standardize
    train_idx, train_y = parts["train"]
    val_idx, val_y = parts["validation"]
    test_idx, test_y = parts["test"]
    cache = load_cache()
    xtr_summary, xtr = make_features(cache, train_idx)
    xval_summary, xval = make_features(cache, val_idx)
    xtest_summary, xtest = make_features(cache, test_idx)
    xtr_s, xval_s, scaler = standardize(xtr, xval)
    _xtr_s2, xtest_s, _scaler = standardize(xtr, xtest)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xt = torch.from_numpy(xtr_s).to(device)
    targets = torch.from_numpy(prototypes[train_y]).to(device)
    target_mean = targets.mean(0, keepdim=True)
    gram = xt.T @ xt
    gram.diagonal().add_(alpha)
    coef = torch.linalg.solve(gram, xt.T @ (targets - target_mean))
    del xt, gram
    eval_x = torch.from_numpy(np.concatenate([xval_s, xtest_s], axis=0)).to(device)
    predicted = F.normalize(eval_x @ coef + target_mean, dim=-1)
    scores = (predicted @ torch.from_numpy(prototypes).to(device).T).float().cpu().numpy()
    val_scores, test_logits = scores[:len(val_y)], scores[len(val_y):]
    val_metrics = classification_metrics(val_y, val_scores, len(prototypes))
    counts = np.bincount(train_y, minlength=len(prototypes))
    run_dir = ROOT / "experiments_v2" / "phase3" / "runs" / split_name / "ridge" / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(run_dir / "ridge_model.npz", coef=coef.float().cpu().numpy(), target_mean=target_mean.float().cpu().numpy(), feature_mean=scaler["mean"], feature_scale=scaler["scale"])
    config = {
        "experiment": f"phase3_{split_name}_ridge", "split": split_name, "model": "ridge_to_fastText_prototypes",
        "seed": seed, "git_commit": None, "alpha": alpha, "training_only_scaler": True,
        "features": "per-channel mean, variance, four normalized-DFT interval powers, plus flattened every-10th-sample epoch",
        "candidate_count": len(prototypes), "candidate_vocabulary_source": fold_config["vocabulary_count_source"],
        "participants": fold_config["subject_partitions"], "checkpoint_selection": "none; alpha fixed at 1.0 from Phase 1 before test evaluation",
        "device": str(device), "n_test_sentences_found_in_train": fold_config["n_test_sentences_found_in_train"],
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    metrics = result_payload("ridge", split_name, seed, config, fold_config["vocabulary"], train_y,
                             test_y, test_logits, None, tables, test_idx, counts, val_metrics,
                             None, [], time.time() - started, run_dir)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    test_metrics = metrics["test_metrics"]["test"]
    return {"split": split_name, "model": "ridge", "seed": seed, "validation_mrr": val_metrics["mrr"], "test_top1": test_metrics["top1"], "test_top5": test_metrics["top5"], "test_mrr": test_metrics["mrr"], "unique_predictions": test_metrics["unique_predictions"], "run_dir": str(run_dir.relative_to(ROOT))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True)
    parser.add_argument("--model", required=True, choices=["E1", "E2", "R0", "R1", "R2", "R3", "E3", "E5", "ridge"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if args.model == "ridge":
        result = run_ridge(args.split, args.seed)
    else:
        result = run_neural(args.split, args.model, args.seed, args.epochs)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
