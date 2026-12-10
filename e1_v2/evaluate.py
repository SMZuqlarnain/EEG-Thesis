"""Metrics for E1_v2. E1-compatible scores are reported beside fuller ones."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import f1_score

from models.metrics import content_word_report, reference_baselines, subject_report


def _safe_norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def semantic_bundle(y_true: np.ndarray, embedding: np.ndarray, prototypes: np.ndarray) -> dict[str, float]:
    embedding = _safe_norm(np.asarray(embedding, dtype=np.float64))
    prototypes = _safe_norm(np.asarray(prototypes, dtype=np.float64))
    y_true = np.asarray(y_true)
    scores = embedding @ prototypes.T
    order = np.argsort(-scores, axis=1)
    ranks = np.argmax(order == y_true[:, None], axis=1) + 1
    true_cosine = np.sum(embedding * prototypes[y_true], axis=1)
    rolled = np.sum(embedding * prototypes[np.roll(y_true, 1)], axis=1)
    other = (scores.sum(axis=1) - true_cosine) / (scores.shape[1] - 1)
    k = min(5, scores.shape[1])
    return {
        "semantic_top1": float(np.mean(ranks <= 1)),
        "semantic_top5": float(np.mean(ranks <= k)),
        "semantic_mrr": float(np.mean(1.0 / ranks)),
        "mean_cosine_true_word": float(true_cosine.mean()),
        "mean_cosine_roll1_word": float(rolled.mean()),
        "cosine_gap_roll1": float(true_cosine.mean() - rolled.mean()),
        "mean_cosine_other_classes": float(other.mean()),
        "cosine_gap_other_classes": float(true_cosine.mean() - other.mean()),
        "uniform_mrr": float(sum(1.0 / r for r in range(1, scores.shape[1] + 1)) / scores.shape[1]),
    }


def classification_bundle(y_true: np.ndarray, logits: np.ndarray, n_classes: int) -> dict[str, float]:
    y_true = np.asarray(y_true)
    pred = np.argmax(logits, axis=1)
    k = min(5, logits.shape[1])
    topk = np.argpartition(-logits, kth=k - 1, axis=1)[:, :k]
    labels = np.arange(n_classes)
    present = np.unique(y_true)
    recall = np.zeros(n_classes, dtype=np.float64)
    supported = np.zeros(n_classes, dtype=bool)
    for c in present:
        mask = y_true == c
        supported[c] = True
        recall[c] = float(np.mean(pred[mask] == c))
    return {
        "top1": float(np.mean(pred == y_true)),
        "top5": float(np.mean(np.any(topk == y_true[:, None], axis=1))),
        "balanced_accuracy": float(recall[supported].mean()) if supported.any() else 0.0,
        "balanced_accuracy_all_classes": float(recall.mean()),
        "macro_f1_present": float(f1_score(y_true, pred, labels=present, average="macro", zero_division=0)),
        "macro_f1_all_classes": float(f1_score(y_true, pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
    }


def prediction_diagnostics(y_true: np.ndarray, logits: np.ndarray, vocabulary: list[str]) -> dict:
    pred = np.argmax(logits, axis=1)
    n_classes = len(vocabulary)
    counts = np.bincount(pred, minlength=n_classes)
    true_counts = np.bincount(y_true, minlength=n_classes)
    tp = np.zeros(n_classes, dtype=np.int64)
    np.add.at(tp, y_true[pred == y_true], 1)
    precision = np.divide(tp, counts, out=np.zeros(n_classes), where=counts > 0)
    recall = np.divide(tp, true_counts, out=np.zeros(n_classes), where=true_counts > 0)
    positive = counts[counts > 0].astype(np.float64)
    positive /= positive.sum()
    pred_entropy = float(-(positive * np.log(positive)).sum()) if len(positive) else 0.0
    the = vocabulary.index("the") if "the" in vocabulary else None
    order = np.argsort(-counts)
    return {
        "unique_predicted": int(np.sum(counts > 0)),
        "majority_word": "the" if the is not None else vocabulary[int(order[0])],
        "majority_prediction_pct": float(counts[the] / len(y_true)) if the is not None else float(counts[order[0]] / len(y_true)),
        "prediction_entropy_nats": pred_entropy,
        "max_entropy_nats": float(math.log(n_classes)),
        "n_classes_with_recall_gt_0": int(np.sum(recall > 0)),
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "prediction_counts": counts.astype(int).tolist(),
        "top_predicted": [
            {
                "word": vocabulary[int(i)],
                "count": int(counts[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
            }
            for i in order[:20]
            if counts[i] > 0
        ],
        "pred": pred,
    }


def embedding_diagnostics(embedding: np.ndarray) -> dict:
    embedding = np.asarray(embedding, dtype=np.float64)
    norms = np.linalg.norm(embedding, axis=1)
    rng = np.random.default_rng(0)
    take = rng.choice(len(embedding), size=min(600, len(embedding)), replace=False)
    sample = _safe_norm(embedding[take])
    gram = sample @ sample.T
    iu = np.triu_indices(len(sample), 1)
    return {
        "norm_mean": float(norms.mean()),
        "finite": bool(np.isfinite(embedding).all()),
        "mean_pairwise_cosine": float(gram[iu].mean()),
        "mean_embedding_norm": float(np.linalg.norm(embedding.mean(axis=0))),
        "per_dim_std_mean": float(embedding.std(axis=0).mean()),
    }


def subject_bundle(y_true, logits, embedding, prototypes, subjects, vocabulary) -> list[dict]:
    rows = subject_report(y_true, logits, subjects)
    pred = np.argmax(logits, axis=1)
    the = vocabulary.index("the") if "the" in vocabulary else None
    for row in rows:
        mask = subjects == row["subject"]
        sem = semantic_bundle(y_true[mask], embedding[mask], prototypes)
        row["semantic_mrr"] = sem["semantic_mrr"]
        row["cosine_gap_roll1"] = sem["cosine_gap_roll1"]
        row["majority_prediction_pct"] = float(np.mean(pred[mask] == the)) if the is not None else None
        row["unique_predicted"] = int(len(np.unique(pred[mask])))
        row["weighted_f1"] = float(f1_score(y_true[mask], pred[mask], average="weighted", zero_division=0))
    return rows


def full_report(y_true, logits, embedding, prototypes, subjects, vocabulary, y_train) -> dict:
    n_classes = len(vocabulary)
    diagnostics = prediction_diagnostics(y_true, logits, vocabulary)
    pred = diagnostics.pop("pred")
    return {
        "classification": classification_bundle(y_true, logits, n_classes),
        "semantic": semantic_bundle(y_true, embedding, prototypes),
        "predictions": diagnostics,
        "embeddings": embedding_diagnostics(embedding),
        "content_words": content_word_report(y_true, logits, vocabulary),
        "baselines": reference_baselines(y_train, y_true, n_classes),
        "by_subject": subject_bundle(y_true, logits, embedding, prototypes, subjects, vocabulary),
        "pred": pred,
    }
