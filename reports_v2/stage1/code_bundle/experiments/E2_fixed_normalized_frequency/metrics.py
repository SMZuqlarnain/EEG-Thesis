"""Full-vocabulary retrieval metrics for E2.

Ranking statistics are read from one float32 score matrix. Tied scores keep
the lower class index because the argsort is stable.
"""

from __future__ import annotations

import math

import numpy as np


def metrics_from_logits(
    y_true: np.ndarray,
    logits: np.ndarray,
    vocabulary: list[str],
    temperature: float,
) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float32)
    n_rows, n_classes = logits.shape
    if n_classes != len(vocabulary) or n_classes != 629:
        raise RuntimeError(f"score matrix has {n_classes} columns, vocabulary has {len(vocabulary)}.")
    if not np.isfinite(logits).all():
        raise RuntimeError("score matrix contains a non-finite value.")
    order = np.argsort(-logits, axis=1, kind="mergesort")
    ranks = np.argmax(order == y_true[:, None], axis=1) + 1
    pred = order[:, 0]
    labels = np.arange(n_classes)
    true_positive = np.bincount(y_true[pred == y_true], minlength=n_classes)
    support = np.bincount(y_true, minlength=n_classes)
    predicted_count = np.bincount(pred, minlength=n_classes)
    precision = np.divide(true_positive, predicted_count, out=np.zeros(n_classes), where=predicted_count > 0)
    recall = np.divide(true_positive, support, out=np.zeros(n_classes), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(n_classes), where=(precision + recall) > 0)
    supported = support > 0
    cosine = logits * np.float32(temperature)
    index = np.arange(n_rows)
    true_cosine = cosine[index, y_true].astype(np.float64)
    other_cosine = cosine[index, np.roll(y_true, 1)].astype(np.float64)
    other_class_cosine = (cosine.astype(np.float64).sum(axis=1) - true_cosine) / (n_classes - 1)
    positive = predicted_count[predicted_count > 0].astype(np.float64)
    positive /= positive.sum()
    the = vocabulary.index("the")
    most_frequent = int(np.argmax(predicted_count))
    top_pred = np.argsort(-predicted_count, kind="mergesort")
    confusion = []
    for class_index in top_pred[:8]:
        if predicted_count[class_index] == 0:
            continue
        chosen = pred == class_index
        true_here = np.bincount(y_true[chosen], minlength=n_classes)
        partners = np.argsort(-true_here, kind="mergesort")[:5]
        confusion.append(
            {
                "predicted": vocabulary[int(class_index)],
                "predicted_count": int(predicted_count[class_index]),
                "precision": float(precision[class_index]),
                "recall": float(recall[class_index]),
                "most_common_true_words": [
                    {"word": vocabulary[int(i)], "count": int(true_here[i])}
                    for i in partners
                    if true_here[i] > 0
                ],
            }
        )
    nonzero = np.flatnonzero(recall > 0)
    return {
        "n": int(n_rows),
        "n_classes_scored": int(n_classes),
        "n_classes_present_in_labels": int(supported.sum()),
        "full_vocabulary": bool(supported.all()),
        "top1": float(np.mean(ranks <= 1)),
        "top5": float(np.mean(ranks <= 5)),
        "mrr": float(np.mean(1.0 / ranks.astype(np.float64))),
        "balanced_accuracy": float(recall[supported].mean()) if supported.any() else 0.0,
        "balanced_accuracy_all_629_absent_as_zero": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "macro_f1_classes_present_in_labels": float(f1[supported].mean()) if supported.any() else 0.0,
        "weighted_f1": float(np.sum(f1 * support) / max(int(support.sum()), 1)),
        "cosine_gap": float(true_cosine.mean() - other_cosine.mean()),
        "mean_cosine_true_word": float(true_cosine.mean()),
        "mean_cosine_rolled_word": float(other_cosine.mean()),
        "mean_cosine_other_word": float(other_cosine.mean()),
        "cosine_gap_other_classes_not_used_for_selection": float(true_cosine.mean() - other_class_cosine.mean()),
        "unique_predicted_classes": int(np.sum(predicted_count > 0)),
        "most_frequent_predicted_word": vocabulary[most_frequent],
        "percentage_predictions_most_frequent_class": float(100.0 * predicted_count[most_frequent] / n_rows),
        "percentage_predicted_the": float(100.0 * predicted_count[the] / n_rows),
        "prediction_entropy_nats": float(-(positive * np.log(positive)).sum()),
        "uniform_entropy_nats": float(math.log(n_classes)),
        "classes_with_nonzero_recall": int(nonzero.size),
        "classes_receiving_predictions": int(np.sum(predicted_count > 0)),
        "words_with_nonzero_recall": [vocabulary[int(i)] for i in nonzero],
        "per_class_recall": [
            {
                "index": int(i),
                "word": vocabulary[i],
                "support": int(support[i]),
                "predicted_count": int(predicted_count[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
            }
            for i in labels
        ],
        "confusion_most_frequent_predictions": confusion,
        "score_dtype": "float32",
        "ranking": "stable argsort of the float32 logits; tied scores keep the lower class index",
        "cosine_gap_definition": (
            "mean cosine of the labelled word minus mean cosine of the word on the "
            "circularly shifted label. Cosine equals the float32 logit times temperature."
        ),
        "macro_f1_definition": "unweighted mean of per-class F1 over all 629 vocabulary classes; a class with no support and no predictions has F1 0",
    }


def public_metrics(metrics: dict) -> dict:
    hidden = {"per_class_recall", "confusion_most_frequent_predictions", "words_with_nonzero_recall"}
    return {key: value for key, value in metrics.items() if key not in hidden}


def slice_metrics(y_true, logits, subjects, vocabulary, temperature, subject: str) -> dict:
    mask = np.asarray(subjects) == subject
    metrics = metrics_from_logits(y_true[mask], logits[mask], vocabulary, temperature)
    metrics["subject"] = subject
    return metrics


def embedding_collapse(embeddings: np.ndarray) -> dict:
    """Collapse diagnostics for L2-normalized EEG embeddings.

    ``mean_embedding_direction_norm`` is the Euclidean norm of the average
    unit embedding. It is 1 when every trial points the same way.
    ``mean_pairwise_cosine`` is the mean off-diagonal cosine.
    """
    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim != 2 or emb.shape[0] < 2:
        raise RuntimeError(f"Need at least two embeddings, received shape {emb.shape}.")
    if not np.isfinite(emb).all():
        raise RuntimeError("embeddings contain a non-finite value.")
    norms = np.linalg.norm(emb, axis=1)
    unit = emb / np.maximum(norms[:, None], 1e-12)
    mean_vec = unit.mean(axis=0)
    direction_norm = float(np.linalg.norm(mean_vec))
    n = int(unit.shape[0])
    sum_vec = unit.sum(axis=0)
    mean_pairwise = float((float(np.dot(sum_vec, sum_vec)) - n) / (n * (n - 1)))
    return {
        "n_embeddings": n,
        "embedding_dim": int(emb.shape[1]),
        "mean_embedding_l2_norm": float(norms.mean()),
        "mean_embedding_direction_norm": direction_norm,
        "mean_pairwise_cosine": mean_pairwise,
    }


def majority_baseline(y_train: np.ndarray, y_eval: np.ndarray, vocabulary: list[str]) -> dict:
    n_classes = len(vocabulary)
    counts = np.bincount(np.asarray(y_train), minlength=n_classes)
    order = np.argsort(-counts, kind="mergesort")
    majority = int(order[0])
    top5 = order[:5]
    y_eval = np.asarray(y_eval)
    majority_pred = np.full(y_eval.shape, majority, dtype=np.int64)
    # Score the constant predictor with the same F1 definition as the model:
    # a one-hot logit on the majority class, then the full 629-class metrics.
    logits = np.full((y_eval.shape[0], n_classes), -1.0e3, dtype=np.float32)
    logits[:, majority] = 0.0
    # Top-5 for a constant predictor is only the majority class, so fill the
    # next training-frequency classes with strictly lower scores. This matches
    # the published majority top-5, which treats the five most frequent
    # training words as the predicted set.
    for rank, class_index in enumerate(top5):
        logits[:, int(class_index)] = np.float32(5 - rank)
    scored = metrics_from_logits(y_eval, logits, vocabulary, temperature=0.1)
    return {
        "majority_word": vocabulary[majority],
        "majority_index": majority,
        "majority_train_count": int(counts[majority]),
        "top5_training_words": [vocabulary[int(i)] for i in top5],
        "majority_top1": float(np.mean(y_eval == majority)),
        "majority_top5": float(np.mean(np.isin(y_eval, top5))),
        "majority_balanced_accuracy_present_classes": float(
            _present_recall(y_eval, majority_pred, n_classes)
        ),
        "majority_macro_f1_all_629": scored["macro_f1"],
        "model_equivalent_topk_from_frequency_logits": {
            "top1": scored["top1"],
            "top5": scored["top5"],
            "mrr": scored["mrr"],
        },
    }


def uniform_ranking_baseline(n_classes: int = 629) -> dict:
    """Expectation of a uniformly random ranking of a fixed candidate set."""
    harmonic = float(np.sum(1.0 / np.arange(1, n_classes + 1, dtype=np.float64)))
    return {
        "chance_top1": 1.0 / n_classes,
        "chance_top5": min(5, n_classes) / n_classes,
        "chance_mrr": harmonic / n_classes,
        "chance_balanced_accuracy": 1.0 / n_classes,
        "uniform_prediction_entropy_nats": float(math.log(n_classes)),
        "definition": (
            "The labelled word's rank is uniform on 1..C. "
            "Top-k probability is k/C. MRR is the mean of 1/k over k = 1..C."
        ),
    }


def _present_recall(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    support = np.bincount(y_true, minlength=n_classes)
    correct = np.bincount(y_true[y_true == y_pred], minlength=n_classes)
    present = support > 0
    recall = np.divide(correct, support, out=np.zeros(n_classes), where=present)
    return float(recall[present].mean())
