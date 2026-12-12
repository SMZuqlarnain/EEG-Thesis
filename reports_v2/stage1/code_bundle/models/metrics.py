"""Classification and semantic-retrieval metrics."""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score


# Closed-class items. Content-word metrics drop these so frequent function
# words do not decide whether the EEG separated the open-class vocabulary.
CLOSED_CLASS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "so", "because", "as",
        "of", "at", "by", "for", "with", "about", "against", "between", "into",
        "through", "during", "before", "after", "to", "from", "up", "down", "in",
        "out", "on", "off", "over", "under", "again", "once", "when", "where",
        "why", "how", "all", "any", "both", "each", "few", "more", "most", "other",
        "some", "such", "no", "nor", "not", "only", "own", "same", "than", "too",
        "very", "can", "will", "just", "should", "now", "he", "she", "it", "they",
        "we", "you", "i", "me", "him", "her", "them", "his", "their", "our", "your",
        "my", "this", "that", "these", "those", "what", "which", "who", "whom",
        "am", "is", "are", "was", "were", "be", "been", "being", "have", "has",
        "had", "do", "does", "did", "would", "could", "may", "might", "must",
        "while", "although", "though", "until", "its", "itself", "himself",
        "herself",
    }
)


def content_class_mask(vocabulary: list[str]) -> np.ndarray:
    return np.asarray([word not in CLOSED_CLASS for word in vocabulary], dtype=bool)


def content_word_report(y_true: np.ndarray, logits: np.ndarray, vocabulary: list[str]) -> dict:
    """Score trials whose true word is open-class.

    full_candidate_set keeps every vocabulary word as a legal prediction.
    content_candidate_set removes closed-class columns before the argmax,
    which is the number that can move when function words dominate top-1.
    """
    content = content_class_mask(vocabulary)
    trials = content[np.asarray(y_true)]
    if not np.any(trials):
        empty = {"top1": 0.0, "top5": 0.0, "macro_f1": 0.0, "balanced_accuracy": 0.0}
        return {"n_trials": 0, "n_content_classes": int(content.sum()), "full_candidate_set": empty, "content_candidate_set": empty}
    y_sub = y_true[trials]
    full = ranking_metrics(y_sub, logits[trials])
    restricted = np.array(logits, copy=True)
    restricted[:, ~content] = -1e9
    return {
        "n_trials": int(trials.sum()),
        "n_content_classes": int(content.sum()),
        "full_candidate_set": full,
        "content_candidate_set": ranking_metrics(y_sub, restricted[trials]),
    }


def ranking_metrics(y_true: np.ndarray, logits: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true)
    present = np.unique(y_true)
    top1_pred = np.argmax(logits, axis=1)
    k = min(5, logits.shape[1])
    topk = np.argpartition(-logits, kth=k - 1, axis=1)[:, :k]
    return {
        "top1": float(np.mean(top1_pred == y_true)),
        "top5": float(np.mean(np.any(topk == y_true[:, None], axis=1))),
        "macro_f1": float(f1_score(y_true, top1_pred, labels=present, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, top1_pred)),
    }


def semantic_metrics(y_true: np.ndarray, embedding: np.ndarray, prototypes: np.ndarray) -> dict[str, float]:
    embedding = embedding / np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-8)
    prototypes = prototypes / np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-8)
    scores = embedding @ prototypes.T
    order = np.argsort(-scores, axis=1)
    ranks = np.argmax(order == y_true[:, None], axis=1) + 1
    true_cosine = np.sum(embedding * prototypes[y_true], axis=1)
    random_cosine = np.sum(embedding * prototypes[np.roll(y_true, 1)], axis=1)
    return {
        "semantic_top1": float(np.mean(ranks <= 1)),
        "semantic_top5": float(np.mean(ranks <= min(5, scores.shape[1]))),
        "semantic_mrr": float(np.mean(1.0 / ranks)),
        "mean_cosine_true_word": float(true_cosine.mean()),
        "mean_cosine_other_word": float(random_cosine.mean()),
    }


def reference_baselines(y_train: np.ndarray, y_eval: np.ndarray, n_classes: int) -> dict[str, float]:
    counts = np.bincount(y_train, minlength=n_classes)
    order = np.argsort(-counts)
    majority = int(order[0])
    top5 = order[: min(5, n_classes)]
    majority_pred = np.full(y_eval.shape, majority, dtype=np.int64)
    return {
        "chance_top1": 1.0 / n_classes,
        "chance_top5": min(5, n_classes) / n_classes,
        "majority_top1": float(np.mean(y_eval == majority)),
        "majority_top5": float(np.mean(np.isin(y_eval, top5))),
        "majority_balanced_accuracy": float(balanced_accuracy_score(y_eval, majority_pred)),
        "majority_macro_f1": float(f1_score(y_eval, majority_pred, average="macro", zero_division=0)),
    }


def subject_report(y_true, logits, subjects) -> list[dict]:
    rows = []
    pred = np.argmax(logits, axis=1)
    k = min(5, logits.shape[1])
    topk = np.argpartition(-logits, kth=k - 1, axis=1)[:, :k]
    for subject in sorted(set(subjects.tolist())):
        mask = subjects == subject
        rows.append(
            {
                "subject": subject,
                "n": int(mask.sum()),
                "top1": float(np.mean(pred[mask] == y_true[mask])),
                "top5": float(np.mean(np.any(topk[mask] == y_true[mask, None], axis=1))),
                "balanced_accuracy": float(balanced_accuracy_score(y_true[mask], pred[mask])),
                "macro_f1": float(
                    f1_score(
                        y_true[mask],
                        pred[mask],
                        labels=np.unique(y_true[mask]),
                        average="macro",
                        zero_division=0,
                    )
                ),
            }
        )
    return rows


def sparse_confusion(y_true: np.ndarray, y_pred: np.ndarray, names: list[str], limit: int = 25) -> list[dict]:
    counts = Counter(zip(y_true.tolist(), y_pred.tolist()))
    ranked = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    rows = []
    for (true_i, pred_i), count in ranked:
        if true_i == pred_i:
            continue
        rows.append(
            {
                "true": names[true_i],
                "predicted": names[pred_i],
                "count": int(count),
            }
        )
        if len(rows) >= limit:
            break
    return rows
