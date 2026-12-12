"""Shared, read-only data helpers for Phase 1 sanity checks."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RESULTS = OUT / "results"
ARTIFACTS = OUT / "artifacts"

import sys
sys.path.insert(0, str(ROOT))
from models.data import encode_targets, indices_for, in_vocabulary, read_tables
from models.paths import CACHE_META_PATH, CACHE_PATH, SEMANTIC_PATH, SPLIT_PATH, VOCAB_PATH


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_context() -> dict:
    """Load the existing protocol without writing to legacy paths."""
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    vocab_payload = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    tables = read_tables()
    subjects = set(tables["subject"].tolist())
    partitions = {key: set(split[key]) for key in ("train", "validation", "test")}
    assert partitions["train"].isdisjoint(partitions["validation"])
    assert partitions["train"].isdisjoint(partitions["test"])
    assert partitions["validation"].isdisjoint(partitions["test"])
    assert set.union(*partitions.values()) == subjects
    assert len(set.union(*partitions.values())) == sum(map(len, partitions.values()))
    assert list(split["train"]) == vocab_payload["train"], "Vocabulary was not built from this training partition."
    semantic = np.load(SEMANTIC_PATH, allow_pickle=True)
    vocabulary = vocab_payload["vocabulary"]
    assert semantic["words"].tolist() == vocabulary, "Prototype row order does not match vocabulary labels."
    prototypes = semantic["vectors"].astype(np.float32)
    prototypes -= prototypes.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(prototypes, axis=1, keepdims=True)
    prototypes /= np.maximum(norms, 1e-8)
    meta = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
    expected_bytes = int(meta["n"]) * int(meta["n_times"]) * int(meta["n_channels"]) * 2
    assert CACHE_PATH.stat().st_size == expected_bytes, "EEG cache size does not match its metadata."
    assert meta["n"] == tables["n"] and meta["n_channels"] == tables["n_channels"] and meta["n_times"] == tables["n_times"]
    return {
        "split": split,
        "vocab_payload": vocab_payload,
        "vocabulary": vocabulary,
        "prototypes": prototypes,
        "tables": tables,
        "cache_meta": meta,
    }


def partition_indices(ctx: dict, part: str) -> tuple[np.ndarray, np.ndarray]:
    tables = ctx["tables"]
    idx = indices_for(tables["subject"], ctx["split"][part], tables["word"])
    y = encode_targets(tables["word"], idx, ctx["vocabulary"])
    return in_vocabulary(idx, y)


def open_cache(ctx: dict):
    meta = ctx["cache_meta"]
    return np.memmap(
        CACHE_PATH,
        dtype=np.float16,
        mode="r",
        shape=(meta["n"], meta["n_times"], meta["n_channels"]),
    )


def normalize_epochs(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    values = values / np.maximum(values.std(axis=1, keepdims=True), 1e-3)
    return np.clip(values, -8.0, 8.0)


def classification_metrics(y_true: np.ndarray, logits: np.ndarray, n_classes: int | None = None) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    logits = np.asarray(logits)
    order = np.argsort(-logits, axis=1, kind="mergesort")
    pred = order[:, 0]
    positions = np.empty_like(order)
    positions[np.arange(len(order))[:, None], order] = np.arange(order.shape[1])[None, :]
    ranks = positions[np.arange(len(y_true)), y_true] + 1
    labels = np.arange(n_classes if n_classes is not None else logits.shape[1])
    counts = np.bincount(pred, minlength=len(labels))
    support = np.bincount(y_true, minlength=len(labels))
    true_positive = np.bincount(y_true[pred == y_true], minlength=len(labels))
    denom = 2 * true_positive + (counts - true_positive) + (support - true_positive)
    f1 = np.divide(2 * true_positive, denom, out=np.zeros_like(denom, dtype=np.float64), where=denom > 0)
    recall = np.divide(true_positive, support, out=np.zeros_like(support, dtype=np.float64), where=support > 0)
    present = support > 0
    return {
        "n": int(len(y_true)),
        "top1": float(np.mean(pred == y_true)),
        "top5": float(np.mean(np.any(order[:, : min(5, order.shape[1])] == y_true[:, None], axis=1))),
        "mrr": float(np.mean(1.0 / ranks)),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall[present].mean()) if present.any() else 0.0,
        "unique_predictions": int(np.count_nonzero(counts)),
        "most_common_prediction_index": int(np.argmax(counts)),
        "most_common_prediction_share": float(counts.max() / len(pred)),
    }


def majority_metrics(y_train: np.ndarray, y_eval: np.ndarray, n_classes: int) -> dict:
    counts = np.bincount(np.asarray(y_train, dtype=np.int64), minlength=n_classes)
    winner = int(np.argmax(counts))
    pred = np.full(len(y_eval), winner, dtype=np.int64)
    return {
        "class_index": winner,
        "class_train_count": int(counts[winner]),
        "top1": float(np.mean(pred == y_eval)),
        "top5": float(np.mean(np.isin(y_eval, np.argsort(-counts, kind="mergesort")[:5]))),
    }


def write_result(name: str, payload: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", path)
    return path
