"""Score the checkpoints chosen by train_e3.py.

Checkpoint selection is not repeated. Validation MRR is recomputed from the
saved primary checkpoint and compared with the selection record. The test
split is loaded only after that comparison succeeds.
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
E2_DIR = OUT.parent / "E2_fixed_normalized_frequency"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(E2_DIR))
sys.path.insert(0, str(OUT))

from data_bundle import configure_runtime, load_verified_data  # noqa: E402
from metrics import (  # noqa: E402
    embedding_collapse,
    majority_baseline,
    metrics_from_logits,
    public_metrics,
    slice_metrics,
    uniform_ranking_baseline,
)
from model_e3 import AdaptiveNormalizedFrequencyModel, collect_outputs, parameter_groups  # noqa: E402
from models.data import materialize  # noqa: E402

REPORT_DIR = ROOT / "reports" / "E3_adaptive_normalized_frequency"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit("STOP: " + message)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def pearson(left: np.ndarray, right: np.ndarray):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left = left - left.mean()
    right = right - right.mean()
    left_energy = float(np.dot(left, left))
    right_energy = float(np.dot(right, right))
    if left_energy <= 0.0 or right_energy <= 0.0:
        return None
    return float(np.dot(left, right) / np.sqrt(left_energy * right_energy))


def build_model(bundle: dict, config: dict, device: torch.device) -> AdaptiveNormalizedFrequencyModel:
    model = AdaptiveNormalizedFrequencyModel(
        n_channels=105,
        n_times=250,
        n_classes=len(bundle["vocabulary"]),
        prototypes=torch.from_numpy(bundle["prototypes"]),
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        n_layers=config["n_layers"],
        dropout=config["dropout"],
        temperature=config["temperature"],
    )
    return model.to(device)


def ranks_from_logits(y_true: np.ndarray, logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=np.int64)
    order = np.argsort(-np.asarray(logits, dtype=np.float32), axis=1, kind="mergesort")
    ranks = np.argmax(order == y_true[:, None], axis=1) + 1
    return order, ranks


def gate_statistics(weights: np.ndarray, y_true: np.ndarray, predicted: np.ndarray, train_counts: np.ndarray, subjects: np.ndarray) -> dict:
    weights = np.asarray(weights, dtype=np.float64)
    correct = (np.asarray(predicted) == np.asarray(y_true)).astype(np.float64)
    log_frequency = np.log1p(train_counts[np.asarray(y_true)])
    entropy = -(weights * np.log(np.clip(weights, 1e-12, 1.0))).sum(axis=1)
    winner = np.argmax(weights, axis=1)
    maximum = weights.max(axis=1)
    bins = np.linspace(0.0, 1.0, 21)
    histograms = []
    regions = []
    for index in range(4):
        counts, edges = np.histogram(weights[:, index], bins=bins)
        histograms.append({"region": f"R{index}", "counts": counts.astype(int).tolist(), "edges": edges.tolist()})
        regions.append(
            {
                "region": f"R{index}",
                "mean": float(weights[:, index].mean()),
                "std": float(weights[:, index].std()),
                "min": float(weights[:, index].min()),
                "max": float(weights[:, index].max()),
                "percentage_of_trials_where_region_is_largest": float(100.0 * np.mean(winner == index)),
                "pearson_with_prediction_correct": pearson(weights[:, index], correct),
                "pearson_with_log_training_frequency_of_true_word": pearson(weights[:, index], log_frequency),
            }
        )
    by_subject = {}
    for subject in [str(item) for item in np.unique(subjects)]:
        mask = np.asarray(subjects) == subject
        by_subject[subject] = {
            "n": int(mask.sum()),
            "mean_region_weights": [float(value) for value in weights[mask].mean(axis=0)],
            "std_region_weights": [float(value) for value in weights[mask].std(axis=0)],
            "mean_gate_entropy_nats": float(entropy[mask].mean()),
        }
    return {
        "n": int(weights.shape[0]),
        "weight_sum_max_abs_error": float(np.abs(weights.sum(axis=1) - 1.0).max()),
        "regions": regions,
        "mean_gate_entropy_nats": float(entropy.mean()),
        "std_gate_entropy_nats": float(entropy.std()),
        "max_gate_entropy_nats": float(np.log(4.0)),
        "percentage_trials_one_region_above_50": float(100.0 * np.mean(maximum > 0.5)),
        "percentage_trials_one_region_above_75": float(100.0 * np.mean(maximum > 0.75)),
        "histograms": histograms,
        "entropy_values_summary": {
            "p50": float(np.percentile(entropy, 50)),
            "p10": float(np.percentile(entropy, 10)),
            "p90": float(np.percentile(entropy, 90)),
        },
        "by_subject": by_subject,
        "interpretation_limit": (
            "Different weights show that the gate is input-dependent. "
            "They do not by themselves show that a region carries word information."
        ),
    }


def ranking_consistency(logits: np.ndarray, vocabulary: list[str], train_counts: np.ndarray) -> dict:
    order = np.argsort(-np.asarray(logits, dtype=np.float32), axis=1, kind="mergesort")
    n_rows, n_classes = order.shape
    positions = np.empty_like(order)
    positions[np.arange(n_rows)[:, None], order] = np.arange(n_classes, dtype=order.dtype)[None, :]
    centered = positions.astype(np.float64)
    centered -= centered.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    unit = centered / np.maximum(norms, 1e-12)
    sum_vector = unit.sum(axis=0)
    mean_spearman = float((float(np.dot(sum_vector, sum_vector)) - n_rows) / (n_rows * (n_rows - 1)))
    packed = np.ascontiguousarray(order)
    voids = packed.view(np.dtype((np.void, packed.dtype.itemsize * n_classes))).ravel()
    _unique, counts = np.unique(voids, return_counts=True)
    modal_index = int(np.argmax(counts))
    modal_void = _unique[modal_index]
    modal_row = int(np.flatnonzero(voids == modal_void)[0])
    modal_order = order[modal_row]
    count_values = counts.astype(np.float64)
    identical_pair_rate = float(np.sum(count_values * (count_values - 1.0)) / (n_rows * (n_rows - 1)))
    generator = np.random.default_rng(42)
    left = generator.integers(0, n_rows, size=4000)
    right = generator.integers(0, n_rows, size=4000)
    same = left == right
    right[same] = (right[same] + 1) % n_rows
    sample = np.sum(unit[left] * unit[right], axis=1)
    frequency_order = np.argsort(-np.asarray(train_counts), kind="mergesort")
    frequency_position = np.empty(n_classes, dtype=np.float64)
    frequency_position[frequency_order] = np.arange(n_classes)
    modal_position = np.empty(n_classes, dtype=np.float64)
    modal_position[modal_order] = np.arange(n_classes)
    top_shares = np.sort(counts)[::-1][:10]
    return {
        "n_trials": int(n_rows),
        "n_classes": int(n_classes),
        "n_unique_complete_rankings": int(counts.size),
        "percentage_trials_sharing_modal_ranking": float(100.0 * counts.max() / n_rows),
        "pairwise_identical_ranking_rate": identical_pair_rate,
        "mean_pairwise_spearman": mean_spearman,
        "spearman_sample": {
            "n_pairs": 4000,
            "seed": 42,
            "mean": float(sample.mean()),
            "p10": float(np.percentile(sample, 10)),
            "p50": float(np.percentile(sample, 50)),
            "p90": float(np.percentile(sample, 90)),
            "note": "The mean over all pairs is mean_pairwise_spearman. This sample describes the distribution.",
        },
        "top_ranking_shares": [float(value / n_rows) for value in top_shares],
        "modal_ranking_first_20_words": [vocabulary[int(index)] for index in modal_order[:20]],
        "spearman_between_modal_ranking_and_training_frequency": pearson(modal_position, frequency_position),
        "method": (
            "Each trial's complete order is the stable argsort of its float32 score row. "
            "Two rankings are identical when that order matches exactly. "
            "Rank-order similarity is the Pearson correlation of rank positions, which is Spearman correlation."
        ),
    }


def trial_specific(y_true: np.ndarray, logits: np.ndarray, train_counts: np.ndarray) -> dict:
    _order, ranks = ranks_from_logits(y_true, logits)
    class_order = np.argsort(np.asarray(train_counts), kind="mergesort")
    class_rank = np.empty(train_counts.shape[0], dtype=np.int64)
    class_rank[class_order] = np.arange(train_counts.shape[0])
    group_id = np.digitize(class_rank, [210, 420])
    group_name = np.array(["low", "middle", "high"])
    groups = {}
    for index, name in enumerate(group_name):
        mask = group_id[np.asarray(y_true)] == index
        groups[name] = {
            "n_trials": int(mask.sum()),
            "n_words": int(np.sum((class_rank >= [0, 210, 420][index]) & (class_rank < [210, 420, 629][index]))),
            "top1": float(np.mean(ranks[mask] <= 1)) if mask.any() else None,
            "top5": float(np.mean(ranks[mask] <= 5)) if mask.any() else None,
            "mrr": float(np.mean(1.0 / ranks[mask].astype(np.float64))) if mask.any() else None,
            "training_count_min": int(train_counts[class_order[0 if index == 0 else 210 if index == 1 else 420]]),
            "training_count_max": int(train_counts[class_order[(209 if index == 0 else 419 if index == 1 else 628)]]),
        }
    edges = [1, 2, 6, 11, 26, 51, 101, 201, 401, 630]
    histogram, _edges = np.histogram(ranks, bins=edges)
    return {
        "candidate_vocabulary": "all 629 words",
        "percentage_true_word_ranked_first": float(100.0 * np.mean(ranks <= 1)),
        "percentage_true_word_ranked_top5": float(100.0 * np.mean(ranks <= 5)),
        "rank_percentiles": {f"p{percentile}": float(np.percentile(ranks, percentile)) for percentile in (10, 25, 50, 75, 90)},
        "mean_true_word_rank": float(ranks.mean()),
        "pearson_true_word_rank_versus_log_training_frequency": pearson(ranks.astype(np.float64), np.log1p(train_counts[np.asarray(y_true)])),
        "frequency_tertiles_from_training_counts_only": {
            "rule": (
                "Words are ordered by training count, with mergesort so a lower class index "
                "is treated as less frequent when counts tie. The ordered list is split into "
                "groups of 210, 210, and 209 words. Metrics use only the trials whose true word "
                "is in the group, still ranked against all 629 words."
            ),
            "groups": groups,
        },
        "rank_histogram": {
            "edges": edges,
            "counts": histogram.astype(int).tolist(),
        },
    }


def prediction_distribution(metrics: dict, embeddings: np.ndarray) -> dict:
    collapse = embedding_collapse(embeddings)
    variance = np.asarray(embeddings, dtype=np.float64).var(axis=0)
    return {
        "percentage_predicted_the": metrics["percentage_predicted_the"],
        "unique_predicted_classes": metrics["unique_predicted_classes"],
        "classes_with_nonzero_recall": metrics["classes_with_nonzero_recall"],
        "words_with_nonzero_recall": metrics["words_with_nonzero_recall"],
        "prediction_entropy_nats": metrics["prediction_entropy_nats"],
        "most_frequent_predicted_word": metrics["most_frequent_predicted_word"],
        "percentage_predictions_most_frequent_class": metrics["percentage_predictions_most_frequent_class"],
        "confusion_most_frequent_predictions": metrics["confusion_most_frequent_predictions"],
        "embedding_collapse": collapse,
        "embedding_variance": {
            "mean_per_dimension": float(variance.mean()),
            "min_per_dimension": float(variance.min()),
            "max_per_dimension": float(variance.max()),
        },
    }


def per_class_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def comparison_rows(e3_payload: dict, stored: dict) -> list[dict]:
    def pack(name, source, values: dict) -> dict:
        return {"name": name, "source": source, **values}

    rows = [
        pack(
            "majority_the",
            "computed on this test split from training counts",
            {
                "top1": stored["majority"]["majority_top1"],
                "top5": stored["majority"]["majority_top5"],
                "mrr": stored["majority"]["model_equivalent_topk_from_frequency_logits"]["mrr"],
                "macro_f1": stored["majority"]["majority_macro_f1_all_629"],
                "balanced_accuracy": stored["majority"]["majority_balanced_accuracy_present_classes"],
                "percentage_predicted_the": 100.0,
                "unique_predicted_classes": 1,
                "classes_with_nonzero_recall": 1,
            },
        ),
        pack(
            "uniform_ranking",
            "expectation over a uniform rank",
            {
                "top1": stored["uniform"]["chance_top1"],
                "top5": stored["uniform"]["chance_top5"],
                "mrr": stored["uniform"]["chance_mrr"],
                "macro_f1": None,
                "balanced_accuracy": stored["uniform"]["chance_balanced_accuracy"],
                "percentage_predicted_the": None,
                "unique_predicted_classes": None,
                "classes_with_nonzero_recall": None,
            },
        ),
    ]
    e1 = json.loads((ROOT / "results" / "E1_broadband_20261207_110759.json").read_text(encoding="utf-8"))
    e1_compare = json.loads((ROOT / "experiments" / "E1_checkpoint_selection_comparison" / "test_comparison.json").read_text(encoding="utf-8"))
    e2 = json.loads((ROOT / "experiments" / "E2_fixed_normalized_frequency" / "results" / "test_metrics.json").read_text(encoding="utf-8"))
    original = e1["test_classification"]
    original_retrieval = e1["test_semantic_retrieval"]
    rows.append(
        pack(
            "E1_original_cosine_gap",
            "results/E1_broadband_20261207_110759.json",
            {
                "top1": original["top1"],
                "top5": original["top5"],
                "mrr": original_retrieval["semantic_mrr"],
                "macro_f1": original["macro_f1"],
                "balanced_accuracy": original["balanced_accuracy"],
                "percentage_predicted_the": None,
                "unique_predicted_classes": None,
                "classes_with_nonzero_recall": None,
            },
        )
    )
    for label, block in (
        ("E1_validation_mrr", e1_compare["checkpoints"]["best_mrr"]),
        ("E1_validation_cosine_gap", e1_compare["checkpoints"]["best_gap"]),
    ):
        metrics = block["complete_test"]
        rows.append(
            pack(
                label,
                "experiments/E1_checkpoint_selection_comparison/test_comparison.json",
                {
                    "epoch": block["epoch"],
                    "top1": metrics["top1"],
                    "top5": metrics["top5"],
                    "mrr": metrics["mrr"],
                    "macro_f1": metrics["macro_f1"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "percentage_predicted_the": metrics.get("percentage_predicted_the"),
                    "unique_predicted_classes": metrics.get("unique_predicted_classes"),
                    "classes_with_nonzero_recall": metrics.get("classes_with_nonzero_recall"),
                    "mean_pairwise_cosine": None,
                },
            )
        )
    for label, key in (("E2_validation_mrr", "validation_mrr"), ("E2_validation_cosine_gap", "validation_cosine_gap")):
        block = e2["checkpoints"][key]
        metrics = block["complete_test"]
        rows.append(
            pack(
                label,
                "experiments/E2_fixed_normalized_frequency/results/test_metrics.json",
                {
                    "epoch": block["epoch"],
                    "top1": metrics["top1"],
                    "top5": metrics["top5"],
                    "mrr": metrics["mrr"],
                    "macro_f1": metrics["macro_f1"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "percentage_predicted_the": metrics["percentage_predicted_the"],
                    "unique_predicted_classes": metrics["unique_predicted_classes"],
                    "classes_with_nonzero_recall": metrics["classes_with_nonzero_recall"],
                    "mean_pairwise_cosine": metrics["embedding_collapse"]["mean_pairwise_cosine"],
                },
            )
        )
    for label, key in (("E3_validation_mrr", "validation_mrr"), ("E3_validation_cosine_gap", "validation_cosine_gap")):
        block = e3_payload["checkpoints"][key]
        metrics = block["complete_test"]
        rows.append(
            pack(
                label,
                "this evaluation",
                {
                    "epoch": block["epoch"],
                    "top1": metrics["top1"],
                    "top5": metrics["top5"],
                    "mrr": metrics["mrr"],
                    "macro_f1": metrics["macro_f1"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "percentage_predicted_the": metrics["percentage_predicted_the"],
                    "unique_predicted_classes": metrics["unique_predicted_classes"],
                    "classes_with_nonzero_recall": metrics["classes_with_nonzero_recall"],
                    "mean_pairwise_cosine": metrics["embedding_collapse"]["mean_pairwise_cosine"],
                },
            )
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_plots(primary: dict, history_path: Path) -> None:
    plot_dir = OUT / "diagnostics"
    plot_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    weights = primary["weights"]
    embeddings = primary["embeddings"]
    ranks = primary["ranks"]
    metrics = primary["metrics"]
    predicted_counts = np.bincount(primary["predicted"], minlength=629)
    top = np.argsort(-predicted_counts, kind="mergesort")[:12]
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.bar([primary["vocabulary"][int(index)] for index in top if predicted_counts[index] > 0], [int(predicted_counts[index]) for index in top if predicted_counts[index] > 0])
    axis.set_ylabel("Test trials")
    axis.set_title("Most common E3 predictions")
    axis.tick_params(axis="x", rotation=45)
    figure.tight_layout()
    figure.savefig(plot_dir / "prediction_distribution.png", dpi=140)
    plt.close(figure)

    unit = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    direction = unit.mean(axis=0)
    direction = direction / np.maximum(np.linalg.norm(direction), 1e-12)
    cosine = unit @ direction
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.hist(cosine, bins=40)
    axis.set_xlabel("Cosine with the mean embedding direction")
    axis.set_ylabel("Test trials")
    axis.set_title("Embedding direction concentration")
    figure.tight_layout()
    figure.savefig(plot_dir / "embedding_similarity.png", dpi=140)
    plt.close(figure)

    variance = embeddings.var(axis=0)
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(np.sort(variance)[::-1])
    axis.set_xlabel("Dimension, sorted by variance")
    axis.set_ylabel("Variance across test trials")
    axis.set_title("Embedding variance")
    figure.tight_layout()
    figure.savefig(plot_dir / "embedding_variance.png", dpi=140)
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(8, 6))
    for index, axis in enumerate(axes.ravel()):
        axis.hist(weights[:, index], bins=20, range=(0, 1))
        axis.set_title(f"R{index} weight")
        axis.set_xlim(0, 1)
    figure.tight_layout()
    figure.savefig(plot_dir / "gate_weight_distributions.png", dpi=140)
    plt.close(figure)

    entropy = -(weights * np.log(np.clip(weights, 1e-12, 1.0))).sum(axis=1)
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.hist(entropy, bins=30)
    axis.axvline(np.log(4.0), color="black", linewidth=1)
    axis.set_xlabel("Gate entropy (nats)")
    axis.set_ylabel("Test trials")
    axis.set_title("Gate entropy; the vertical line is the uniform-gate value")
    figure.tight_layout()
    figure.savefig(plot_dir / "gate_entropy.png", dpi=140)
    plt.close(figure)

    subjects = primary["subjects"]
    figure, axis = plt.subplots(figsize=(7, 4))
    positions = np.arange(4)
    width = 0.35
    for offset, subject in enumerate(("YSL", "YTL")):
        mask = subjects == subject
        means = weights[mask].mean(axis=0)
        axis.bar(positions + offset * width, means, width=width, label=subject)
    axis.set_xticks(positions + width / 2, ["R0", "R1", "R2", "R3"])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Mean region weight")
    axis.set_title("Region weights by held-out participant")
    axis.legend()
    figure.tight_layout()
    figure.savefig(plot_dir / "gate_weights_by_participant.png", dpi=140)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.hist(ranks, bins=30)
    axis.set_xlabel("Rank of the true word")
    axis.set_ylabel("Test trials")
    axis.set_title("True-word rank")
    figure.tight_layout()
    figure.savefig(plot_dir / "true_word_rank.png", dpi=140)
    plt.close(figure)

    shares = primary["ranking"]["top_ranking_shares"]
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.bar(np.arange(1, len(shares) + 1), [100.0 * value for value in shares])
    axis.set_xlabel("Complete ranking, ordered by frequency")
    axis.set_ylabel("Percentage of test trials")
    axis.set_title("Most common complete 629-word rankings")
    figure.tight_layout()
    figure.savefig(plot_dir / "ranking_consistency.png", dpi=140)
    plt.close(figure)

    if history_path.exists():
        with history_path.open(encoding="utf-8") as handle:
            history = list(csv.DictReader(handle))
        epochs = [int(row["epoch"]) for row in history]
        figure, axes = plt.subplots(2, 2, figsize=(10, 7))
        axes[0, 0].plot(epochs, [float(row["train_loss"]) for row in history])
        axes[0, 0].set_title("Training loss")
        axes[0, 1].plot(epochs, [float(row["val_mrr"]) for row in history])
        axes[0, 1].set_title("Validation MRR")
        axes[1, 0].plot(epochs, [float(row["val_percentage_predicted_the"]) for row in history])
        axes[1, 0].set_title("Validation predictions equal to 'the' (%)")
        for index in range(4):
            axes[1, 1].plot(
                epochs,
                [float(row[f"val_mean_region_weight_r{index}"]) for row in history],
                label=f"R{index}",
            )
        axes[1, 1].legend()
        axes[1, 1].set_title("Mean validation region weights")
        for axis in axes.ravel():
            axis.set_xlabel("Epoch")
            axis.grid(True, linewidth=0.4)
        figure.tight_layout()
        figure.savefig(plot_dir / "training_curves.png", dpi=140)
        plt.close(figure)
    _ = metrics


def fmt_pct(value) -> str:
    if value is None:
        return "not recorded"
    return f"{100.0 * float(value):.3f}%"


def fmt_num(value, digits: int = 4) -> str:
    if value is None:
        return "not recorded"
    return f"{float(value):.{digits}f}"


def write_result_reports(payload: dict, rows: list[dict]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    primary = payload["checkpoints"]["validation_mrr"]
    secondary = payload["checkpoints"]["validation_cosine_gap"]
    test = primary["complete_test"]
    by_name = {row["name"]: row for row in rows}
    e2 = by_name["E2_validation_mrr"]
    e1 = by_name["E1_validation_mrr"]
    majority = by_name["majority_the"]
    gate = payload["adaptive_gate_statistics"]["validation_mrr_test"]
    ranking = payload["ranking_consistency"]["validation_mrr"]
    retrieval = payload["trial_specific_retrieval"]["validation_mrr"]
    groups = parameter_groups_from_payload(payload)

    def better(left, right) -> str:
        if left is None or right is None:
            return "cannot be compared because a published value is missing"
        if float(left) > float(right):
            return "higher"
        if float(left) < float(right):
            return "lower"
        return "the same"

    cases = []
    collapsed = test["percentage_predicted_the"] >= 90.0 or test["unique_predicted_classes"] <= 5
    if test["mrr"] > e2["mrr"] and collapsed:
        cases.append(
            "Case 1 applies relative to E2. MRR is higher, and the predictions remain concentrated on very few classes. "
            "That is a numerical ranking change without evidence of word-level decoding."
        )
    if test["top1"] <= majority["top1"]:
        cases.append(
            "Case 2 applies. Top-1 is at or below the majority-word baseline, so the model has not shown a reliable gain over predicting 'the'."
        )
    if test["unique_predicted_classes"] > e2["unique_predicted_classes"] and test["macro_f1"] < 0.01:
        cases.append(
            "Case 3 applies. The prediction set is broader than E2's primary checkpoint, while macro-F1 remains extremely low. "
            "Broader predictions are not the same thing as word-level discrimination."
        )
    weight_std = float(np.mean([region["std"] for region in gate["regions"]]))
    if weight_std > 0.01 and test["top1"] <= e2["top1"] and test["mrr"] <= e2["mrr"]:
        cases.append(
            "Case 4 applies. The gate assigns different weights across trials, and retrieval does not improve on Top-1 or MRR relative to E2. "
            "Input-dependent weights are not evidence of a decoding benefit."
        )
    ysl = primary["YSL"]
    ytl = primary["YTL"]
    e2_block = json.loads((ROOT / "experiments" / "E2_fixed_normalized_frequency" / "results" / "test_metrics.json").read_text(encoding="utf-8"))
    e2_ysl = e2_block["checkpoints"]["validation_mrr"]["YSL"]
    e2_ytl = e2_block["checkpoints"]["validation_mrr"]["YTL"]
    both_move = ysl["top1"] > e2_ysl["top1"] and ytl["top1"] > e2_ytl["top1"] and test["top1"] > majority["top1"] and not collapsed
    if both_move and test["macro_f1"] > e2["macro_f1"] and test["unique_predicted_classes"] > e2["unique_predicted_classes"]:
        cases.append(
            "Case 5 applies. Retrieval is higher than the majority baseline, collapse is reduced, and both held-out participants move in the same direction. "
            "Two participants and overlapping sentences still block a population or unseen-sentence claim."
        )
    if test["top1"] < e2["top1"] and test["top5"] < e2["top5"] and test["mrr"] < e2["mrr"]:
        cases.append(
            "Case 6 applies. E3 is lower than E2 on Top-1, Top-5, and MRR. Adaptive fusion did not improve those retrieval metrics under this configuration."
        )
    if not cases:
        cases.append("None of the six named cases fits exclusively. The metric pattern is mixed and is described question by question below.")

    supports = both_move and test["percentage_predicted_the"] < 50.0 and test["unique_predicted_classes"] > 20
    partial = (not supports) and test["top1"] > max(e1["top1"], e2["top1"]) and test["percentage_predicted_the"] < 80.0 and test["unique_predicted_classes"] >= 10
    if supports:
        claim = "The result supports a limited claim that adaptive region weighting improved word-level retrieval on these two held-out participants."
    elif partial:
        claim = "The result partially supports a retrieval change, but it does not support a claim of successful word-level semantic decoding."
    else:
        claim = "The result does not support the claim that adaptive normalized-frequency weighting improves word-level semantic decoding."

    results = f"""# E3 results

The primary checkpoint maximises validation MRR. It is epoch {primary['epoch']}. The secondary checkpoint maximises validation cosine gap. It is epoch {secondary['epoch']}. Test scores were computed after that choice. The candidate set is the 629-word vocabulary.

## Primary test result

| Metric | E3 validation-MRR | Majority word | E2 validation-MRR | E1 validation-MRR |
|---|---:|---:|---:|---:|
| Top-1 | {fmt_pct(test['top1'])} | {fmt_pct(majority['top1'])} | {fmt_pct(e2['top1'])} | {fmt_pct(e1['top1'])} |
| Top-5 | {fmt_pct(test['top5'])} | {fmt_pct(majority['top5'])} | {fmt_pct(e2['top5'])} | {fmt_pct(e1['top5'])} |
| MRR | {fmt_num(test['mrr'])} | {fmt_num(majority['mrr'])} | {fmt_num(e2['mrr'])} | {fmt_num(e1['mrr'])} |
| Macro-F1 | {fmt_num(test['macro_f1'], 6)} | {fmt_num(majority['macro_f1'], 6)} | {fmt_num(e2['macro_f1'], 6)} | {fmt_num(e1['macro_f1'], 6)} |
| Balanced accuracy | {fmt_num(test['balanced_accuracy'], 6)} | {fmt_num(majority['balanced_accuracy'], 6)} | {fmt_num(e2['balanced_accuracy'], 6)} | {fmt_num(e1['balanced_accuracy'], 6)} |
| Predictions equal to "the" | {test['percentage_predicted_the']:.2f}% | 100% | {float(e2['percentage_predicted_the']):.2f}% | {float(e1['percentage_predicted_the']):.2f}% |
| Unique predicted classes | {test['unique_predicted_classes']} | 1 | {e2['unique_predicted_classes']} | {e1['unique_predicted_classes']} |
| Classes with nonzero recall | {test['classes_with_nonzero_recall']} | 1 | {e2['classes_with_nonzero_recall']} | {e1['classes_with_nonzero_recall']} |

Mean pairwise embedding cosine is {fmt_num(test['embedding_collapse']['mean_pairwise_cosine'])}. Mean embedding direction norm is {fmt_num(test['embedding_collapse']['mean_embedding_direction_norm'])}. Mean per-dimension embedding variance is {fmt_num(test['embedding_variance']['mean_per_dimension'], 6)}.

The secondary cosine-gap checkpoint, which is not the primary claim, has Top-1 {fmt_pct(secondary['complete_test']['top1'])}, Top-5 {fmt_pct(secondary['complete_test']['top5'])}, MRR {fmt_num(secondary['complete_test']['mrr'])}, macro-F1 {fmt_num(secondary['complete_test']['macro_f1'], 6)}, {secondary['complete_test']['percentage_predicted_the']:.2f}% predictions equal to "the", and {secondary['complete_test']['unique_predicted_classes']} unique predictions.

Uniform-ranking expectations are Top-1 {fmt_pct(by_name['uniform_ranking']['top1'])}, Top-5 {fmt_pct(by_name['uniform_ranking']['top5'])}, and MRR {fmt_num(by_name['uniform_ranking']['mrr'])}.

## Participants

There are two held-out participants. These rows are descriptions of those people, not a population interval.

| Participant | Trials | Top-1 | Top-5 | MRR | Macro-F1 | Balanced accuracy | "the" predictions | Unique classes | Mean pairwise cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YSL | {ysl['n']} | {fmt_pct(ysl['top1'])} | {fmt_pct(ysl['top5'])} | {fmt_num(ysl['mrr'])} | {fmt_num(ysl['macro_f1'], 6)} | {fmt_num(ysl['balanced_accuracy'], 6)} | {ysl['percentage_predicted_the']:.2f}% | {ysl['unique_predicted_classes']} | {fmt_num(ysl['embedding_collapse']['mean_pairwise_cosine'])} |
| YTL | {ytl['n']} | {fmt_pct(ytl['top1'])} | {fmt_pct(ytl['top5'])} | {fmt_num(ytl['mrr'])} | {fmt_num(ytl['macro_f1'], 6)} | {fmt_num(ytl['balanced_accuracy'], 6)} | {ytl['percentage_predicted_the']:.2f}% | {ytl['unique_predicted_classes']} | {fmt_num(ytl['embedding_collapse']['mean_pairwise_cosine'])} |

Macro-F1 on a participant averages all 629 classes, so a word the participant never produced contributes zero. Balanced accuracy in this table averages recall over classes present in that participant's labels. The all-629 balanced accuracies are {fmt_num(ysl['balanced_accuracy_all_629_absent_as_zero'], 6)} for YSL and {fmt_num(ytl['balanced_accuracy_all_629_absent_as_zero'], 6)} for YTL.

No trial bootstrap is reported. Trials from the same participant and the same sentences are dependent, so a trial bootstrap would not be a participant-level confidence interval.

## Ranking consistency

The primary test checkpoint has {ranking['n_unique_complete_rankings']} distinct complete rankings. {ranking['percentage_trials_sharing_modal_ranking']:.2f}% of trials share the single most common ranking. The fraction of trial pairs with exactly the same ranking is {ranking['pairwise_identical_ranking_rate']:.4f}. Mean pairwise Spearman correlation of the rank positions is {ranking['mean_pairwise_spearman']:.4f}.

The first 20 words of the modal ranking are: {', '.join(ranking['modal_ranking_first_20_words'])}.

Spearman correlation between that modal order and training-frequency order is {fmt_num(ranking['spearman_between_modal_ranking_and_training_frequency'])}.

## Trial-specific retrieval

Mean true-word rank is {retrieval['mean_true_word_rank']:.2f}. The median is {retrieval['rank_percentiles']['p50']:.1f}. Pearson correlation between true-word rank and the log training count of the true word is {fmt_num(retrieval['pearson_true_word_rank_versus_log_training_frequency'])}.

Training-count tertiles, ranked against the full vocabulary:

| Group | Trials | Top-1 | Top-5 | MRR |
|---|---:|---:|---:|---:|
| Low | {groups_cell(retrieval, 'low', 'n_trials')} | {fmt_pct(groups_cell(retrieval, 'low', 'top1'))} | {fmt_pct(groups_cell(retrieval, 'low', 'top5'))} | {fmt_num(groups_cell(retrieval, 'low', 'mrr'))} |
| Middle | {groups_cell(retrieval, 'middle', 'n_trials')} | {fmt_pct(groups_cell(retrieval, 'middle', 'top1'))} | {fmt_pct(groups_cell(retrieval, 'middle', 'top5'))} | {fmt_num(groups_cell(retrieval, 'middle', 'mrr'))} |
| High | {groups_cell(retrieval, 'high', 'n_trials')} | {fmt_pct(groups_cell(retrieval, 'high', 'top1'))} | {fmt_pct(groups_cell(retrieval, 'high', 'top5'))} | {fmt_num(groups_cell(retrieval, 'high', 'mrr'))} |

## Adaptive gate

Mean weights on the primary test checkpoint are {', '.join(f"R{index} {region['mean']:.4f}" for index, region in enumerate(gate['regions']))}. Mean within-region standard deviations are {', '.join(f"R{index} {region['std']:.4f}" for index, region in enumerate(gate['regions']))}. Mean gate entropy is {gate['mean_gate_entropy_nats']:.4f} nats, compared with {gate['max_gate_entropy_nats']:.4f} nats for a uniform gate.

Trials in which one region exceeds half of the weight: {gate['percentage_trials_one_region_above_50']:.2f}%. Trials in which one region exceeds three quarters: {gate['percentage_trials_one_region_above_75']:.2f}%.

YSL mean weights: {gate['by_subject']['YSL']['mean_region_weights']}. YTL mean weights: {gate['by_subject']['YTL']['mean_region_weights']}.

## Capacity

E3 has {groups['total']} trainable parameters: {groups['regional_encoder']} in the shared regional encoder, {groups['projection']} in the 300-dimensional projection, and {groups['gating']} in the gate. E1 has 682,604. E2 has 748,268. E3 therefore has {groups['total'] - 682604} parameters relative to E1 and {groups['total'] - 748268} parameters relative to E2. The trunk width, depth, and head count match E1 and E2. The capacity difference is the fusion block: E2 uses a 512-to-128 linear layer (65,664 parameters) and E3 uses a 512-to-4 linear gate (2,052 parameters). A gain cannot be attributed only to extra capacity, because E3 has the smaller fusion block. A loss also cannot be attributed only to the weighting rule, because the fusion family itself changed from an unconstrained linear mix to a convex combination.

## Files

The numerical sources are `results/test_metrics.json`, `results/participant_metrics.json`, `results/prediction_distribution.json`, `results/ranking_consistency.json`, `results/trial_specific_retrieval.json`, `results/adaptive_gate_statistics.json`, and `results/baseline_comparison.csv`.
"""
    (REPORT_DIR / "E3_results.md").write_text(results, encoding="utf-8")

    questions = f"""# E3 interpretation

{claim}

No significance test was performed. Differences below are numerical differences on this fixed test split.

1. Top-1 is {better(test['top1'], e2['top1'])} than E2's validation-MRR checkpoint ({fmt_pct(test['top1'])} versus {fmt_pct(e2['top1'])}) and {better(test['top1'], e1['top1'])} than E1's validation-MRR checkpoint ({fmt_pct(e1['top1'])}).
2. Top-5 is {better(test['top5'], e2['top5'])} than E2 ({fmt_pct(test['top5'])} versus {fmt_pct(e2['top5'])}) and {better(test['top5'], e1['top5'])} than E1 ({fmt_pct(e1['top5'])}).
3. MRR is {better(test['mrr'], e2['mrr'])} than E2 ({fmt_num(test['mrr'])} versus {fmt_num(e2['mrr'])}) and {better(test['mrr'], e1['mrr'])} than E1 ({fmt_num(e1['mrr'])}).
4. Macro-F1 is {better(test['macro_f1'], e2['macro_f1'])} than E2 ({fmt_num(test['macro_f1'], 6)} versus {fmt_num(e2['macro_f1'], 6)}). Balanced accuracy is {better(test['balanced_accuracy'], e2['balanced_accuracy'])} than E2 ({fmt_num(test['balanced_accuracy'], 6)} versus {fmt_num(e2['balanced_accuracy'], 6)}). Both remain close to the majority-word floor when predictions collapse.
5. Prediction collapse: {test['percentage_predicted_the']:.2f}% of E3 predictions are "the", with {test['unique_predicted_classes']} unique predicted words. E2's primary checkpoint predicted only "the". E1's validation-MRR checkpoint predicted "the" for {e1['percentage_predicted_the']}% of trials and used {e1['unique_predicted_classes']} words.
6. Classes with nonzero recall: E3 has {test['classes_with_nonzero_recall']}, E2's primary checkpoint has {e2['classes_with_nonzero_recall']}, and E1's validation-MRR checkpoint has {e1['classes_with_nonzero_recall']}.
7. Trial-specific ranking: {ranking['percentage_trials_sharing_modal_ranking']:.2f}% of test trials share one complete ranking, and the mean pairwise Spearman correlation is {ranking['mean_pairwise_spearman']:.4f}. A high share or a high correlation means MRR is largely a property of one prototype order rather than a different order for each trial.
8. Gate weights: the mean within-region standard deviation is {weight_std:.4f}. {"The weights vary across trials." if weight_std > 1e-4 else "The weights barely vary across trials."} Variation is not evidence that the selected region contains word information.
9. Participant gate means are {gate['by_subject']['YSL']['mean_region_weights']} for YSL and {gate['by_subject']['YTL']['mean_region_weights']} for YTL.
10. YSL Top-1 is {better(ysl['top1'], e2_ysl['top1'])} than E2's YSL result. YTL Top-1 is {better(ytl['top1'], e2_ytl['top1'])} than E2's YTL result. Both participants have to be read together with the collapse diagnostics above.
11. Against E2, the primary comparison is the validation-MRR checkpoint on both sides. The answers above are that comparison. E2's cosine-gap checkpoint is a secondary diagnostic and is in `baseline_comparison.csv`.
12. Against the broadband E1 validation-MRR checkpoint, Top-1 is {better(test['top1'], e1['top1'])}, Top-5 is {better(test['top5'], e1['top5'])}, and MRR is {better(test['mrr'], e1['mrr'])}. The original E1 cosine-gap run is also listed in the comparison table and is not the same checkpoint.
13. {claim}
14. The effective sampling rate and the epoch duration are unknown, so the regions are normalized-frequency intervals rather than physiological bands. Only YSL and YTL are held out. Sentence identifiers in the test rows also occur in training, so this is unseen-participant performance on overlapping sentence material. It is not unseen-sentence generalisation and it is not a population estimate.

## Applicable cases

{chr(10).join('- ' + case for case in cases)}

## What would have counted as support

Support would have required retrieval above the majority baseline, a real reduction in single-class prediction, and the same direction of change in both held-out participants. A higher MRR with a collapsed prediction set would not have been enough.
"""
    (REPORT_DIR / "E3_interpretation.md").write_text(questions, encoding="utf-8")


def groups_cell(retrieval: dict, group: str, key: str):
    return retrieval["frequency_tertiles_from_training_counts_only"]["groups"][group][key]


def parameter_groups_from_payload(payload: dict) -> dict:
    return payload["parameter_groups"]


def write_integrity_report() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    preflight_path = OUT / "results" / "preflight_audit.json"
    comparison_path = OUT / "integrity_comparison.json"
    preflight = json.loads(preflight_path.read_text(encoding="utf-8")) if preflight_path.exists() else {}
    comparison = json.loads(comparison_path.read_text(encoding="utf-8")) if comparison_path.exists() else {}
    selection_path = OUT / "checkpoints" / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.exists() else {}
    model = preflight.get("model") or {}
    signal = preflight.get("signal") or {}
    cuda = preflight.get("cuda") or {}
    lines = [
        "# E3 integrity audit",
        "",
        "## Dataset, split, and vocabulary",
        "",
        "The loader is the E2 `load_verified_data` function, which checks the following against the stored E1 files:",
        "",
        "- 629 vocabulary words, with `the` at index 553 and 2,269 training occurrences.",
        "- Training, validation, and test participants listed in the E3 methodology.",
        "- In-vocabulary row counts 38,217, 6,217, and 7,548.",
        "- Inverse-square-root class weight of `the` equal to the reference value.",
        "- Cache processing: per-trial, per-channel time demean, with the per-trial per-channel standard deviation applied when a split is materialized. Non-finite values in the source are set to zero before the demean. Values are clipped to [-8, 8].",
        "",
        f"Preflight status: **{'passed' if preflight.get('passed') else 'failed'}**.",
        "",
        "## Frequency partition",
        "",
        f"- Bin coverage matches E2: {preflight.get('partition', {}).get('matches_e2')}.",
        f"- DC excluded: {preflight.get('partition', {}).get('dc_excluded')}.",
        f"- Nyquist bin in R3: {preflight.get('partition', {}).get('nyquist_in_r3')}.",
        f"- FFT round-trip maximum absolute error: {signal.get('fft_roundtrip_max_abs')}.",
        f"- Sum of regions versus the DC-removed signal, maximum absolute error: {signal.get('region_sum_versus_dc_removed_max_abs')}.",
        f"- Constant-epoch leakage: {signal.get('constant_epoch_max_abs_in_regions')}.",
        "- On-grid tones at the region edges stayed inside the assigned region. The rectangular window was retained.",
        "",
        "## Model and gradients",
        "",
        f"- Shared trunk parameters, including the projection: {model.get('e1_trainable')}.",
        f"- Regional encoder excluding the projection: {model.get('regional_encoder')}.",
        f"- Projection: {model.get('projection')}.",
        f"- Gate: {model.get('gating')}.",
        f"- E3 total: {model.get('e3_trainable')}.",
        f"- Difference versus E1: {model.get('parameter_difference_versus_e1')}.",
        f"- Difference versus E2: {model.get('parameter_difference_versus_e2')}.",
        "- Seed 42 reproduced the E1 trunk initialisation, including the projection.",
        "- One encoder module is called for every region.",
        "- Region weights summed to one, were identical for identical inputs, and differed across different inputs at initialisation.",
        "- Perturbing each region changed the embedding.",
        "- Gradients reached the gate, the projection, the stem, the positional tokens, and all four region inputs.",
        f"- Seeded CPU forward losses matched ({(preflight.get('smoke') or {}).get('seeded_forward_loss')}).",
        f"- CUDA overfit loss moved from {cuda.get('overfit_loss_first')} to {cuda.get('overfit_loss_last')} on 32 training rows for 30 steps. This was an implementation check.",
        f"- Determinism: {cuda.get('determinism_note')}",
        "",
        "## Hashes",
        "",
        f"- Files compared: {comparison.get('n_files')}.",
        f"- Unchanged: {comparison.get('unchanged')}.",
        f"- Changed files: {comparison.get('changed_files')}.",
        f"- Git head before: {comparison.get('git_head_before')}.",
        f"- Git head after: {comparison.get('git_head_after')}.",
        "",
        "Dataset, vocabulary, split, and prototype hashes are in `integrity_before.json` and `results/preflight_audit.json`.",
        "",
        "## Test isolation",
        "",
        f"- Selection record says test was used for selection: {selection.get('test_used_for_selection')}.",
        f"- Validation-MRR epoch: {selection.get('validation_mrr_epoch')}.",
        f"- Validation-gap epoch: {selection.get('validation_cosine_gap_epoch')}.",
        "- `evaluate_e3.py` recomputes validation MRR from the saved checkpoint and stops if it disagrees with the selection record. The test arrays are materialized after that check.",
        "- The gate, loss weights, frequency edges, vocabulary, and epoch count were fixed in `config.json` before training.",
        "",
    ]
    if preflight.get("error"):
        lines.extend(["## Preflight error", "", "```", preflight["error"], "```", ""])
    (REPORT_DIR / "E3_integrity_audit.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    selection_path = OUT / "checkpoints" / "selection.json"
    require(selection_path.exists(), "selection.json is missing. Refusing to score test data before checkpoint selection.")
    require((OUT / "results" / "validation_metrics.json").exists(), "validation_metrics.json is missing.")
    result_path = OUT / "results" / "test_metrics.json"
    require(not result_path.exists(), f"{result_path} already exists. Refusing to run a second test evaluation. Delete it only if a documented recomputation is required.")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    require(selection.get("test_used_for_selection") is False, "selection record says test metrics were used.")
    config = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    bundle = load_verified_data()
    device = configure_runtime(config["seed"])
    require(device.type == "cuda", "evaluation requires CUDA so the forward matches training.")
    model = build_model(bundle, config, device)
    groups = parameter_groups(model)
    x_val, _ = materialize(bundle["parts"]["validation"][0])
    y_val = bundle["parts"]["validation"][1]
    timestamps = {"evaluation_process_start": utc_now(), "validation_recheck_start": utc_now()}
    for name, expected_key in (("validation_mrr", "validation_mrr"), ("validation_cosine_gap", "validation_cosine_gap")):
        checkpoint = torch.load(OUT / "checkpoints" / ("best_validation_mrr.pt" if name == "validation_mrr" else "best_validation_gap.pt"), map_location=device, weights_only=False)
        require(checkpoint.get("test_metrics_used") is False, f"{name} checkpoint was saved with test information.")
        model.load_state_dict(checkpoint["model"])
        logits, _embeddings, _weights = collect_outputs(model, x_val, device, config["eval_batch_size"])
        metrics = metrics_from_logits(y_val, logits, bundle["vocabulary"], config["temperature"])
        if name == "validation_mrr":
            delta = abs(metrics["mrr"] - selection["validation_mrr"])
            require(delta <= 1e-5, f"reloaded validation MRR {metrics['mrr']} != selection {selection['validation_mrr']} (delta {delta}).")
        else:
            delta = abs(metrics["cosine_gap"] - selection["validation_cosine_gap"])
            require(delta <= 1e-5, f"reloaded validation cosine gap {metrics['cosine_gap']} != selection {selection['validation_cosine_gap']} (delta {delta}).")
        require(int(checkpoint["epoch"]) == int(selection["validation_mrr_epoch" if name == "validation_mrr" else "validation_cosine_gap_epoch"]), "checkpoint epoch does not match selection.json.")
    timestamps["validation_recheck_end"] = utc_now()
    timestamps["test_evaluation_start"] = utc_now()
    x_test, _ = materialize(bundle["parts"]["test"][0])
    y_test = np.asarray(bundle["parts"]["test"][1], dtype=np.int64)
    subjects = np.asarray(bundle["subjects"]["test"])
    require(set(np.unique(subjects).tolist()) == {"YSL", "YTL"}, "test subjects are not YSL and YTL.")
    majority = majority_baseline(bundle["parts"]["train"][1], y_test, bundle["vocabulary"])
    uniform = uniform_ranking_baseline(629)
    published_majority = json.loads((ROOT / "experiments" / "E2_fixed_normalized_frequency" / "results" / "test_metrics.json").read_text(encoding="utf-8"))
    require(
        abs(majority["majority_top1"] - published_majority["baselines"]["majority"]["majority_top1"]) < 1e-12,
        "majority baseline does not match the published E2 value.",
    )

    checkpoints = {}
    participant = {}
    predictions = {}
    rankings = {}
    retrievals = {}
    gates = {}
    primary_plot = None
    for name, filename in (("validation_mrr", "best_validation_mrr.pt"), ("validation_cosine_gap", "best_validation_gap.pt")):
        checkpoint = torch.load(OUT / "checkpoints" / filename, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        logits, embeddings, weights = collect_outputs(model, x_test, device, config["eval_batch_size"])
        full = metrics_from_logits(y_test, logits, bundle["vocabulary"], config["temperature"])
        collapse = embedding_collapse(embeddings)
        public = public_metrics(full)
        variance = np.asarray(embeddings, dtype=np.float64).var(axis=0)
        public["embedding_collapse"] = collapse
        public["embedding_variance"] = {
            "mean_per_dimension": float(variance.mean()),
            "min_per_dimension": float(variance.min()),
            "max_per_dimension": float(variance.max()),
        }
        by_subject = {}
        for subject in ("YSL", "YTL"):
            subject_metrics = slice_metrics(y_test, logits, subjects, bundle["vocabulary"], config["temperature"], subject)
            mask = subjects == subject
            subject_public = public_metrics(subject_metrics)
            subject_public["embedding_collapse"] = embedding_collapse(embeddings[mask])
            subject_public["mean_region_weights"] = [float(value) for value in weights[mask].mean(axis=0)]
            subject_public["prediction_entropy_nats"] = subject_metrics["prediction_entropy_nats"]
            by_subject[subject] = subject_public
        order, ranks = ranks_from_logits(y_test, logits)
        predicted = order[:, 0]
        checkpoints[name] = {
            "epoch": int(checkpoint["epoch"]),
            "primary": name == "validation_mrr",
            "complete_test": public,
            "YSL": by_subject["YSL"],
            "YTL": by_subject["YTL"],
        }
        participant[name] = by_subject
        predictions[name] = prediction_distribution(full, embeddings)
        rankings[name] = ranking_consistency(logits, bundle["vocabulary"], bundle["counts"])
        retrievals[name] = trial_specific(y_test, logits, bundle["counts"])
        gates[name + "_test"] = gate_statistics(weights, y_test, predicted, bundle["counts"], subjects)
        per_class_csv(OUT / "results" / f"test_per_class_recall_{name}.csv", full["per_class_recall"])
        np.savez_compressed(
            OUT / "results" / f"region_weights_{name}_test.npz",
            weights=weights.astype(np.float32),
            y=y_test,
            subject=subjects.astype(str),
        )
        if name == "validation_mrr":
            primary_plot = {
                "weights": weights,
                "embeddings": embeddings,
                "ranks": ranks,
                "metrics": full,
                "predicted": predicted,
                "vocabulary": bundle["vocabulary"],
                "subjects": subjects,
                "ranking": rankings[name],
            }
        print(
            f"test {name} top1 {full['top1']:.4f} top5 {full['top5']:.4f} mrr {full['mrr']:.4f} "
            f"macro_f1 {full['macro_f1']:.6f} the {full['percentage_predicted_the']:.1f}% "
            f"unique {full['unique_predicted_classes']}",
            flush=True,
        )
    # Validation weights for the selected checkpoints. Selection itself already happened.
    for name, filename in (("validation_mrr", "best_validation_mrr.pt"), ("validation_cosine_gap", "best_validation_gap.pt")):
        checkpoint = torch.load(OUT / "checkpoints" / filename, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        _logits, _embeddings, weights = collect_outputs(model, x_val, device, config["eval_batch_size"])
        val_subjects = np.asarray(bundle["subjects"]["validation"])
        val_y = np.asarray(y_val)
        order, _ranks = ranks_from_logits(val_y, _logits)
        gates[name + "_validation"] = gate_statistics(weights, val_y, order[:, 0], bundle["counts"], val_subjects)
        np.savez_compressed(
            OUT / "results" / f"region_weights_{name}_validation.npz",
            weights=weights.astype(np.float32),
            y=val_y,
            subject=val_subjects.astype(str),
        )
    timestamps["test_evaluation_end"] = utc_now()
    payload = {
        "evaluated_after_validation_selection": True,
        "test_used_for_selection": False,
        "timestamps": timestamps,
        "parameter_groups": {key: groups[key] for key in ("regional_encoder", "projection", "gating", "total")},
        "baselines": {"majority": majority, "uniform_ranking": uniform},
        "checkpoints": checkpoints,
    }
    result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (OUT / "results" / "participant_metrics.json").write_text(json.dumps(participant, indent=2), encoding="utf-8")
    (OUT / "results" / "prediction_distribution.json").write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    (OUT / "results" / "ranking_consistency.json").write_text(json.dumps(rankings, indent=2), encoding="utf-8")
    (OUT / "results" / "trial_specific_retrieval.json").write_text(json.dumps(retrievals, indent=2), encoding="utf-8")
    (OUT / "results" / "adaptive_gate_statistics.json").write_text(json.dumps(gates, indent=2), encoding="utf-8")
    rows = comparison_rows(payload, {"majority": majority, "uniform": uniform})
    write_csv(OUT / "results" / "baseline_comparison.csv", rows)
    save_plots(primary_plot, OUT / "logs" / "training_history.csv")
    payload["adaptive_gate_statistics"] = gates
    payload["ranking_consistency"] = rankings
    payload["trial_specific_retrieval"] = retrievals
    write_result_reports(payload, rows)
    print("evaluation complete", flush=True)


if __name__ == "__main__":
    main()
