"""Train E2 and evaluate the held-out participants only after checkpoint selection.

Primary checkpoint: highest validation MRR on the full 629-word vocabulary.
The validation cosine-gap checkpoint is saved as a secondary diagnostic.
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))

from data_bundle import EXPECTED, configure_runtime, load_verified_data, reference_hashes  # noqa: E402
from metrics import (  # noqa: E402
    embedding_collapse,
    majority_baseline,
    metrics_from_logits,
    public_metrics,
    slice_metrics,
    uniform_ranking_baseline,
)
from model import FixedNormalizedFrequencyModel, collect_outputs  # noqa: E402
from models.data import materialize  # noqa: E402
from objective import augment, batch_loss, learning_rate  # noqa: E402

REPORT_DIR = ROOT / "reports" / "E2_fixed_normalized_frequency"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit("STOP: " + message)


def load_config() -> dict:
    config = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    expected = {
        "seed": 42,
        "epochs": 20,
        "batch_size": 256,
        "eval_batch_size": 512,
        "lr": 3e-4,
        "weight_decay": 0.01,
        "grad_clip": 1.0,
        "warmup_epochs": 2,
        "d_model": 128,
        "n_heads": 4,
        "n_layers": 3,
        "dropout": 0.15,
        "temperature": 0.1,
        "contrastive_weight": 1.0,
        "variance_weight": 0.1,
        "early_stopping": False,
        "primary_selection": "validation_mrr",
    }
    for key, value in expected.items():
        require(config.get(key) == value, f"config.json {key} is {config.get(key)!r}, expected {value!r}.")
    return config


def save_checkpoint(path: Path, state, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, **payload}, path)


def write_history(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_plots(rows: list[dict]) -> None:
    plot_dir = OUT / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        (plot_dir / "README.txt").write_text("matplotlib is not installed; plots were not written.\n", encoding="utf-8")
        return
    epochs = [row["epoch"] for row in rows]
    figure, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes[0, 0].plot(epochs, [row["train_loss"] for row in rows])
    axes[0, 0].set_title("Training loss")
    axes[0, 1].plot(epochs, [row["val_mrr"] for row in rows])
    axes[0, 1].set_title("Validation MRR")
    axes[1, 0].plot(epochs, [row["val_cosine_gap"] for row in rows])
    axes[1, 0].set_title("Validation cosine gap")
    axes[1, 1].plot(epochs, [row["val_percentage_predictions_most_frequent_class"] for row in rows])
    axes[1, 1].set_title("Validation predictions in the most frequent class (%)")
    for axis in axes.ravel():
        axis.set_xlabel("Epoch")
        axis.grid(True, linewidth=0.4)
    figure.tight_layout()
    figure.savefig(plot_dir / "training_curves.png", dpi=140)
    plt.close(figure)


def per_class_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_model(bundle: dict, config: dict, device: torch.device) -> FixedNormalizedFrequencyModel:
    model = FixedNormalizedFrequencyModel(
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


def summarise(metrics: dict, collapse: dict) -> dict:
    public = public_metrics(metrics)
    public["embedding_collapse"] = collapse
    return public


def main() -> None:
    config = load_config()
    primary = OUT / "checkpoints" / "best_validation_mrr.pt"
    require(not primary.exists(), f"{primary} already exists. Refusing to overwrite a completed E2 run.")
    validation = subprocess.run([sys.executable, str(OUT / "validate_pretrain.py")], check=False)
    require(validation.returncode == 0, "pre-training validation failed. Full training was not started.")
    pretrain = json.loads((OUT / "results" / "pretrain_validation.json").read_text(encoding="utf-8"))
    require(pretrain.get("passed") is True, "pre-training report is not marked passed.")
    require(pretrain.get("cuda_training_allowed") is True, "CUDA training was not allowed by the pre-training checks.")

    for directory in ("checkpoints", "logs", "results", "plots"):
        (OUT / directory).mkdir(parents=True, exist_ok=True)
    hashes_before = reference_hashes()
    bundle = load_verified_data()
    manifest = {
        "experiment": config["experiment"],
        "status": "training",
        "reference_run": config["reference_run"],
        "config": config,
        "platform": platform.platform(),
        "reference_hashes_before": hashes_before,
        "pretrain_validation_passed": True,
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    device = configure_runtime(config["seed"])
    require(device.type == "cuda", "training requires CUDA so the optimiser and autocast match the E1 reference runtime.")
    model = build_model(bundle, config, device)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    require(trainable == pretrain["model"]["e2_trainable"], f"trainable count changed from the validation count: {trainable}.")
    weight = torch.tensor(bundle["class_weight"], dtype=torch.float32, device=device)
    y_train = bundle["parts"]["train"][1]
    y_val = bundle["parts"]["validation"][1]
    x_train, scale = materialize(bundle["parts"]["train"][0])
    x_val, _ = materialize(bundle["parts"]["validation"][0])
    require(scale == 1.0, "materialize returned a shared scale.")
    require(tuple(x_train.shape) == (EXPECTED["rows"]["train"], 250, 105), f"train shape {tuple(x_train.shape)}.")
    require(tuple(x_val.shape) == (EXPECTED["rows"]["validation"], 250, 105), f"validation shape {tuple(x_val.shape)}.")
    loader = DataLoader(
        TensorDataset(x_train, torch.from_numpy(np.asarray(y_train, dtype=np.int64))),
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    fused = True
    groups = [{"params": model.parameters(), "lr": config["lr"], "weight_decay": config["weight_decay"], "lr_scale": 1.0}]
    try:
        optimizer = torch.optim.AdamW(groups, fused=fused)
    except TypeError:
        optimizer = torch.optim.AdamW(groups)
        fused = False
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    manifest["optimiser_fused"] = fused
    manifest["n_trainable"] = int(trainable)
    manifest["device"] = str(device)
    manifest["cuda_name"] = torch.cuda.get_device_name(0)
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    history = []
    best_mrr = -1.0
    best_gap = -1e9
    best_mrr_state = None
    best_gap_state = None
    best_mrr_epoch = None
    best_gap_epoch = None
    started = time.time()
    print(f"device {device} trainable {trainable} fused {fused}", flush=True)
    for epoch in range(config["epochs"]):
        lr = learning_rate(epoch, config["epochs"], config["warmup_epochs"], config["lr"])
        for group in optimizer.param_groups:
            group["lr"] = lr * group["lr_scale"]
        model.train()
        totals = np.zeros(4, dtype=np.float64)
        seen = 0
        for x, y in loader:
            x = augment(x.to(device, non_blocking=True))
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=True):
                logits, embedding = model(x)
            loss, loss_ce, loss_con, loss_var = batch_loss(
                logits,
                embedding,
                y,
                weight,
                config["temperature"],
                config["contrastive_weight"],
                config["variance_weight"],
            )
            require(bool(torch.isfinite(loss)), f"non-finite loss at epoch {epoch + 1}.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            n = int(y.shape[0])
            totals += n * np.array([float(loss), float(loss_ce), float(loss_con), float(loss_var)], dtype=np.float64)
            seen += n
        val_logits, val_embeddings = collect_outputs(model, x_val, device, config["eval_batch_size"])
        val_metrics = metrics_from_logits(y_val, val_logits, bundle["vocabulary"], config["temperature"])
        val_collapse = embedding_collapse(val_embeddings)
        row = {
            "epoch": epoch + 1,
            "lr": lr,
            "train_loss": totals[0] / seen,
            "train_ce": totals[1] / seen,
            "train_contrastive": totals[2] / seen,
            "train_variance": totals[3] / seen,
            "val_top1": val_metrics["top1"],
            "val_top5": val_metrics["top5"],
            "val_mrr": val_metrics["mrr"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "val_cosine_gap": val_metrics["cosine_gap"],
            "val_cosine_true": val_metrics["mean_cosine_true_word"],
            "val_cosine_rolled": val_metrics["mean_cosine_rolled_word"],
            "val_unique_predicted_classes": val_metrics["unique_predicted_classes"],
            "val_most_frequent_predicted_word": val_metrics["most_frequent_predicted_word"],
            "val_percentage_predictions_most_frequent_class": val_metrics["percentage_predictions_most_frequent_class"],
            "val_percentage_predicted_the": val_metrics["percentage_predicted_the"],
            "val_prediction_entropy_nats": val_metrics["prediction_entropy_nats"],
            "val_classes_with_nonzero_recall": val_metrics["classes_with_nonzero_recall"],
            "val_mean_pairwise_cosine": val_collapse["mean_pairwise_cosine"],
            "val_mean_embedding_direction_norm": val_collapse["mean_embedding_direction_norm"],
        }
        mrr_chosen = row["val_mrr"] > best_mrr
        gap_chosen = row["val_cosine_gap"] > best_gap
        if mrr_chosen:
            best_mrr = row["val_mrr"]
            best_mrr_epoch = row["epoch"]
            best_mrr_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if gap_chosen:
            best_gap = row["val_cosine_gap"]
            best_gap_epoch = row["epoch"]
            best_gap_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        row["selected_best_mrr"] = int(mrr_chosen)
        row["selected_best_gap"] = int(gap_chosen)
        history.append(row)
        write_history(OUT / "logs" / "training_history.csv", history)
        print(
            f"epoch {row['epoch']:02d} loss {row['train_loss']:.3f} mrr {row['val_mrr']:.4f} "
            f"gap {row['val_cosine_gap']:+.5f} top1 {row['val_top1']:.4f} "
            f"top {row['val_most_frequent_predicted_word']} {row['val_percentage_predictions_most_frequent_class']:.1f}% "
            f"{'MRR' if mrr_chosen else ''} {'GAP' if gap_chosen else ''}",
            flush=True,
        )
    require(best_mrr_state is not None and best_gap_state is not None, "a checkpoint was not selected.")
    common = {
        "experiment": config["experiment"],
        "vocabulary": bundle["vocabulary"],
        "temperature": config["temperature"],
        "config": config,
        "tie_break": "earliest epoch on exact equality",
    }
    save_checkpoint(primary, best_mrr_state, {**common, "selection": "validation_mrr", "epoch": best_mrr_epoch, "validation_mrr": best_mrr})
    save_checkpoint(
        OUT / "checkpoints" / "best_validation_gap.pt",
        best_gap_state,
        {**common, "selection": "validation_cosine_gap", "epoch": best_gap_epoch, "validation_cosine_gap": best_gap},
    )
    save_checkpoint(
        OUT / "checkpoints" / "final_epoch_model.pt",
        {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
        {**common, "selection": "final_epoch", "epoch": config["epochs"]},
    )
    torch.save({"optimizer": optimizer.state_dict(), "epoch": config["epochs"], "note": "final epoch, not the MRR-selected epoch"}, OUT / "checkpoints" / "final_epoch_optimizer.pt")

    recomputed = {}
    for name, state, epoch in (
        ("validation_mrr", best_mrr_state, best_mrr_epoch),
        ("validation_cosine_gap", best_gap_state, best_gap_epoch),
    ):
        model.load_state_dict(state)
        logits, embeddings = collect_outputs(model, x_val, device, config["eval_batch_size"])
        metrics = metrics_from_logits(y_val, logits, bundle["vocabulary"], config["temperature"])
        logged = next(row for row in history if row["epoch"] == epoch)
        for key, logged_key in (("mrr", "val_mrr"), ("cosine_gap", "val_cosine_gap"), ("top1", "val_top1")):
            require(abs(metrics[key] - logged[logged_key]) <= 1e-5, f"reloaded {name} {key} {metrics[key]} != logged {logged[logged_key]}.")
        recomputed[name] = {"metrics": metrics, "collapse": embedding_collapse(embeddings)}
    validation_payload = {
        "test_used": False,
        "primary_selection": "validation_mrr",
        "best_validation_mrr": {"epoch": best_mrr_epoch, **summarise(recomputed["validation_mrr"]["metrics"], recomputed["validation_mrr"]["collapse"])},
        "best_validation_cosine_gap": {
            "epoch": best_gap_epoch,
            **summarise(recomputed["validation_cosine_gap"]["metrics"], recomputed["validation_cosine_gap"]["collapse"]),
        },
        "history": history,
    }
    (OUT / "results" / "validation_metrics.json").write_text(json.dumps(validation_payload, indent=2), encoding="utf-8")
    print(f"validation checkpoints mrr epoch {best_mrr_epoch} gap epoch {best_gap_epoch}", flush=True)

    del loader
    del x_train
    x_test, _ = materialize(bundle["parts"]["test"][0])
    y_test = bundle["parts"]["test"][1]
    test_subjects = bundle["subjects"]["test"]
    require(set(np.unique(test_subjects).tolist()) == {"YSL", "YTL"}, "test subjects are not YSL and YTL.")
    reference = json.loads((ROOT / "results" / "E1_broadband_20261207_110759.json").read_text(encoding="utf-8"))
    comparison_path = ROOT / "experiments" / "E1_checkpoint_selection_comparison" / "test_comparison.json"
    comparison = json.loads(comparison_path.read_text(encoding="utf-8")) if comparison_path.exists() else None
    baselines = {
        "majority": majority_baseline(y_train, y_test, bundle["vocabulary"]),
        "uniform_ranking": uniform_ranking_baseline(629),
        "e1_reference_gap_selected": {
            "source": "results/E1_broadband_20261207_110759.json",
            "checkpoint_metric": reference.get("checkpoint_metric"),
            "test_classification": reference.get("test_classification"),
            "test_semantic_retrieval": reference.get("test_semantic_retrieval"),
            "baselines": reference.get("baselines"),
            "subject_wise_test": reference.get("subject_wise_test"),
        },
        "e1_mrr_selected_comparison": None if comparison is None else comparison.get("checkpoints", {}).get("best_mrr"),
    }
    test_payload = {"evaluated_after_validation_selection": True, "baselines": baselines, "checkpoints": {}}
    diagnostics = {"validation": {}, "test": {}}
    for name, state, epoch in (
        ("validation_mrr", best_mrr_state, best_mrr_epoch),
        ("validation_cosine_gap", best_gap_state, best_gap_epoch),
    ):
        model.load_state_dict(state)
        logits, embeddings = collect_outputs(model, x_test, device, config["eval_batch_size"])
        full = metrics_from_logits(y_test, logits, bundle["vocabulary"], config["temperature"])
        collapse = embedding_collapse(embeddings)
        by_subject = {}
        for subject in ("YSL", "YTL"):
            subject_metrics = slice_metrics(y_test, logits, test_subjects, bundle["vocabulary"], config["temperature"], subject)
            mask = np.asarray(test_subjects) == subject
            subject_metrics["embedding_collapse"] = embedding_collapse(embeddings[mask])
            by_subject[subject] = subject_metrics
        test_payload["checkpoints"][name] = {
            "epoch": epoch,
            "primary": name == "validation_mrr",
            "complete_test": summarise(full, collapse),
            "YSL": public_metrics(by_subject["YSL"]),
            "YTL": public_metrics(by_subject["YTL"]),
        }
        per_class_csv(OUT / "results" / f"test_per_class_recall_{name}.csv", full["per_class_recall"])
        diagnostics["validation"][name] = {
            "epoch": epoch,
            "words_with_nonzero_recall": recomputed[name]["metrics"]["words_with_nonzero_recall"],
            "confusion_most_frequent_predictions": recomputed[name]["metrics"]["confusion_most_frequent_predictions"],
        }
        diagnostics["test"][name] = {
            "words_with_nonzero_recall": full["words_with_nonzero_recall"],
            "confusion_most_frequent_predictions": full["confusion_most_frequent_predictions"],
            "per_class_recall_nonzero_or_predicted": [
                row for row in full["per_class_recall"] if row["support"] or row["predicted_count"] or row["recall"]
            ],
        }
        print(
            f"test {name} top1 {full['top1']:.4f} top5 {full['top5']:.4f} mrr {full['mrr']:.4f} "
            f"macro_f1 {full['macro_f1']:.6f} most {full['most_frequent_predicted_word']} "
            f"{full['percentage_predictions_most_frequent_class']:.1f}%",
            flush=True,
        )
    test_payload["seconds"] = time.time() - started
    (OUT / "results" / "test_metrics.json").write_text(json.dumps(test_payload, indent=2), encoding="utf-8")
    (OUT / "results" / "prediction_diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    save_plots(history)
    hashes_after = reference_hashes()
    manifest["status"] = "completed"
    manifest["seconds"] = test_payload["seconds"]
    manifest["selected_epochs"] = {"validation_mrr": best_mrr_epoch, "validation_cosine_gap": best_gap_epoch}
    manifest["reference_hashes_after"] = hashes_after
    manifest["reference_files_unchanged"] = hashes_before == hashes_after
    manifest["test_used_for_selection"] = False
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    require(hashes_before == hashes_after, "a reference file changed during the run: " + ", ".join(
        key for key in hashes_before if hashes_before[key] != hashes_after.get(key)
    ))
    print("reference files unchanged", flush=True)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
