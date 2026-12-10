"""Train E3 and select checkpoints from validation scores only.

Primary checkpoint: highest validation MRR on the full 629-word vocabulary.
The validation cosine-gap checkpoint is saved as a secondary diagnostic.
Test participants are scored by evaluate_e3.py after both checkpoints exist.
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
E2_DIR = OUT.parent / "E2_fixed_normalized_frequency"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(E2_DIR))
sys.path.insert(0, str(OUT))

from audit_e3 import INTEGRITY_FILES, integrity_record  # noqa: E402
from data_bundle import EXPECTED, configure_runtime, load_verified_data  # noqa: E402
from metrics import embedding_collapse, metrics_from_logits, public_metrics  # noqa: E402
from model_e3 import AdaptiveNormalizedFrequencyModel, parameter_groups  # noqa: E402
from models.data import materialize  # noqa: E402
from objective import augment, batch_loss, learning_rate  # noqa: E402


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit("STOP: " + message)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
    require(config["gate"]["type"] == "trial_wise_softmax", "the gate specification changed.")
    require(config["gate"]["global_scalar_weights"] is False, "the gate was replaced by global scalars.")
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


def append_log(message: str) -> None:
    path = OUT / "logs" / "training.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")
    print(message, flush=True)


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


@torch.no_grad()
def validation_pass(model, x, y, class_weight, device, config):
    """Score the validation split. Dropout is off. Augmentation is not applied."""
    model.eval()
    logit_chunks = []
    embedding_chunks = []
    weight_chunks = []
    totals = np.zeros(4, dtype=np.float64)
    seen = 0
    y_array = np.asarray(y, dtype=np.int64)
    for start in range(0, x.shape[0], config["eval_batch_size"]):
        stop = min(x.shape[0], start + config["eval_batch_size"])
        batch = x[start:stop].to(device, non_blocking=True)
        target = torch.from_numpy(y_array[start:stop]).to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits, embedding, weights = model(batch, return_weights=True)
        loss, loss_ce, loss_con, loss_var = batch_loss(
            logits,
            embedding,
            target,
            class_weight,
            config["temperature"],
            config["contrastive_weight"],
            config["variance_weight"],
        )
        require(bool(torch.isfinite(loss)), "validation loss is not finite.")
        n = int(target.shape[0])
        totals += n * np.array([float(loss), float(loss_ce), float(loss_con), float(loss_var)], dtype=np.float64)
        seen += n
        logit_chunks.append(logits.float().cpu())
        embedding_chunks.append(embedding.float().cpu())
        weight_chunks.append(weights.float().cpu())
    return (
        torch.cat(logit_chunks).numpy(),
        torch.cat(embedding_chunks).numpy(),
        torch.cat(weight_chunks).numpy(),
        totals / seen,
    )


def main() -> None:
    config = load_config()
    primary = OUT / "checkpoints" / "best_validation_mrr.pt"
    require(not primary.exists(), f"{primary} already exists. Refusing to overwrite a completed E3 run.")
    for directory in ("checkpoints", "logs", "results", "diagnostics"):
        (OUT / directory).mkdir(parents=True, exist_ok=True)
    validation = subprocess.run([sys.executable, str(OUT / "audit_e3.py")], check=False)
    require(validation.returncode == 0, "preflight audit failed. Full training was not started.")
    preflight = json.loads((OUT / "results" / "preflight_audit.json").read_text(encoding="utf-8"))
    require(preflight.get("passed") is True, "preflight report is not marked passed.")
    require(preflight.get("cuda_training_allowed") is True, "CUDA training was not allowed by the preflight checks.")
    require(preflight.get("test_scored") is False, "preflight scored the test set.")

    bundle = load_verified_data()
    timestamps = {"preflight_passed": utc_now()}
    manifest = {
        "experiment": config["experiment"],
        "status": "training",
        "reference_run": config["reference_run"],
        "config": config,
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "preflight_passed": True,
        "test_used_for_selection": False,
        "timestamps": timestamps,
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    device = configure_runtime(config["seed"])
    require(device.type == "cuda", "training requires CUDA so the optimiser and autocast match the reference runtime.")
    model = build_model(bundle, config, device)
    groups = parameter_groups(model)
    require(groups["total"] == preflight["model"]["e3_trainable"], f"trainable count changed from the preflight count: {groups['total']}.")
    class_weight = torch.tensor(bundle["class_weight"], dtype=torch.float32, device=device)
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
    optimiser_groups = [{"params": model.parameters(), "lr": config["lr"], "weight_decay": config["weight_decay"], "lr_scale": 1.0}]
    try:
        optimizer = torch.optim.AdamW(optimiser_groups, fused=fused)
    except TypeError:
        optimizer = torch.optim.AdamW(optimiser_groups)
        fused = False
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    manifest["optimiser_fused"] = fused
    manifest["parameter_groups"] = {key: groups[key] for key in ("regional_encoder", "projection", "gating", "total")}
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
    timestamps["training_start"] = utc_now()
    append_log(f"device {device} trainable {groups['total']} gate {groups['gating']} fused {fused}")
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
                class_weight,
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
        val_logits, val_embeddings, val_weights, val_losses = validation_pass(
            model, x_val, y_val, class_weight, device, config
        )
        val_metrics = metrics_from_logits(y_val, val_logits, bundle["vocabulary"], config["temperature"])
        val_collapse = embedding_collapse(val_embeddings)
        weight_mean = val_weights.mean(axis=0)
        entropy = -(val_weights * np.log(np.clip(val_weights, 1e-12, 1.0))).sum(axis=1).mean()
        row = {
            "epoch": epoch + 1,
            "lr": lr,
            "train_loss": float(totals[0] / seen),
            "train_ce": float(totals[1] / seen),
            "train_contrastive": float(totals[2] / seen),
            "train_variance": float(totals[3] / seen),
            "val_loss": float(val_losses[0]),
            "val_ce": float(val_losses[1]),
            "val_contrastive": float(val_losses[2]),
            "val_variance": float(val_losses[3]),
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
            "val_mean_region_weight_r0": float(weight_mean[0]),
            "val_mean_region_weight_r1": float(weight_mean[1]),
            "val_mean_region_weight_r2": float(weight_mean[2]),
            "val_mean_region_weight_r3": float(weight_mean[3]),
            "val_mean_gate_entropy_nats": float(entropy),
        }
        # Selection uses validation MRR and validation cosine gap only.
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
        append_log(
            f"epoch {row['epoch']:02d} loss {row['train_loss']:.3f} val_loss {row['val_loss']:.3f} "
            f"mrr {row['val_mrr']:.4f} gap {row['val_cosine_gap']:+.5f} top1 {row['val_top1']:.4f} "
            f"the {row['val_percentage_predicted_the']:.1f}% unique {row['val_unique_predicted_classes']} "
            f"w {weight_mean[0]:.3f} {weight_mean[1]:.3f} {weight_mean[2]:.3f} {weight_mean[3]:.3f} "
            f"{'MRR' if mrr_chosen else ''} {'GAP' if gap_chosen else ''}"
        )
    require(best_mrr_state is not None and best_gap_state is not None, "a checkpoint was not selected.")
    timestamps["training_end"] = utc_now()
    common = {
        "experiment": config["experiment"],
        "vocabulary": bundle["vocabulary"],
        "temperature": config["temperature"],
        "config": config,
        "tie_break": "earliest epoch on exact equality; a later epoch replaces a checkpoint only when its validation score is strictly larger",
        "test_metrics_used": False,
    }
    save_checkpoint(
        primary,
        best_mrr_state,
        {**common, "selection": "validation_mrr", "epoch": best_mrr_epoch, "validation_mrr": best_mrr},
    )
    save_checkpoint(
        OUT / "checkpoints" / "best_validation_gap.pt",
        best_gap_state,
        {**common, "selection": "validation_cosine_gap", "epoch": best_gap_epoch, "validation_cosine_gap": best_gap},
    )
    timestamps["checkpoints_saved"] = utc_now()

    recomputed = {}
    for name, state, epoch in (
        ("validation_mrr", best_mrr_state, best_mrr_epoch),
        ("validation_cosine_gap", best_gap_state, best_gap_epoch),
    ):
        model.load_state_dict(state)
        logits, embeddings, weights, losses = validation_pass(model, x_val, y_val, class_weight, device, config)
        metrics = metrics_from_logits(y_val, logits, bundle["vocabulary"], config["temperature"])
        logged = next(row for row in history if row["epoch"] == epoch)
        for key, logged_key in (("mrr", "val_mrr"), ("cosine_gap", "val_cosine_gap"), ("top1", "val_top1")):
            require(
                abs(metrics[key] - logged[logged_key]) <= 1e-5,
                f"reloaded {name} {key} {metrics[key]} != logged {logged[logged_key]}.",
            )
        public = public_metrics(metrics)
        public["embedding_collapse"] = embedding_collapse(embeddings)
        public["validation_loss"] = {
            "total": float(losses[0]),
            "cross_entropy": float(losses[1]),
            "contrastive": float(losses[2]),
            "variance": float(losses[3]),
            "note": "Eval mode, dropout disabled, no augmentation. Not used for checkpoint selection.",
        }
        public["mean_region_weights"] = [float(value) for value in weights.mean(axis=0)]
        recomputed[name] = {"metrics": metrics, "public": public}
    validation_payload = {
        "test_used": False,
        "primary_selection": "validation_mrr",
        "selection_rule": "strict improvement; earliest epoch wins ties",
        "best_validation_mrr": {"epoch": best_mrr_epoch, **recomputed["validation_mrr"]["public"]},
        "best_validation_cosine_gap": {"epoch": best_gap_epoch, **recomputed["validation_cosine_gap"]["public"]},
        "history": history,
    }
    (OUT / "results" / "validation_metrics.json").write_text(json.dumps(validation_payload, indent=2), encoding="utf-8")
    selection = {
        "primary_criterion": "validation_mrr",
        "secondary_criterion": "validation_cosine_gap",
        "validation_mrr_epoch": best_mrr_epoch,
        "validation_mrr": best_mrr,
        "validation_cosine_gap_epoch": best_gap_epoch,
        "validation_cosine_gap": best_gap,
        "test_used_for_selection": False,
        "timestamps": timestamps,
        "parameter_groups": manifest["parameter_groups"],
    }
    (OUT / "checkpoints" / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    append_log(f"validation checkpoints mrr epoch {best_mrr_epoch} gap epoch {best_gap_epoch}")
    append_log("checkpoint selection complete; test evaluation has not started")

    # Drop training tensors before the evaluation process loads the test split.
    del loader, x_train, x_val, model, optimizer, scaler
    torch.cuda.empty_cache()
    evaluation = subprocess.run([sys.executable, str(OUT / "evaluate_e3.py")], check=False)
    require(evaluation.returncode == 0, "test evaluation failed after checkpoint selection. Checkpoints were kept.")

    after = integrity_record("after_training")
    (OUT / "integrity_after.json").write_text(json.dumps(after, indent=2), encoding="utf-8")
    before = json.loads((OUT / "integrity_before.json").read_text(encoding="utf-8"))
    changed = [key for key in INTEGRITY_FILES if before["hashes"].get(key) != after["hashes"].get(key)]
    comparison = {
        "before_timestamp_utc": before["timestamp_utc"],
        "after_timestamp_utc": after["timestamp_utc"],
        "n_files": len(INTEGRITY_FILES),
        "unchanged": not changed,
        "changed_files": changed,
        "git_head_before": before.get("git_head"),
        "git_head_after": after.get("git_head"),
    }
    (OUT / "integrity_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    from evaluate_e3 import write_integrity_report
    write_integrity_report()
    manifest["status"] = "completed" if not changed else "completed_with_reference_changes"
    manifest["seconds"] = time.time() - started
    manifest["selected_epochs"] = {"validation_mrr": best_mrr_epoch, "validation_cosine_gap": best_gap_epoch}
    manifest["reference_files_unchanged"] = not changed
    manifest["timestamps"] = timestamps
    manifest["test_used_for_selection"] = False
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    require(not changed, "a reference file changed during the run: " + ", ".join(changed))
    append_log(f"reference files unchanged; elapsed {manifest['seconds']:.1f}s")


if __name__ == "__main__":
    main()
