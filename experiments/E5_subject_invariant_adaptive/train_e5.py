"""Train E5 with a training-subject adversary; test only after selection."""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
E2_DIR = OUT.parent / "E2_fixed_normalized_frequency"
E3_DIR = OUT.parent / "E3_adaptive_normalized_frequency"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(E2_DIR))
sys.path.insert(0, str(E3_DIR))

from data_bundle import EXPECTED, configure_runtime, load_verified_data, reference_hashes  # noqa: E402
from metrics import (  # noqa: E402
    embedding_collapse,
    majority_baseline,
    metrics_from_logits,
    public_metrics,
    slice_metrics,
    uniform_ranking_baseline,
)
from models.data import materialize  # noqa: E402
from objective import augment, batch_loss, learning_rate  # noqa: E402
from model_e5 import SubjectInvariantAdaptiveModel  # noqa: E402


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit("STOP: " + message)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_history(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_model(bundle: dict, config: dict, n_subjects: int, device):
    model = SubjectInvariantAdaptiveModel(
        n_channels=105,
        n_times=250,
        n_classes=len(bundle["vocabulary"]),
        prototypes=torch.from_numpy(bundle["prototypes"]),
        n_train_subjects=n_subjects,
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        n_layers=config["n_layers"],
        dropout=config["dropout"],
        temperature=config["temperature"],
        subject_hidden=config["subject_classifier_hidden"],
    )
    return model.to(device)


@torch.no_grad()
def collect_outputs(model, x, device, batch_size: int):
    model.eval()
    logit_chunks, embedding_chunks, weight_chunks = [], [], []
    for start in range(0, x.shape[0], batch_size):
        batch = x[start : start + batch_size].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits, embeddings, _, weights = model(batch, reversal_strength=0.0)
        logit_chunks.append(logits.float().cpu())
        embedding_chunks.append(embeddings.float().cpu())
        weight_chunks.append(weights.float().cpu())
    return torch.cat(logit_chunks).numpy(), torch.cat(embedding_chunks).numpy(), torch.cat(weight_chunks).numpy()


def main() -> None:
    config = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    primary = OUT / "checkpoints" / "best_validation_mrr.pt"
    require(not primary.exists(), f"{primary} already exists; refusing to overwrite a completed run.")
    for directory in ("checkpoints", "logs", "results"):
        (OUT / directory).mkdir(parents=True, exist_ok=True)

    hashes_before = reference_hashes()
    bundle = load_verified_data()
    train_subject_names = [str(item) for item in sorted(np.unique(bundle["subjects"]["train"]).tolist())]
    require(len(train_subject_names) == 14, f"expected 14 train subjects, found {train_subject_names}.")
    require(
        set(train_subject_names).isdisjoint(set(bundle["subjects"]["validation"]))
        and set(train_subject_names).isdisjoint(set(bundle["subjects"]["test"])),
        "validation or test subject entered the adversarial training set.",
    )
    subject_to_index = {name: index for index, name in enumerate(train_subject_names)}
    subject_ids = np.asarray([subject_to_index[str(item)] for item in bundle["subjects"]["train"]], dtype=np.int64)
    subject_counts = np.bincount(subject_ids, minlength=len(train_subject_names)).astype(np.float64)
    subject_weights = len(train_subject_names) / np.maximum(subject_counts, 1.0)

    device = configure_runtime(config["seed"])
    require(device.type == "cuda", "CUDA is required to match the E1/E2/E3 reference runtime.")
    manifest = {
        "experiment": config["experiment"],
        "status": "training",
        "config": config,
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0),
        "train_subjects": train_subject_names,
        "subject_to_index": subject_to_index,
        "subject_counts": {name: int(subject_counts[index]) for name, index in subject_to_index.items()},
        "reference_hashes_before": hashes_before,
        "test_used_for_selection": False,
        "validation_test_subject_labels_used_for_adversary": False,
    }
    write_json(OUT / "run_manifest.json", manifest)

    y_train = np.asarray(bundle["parts"]["train"][1], dtype=np.int64)
    y_val = np.asarray(bundle["parts"]["validation"][1], dtype=np.int64)
    x_train, train_scale = materialize(bundle["parts"]["train"][0])
    x_val, val_scale = materialize(bundle["parts"]["validation"][0])
    require(train_scale == val_scale == 1.0, "materialize returned a shared scale.")
    require(tuple(x_train.shape) == (EXPECTED["rows"]["train"], 250, 105), "unexpected training shape.")
    require(tuple(x_val.shape) == (EXPECTED["rows"]["validation"], 250, 105), "unexpected validation shape.")

    model = build_model(bundle, config, len(train_subject_names), device)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    dataset = TensorDataset(
        x_train,
        torch.from_numpy(y_train),
        torch.from_numpy(subject_ids),
    )
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    groups = [{"params": model.parameters(), "lr": config["lr"], "weight_decay": config["weight_decay"]}]
    try:
        optimizer = torch.optim.AdamW(groups, fused=True)
        fused = True
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(groups)
        fused = False
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    class_weight = torch.tensor(bundle["class_weight"], dtype=torch.float32, device=device)
    subject_weight_tensor = torch.tensor(subject_weights, dtype=torch.float32, device=device)
    best_mrr, best_epoch, best_state = -1.0, None, None
    history = []
    started = time.time()
    for epoch in range(config["epochs"]):
        lr = learning_rate(epoch, config["epochs"], config["warmup_epochs"], config["lr"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        totals = np.zeros(6, dtype=np.float64)
        seen = 0
        domain_correct = 0
        for x, y, subject_y in loader:
            x = augment(x.to(device, non_blocking=True))
            y = y.to(device, non_blocking=True)
            subject_y = subject_y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=True):
                logits, embedding, subject_logits, _ = model(
                    x, reversal_strength=1.0
                )
            word_loss, loss_ce, loss_con, loss_var = batch_loss(
                logits, embedding, y, class_weight, config["temperature"],
                config["contrastive_weight"], config["variance_weight"],
            )
            subject_loss = F.cross_entropy(subject_logits.float(), subject_y, weight=subject_weight_tensor)
            loss = word_loss + config["subject_adversarial_weight"] * subject_loss
            require(bool(torch.isfinite(loss)), f"non-finite loss at epoch {epoch + 1}.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            n = int(y.shape[0])
            totals += n * np.array([
                float(loss.detach()), float(loss_ce.detach()), float(loss_con.detach()),
                float(loss_var.detach()), float(subject_loss.detach()),
                float(word_loss.detach()),
            ], dtype=np.float64)
            seen += n
            domain_correct += int((subject_logits.argmax(dim=1) == subject_y).sum().item())

        logits_val, embeddings_val, weights_val = collect_outputs(
            model, x_val, device, config["eval_batch_size"]
        )
        val_metrics = metrics_from_logits(y_val, logits_val, bundle["vocabulary"], config["temperature"])
        collapse = embedding_collapse(embeddings_val)
        row = {
            "epoch": epoch + 1,
            "lr": lr,
            "train_total_loss": totals[0] / seen,
            "train_ce": totals[1] / seen,
            "train_contrastive": totals[2] / seen,
            "train_variance": totals[3] / seen,
            "train_subject_loss": totals[4] / seen,
            "train_word_loss": totals[5] / seen,
            "train_subject_accuracy": domain_correct / seen,
            "val_top1": val_metrics["top1"],
            "val_top5": val_metrics["top5"],
            "val_mrr": val_metrics["mrr"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_cosine_gap": val_metrics["cosine_gap"],
            "val_unique_predicted_classes": val_metrics["unique_predicted_classes"],
            "val_percentage_predicted_the": val_metrics["percentage_predicted_the"],
            "val_mean_pairwise_cosine": collapse["mean_pairwise_cosine"],
            "mean_region_weights": weights_val.mean(axis=0).tolist(),
        }
        if row["val_mrr"] > best_mrr:
            best_mrr, best_epoch = row["val_mrr"], row["epoch"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        history.append(row)
        write_history(OUT / "logs" / "training_history.csv", history)
        print(
            f"epoch {epoch + 1:02d} loss {row['train_total_loss']:.3f} "
            f"subj_loss {row['train_subject_loss']:.3f} subj_acc {row['train_subject_accuracy']:.3f} "
            f"val_mrr {row['val_mrr']:.4f} top1 {row['val_top1']:.4f} "
            f"unique {row['val_unique_predicted_classes']}",
            flush=True,
        )

    require(best_state is not None, "E5 did not select a validation checkpoint.")
    torch.save({
        "model": best_state,
        "experiment": config["experiment"],
        "selection": "validation_mrr",
        "epoch": best_epoch,
        "validation_mrr": best_mrr,
        "config": config,
        "vocabulary": bundle["vocabulary"],
        "train_subjects": train_subject_names,
    }, primary)
    model.load_state_dict(best_state)
    val_logits, val_embeddings, val_weights = collect_outputs(
        model, x_val, device, config["eval_batch_size"]
    )
    val_metrics = metrics_from_logits(y_val, val_logits, bundle["vocabulary"], config["temperature"])
    require(abs(val_metrics["mrr"] - best_mrr) < 1e-6, "reloaded validation MRR mismatch.")
    write_json(OUT / "results" / "validation_metrics.json", {
        "test_used": False,
        "selected_epoch": best_epoch,
        "selection": "highest validation MRR; earliest epoch wins ties",
        "metrics": {**public_metrics(val_metrics), "embedding_collapse": embedding_collapse(val_embeddings)},
        "mean_region_weights": val_weights.mean(axis=0).tolist(),
        "training_history": history,
    })

    # Held-out test data is first materialized after selection and reload check.
    del loader, dataset, x_train
    x_test, test_scale = materialize(bundle["parts"]["test"][0])
    require(test_scale == 1.0, "test materialization returned a shared scale.")
    y_test = np.asarray(bundle["parts"]["test"][1], dtype=np.int64)
    test_subjects = np.asarray(bundle["subjects"]["test"])
    logits, embeddings, weights = collect_outputs(model, x_test, device, config["eval_batch_size"])
    full = metrics_from_logits(y_test, logits, bundle["vocabulary"], config["temperature"])
    test_result = {
        "evaluated_after_validation_selection": True,
        "selected_epoch": best_epoch,
        "majority_baseline": majority_baseline(y_train, y_test, bundle["vocabulary"]),
        "uniform_ranking_baseline": uniform_ranking_baseline(len(bundle["vocabulary"])),
        "complete_test": {**public_metrics(full), "embedding_collapse": embedding_collapse(embeddings)},
        "mean_region_weights": weights.mean(axis=0).tolist(),
        "participants": {},
        "E3_adaptive_without_subject_loss": json.loads(
            (E3_DIR / "results" / "test_metrics.json").read_text(encoding="utf-8")
        )["checkpoints"]["validation_mrr"]["complete_test"],
    }
    for subject in ("YSL", "YTL"):
        mask = test_subjects == subject
        subject_metrics = slice_metrics(y_test, logits, test_subjects, bundle["vocabulary"], config["temperature"], subject)
        test_result["participants"][subject] = public_metrics(subject_metrics)
        test_result["participants"][subject]["embedding_collapse"] = embedding_collapse(embeddings[mask])
    write_json(OUT / "results" / "test_metrics.json", test_result)

    hashes_after = reference_hashes()
    manifest.update({
        "status": "completed",
        "seconds": time.time() - started,
        "selected_epoch": best_epoch,
        "selected_validation_mrr": best_mrr,
        "trainable_parameters": trainable,
        "optimizer_fused": fused,
        "reference_hashes_after": hashes_after,
        "reference_files_unchanged": hashes_before == hashes_after,
        "test_used_for_selection": False,
    })
    write_json(OUT / "run_manifest.json", manifest)
    require(hashes_before == hashes_after, "a reference file changed during training.")
    print(
        f"TEST top1 {full['top1']:.4f} top5 {full['top5']:.4f} mrr {full['mrr']:.4f} "
        f"the {full['percentage_predicted_the']:.1f}% unique {full['unique_predicted_classes']}",
        flush=True,
    )
    print("E5 completed; reference files unchanged.", flush=True)


if __name__ == "__main__":
    main()
