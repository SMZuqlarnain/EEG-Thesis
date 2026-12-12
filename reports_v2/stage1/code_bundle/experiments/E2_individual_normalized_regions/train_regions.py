"""Train and evaluate four matched single-region word-retrieval models.

The test split is materialized only after all four checkpoints have been
selected on validation MRR. Regions are normalized-frequency intervals, not
physiological bands.
"""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
E2_DIR = OUT.parent / "E2_fixed_normalized_frequency"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(E2_DIR))

from data_bundle import EXPECTED, configure_runtime, load_verified_data, reference_hashes  # noqa: E402
from metrics import (  # noqa: E402
    embedding_collapse,
    majority_baseline,
    metrics_from_logits,
    public_metrics,
    slice_metrics,
    uniform_ranking_baseline,
)
from model import SharedBroadbandEncoder  # noqa: E402
from models.data import materialize  # noqa: E402
from objective import augment, batch_loss, learning_rate  # noqa: E402
from preprocessing import N_REGIONS, N_TIMES, decompose_regions, partition_records, region_mask_tensor  # noqa: E402


class SingleRegionModel(nn.Module):
    def __init__(self, prototypes: np.ndarray, region_index: int, config: dict):
        super().__init__()
        if not 0 <= region_index < N_REGIONS:
            raise ValueError(f"Invalid region index {region_index}.")
        self.region_index = region_index
        self.temperature = float(config["temperature"])
        self.encoder = SharedBroadbandEncoder(
            n_channels=105,
            n_times=N_TIMES,
            d_model=config["d_model"],
            n_heads=config["n_heads"],
            n_layers=config["n_layers"],
            dropout=config["dropout"],
            embedding_dim=int(prototypes.shape[1]),
        )
        self.register_buffer("prototypes", torch.from_numpy(prototypes.astype(np.float32)))
        self.register_buffer("window", torch.ones(N_TIMES, dtype=torch.float32))
        self.register_buffer("region_mask", region_mask_tensor(N_TIMES))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        regions = decompose_regions(x, 105, self.window, self.region_mask)
        state = self.encoder(regions[:, self.region_index])
        embedding = F.normalize(self.encoder.emb(state), dim=-1)
        logits = embedding @ self.prototypes.T / self.temperature
        return logits, embedding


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


@torch.no_grad()
def collect_outputs(model, x, device, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, embeddings = [], []
    for start in range(0, x.shape[0], batch_size):
        batch = x[start : start + batch_size].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            score, embedding = model(batch)
        logits.append(score.float().cpu())
        embeddings.append(embedding.float().cpu())
    return torch.cat(logits).numpy(), torch.cat(embeddings).numpy()


def train_region(index: int, bundle: dict, x_train, y_train, x_val, y_val, config: dict, device) -> dict:
    region = f"R{index}"
    configure_runtime(config["seed"])
    model = SingleRegionModel(bundle["prototypes"], index, config).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    require(trainable == EXPECTED["e1_trainable"], f"{region} parameter count {trainable} differs from E1.")
    loader = DataLoader(
        TensorDataset(x_train, torch.from_numpy(np.asarray(y_train, dtype=np.int64))),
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
    best_mrr, best_epoch, best_state = -1.0, None, None
    history = []
    for epoch in range(config["epochs"]):
        lr = learning_rate(epoch, config["epochs"], config["warmup_epochs"], config["lr"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        total_loss, seen = 0.0, 0
        for x, y in loader:
            x = augment(x.to(device, non_blocking=True))
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=True):
                logits, embedding = model(x)
            loss, _, _, _ = batch_loss(
                logits, embedding, y, class_weight, config["temperature"],
                config["contrastive_weight"], config["variance_weight"],
            )
            require(bool(torch.isfinite(loss)), f"{region} has non-finite loss at epoch {epoch + 1}.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            n = int(y.shape[0])
            total_loss += float(loss.detach()) * n
            seen += n
        val_logits, val_embeddings = collect_outputs(model, x_val, device, config["eval_batch_size"])
        val_metrics = metrics_from_logits(y_val, val_logits, bundle["vocabulary"], config["temperature"])
        row = {
            "region": region,
            "epoch": epoch + 1,
            "lr": lr,
            "train_loss": total_loss / seen,
            "val_top1": val_metrics["top1"],
            "val_top5": val_metrics["top5"],
            "val_mrr": val_metrics["mrr"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_cosine_gap": val_metrics["cosine_gap"],
            "val_unique_predicted_classes": val_metrics["unique_predicted_classes"],
            "val_percentage_predicted_the": val_metrics["percentage_predicted_the"],
            "val_mean_pairwise_cosine": embedding_collapse(val_embeddings)["mean_pairwise_cosine"],
        }
        if row["val_mrr"] > best_mrr:
            best_mrr, best_epoch = row["val_mrr"], row["epoch"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        history.append(row)
        write_history(OUT / "logs" / f"{region}_training_history.csv", history)
        print(
            f"{region} epoch {epoch + 1:02d} loss {row['train_loss']:.3f} "
            f"val_mrr {row['val_mrr']:.4f} top1 {row['val_top1']:.4f} "
            f"unique {row['val_unique_predicted_classes']} the {row['val_percentage_predicted_the']:.1f}%",
            flush=True,
        )
    require(best_state is not None, f"{region} did not select a validation checkpoint.")
    checkpoint = {
        "model": best_state,
        "experiment": config["experiment"],
        "region_id": region,
        "selection": "validation_mrr",
        "epoch": best_epoch,
        "validation_mrr": best_mrr,
        "config": config,
        "vocabulary": bundle["vocabulary"],
    }
    path = OUT / "checkpoints" / f"{region}_best_validation_mrr.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    model.load_state_dict(best_state)
    val_logits, val_embeddings = collect_outputs(model, x_val, device, config["eval_batch_size"])
    recomputed = metrics_from_logits(y_val, val_logits, bundle["vocabulary"], config["temperature"])
    require(abs(recomputed["mrr"] - best_mrr) < 1e-6, f"{region} checkpoint validation MRR mismatch.")
    return {
        "region": region,
        "epoch": best_epoch,
        "validation_mrr": best_mrr,
        "validation": {**public_metrics(recomputed), "embedding_collapse": embedding_collapse(val_embeddings)},
        "checkpoint": str(path.relative_to(ROOT)),
        "model": model,
        "history": history,
        "optimizer_fused": fused,
        "trainable_parameters": trainable,
    }


def main() -> None:
    config = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    require(config["test_used_for_selection"] is False, "test use must be disabled for checkpoint selection.")
    primary = OUT / "checkpoints" / "R0_best_validation_mrr.pt"
    require(not primary.exists(), f"{primary} already exists; refusing to overwrite a run.")
    for directory in ("checkpoints", "logs", "results"):
        (OUT / directory).mkdir(parents=True, exist_ok=True)
    hashes_before = reference_hashes()
    bundle = load_verified_data()
    device = configure_runtime(config["seed"])
    require(device.type == "cuda", "CUDA is required to match the E1/E2 reference training runtime.")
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
        "reference_hashes_before": hashes_before,
        "test_used_for_selection": False,
        "regions": partition_records(),
    }
    write_json(OUT / "run_manifest.json", manifest)
    y_train, y_val = bundle["parts"]["train"][1], bundle["parts"]["validation"][1]
    x_train, train_scale = materialize(bundle["parts"]["train"][0])
    x_val, val_scale = materialize(bundle["parts"]["validation"][0])
    require(train_scale == val_scale == 1.0, "materialize returned a shared scale.")
    require(tuple(x_train.shape) == (EXPECTED["rows"]["train"], N_TIMES, 105), "unexpected training shape.")
    require(tuple(x_val.shape) == (EXPECTED["rows"]["validation"], N_TIMES, 105), "unexpected validation shape.")
    started = time.time()
    selected = []
    for index in range(N_REGIONS):
        selected.append(train_region(index, bundle, x_train, y_train, x_val, y_val, config, device))
    validation_payload = {
        "test_used": False,
        "selection": "highest validation MRR; earliest epoch wins ties",
        "regions": [
            {key: value for key, value in row.items() if key not in {"model", "history"}}
            for row in selected
        ],
    }
    write_json(OUT / "results" / "validation_metrics.json", validation_payload)

    # Test tensors are deliberately materialized only after all four selections.
    del x_train
    x_test, test_scale = materialize(bundle["parts"]["test"][0])
    require(test_scale == 1.0, "test materialization returned a shared scale.")
    y_test = bundle["parts"]["test"][1]
    test_subjects = np.asarray(bundle["subjects"]["test"])
    results = {
        "evaluated_after_all_validation_selections": True,
        "candidate_vocabulary_size": len(bundle["vocabulary"]),
        "majority_baseline": majority_baseline(y_train, y_test, bundle["vocabulary"]),
        "uniform_ranking_baseline": uniform_ranking_baseline(len(bundle["vocabulary"])),
        "regions": {},
    }
    summary_rows = []
    for run in selected:
        name = run["region"]
        model = run["model"]
        logits, embeddings = collect_outputs(model, x_test, device, config["eval_batch_size"])
        full = metrics_from_logits(y_test, logits, bundle["vocabulary"], config["temperature"])
        region_result = {
            "selected_epoch": run["epoch"],
            "validation_mrr": run["validation_mrr"],
            "complete_test": {**public_metrics(full), "embedding_collapse": embedding_collapse(embeddings)},
            "participants": {},
        }
        for subject in ("YSL", "YTL"):
            mask = test_subjects == subject
            subject_metrics = slice_metrics(y_test, logits, test_subjects, bundle["vocabulary"], config["temperature"], subject)
            region_result["participants"][subject] = public_metrics(subject_metrics)
            region_result["participants"][subject]["embedding_collapse"] = embedding_collapse(embeddings[mask])
        results["regions"][name] = region_result
        summary_rows.append({
            "region": name,
            "selected_epoch": run["epoch"],
            "top1": full["top1"],
            "top5": full["top5"],
            "mrr": full["mrr"],
            "macro_f1": full["macro_f1"],
            "balanced_accuracy": full["balanced_accuracy"],
            "unique_predicted_classes": full["unique_predicted_classes"],
            "percentage_predicted_the": full["percentage_predicted_the"],
            "classes_with_nonzero_recall": full["classes_with_nonzero_recall"],
        })
        print(f"TEST {name} top1 {full['top1']:.4f} top5 {full['top5']:.4f} mrr {full['mrr']:.4f}", flush=True)
    write_json(OUT / "results" / "region_test_metrics.json", results)
    with (OUT / "results" / "region_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    hashes_after = reference_hashes()
    manifest.update({
        "status": "completed",
        "seconds": time.time() - started,
        "reference_hashes_after": hashes_after,
        "reference_files_unchanged": hashes_before == hashes_after,
        "test_used_for_selection": False,
    })
    write_json(OUT / "run_manifest.json", manifest)
    require(hashes_before == hashes_after, "a reference file changed during training.")
    print("All four region runs completed; reference files unchanged.", flush=True)


if __name__ == "__main__":
    main()
