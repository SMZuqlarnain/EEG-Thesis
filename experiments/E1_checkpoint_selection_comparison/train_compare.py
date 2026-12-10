"""One E1 rerun comparing validation-MRR and validation-cosine-gap checkpoints.

The training objective, data, and schedule follow the reference run
E1_broadband_20261207_110759. Nothing is written to the original
checkpoint or results directories. Test EEG is not loaded until both
checkpoints have been chosen from validation scores.

Cosine gap is the reference roll-1 gap: mean cosine of the true word
minus mean cosine of the word on the circularly shifted label. Top-1,
top-5, MRR, and that gap are read from one float32 logit matrix.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.broadband import BroadbandEEGTransformer  # noqa: E402
from models.data import (  # noqa: E402
    encode_targets,
    ensure_eeg_cache,
    in_vocabulary,
    indices_for,
    load_split,
    materialize,
    read_tables,
)
from models.paths import SEMANTIC_PATH, SPLIT_PATH, VOCAB_PATH  # noqa: E402

OUT = Path(__file__).resolve().parent
EXPERIMENT_ID = "E1_checkpoint_selection_comparison"
REFERENCE_RESULT = ROOT / "results" / "E1_broadband_20261207_110759.json"
REFERENCE_CHECKPOINT = ROOT / "checkpoints" / "E1_broadband_20261207_110759.pt"

# Saved with the reference checkpoint. The reference run still finished
# all 20 epochs; see experiment_config.json for why this script does not
# stop early.
REFERENCE_ARGS = {
    "epochs": 20,
    "batch_size": 256,
    "eval_batch_size": 512,
    "lr": 3e-4,
    "seed": 42,
    "d_model": 128,
    "layers": 3,
    "n_heads": 4,
    "dropout": 0.15,
    "contrastive_weight": 1.0,
    "variance_weight": 0.1,
    "temperature": 0.1,
    "patience": 6,
    "warmup": 2,
    "min_epochs": 8,
    "max_rows": 0,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
}
EXPECTED = {
    "vocabulary_size": 629,
    "the_index": 553,
    "the_train_count": 2269,
    "the_inv_sqrt_weight": 0.12476033740670621,
    "rows": {"train": 38217, "validation": 6217, "test": 7548},
    "n_trainable": 682604,
    "train": [
        "YAC", "YAG", "YAK", "YDG", "YDR", "YFR", "YFS",
        "YHS", "YIS", "YLS", "YMD", "YMS", "YRH", "YRK",
    ],
    "validation": ["YRP", "YSD"],
    "test": ["YSL", "YTL"],
}


def configure_runtime(seed: int) -> torch.device:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.set_float32_matmul_precision("high")
        return torch.device("cuda")
    return torch.device("cpu")


def learning_rate(epoch: int, total: int, warmup: int, base: float) -> float:
    if epoch < warmup:
        return base * float(epoch + 1) / float(max(warmup, 1))
    progress = (epoch - warmup) / max(1, total - warmup)
    return base * 0.5 * (1.0 + math.cos(math.pi * progress))


def augment(x: torch.Tensor) -> torch.Tensor:
    shift = int(torch.randint(-4, 5, (1,), device=x.device))
    if shift:
        x = torch.roll(x, shifts=shift, dims=1)
    width = 12
    start = int(torch.randint(0, x.shape[1] - width, (1,), device=x.device))
    x = x.clone()
    x[:, start : start + width] = 0
    channel_keep = torch.rand(x.shape[0], 1, x.shape[2], device=x.device) > 0.05
    scale = 0.9 + 0.2 * torch.rand(x.shape[0], 1, 1, device=x.device)
    return x * channel_keep * scale + torch.randn_like(x) * 0.02


def contrastive_loss(embedding: torch.Tensor, y: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    logits = embedding @ embedding.T / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    eye = torch.eye(logits.size(0), device=logits.device, dtype=torch.bool)
    logits = logits.masked_fill(eye, -1e4)
    match = (y[:, None] == y[None, :]) & ~eye
    positive = match.sum(dim=1)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    keep = positive > 0
    if not torch.any(keep):
        return embedding.sum() * 0.0
    mean_log_prob = (log_prob * match).sum(dim=1) / positive.clamp(min=1)
    return -mean_log_prob[keep].mean()


def variance_loss(embedding: torch.Tensor) -> torch.Tensor:
    target = embedding.shape[1] ** -0.5
    return torch.relu(target - embedding.std(dim=0)).mean()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def original_file_hashes() -> dict[str, str]:
    paths = [
        REFERENCE_RESULT,
        REFERENCE_CHECKPOINT,
        ROOT / "scripts" / "04_train_baseline.py",
        ROOT / "models" / "broadband.py",
        ROOT / "models" / "data.py",
        ROOT / "models" / "metrics.py",
        VOCAB_PATH,
        SPLIT_PATH,
        SEMANTIC_PATH,
    ]
    paths.extend(sorted((ROOT / "checkpoints").glob("E1_broadband_*.pt")))
    paths.extend(sorted((ROOT / "results").glob("E1_broadband_*.json")))
    paths.extend(sorted((ROOT / "results").glob("E1_broadband_*.docx")))
    hashes = {}
    for path in paths:
        if path.exists():
            hashes[str(path.relative_to(ROOT))] = sha256(path)
    return hashes


def class_weights(counts: np.ndarray) -> np.ndarray:
    weight = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    weight = weight.astype(np.float64)
    weight[counts == 0] = 0.0
    positive = weight > 0
    weight[positive] *= positive.sum() / weight[positive].sum()
    return weight


def prepare_prototypes(raw: np.ndarray) -> np.ndarray:
    vectors = raw.astype(np.float32).copy()
    vectors -= vectors.mean(axis=0, keepdims=True)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    return vectors


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit("STOP before training: " + message)


def load_verified_data() -> dict:
    split = load_split()
    tables = read_tables()
    vocab_payload = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    vocabulary = list(vocab_payload["vocabulary"])
    stored = np.load(SEMANTIC_PATH, allow_pickle=True)
    stored_words = [str(w) for w in stored["words"].tolist()]
    raw = stored["vectors"].astype(np.float32)
    require(stored_words == vocabulary, "word-vector order does not match vocabulary.json.")
    require(len(vocabulary) == EXPECTED["vocabulary_size"], f"vocabulary size is {len(vocabulary)}.")
    require(vocabulary[EXPECTED["the_index"]] == "the", "index 553 is not 'the'.")
    require(
        list(split["train"]) == EXPECTED["train"]
        and list(split["validation"]) == EXPECTED["validation"]
        and list(split["test"]) == EXPECTED["test"],
        "participant split does not match the reference E1 split.",
    )
    require(
        set(split["train"]).isdisjoint(split["validation"])
        and set(split["train"]).isdisjoint(split["test"])
        and set(split["validation"]).isdisjoint(split["test"]),
        "participant partitions overlap.",
    )
    parts = {}
    subjects = {}
    for part in ("train", "validation", "test"):
        idx = indices_for(tables["subject"], split[part], tables["word"])
        y = encode_targets(tables["word"], idx, vocabulary)
        idx, y = in_vocabulary(idx, y)
        parts[part] = (idx, y)
        subjects[part] = tables["subject"][idx]
        require(len(y) == EXPECTED["rows"][part], f"{part} row count is {len(y)}.")
        require(int(y.min()) >= 0 and int(y.max()) < len(vocabulary), f"{part} labels leave 0..628.")
    y_train = parts["train"][1]
    counts = np.bincount(y_train, minlength=len(vocabulary)).astype(np.float64)
    require(int(counts.min()) >= 20, "a training class has fewer than 20 trials.")
    require(int(counts[EXPECTED["the_index"]]) == EXPECTED["the_train_count"], "training count of 'the' changed.")
    weight = class_weights(counts)
    require(
        abs(float(weight[EXPECTED["the_index"]]) - EXPECTED["the_inv_sqrt_weight"]) < 1e-8,
        "inverse-sqrt class weight of 'the' does not match the reference.",
    )
    for part in ("validation", "test"):
        present = np.unique(parts[part][1])
        require(len(present) == len(vocabulary), f"{part} does not contain every vocabulary class.")
    prototypes = prepare_prototypes(raw)
    require(prototypes.shape == (629, 300), f"prototype shape is {prototypes.shape}.")
    cache_meta = ensure_eeg_cache()
    require(cache_meta["n_times"] == 250 and cache_meta["n_channels"] == 105, "EEG cache shape is not 105 x 250.")
    require(
        cache_meta["processing"] == "per-trial per-channel time demean; no frequency filter",
        f"EEG cache processing is {cache_meta['processing']!r}.",
    )
    return {
        "split": split,
        "vocabulary": vocabulary,
        "parts": parts,
        "subjects": subjects,
        "counts": counts,
        "class_weight": weight,
        "prototypes": prototypes,
        "cache_meta": cache_meta,
        "min_train_count": vocab_payload.get("min_train_count"),
    }


def metrics_from_logits(
    y_true: np.ndarray,
    logits: np.ndarray,
    vocabulary: list[str],
    temperature: float,
) -> dict:
    """Every ranking number comes from this float32 logit matrix."""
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
    top_pred = np.argsort(-predicted_count)
    confusion = []
    for class_index in top_pred[:8]:
        if predicted_count[class_index] == 0:
            continue
        chosen = pred == class_index
        true_here = np.bincount(y_true[chosen], minlength=n_classes)
        partners = np.argsort(-true_here)[:5]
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
        "mean_cosine_other_word": float(other_cosine.mean()),
        "cosine_gap_other_classes_not_used_for_selection": float(true_cosine.mean() - other_class_cosine.mean()),
        "unique_predicted_classes": int(np.sum(predicted_count > 0)),
        "percentage_predicted_the": float(100.0 * predicted_count[the] / n_rows),
        "prediction_entropy_nats": float(-(positive * np.log(positive)).sum()),
        "uniform_entropy_nats": float(math.log(n_classes)),
        "classes_with_nonzero_recall": int(nonzero.size),
        "words_with_nonzero_recall": [vocabulary[int(i)] for i in nonzero],
        "per_class": [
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
            "mean logit[i, y_i] * temperature minus mean logit[i, roll(y, 1)] * temperature. "
            "This is the reference E1 true-word versus another-word cosine. "
            "The mean over the other 628 classes is recorded separately and is not a selection metric."
        ),
    }


def public_metrics(metrics: dict) -> dict:
    hidden = {"per_class", "confusion_most_frequent_predictions", "words_with_nonzero_recall"}
    return {key: value for key, value in metrics.items() if key not in hidden}


def slice_metrics(y_true, logits, subjects, vocabulary, temperature, subject: str) -> dict:
    mask = np.asarray(subjects) == subject
    metrics = metrics_from_logits(y_true[mask], logits[mask], vocabulary, temperature)
    metrics["subject"] = subject
    metrics["slice"] = (
        "Participant trials only. Top-1, top-5, MRR, and cosine gap still rank each trial "
        "against all 629 prototypes. macro_f1 averages all 629 classes, so classes this "
        "participant never produced contribute F1 0. macro_f1_classes_present_in_labels "
        "averages only classes present in this participant's labels and is not the 629-class score."
    )
    return metrics


@torch.no_grad()
def collect_logits(model, x: torch.Tensor, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    chunks = []
    for start in range(0, x.shape[0], batch_size):
        batch = x[start : start + batch_size].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logit, _embedding = model(batch)
        chunks.append(logit.float().cpu())
    logits = torch.cat(chunks).numpy()
    if logits.dtype != np.float32:
        raise RuntimeError(f"logits dtype is {logits.dtype}.")
    return logits


def save_checkpoint(path: Path, state, payload: dict) -> None:
    torch.save({"model": state, **payload}, path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if REFERENCE_ARGS["max_rows"] != 0:
        raise SystemExit("STOP before training: max_rows would subsample the splits.")
    hashes_before = original_file_hashes()
    bundle = load_verified_data()
    vocabulary = bundle["vocabulary"]
    y_train = bundle["parts"]["train"][1]
    y_val = bundle["parts"]["validation"][1]
    config = {
        "experiment": EXPERIMENT_ID,
        "reference_run": "E1_broadband_20261207_110759",
        "purpose": (
            "One training run of the reference E1 broadband objective. "
            "Keep the validation-MRR checkpoint and the validation cosine-gap checkpoint. "
            "Score each once on the held-out test set after both have been selected."
        ),
        "model": {
            "class": "BroadbandEEGTransformer",
            "d_model": REFERENCE_ARGS["d_model"],
            "n_heads": REFERENCE_ARGS["n_heads"],
            "n_layers": REFERENCE_ARGS["layers"],
            "dropout": REFERENCE_ARGS["dropout"],
            "temperature": REFERENCE_ARGS["temperature"],
            "logits": "L2-normalised embedding dotted with frozen centred prototypes, divided by temperature. No class bias.",
            "filters_applied": False,
            "sampling_rate_hz": None,
        },
        "objective": {
            "cross_entropy": "mean-reduced, inverse-square-root class weights, all in-vocabulary training trials including closed class",
            "contrastive": "sample-averaged same-word InfoNCE, diagonal removed, temperature 0.1",
            "variance": "hinge of per-dimension batch standard deviation below 1/sqrt(300)",
            "contrastive_weight": REFERENCE_ARGS["contrastive_weight"],
            "variance_weight": REFERENCE_ARGS["variance_weight"],
            "class_weight": "1/sqrt(count), zero if unseen, then rescaled so positive weights sum to 629",
        },
        "optimiser": {
            "name": "AdamW",
            "lr": REFERENCE_ARGS["lr"],
            "weight_decay": REFERENCE_ARGS["weight_decay"],
            "schedule": "linear warmup for 2 epochs, then cosine decay to zero",
            "warmup_epochs": REFERENCE_ARGS["warmup"],
            "grad_clip": REFERENCE_ARGS["grad_clip"],
            "amp": "torch.autocast cuda and GradScaler",
            "fused": "requested when cuda is available",
        },
        "batch_size": REFERENCE_ARGS["batch_size"],
        "eval_batch_size": REFERENCE_ARGS["eval_batch_size"],
        "epochs": REFERENCE_ARGS["epochs"],
        "early_stopping": {
            "applied": False,
            "reference_patience": REFERENCE_ARGS["patience"],
            "reference_min_epochs": REFERENCE_ARGS["min_epochs"],
            "reason": (
                "The reference checkpoint records patience 6 and min_epochs 8. "
                "That run completed all 20 epochs because the cosine gap last improved at epoch 17. "
                "This comparison also trains for 20 epochs and does not stop early, so both "
                "selection rules observe the same complete schedule. Stopping on the cosine gap "
                "would have made the MRR candidate set depend on the gap rule."
            ),
        },
        "seed": REFERENCE_ARGS["seed"],
        "deterministic_settings": {
            "numpy_seed": REFERENCE_ARGS["seed"],
            "torch_seed": REFERENCE_ARGS["seed"],
            "cuda_seed": REFERENCE_ARGS["seed"],
            "cudnn_benchmark": True,
            "cudnn_deterministic": False,
            "allow_tf32": True,
            "float32_matmul_precision": "high",
            "note": "Matches the reference runtime. The run is seeded but not bitwise deterministic.",
        },
        "augmentation": {
            "time_shift": "one integer in -4..4 for the whole batch, torch.roll on the time axis",
            "zero_span": "one shared 12-sample span",
            "channel_dropout": 0.05,
            "gain": "[0.9, 1.1] per trial",
            "gaussian_noise_std": 0.02,
            "applied_to": "training batches only",
        },
        "eeg_preprocessing": bundle["cache_meta"],
        "normalisation": "Per-trial per-channel z-score across time. No shared scale and no frequency filter.",
        "word_vectors": "Unweighted mean of the 629 saved vectors removed, then each vector L2-normalised. Frozen.",
        "vocabulary": {
            "size": len(vocabulary),
            "min_train_count": bundle["min_train_count"],
            "the_index": EXPECTED["the_index"],
            "source": "results/vocabulary.json built from training participants only",
        },
        "split": {key: bundle["split"][key] for key in ("train", "validation", "test")},
        "split_rule": bundle["split"].get("rule"),
        "rows": EXPECTED["rows"],
        "selection": {
            "rules": ["highest validation MRR", "highest validation roll-1 cosine gap"],
            "tie_break": "exact float equality keeps the earliest epoch",
            "candidates": "all 629 prototypes on every validation trial",
            "score_matrix": "one float32 logit matrix per evaluation",
            "test_used_for_selection": False,
        },
        "device": None,
        "cuda_name": None,
        "platform": platform.platform(),
        "n_trainable": None,
        "original_file_hashes_before": hashes_before,
    }
    (OUT / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    device = configure_runtime(REFERENCE_ARGS["seed"])
    config["device"] = str(device)
    config["cuda_name"] = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    if device.type != "cuda":
        raise SystemExit("STOP before training: the reference run used CUDA. This machine has no CUDA device.")

    train_idx, _y_train = bundle["parts"]["train"]
    val_idx, _y_val = bundle["parts"]["validation"]
    x_train, scale = materialize(train_idx)
    x_val, _ = materialize(val_idx)
    require(scale == 1.0, "materialize returned a shared scale.")
    require(tuple(x_train.shape) == (EXPECTED["rows"]["train"], 250, 105), f"train tensor shape {tuple(x_train.shape)}.")
    model = BroadbandEEGTransformer(
        n_channels=x_train.shape[2],
        n_times=x_train.shape[1],
        n_classes=len(vocabulary),
        prototypes=torch.from_numpy(bundle["prototypes"]),
        d_model=REFERENCE_ARGS["d_model"],
        n_heads=REFERENCE_ARGS["n_heads"],
        n_layers=REFERENCE_ARGS["layers"],
        dropout=REFERENCE_ARGS["dropout"],
        temperature=REFERENCE_ARGS["temperature"],
    ).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    config["n_trainable"] = int(n_trainable)
    (OUT / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    require(n_trainable == EXPECTED["n_trainable"], f"trainable parameter count is {n_trainable}.")
    require(not model.prototypes.requires_grad, "prototypes are trainable.")
    weight = torch.tensor(bundle["class_weight"], dtype=torch.float32, device=device)
    train_loader = DataLoader(
        TensorDataset(x_train, torch.from_numpy(np.asarray(y_train, dtype=np.int64))),
        batch_size=REFERENCE_ARGS["batch_size"],
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )
    fused = True
    groups = [{"params": model.parameters(), "lr": REFERENCE_ARGS["lr"], "weight_decay": REFERENCE_ARGS["weight_decay"], "lr_scale": 1.0}]
    try:
        opt = torch.optim.AdamW(groups, fused=fused)
    except TypeError:
        opt = torch.optim.AdamW(groups)
        fused = False
    config["optimiser"]["fused_applied"] = fused
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    (OUT / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    history_path = OUT / "training_history.csv"
    history_fields = [
        "epoch", "lr", "train_loss", "train_ce", "train_contrastive", "train_variance",
        "val_top1", "val_top5", "val_mrr", "val_balanced_accuracy", "val_macro_f1",
        "val_weighted_f1", "val_cosine_gap", "val_cosine_true", "val_cosine_other",
        "val_unique_predicted_classes", "val_percentage_predicted_the",
        "val_prediction_entropy_nats", "val_classes_with_nonzero_recall",
        "val_n_classes_present", "selected_best_mrr", "selected_best_gap",
    ]
    history_file = history_path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(history_file, fieldnames=history_fields)
    writer.writeheader()
    history = []
    best_mrr = -1.0
    best_gap = -1e9
    best_mrr_state = None
    best_gap_state = None
    best_mrr_epoch = None
    best_gap_epoch = None
    started = time.time()
    print(
        f"device {device} trainable {n_trainable} rows train/val {len(y_train)} {len(y_val)}",
        flush=True,
    )
    for epoch in range(REFERENCE_ARGS["epochs"]):
        lr = learning_rate(epoch, REFERENCE_ARGS["epochs"], REFERENCE_ARGS["warmup"], REFERENCE_ARGS["lr"])
        for group in opt.param_groups:
            group["lr"] = lr * group["lr_scale"]
        model.train()
        totals = np.zeros(4, dtype=np.float64)
        seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x = augment(x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=True):
                logits, embedding = model(x)
            embedding = embedding.float()
            logits = logits.float()
            loss_ce = F.cross_entropy(logits, y, weight=weight)
            loss_con = contrastive_loss(embedding, y, temperature=REFERENCE_ARGS["temperature"])
            loss_var = variance_loss(embedding)
            loss = (
                loss_ce
                + REFERENCE_ARGS["contrastive_weight"] * loss_con
                + REFERENCE_ARGS["variance_weight"] * loss_var
            )
            if not torch.isfinite(loss):
                raise SystemExit(f"STOP: non-finite loss at epoch {epoch + 1}.")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), REFERENCE_ARGS["grad_clip"])
            scaler.step(opt)
            scaler.update()
            n = int(y.shape[0])
            totals += n * np.array([float(loss), float(loss_ce), float(loss_con), float(loss_var)], dtype=np.float64)
            seen += n
        val_logits = collect_logits(model, x_val, device, REFERENCE_ARGS["eval_batch_size"])
        val_metrics = metrics_from_logits(y_val, val_logits, vocabulary, REFERENCE_ARGS["temperature"])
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
            "val_cosine_other": val_metrics["mean_cosine_other_word"],
            "val_unique_predicted_classes": val_metrics["unique_predicted_classes"],
            "val_percentage_predicted_the": val_metrics["percentage_predicted_the"],
            "val_prediction_entropy_nats": val_metrics["prediction_entropy_nats"],
            "val_classes_with_nonzero_recall": val_metrics["classes_with_nonzero_recall"],
            "val_n_classes_present": val_metrics["n_classes_present_in_labels"],
        }
        mrr_chosen = row["val_mrr"] > best_mrr
        gap_chosen = row["val_cosine_gap"] > best_gap
        if mrr_chosen:
            best_mrr = row["val_mrr"]
            best_mrr_epoch = row["epoch"]
            best_mrr_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if gap_chosen:
            best_gap = row["val_cosine_gap"]
            best_gap_epoch = row["epoch"]
            best_gap_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        row["selected_best_mrr"] = int(mrr_chosen)
        row["selected_best_gap"] = int(gap_chosen)
        history.append(row)
        writer.writerow(row)
        history_file.flush()
        print(
            f"epoch {row['epoch']:02d} loss {row['train_loss']:.3f} "
            f"ce {row['train_ce']:.3f} con {row['train_contrastive']:.3f} var {row['train_variance']:.4f} "
            f"mrr {row['val_mrr']:.4f} gap {row['val_cosine_gap']:+.5f} "
            f"top1 {row['val_top1']:.4f} ba {row['val_balanced_accuracy']:.5f} "
            f"{'MRR' if mrr_chosen else ''} {'GAP' if gap_chosen else ''}",
            flush=True,
        )
    history_file.close()
    if best_mrr_state is None or best_gap_state is None:
        raise SystemExit("STOP: a checkpoint was not selected.")

    common = {
        "experiment": EXPERIMENT_ID,
        "vocabulary": vocabulary,
        "split": config["split"],
        "temperature": REFERENCE_ARGS["temperature"],
        "tie_break": "earliest epoch on exact equality",
        "reference_args": REFERENCE_ARGS,
    }
    save_checkpoint(
        OUT / "best_mrr_checkpoint.pt",
        best_mrr_state,
        {**common, "selection": "validation_mrr", "epoch": best_mrr_epoch, "validation_mrr": best_mrr},
    )
    save_checkpoint(
        OUT / "best_gap_checkpoint.pt",
        best_gap_state,
        {**common, "selection": "validation_cosine_gap", "epoch": best_gap_epoch, "validation_cosine_gap": best_gap},
    )

    def reload(state):
        model.load_state_dict(state)
        return collect_logits(model, x_val, device, REFERENCE_ARGS["eval_batch_size"])

    recomputed = {}
    for name, state, epoch in (
        ("best_mrr", best_mrr_state, best_mrr_epoch),
        ("best_gap", best_gap_state, best_gap_epoch),
    ):
        logits = reload(state)
        metrics = metrics_from_logits(y_val, logits, vocabulary, REFERENCE_ARGS["temperature"])
        logged = next(row for row in history if row["epoch"] == epoch)
        for key, logged_key in (
            ("mrr", "val_mrr"),
            ("cosine_gap", "val_cosine_gap"),
            ("top1", "val_top1"),
            ("balanced_accuracy", "val_balanced_accuracy"),
        ):
            if abs(metrics[key] - logged[logged_key]) > 1e-6:
                raise SystemExit(
                    f"STOP before test: reloaded {name} {key} {metrics[key]} != logged {logged[logged_key]}."
                )
        recomputed[name] = metrics
    validation_comparison = {
        "test_used": False,
        "tie_break": "earliest epoch on exact float equality",
        "score_matrix": "float32 logits; cosine = logit * temperature 0.1",
        "best_mrr_checkpoint": {"epoch": best_mrr_epoch, **public_metrics(recomputed["best_mrr"])},
        "best_cosine_gap_checkpoint": {"epoch": best_gap_epoch, **public_metrics(recomputed["best_gap"])},
        "history": history,
    }
    (OUT / "validation_comparison.json").write_text(json.dumps(validation_comparison, indent=2), encoding="utf-8")
    print(f"validation checkpoints mrr epoch {best_mrr_epoch} gap epoch {best_gap_epoch}", flush=True)

    test_idx, y_test = bundle["parts"]["test"]
    x_test, _ = materialize(test_idx)
    test_subjects = bundle["subjects"]["test"]
    require(set(np.unique(test_subjects).tolist()) == {"YSL", "YTL"}, "test subjects are not YSL and YTL.")
    test_payload = {"evaluated_after_validation_selection": True, "checkpoints": {}}
    diagnostics = {"validation": {}, "test": {}}
    for name, state in (("best_mrr", best_mrr_state), ("best_gap", best_gap_state)):
        model.load_state_dict(state)
        logits = collect_logits(model, x_test, device, REFERENCE_ARGS["eval_batch_size"])
        full = metrics_from_logits(y_test, logits, vocabulary, REFERENCE_ARGS["temperature"])
        by_subject = {
            subject: slice_metrics(y_test, logits, test_subjects, vocabulary, REFERENCE_ARGS["temperature"], subject)
            for subject in ("YSL", "YTL")
        }
        test_payload["checkpoints"][name] = {
            "epoch": best_mrr_epoch if name == "best_mrr" else best_gap_epoch,
            "complete_test": public_metrics(full),
            "YSL": public_metrics(by_subject["YSL"]),
            "YTL": public_metrics(by_subject["YTL"]),
        }
        diagnostics["validation"][name] = {
            "epoch": best_mrr_epoch if name == "best_mrr" else best_gap_epoch,
            "summary": public_metrics(recomputed[name]),
            "words_with_nonzero_recall": recomputed[name]["words_with_nonzero_recall"],
            "per_class": recomputed[name]["per_class"],
            "confusion_most_frequent_predictions": recomputed[name]["confusion_most_frequent_predictions"],
        }
        diagnostics["test"][name] = {
            "complete_test": {
                "words_with_nonzero_recall": full["words_with_nonzero_recall"],
                "per_class": full["per_class"],
                "confusion_most_frequent_predictions": full["confusion_most_frequent_predictions"],
            },
            "YSL": {
                "words_with_nonzero_recall": by_subject["YSL"]["words_with_nonzero_recall"],
                "confusion_most_frequent_predictions": by_subject["YSL"]["confusion_most_frequent_predictions"],
                "per_class_present_or_predicted": [
                    row for row in by_subject["YSL"]["per_class"] if row["support"] or row["predicted_count"]
                ],
            },
            "YTL": {
                "words_with_nonzero_recall": by_subject["YTL"]["words_with_nonzero_recall"],
                "confusion_most_frequent_predictions": by_subject["YTL"]["confusion_most_frequent_predictions"],
                "per_class_present_or_predicted": [
                    row for row in by_subject["YTL"]["per_class"] if row["support"] or row["predicted_count"]
                ],
            },
        }
        print(
            f"test {name} top1 {full['top1']:.4f} mrr {full['mrr']:.4f} "
            f"gap {full['cosine_gap']:+.5f} the {full['percentage_predicted_the']:.1f}% "
            f"nonzero {full['classes_with_nonzero_recall']}",
            flush=True,
        )
    test_payload["seconds"] = time.time() - started
    (OUT / "test_comparison.json").write_text(json.dumps(test_payload, indent=2), encoding="utf-8")
    (OUT / "prediction_diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    hashes_after = original_file_hashes()
    config["original_file_hashes_after"] = hashes_after
    config["original_files_unchanged"] = hashes_before == hashes_after
    config["seconds"] = test_payload["seconds"]
    config["selected_epochs"] = {"validation_mrr": best_mrr_epoch, "validation_cosine_gap": best_gap_epoch}
    (OUT / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if hashes_before != hashes_after:
        changed = [key for key in hashes_before if hashes_before[key] != hashes_after.get(key)]
        raise SystemExit(f"Original E1 files changed: {changed}")
    print("original E1 files unchanged", flush=True)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
