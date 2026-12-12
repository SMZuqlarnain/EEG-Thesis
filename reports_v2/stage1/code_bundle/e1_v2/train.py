"""E1_v2 broadband ablations.

Same encoder, split, vocabulary, and test participants as E1.
Each ablation changes one training choice. The test split is scored
once, after checkpoint selection on validation.

This script does not write the E1 checkpoint or the E1 results file.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from e1_v2.augment import augment  # noqa: E402
from e1_v2.evaluate import classification_bundle, full_report, semantic_bundle  # noqa: E402
from e1_v2.losses import class_weights, total_loss  # noqa: E402
from models.broadband import BroadbandEEGTransformer  # noqa: E402
from models.data import (  # noqa: E402
    build_vocabulary,
    encode_targets,
    ensure_eeg_cache,
    in_vocabulary,
    indices_for,
    load_split,
    materialize,
    read_tables,
)
from models.paths import CHECKPOINT_DIR, RESULTS_DIR, SEMANTIC_PATH  # noqa: E402

CONFIG_DIR = ROOT / "configs"
LOG_DIR = ROOT / "logs"
PREDICTION_DIR = RESULTS_DIR / "predictions"

# One change relative to the E1 reference, except replicate which is the control.
ABLATIONS = {
    "replicate": {
        "question": "Does the separated E1_v2 code path recover the E1 objective?",
        "class_weight": "inv_sqrt",
        "contrastive_weight": 1.0,
        "variance_weight": 0.1,
        "contrastive_reduction": "sample",
        "sampler": "shuffle",
        "prototype_center": "uniform",
    },
    "inverse_frequency": {
        "question": "Does giving every class equal cross-entropy mass change validation retrieval?",
        "class_weight": "inv_freq",
        "contrastive_weight": 1.0,
        "variance_weight": 0.1,
        "contrastive_reduction": "sample",
        "sampler": "shuffle",
        "prototype_center": "uniform",
    },
    "classification_only": {
        "question": "Does removing the contrastive term and the variance hinge reduce collapse?",
        "class_weight": "inv_sqrt",
        "contrastive_weight": 0.0,
        "variance_weight": 0.0,
        "contrastive_reduction": "sample",
        "sampler": "shuffle",
        "prototype_center": "uniform",
    },
    "balanced_batch": {
        "question": "Does sampling trials with probability inverse to class count change the contrastive pair mix?",
        "class_weight": "inv_sqrt",
        "contrastive_weight": 1.0,
        "variance_weight": 0.1,
        "contrastive_reduction": "sample",
        "sampler": "balanced",
        "prototype_center": "uniform",
    },
    "class_contrastive": {
        "question": "Does averaging the contrastive loss once per class, instead of once per trial, change validation retrieval?",
        "class_weight": "inv_sqrt",
        "contrastive_weight": 1.0,
        "variance_weight": 0.1,
        "contrastive_reduction": "class",
        "sampler": "shuffle",
        "prototype_center": "uniform",
    },
    "frequency_weighted_center": {
        "question": "Does removing the training-frequency-weighted prototype mean change which word a collapsed embedding selects?",
        "class_weight": "inv_sqrt",
        "contrastive_weight": 1.0,
        "variance_weight": 0.1,
        "contrastive_reduction": "sample",
        "sampler": "shuffle",
        "prototype_center": "frequency",
    },
}


def configure_runtime(seed: int) -> torch.device:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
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


def prepare_prototypes(raw: np.ndarray, counts: np.ndarray, mode: str) -> np.ndarray:
    vectors = raw.astype(np.float32).copy()
    if mode == "uniform":
        center = vectors.mean(axis=0, keepdims=True)
    elif mode == "frequency":
        weight = counts.astype(np.float64)
        weight = weight / weight.sum()
        center = (weight[:, None] * vectors).sum(axis=0, keepdims=True).astype(np.float32)
    else:
        raise ValueError(mode)
    vectors -= center
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    return vectors


def make_loader(x, y, batch_size, sampler_name, seed, epoch):
    dataset = TensorDataset(x, torch.from_numpy(np.asarray(y, dtype=np.int64)))
    if sampler_name == "shuffle":
        generator = torch.Generator()
        generator.manual_seed(seed + epoch)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )
    if sampler_name == "balanced":
        counts = np.bincount(y)
        weights = 1.0 / np.maximum(counts[y], 1)
        generator = torch.Generator()
        generator.manual_seed(seed + 1000 + epoch)
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(y),
            replacement=True,
            generator=generator,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )
    raise ValueError(sampler_name)


@torch.no_grad()
def collect(model, x, y, device, batch_size):
    model.eval()
    logits, embeddings = [], []
    for start in range(0, len(y), batch_size):
        batch = x[start : start + batch_size].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logit, embedding = model(batch)
        logits.append(logit.float().cpu())
        embeddings.append(embedding.float().cpu())
    return torch.cat(logits).numpy(), torch.cat(embeddings).numpy()


def load_partitions(seed: int):
    split = load_split()
    tables = read_tables()
    vocab_payload = build_vocabulary(tables, split)
    vocabulary = vocab_payload["vocabulary"]
    raw = np.load(SEMANTIC_PATH, allow_pickle=True)["vectors"].astype(np.float32)
    saved_words = [str(w) for w in np.load(SEMANTIC_PATH, allow_pickle=True)["words"].tolist()]
    if saved_words != vocabulary:
        raise RuntimeError("Saved word vectors are not aligned with vocabulary.json.")
    parts = {}
    for part in ("train", "validation", "test"):
        idx = indices_for(tables["subject"], split[part], tables["word"])
        y = encode_targets(tables["word"], idx, vocabulary)
        idx, y = in_vocabulary(idx, y)
        parts[part] = (idx, y)
    overlap = set(split["train"]) & set(split["validation"]) & set(split["test"])
    if overlap or set(split["train"]) & set(split["test"]) or set(split["validation"]) & set(split["test"]):
        raise RuntimeError(f"Participant leakage: {overlap}")
    ensure_eeg_cache()
    data = {}
    subjects = {}
    for part, (idx, y) in parts.items():
        data[part] = (materialize(idx)[0], y)
        subjects[part] = tables["subject"][idx]
    counts = np.bincount(parts["train"][1], minlength=len(vocabulary)).astype(np.float64)
    return {
        "split": split,
        "vocabulary": vocabulary,
        "raw_vectors": raw,
        "data": data,
        "subjects": subjects,
        "counts": counts,
        "seed": seed,
    }


def run_ablation(bundle, name: str, epochs: int, batch_size: int, eval_batch_size: int, lr: float, seed: int, device):
    spec = ABLATIONS[name]
    vocabulary = bundle["vocabulary"]
    counts = bundle["counts"]
    prototypes = prepare_prototypes(bundle["raw_vectors"], counts, spec["prototype_center"])
    x_train, y_train = bundle["data"]["train"]
    x_val, y_val = bundle["data"]["validation"]
    x_test, y_test = bundle["data"]["test"]
    weight = class_weights(counts, spec["class_weight"]).to(device)

    model = BroadbandEEGTransformer(
        n_channels=x_train.shape[2],
        n_times=x_train.shape[1],
        n_classes=len(vocabulary),
        prototypes=torch.from_numpy(prototypes),
        d_model=128,
        n_heads=4,
        n_layers=3,
        dropout=0.15,
        temperature=0.1,
    ).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if any(p.requires_grad for p in [model.prototypes]):
        raise RuntimeError("Prototypes must stay frozen.")
    fused = device.type == "cuda"
    try:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=fused)
    except TypeError:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_gap = -1e9
    best_ba = -1e9
    best_gap_state = None
    best_ba_state = None
    best_gap_epoch = None
    best_ba_epoch = None
    history = []
    started = time.time()
    log_path = LOG_DIR / f"E1v2_{name}.jsonl"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")
    config = {
        "experiment": "E1_v2",
        "ablation": name,
        "question": spec["question"],
        "change_from_e1": name,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "temperature": 0.1,
        "selection_metric": "validation roll-1 cosine gap",
        "spec": spec,
        "vocabulary_size": len(vocabulary),
        "rows": {part: int(len(bundle["data"][part][1])) for part in ("train", "validation", "test")},
        "n_trainable": int(n_trainable),
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "platform": platform.platform(),
        "split": {k: bundle["split"][k] for k in ("train", "validation", "test")},
        "git_commit": None,
    }
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    (CONFIG_DIR / f"E1v2_{name}.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    for epoch in range(epochs):
        current_lr = learning_rate(epoch, epochs, 2, lr)
        for group in opt.param_groups:
            group["lr"] = current_lr
        model.train()
        totals = np.zeros(4, dtype=np.float64)
        seen = 0
        loader = make_loader(x_train, y_train, batch_size, spec["sampler"], seed, epoch)
        for x, y in loader:
            x = augment(x.to(device, non_blocking=True))
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits, embedding = model(x)
            loss, loss_ce, loss_con, loss_var = total_loss(
                logits.float(),
                embedding.float(),
                y,
                weight,
                0.1,
                spec["contrastive_weight"],
                spec["variance_weight"],
                spec["contrastive_reduction"],
            )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            n = int(y.shape[0])
            totals += n * np.array([float(loss), float(loss_ce), float(loss_con), float(loss_var)])
            seen += n
        val_logits, val_emb = collect(model, x_val, y_val, device, eval_batch_size)
        rank_gap = semantic_bundle(y_val, val_emb, prototypes)
        val_cls = classification_bundle(y_val, val_logits, len(vocabulary))
        row = {
            "epoch": epoch + 1,
            "lr": current_lr,
            "train_loss": totals[0] / seen,
            "train_ce": totals[1] / seen,
            "train_contrastive": totals[2] / seen,
            "train_variance": totals[3] / seen,
            "val_top1": val_cls["top1"],
            "val_top5": val_cls["top5"],
            "val_balanced_accuracy": val_cls["balanced_accuracy"],
            "val_macro_f1": val_cls["macro_f1_present"],
            "val_weighted_f1": val_cls["weighted_f1"],
            "val_mrr": rank_gap["semantic_mrr"],
            "val_cosine_gap": rank_gap["cosine_gap_roll1"],
            "val_cosine_true": rank_gap["mean_cosine_true_word"],
            "val_cosine_roll1": rank_gap["mean_cosine_roll1_word"],
        }
        history.append(row)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(
            f"{name} epoch {row['epoch']:02d} loss {row['train_loss']:.3f} "
            f"ce {row['train_ce']:.3f} con {row['train_contrastive']:.3f} var {row['train_variance']:.4f} "
            f"gap {row['val_cosine_gap']:+.5f} mrr {row['val_mrr']:.4f} "
            f"top1 {row['val_top1']:.4f} ba {row['val_balanced_accuracy']:.5f}",
            flush=True,
        )
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if row["val_cosine_gap"] > best_gap:
            best_gap = row["val_cosine_gap"]
            best_gap_state = state
            best_gap_epoch = row["epoch"]
        if row["val_balanced_accuracy"] > best_ba:
            best_ba = row["val_balanced_accuracy"]
            best_ba_state = state
            best_ba_epoch = row["epoch"]

    if best_gap_state is None:
        raise RuntimeError("No checkpoint was selected.")

    def score(state, selection_name, selection_epoch, selection_value):
        model.load_state_dict(state)
        logits, emb = collect(model, x_test, y_test, device, eval_batch_size)
        report = full_report(
            y_test,
            logits,
            emb,
            prototypes,
            bundle["subjects"]["test"],
            vocabulary,
            y_train,
        )
        pred = report.pop("pred")
        return report, pred, {
            "selection_metric": selection_name,
            "checkpoint_epoch": int(selection_epoch),
            "selection_value": float(selection_value),
        }

    primary, pred, primary_sel = score(best_gap_state, "validation roll-1 cosine gap", best_gap_epoch, best_gap)
    alternate = None
    if name == "replicate" and best_ba_epoch != best_gap_epoch:
        alternate_report, alternate_pred, alternate_sel = score(
            best_ba_state,
            "validation balanced accuracy",
            best_ba_epoch,
            best_ba,
        )
        alternate = (alternate_report, alternate_pred, alternate_sel)
    elif name == "replicate":
        alternate = None

    stamp = time.strftime("%Y%m%d_%H%M%S")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINT_DIR / f"E1v2_{name}_{stamp}.pt"
    torch.save(
        {
            "model": best_gap_state,
            "ablation": name,
            "vocabulary": vocabulary,
            "selection": primary_sel,
            "spec": spec,
            "seed": seed,
        },
        ckpt_path,
    )
    np.savez_compressed(
        PREDICTION_DIR / f"E1v2_{name}_{stamp}.npz",
        y_true=y_test,
        y_pred=pred,
        subject=np.asarray(bundle["subjects"]["test"], dtype=str),
    )
    payload = {
        **config,
        "seconds": time.time() - started,
        "checkpoint": str(ckpt_path),
        "selection": primary_sel,
        "validation_history": history,
        "test": primary,
        "note": (
            "E1_v2 does not replace E1_broadband_20261207_110759. "
            "Test participants were not used to choose the checkpoint."
        ),
    }
    out = RESULTS_DIR / f"E1v2_{name}_{stamp}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", out, flush=True)
    saved = {"primary": out, "alternate": None}
    if alternate is not None:
        alternate_report, alternate_pred, alternate_sel = alternate
        alt_name = f"E1v2_{name}_select_balanced_accuracy_{stamp}"
        alt_path = RESULTS_DIR / f"{alt_name}.json"
        alt_payload = {
            **config,
            "ablation": f"{name}_select_balanced_accuracy",
            "question": "On the replicate trajectory, does selecting by validation balanced accuracy change the test score?",
            "seconds": payload["seconds"],
            "checkpoint": str(ckpt_path),
            "selection": alternate_sel,
            "validation_history": history,
            "test": alternate_report,
            "note": "Same training run as replicate. Only the checkpoint rule differs. Test labels were not used to choose it.",
        }
        alt_path.write_text(json.dumps(alt_payload, indent=2), encoding="utf-8")
        np.savez_compressed(
            PREDICTION_DIR / f"{alt_name}.npz",
            y_true=y_test,
            y_pred=alternate_pred,
            subject=np.asarray(bundle["subjects"]["test"], dtype=str),
        )
        saved["alternate"] = alt_path
        print("wrote", alt_path, flush=True)
    return saved


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ablation",
        nargs="+",
        default=["replicate", "classification_only", "balanced_batch", "class_contrastive", "inverse_frequency", "frequency_weighted_center"],
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    unknown = [name for name in args.ablation if name not in ABLATIONS]
    if unknown:
        raise SystemExit(f"Unknown ablations: {unknown}")
    device = configure_runtime(args.seed)
    print("device", device, flush=True)
    bundle = load_partitions(args.seed)
    print(
        "rows",
        {part: len(bundle["data"][part][1]) for part in ("train", "validation", "test")},
        "classes",
        len(bundle["vocabulary"]),
        flush=True,
    )
    for name in args.ablation:
        print("start", name, flush=True)
        run_ablation(bundle, name, args.epochs, args.batch_size, args.eval_batch_size, args.lr, args.seed, device)


if __name__ == "__main__":
    main()
