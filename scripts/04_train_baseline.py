"""E1: broadband EEG Transformer, subject-independent split.

Participants are partitioned before this script runs. The test participants
are used once, after checkpoint selection on the validation participants.

The objective is cosine classification against frozen word vectors, plus a
contrastive term on trials of the same word. The word-frequency prior is
reported as a baseline and is not added to the logits. No frequency-band
filter is applied.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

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
from models.metrics import (  # noqa: E402
    content_class_mask,
    content_word_report,
    ranking_metrics,
    reference_baselines,
    semantic_metrics,
    sparse_confusion,
    subject_report,
)
from models.paths import CHECKPOINT_DIR, RESULTS_DIR, SEMANTIC_PATH  # noqa: E402

RESEARCH_QUESTION = (
    "Does adaptive frequency-specific EEG representation learning improve "
    "word-level semantic decoding and generalisation to unseen participants "
    "compared with conventional broadband EEG Transformers?"
)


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


def augment(x: torch.Tensor) -> torch.Tensor:
    # Light noise only. Strong time masks were wiping a weak word-level effect.
    # x is (batch, time, channel), which matches the on-disk cache.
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
    """Pull different trials of the same word together."""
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


@torch.no_grad()
def collect(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits, embeddings, targets = [], [], []
    autocast = device.type == "cuda"
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=autocast):
            logit, embedding = model(x)
        logits.append(logit.float().cpu())
        embeddings.append(embedding.float().cpu())
        targets.append(y)
    return (
        torch.cat(logits).numpy(),
        torch.cat(embeddings).numpy(),
        torch.cat(targets).numpy(),
    )


def make_loader(x, y, batch_size, sampler=None, shuffle=False):
    dataset = TensorDataset(x, torch.from_numpy(np.asarray(y, dtype=np.int64)))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def train(args) -> None:
    device = configure_runtime(args.seed)
    print("device:", device)
    split = load_split()
    tables = read_tables()
    vocab_payload = build_vocabulary(tables, split)
    vocabulary = vocab_payload["vocabulary"]
    prototypes = np.load(SEMANTIC_PATH, allow_pickle=True)["vectors"].astype(np.float32)
    prototypes -= prototypes.mean(axis=0, keepdims=True)
    prototypes /= np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-8)

    def prepare(part: str):
        idx = indices_for(tables["subject"], split[part], tables["word"])
        y = encode_targets(tables["word"], idx, vocabulary)
        idx, y = in_vocabulary(idx, y)
        if args.max_rows and len(idx) > args.max_rows:
            choose = np.random.default_rng(args.seed).choice(len(idx), args.max_rows, replace=False)
            choose.sort()
            idx, y = idx[choose], y[choose]
        return idx, y

    train_idx, y_train = prepare("train")
    val_idx, y_val = prepare("validation")
    test_idx, y_test = prepare("test")
    content = content_class_mask(vocabulary)
    y_train_all = y_train
    train_keep = content[y_train]
    train_idx, y_train = train_idx[train_keep], y_train[train_keep]
    print(f"in-vocabulary rows train/val/test: {len(y_train_all)} {len(y_val)} {len(y_test)}")
    print(f"content-word training rows: {len(y_train)} of {len(y_train_all)}")
    print(f"classes: {len(vocabulary)} ({int(content.sum())} content)")

    ensure_eeg_cache()
    x_train, scale = materialize(train_idx)
    x_val, _ = materialize(val_idx, scale)
    x_test, _ = materialize(test_idx, scale)
    print(f"per-trial z-score, tensors: {tuple(x_train.shape)}")

    counts = np.bincount(y_train, minlength=len(vocabulary)).astype(np.float64)
    full_counts = np.bincount(y_train_all, minlength=len(vocabulary)).astype(np.float64)
    majority_index = int(full_counts.argmax())
    content_majority_index = int(counts.argmax())
    # Down-weight frequent words. A flat cross-entropy still spends almost
    # all of its gradient on "the" even after the class bias head is gone.
    class_weight = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    class_weight[counts == 0] = 0.0
    positive = class_weight > 0
    class_weight[positive] *= positive.sum() / class_weight[positive].sum()
    class_weight_t = torch.tensor(class_weight, dtype=torch.float32, device=device)
    train_loader = make_loader(x_train, y_train, args.batch_size, shuffle=True)
    val_loader = make_loader(x_val, y_val, args.eval_batch_size)
    test_loader = make_loader(x_test, y_test, args.eval_batch_size)

    model = BroadbandEEGTransformer(
        n_channels=x_train.shape[2],
        n_times=x_train.shape[1],
        n_classes=len(vocabulary),
        prototypes=torch.from_numpy(prototypes),
        d_model=args.d_model,
        n_heads=4,
        n_layers=args.layers,
        dropout=0.15,
        temperature=args.temperature,
    ).to(device)
    fused = device.type == "cuda"
    groups = [{"params": model.parameters(), "lr": args.lr, "weight_decay": 0.01, "lr_scale": 1.0}]
    try:
        opt = torch.optim.AdamW(groups, fused=fused)
    except TypeError:
        opt = torch.optim.AdamW(groups)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_content_top1 = -1.0
    best_state = None
    bad = 0
    history = []
    started = time.time()
    for epoch in range(args.epochs):
        lr = learning_rate(epoch, args.epochs, args.warmup, args.lr)
        for group in opt.param_groups:
            group["lr"] = lr * group["lr_scale"]
        model.train()
        total = seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x = augment(x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits, embedding = model(x)
            embedding = embedding.float()
            logits = logits.float()
            loss_ce = F.cross_entropy(logits, y, weight=class_weight_t)
            loss_con = contrastive_loss(embedding, y, temperature=args.temperature)
            loss_var = variance_loss(embedding)
            loss = loss_ce + args.contrastive_weight * loss_con + args.variance_weight * loss_var
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            total += float(loss.item()) * len(y)
            seen += len(y)
        val_logits, val_emb, val_y = collect(model, val_loader, device)
        val_rank = ranking_metrics(val_y, val_logits)
        val_content = content_word_report(val_y, val_logits, vocabulary)
        val_content_y = val_y[content[val_y]]
        val_sem = semantic_metrics(val_content_y, val_emb[content[val_y]], prototypes)
        content_score = val_content["content_candidate_set"]
        row = {
            "epoch": epoch + 1,
            "lr": lr,
            "train_loss": total / max(seen, 1),
            "val_top1": val_rank["top1"],
            "val_top5": val_rank["top5"],
            "val_balanced_accuracy": val_rank["balanced_accuracy"],
            "val_macro_f1": val_rank["macro_f1"],
            "val_cosine_gap": val_sem["mean_cosine_true_word"] - val_sem["mean_cosine_other_word"],
            "val_content_top1": content_score["top1"],
            "val_content_top5": content_score["top5"],
            "val_content_balanced_accuracy": content_score["balanced_accuracy"],
        }
        history.append(row)
        print(
            f"epoch {row['epoch']:02d} loss {row['train_loss']:.3f} "
            f"content_top1 {row['val_content_top1']:.4f} content_top5 {row['val_content_top5']:.4f} "
            f"content_bal {row['val_content_balanced_accuracy']:.4f} "
            f"content_gap {row['val_cosine_gap']:.4f}",
            flush=True,
        )
        score = row["val_content_top1"]
        if score > best_content_top1 + 1e-5:
            best_content_top1 = score
            bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if epoch + 1 >= args.min_epochs and bad >= args.patience:
            print(f"early stop at epoch {epoch + 1}")
            break

    if best_state is None:
        raise RuntimeError("Training produced no checkpoint.")
    model.load_state_dict(best_state)
    test_logits, test_emb, test_y = collect(model, test_loader, device)
    classification = ranking_metrics(test_y, test_logits)
    semantic = semantic_metrics(test_y, test_emb, prototypes)
    content_report = content_word_report(test_y, test_logits, vocabulary)
    baselines = reference_baselines(y_train_all, test_y, len(vocabulary))
    subjects = tables["subject"][test_idx]
    by_subject = subject_report(test_y, test_logits, subjects)
    confusions = sparse_confusion(test_y, np.argmax(test_logits, axis=1), vocabulary)
    restricted = np.array(test_logits, copy=True)
    restricted[:, ~content] = -1e9
    content_trials = content[test_y]
    content_pred = np.argmax(restricted[content_trials], axis=1)
    content_confusions = sparse_confusion(test_y[content_trials], content_pred, vocabulary)
    n_content_classes = int(content.sum())
    content_baselines = {
        "chance_top1": 1.0 / n_content_classes,
        "chance_top5": min(5, n_content_classes) / n_content_classes,
        "majority_word": vocabulary[content_majority_index],
        "majority_top1": float(np.mean(test_y[content_trials] == content_majority_index)),
    }

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    ckpt = CHECKPOINT_DIR / f"E1_broadband_{stamp}.pt"
    torch.save(
        {
            "model": best_state,
            "vocabulary": vocabulary,
            "scale": scale,
            "split": {k: split[k] for k in ("train", "validation", "test")},
            "args": vars(args),
        },
        ckpt,
    )
    payload = {
        "experiment": "E1",
        "research_question": RESEARCH_QUESTION,
        "hypotheses_tested": [],
        "note": "E1 establishes the broadband baseline. H1, H2, and H3 are not tested here.",
        "model": "BroadbandEEGTransformer",
        "filters_applied": False,
        "sampling_rate_hz": None,
        "split_rule": split.get("rule"),
        "split": {k: split[k] for k in ("train", "validation", "test")},
        "vocabulary_size": len(vocabulary),
        "rows": {
            "train_in_vocabulary": int(len(y_train_all)),
            "train_content": int(len(y_train)),
            "validation": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "closed_class_in_training_loss": False,
        "normalisation": "Per-trial per-channel z-score across time. No shared scale and no frequency filter.",
        "word_vectors": "Training-vocabulary mean removed, then each vector L2-normalised.",
        "objective": (
            "Cross-entropy on cosine-to-prototype logits for content-word trials only. "
            "Closed-class trials are left out of the loss. Inverse-sqrt class weights, "
            "a same-word contrastive term, and an embedding variance penalty remain. "
            "Checkpoint selected by validation content-word top-1 with function words "
            "removed from the candidate list."
        ),
        "checkpoint_metric": "validation content-candidate top-1",
        "best_validation_content_top1": best_content_top1,
        "min_train_count": vocab_payload.get("min_train_count"),
        "temperature": args.temperature,
        "contrastive_weight": args.contrastive_weight,
        "variance_weight": args.variance_weight,
        "majority_word": vocabulary[majority_index],
        "content_majority_word": vocabulary[content_majority_index],
        "test_classification": classification,
        "test_content_words": content_report,
        "content_baselines": content_baselines,
        "content_confusions": content_confusions,
        "test_semantic_retrieval": semantic,
        "baselines": baselines,
        "subject_wise_test": by_subject,
        "top_confusions": confusions,
        "history": history,
        "seconds": time.time() - started,
        "checkpoint": str(ckpt),
    }
    out = RESULTS_DIR / f"E1_broadband_{stamp}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("TEST", json.dumps({**classification, **semantic}, indent=2))
    print("CONTENT", json.dumps(content_report, indent=2))
    print("CONTENT_BASELINES", json.dumps(content_baselines, indent=2))
    print("CONTENT_CONFUSIONS", json.dumps(content_confusions[:12], indent=2))
    print("BASELINES", json.dumps(baselines, indent=2))
    print("wrote", out)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("quick", "standard"), default="standard")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--contrastive-weight", type=float, default=1.0)
    parser.add_argument("--variance-weight", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--min-epochs", type=int, default=15)
    parser.add_argument("--max-rows", type=int, default=0, help="Cap each split. 0 uses every in-vocabulary row.")
    args = parser.parse_args()
    if args.profile == "quick":
        args.epochs = args.epochs or 1
        args.batch_size = args.batch_size or 128
        args.max_rows = args.max_rows or 4000
        args.min_epochs = 1
        args.patience = 1
        args.warmup = 0
    else:
        args.epochs = args.epochs or 20
        args.batch_size = args.batch_size or 256
    return args


if __name__ == "__main__":
    train(parse_args())
