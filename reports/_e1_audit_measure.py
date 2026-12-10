"""Read-only measurements for the E1 audit.

Does not write checkpoints, does not update vocabulary, and does not train.
Prints a JSON object to stdout.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.broadband import BroadbandEEGTransformer  # noqa: E402
from models.data import (  # noqa: E402
    encode_targets,
    indices_for,
    in_vocabulary,
    load_split,
    materialize,
    read_tables,
)
from models.metrics import CLOSED_CLASS, ranking_metrics, semantic_metrics  # noqa: E402
from models.paths import RESULTS_DIR, SEMANTIC_PATH, VOCAB_PATH  # noqa: E402

CKPT = ROOT / "checkpoints" / "E1_broadband_20261207_110759.pt"
RESULT = RESULTS_DIR / "E1_broadband_20261207_110759.json"


def entropy(counts: np.ndarray) -> float:
    p = counts.astype(np.float64)
    p = p[p > 0]
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


def prediction_summary(y: np.ndarray, logits: np.ndarray, vocabulary: list[str]) -> dict:
    pred = np.argmax(logits, axis=1)
    counts = np.bincount(pred, minlength=len(vocabulary))
    true_counts = np.bincount(y, minlength=len(vocabulary))
    the = vocabulary.index("the")
    present = np.unique(y)
    tp = np.bincount(y[pred == y], minlength=len(vocabulary))
    recall = np.zeros(len(vocabulary))
    precision = np.zeros(len(vocabulary))
    for i in range(len(vocabulary)):
        if true_counts[i]:
            recall[i] = tp[i] / true_counts[i]
        if counts[i]:
            precision[i] = tp[i] / counts[i]
    top_pred = np.argsort(-counts)[:15]
    top_true = np.argsort(-true_counts)[:10]
    order = np.argsort(-counts)
    return {
        "n": int(len(y)),
        "unique_predicted": int(np.sum(counts > 0)),
        "unique_true": int(np.sum(true_counts > 0)),
        "pct_predicted_the": float(counts[the] / len(y)),
        "pct_true_the": float(true_counts[the] / len(y)),
        "prediction_entropy_nats": entropy(counts),
        "true_entropy_nats": entropy(true_counts),
        "max_entropy_nats": float(np.log(len(vocabulary))),
        "top1": float(np.mean(pred == y)),
        "recall_the": float(recall[the]),
        "precision_the": float(precision[the]),
        "n_classes_with_recall_gt_0": int(np.sum(recall > 0)),
        "mean_recall_present": float(recall[present].mean()),
        "top_predicted": [
            {
                "word": vocabulary[int(i)],
                "count": int(counts[i]),
                "pct": float(counts[i] / len(y)),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "true_count": int(true_counts[i]),
            }
            for i in top_pred
        ],
        "top_true": [
            {"word": vocabulary[int(i)], "count": int(true_counts[i]), "recall": float(recall[i])}
            for i in top_true
        ],
        "pred_counts_desc": [int(counts[i]) for i in order if counts[i] > 0][:30],
    }


def main() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tables = read_tables()
    split = load_split()
    vocab_payload = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    vocabulary = vocab_payload["vocabulary"]
    saved = np.load(SEMANTIC_PATH, allow_pickle=True)
    saved_words = [str(w) for w in saved["words"].tolist()]
    raw_vectors = saved["vectors"].astype(np.float32)
    prototypes = raw_vectors.copy()
    prototypes -= prototypes.mean(axis=0, keepdims=True)
    prototypes /= np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-8)

    parts = {}
    overlap = {}
    assigned = []
    for part in ("train", "validation", "test"):
        assigned.extend(split[part])
    subject_set = set(tables["subject"].tolist())
    for part in ("train", "validation", "test"):
        idx = indices_for(tables["subject"], split[part], tables["word"])
        y = encode_targets(tables["word"], idx, vocabulary)
        idx, y = in_vocabulary(idx, y)
        parts[part] = (idx, y)
    sets = {k: set(v) for k, v in split.items() if k in ("train", "validation", "test")}
    pair_keys = list(
        zip(
            tables["subject"].tolist(),
            tables["sentence_id"].tolist(),
            tables["word_id"].tolist(),
        )
    )
    train_sentences = set(tables["sentence_id"][np.isin(tables["subject"], split["train"])].tolist())
    test_rows = np.isin(tables["subject"], split["test"])
    test_sentence_overlap = float(np.mean(np.isin(tables["sentence_id"][test_rows], list(train_sentences))))

    counts = {w: int(vocab_payload["train_counts"][w]) for w in vocabulary}
    n_c = np.array([counts[w] for w in vocabulary], dtype=np.float64)
    inv_sqrt = 1.0 / np.sqrt(n_c)
    inv_sqrt *= len(vocabulary) / inv_sqrt.sum()
    inv_freq = 1.0 / n_c
    inv_freq *= len(vocabulary) / inv_freq.sum()
    mass_sqrt = n_c * (1.0 / np.sqrt(n_c))
    mass_freq = n_c * (1.0 / n_c)
    the = vocabulary.index("the")

    # Prototype geometry.
    sim = prototypes @ prototypes.T
    np.fill_diagonal(sim, -np.inf)
    nn = np.argmax(sim, axis=1)
    the_order = np.argsort(-sim[the])[:8]
    # Restore diagonal for anisotropy.
    gram = prototypes @ prototypes.T
    evals = np.linalg.eigvalsh(gram / len(vocabulary))
    evals = np.sort(evals)[::-1]

    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = BroadbandEEGTransformer(
        n_channels=105,
        n_times=250,
        n_classes=len(vocabulary),
        prototypes=torch.from_numpy(prototypes),
        d_model=128,
        n_heads=4,
        n_layers=3,
        dropout=0.15,
        temperature=0.1,
    )
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    proto_diff = float(torch.max(torch.abs(model.prototypes - torch.from_numpy(prototypes))).item())
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    proto_grad = bool(model.prototypes.requires_grad)
    with torch.no_grad():
        dummy = torch.zeros(2, 250, 105)
        logits, emb = model(dummy)
        hidden_tokens = model.stem(dummy.transpose(1, 2))
    model.to(device)

    def run_split(name: str):
        idx, y = parts[name]
        x, _ = materialize(idx)
        loader_x = x
        outs_l, outs_e = [], []
        model.eval()
        bs = 256
        with torch.no_grad():
            for start in range(0, len(y), bs):
                batch = loader_x[start : start + bs].to(device)
                logit, embedding = model(batch)
                outs_l.append(logit.float().cpu())
                outs_e.append(embedding.float().cpu())
        return torch.cat(outs_l).numpy(), torch.cat(outs_e).numpy(), y

    val_logits, val_emb, y_val = run_split("validation")
    test_logits, test_emb, y_test = run_split("test")

    def embedding_stats(emb: np.ndarray) -> dict:
        norms = np.linalg.norm(emb, axis=1)
        centered = emb - emb.mean(axis=0, keepdims=True)
        # Sample pairwise cosine.
        rng = np.random.default_rng(0)
        take = rng.choice(len(emb), size=min(800, len(emb)), replace=False)
        sample = emb[take]
        sample = sample / np.maximum(np.linalg.norm(sample, axis=1, keepdims=True), 1e-8)
        gram_s = sample @ sample.T
        iu = np.triu_indices(len(sample), k=1)
        var = emb.var(axis=0)
        return {
            "norm_mean": float(norms.mean()),
            "norm_std": float(norms.std()),
            "norm_min": float(norms.min()),
            "finite": bool(np.isfinite(emb).all() and np.isfinite(val_logits).all()),
            "per_dim_std_mean": float(np.sqrt(var).mean()),
            "per_dim_std_min": float(np.sqrt(var).min()),
            "variance_hinge_target": float(emb.shape[1] ** -0.5),
            "mean_pairwise_cosine": float(gram_s[iu].mean()),
            "pairwise_cosine_p05": float(np.quantile(gram_s[iu], 0.05)),
            "pairwise_cosine_p95": float(np.quantile(gram_s[iu], 0.95)),
            "embedding_mean_norm": float(np.linalg.norm(emb.mean(axis=0))),
            "centered_singular_top": [float(s) for s in np.linalg.svd(centered, compute_uv=False)[:5]],
        }

    def cosine_variants(y: np.ndarray, emb: np.ndarray) -> dict:
        emb_n = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
        scores = emb_n @ prototypes.T
        true = scores[np.arange(len(y)), y]
        rolled = scores[np.arange(len(y)), np.roll(y, 1)]
        # Mean cosine to all other classes.
        other = (scores.sum(axis=1) - true) / (scores.shape[1] - 1)
        same_as_roll = float(np.mean(y == np.roll(y, 1)))
        mean_dir = emb_n.mean(axis=0)
        mean_dir = mean_dir / (np.linalg.norm(mean_dir) + 1e-8)
        nearest = np.argsort(-(mean_dir @ prototypes.T))[:8]
        return {
            "mean_true": float(true.mean()),
            "mean_roll1_other": float(rolled.mean()),
            "gap_roll1": float(true.mean() - rolled.mean()),
            "mean_all_other_classes": float(other.mean()),
            "gap_all_other_classes": float(true.mean() - other.mean()),
            "fraction_roll1_same_word": same_as_roll,
            "nearest_prototypes_to_mean_embedding": [vocabulary[int(i)] for i in nearest],
            "cosine_of_mean_embedding_to_those": [float(mean_dir @ prototypes[int(i)]) for i in nearest],
        }

    # Loss components on one seeded training batch, no augmentation, no step.
    idx_tr, y_tr = parts["train"]
    x_tr, _ = materialize(idx_tr[:2048])
    g = torch.Generator().manual_seed(42)
    choice = torch.randperm(len(y_tr[:2048]), generator=g)[:256]
    xb = x_tr[choice].to(device)
    yb = torch.tensor(y_tr[:2048][choice.numpy()], dtype=torch.long, device=device)
    class_weight = torch.tensor(inv_sqrt, dtype=torch.float32, device=device)
    model.train()
    logits_b, emb_b = model(xb)
    logits_b = logits_b.float()
    emb_b = emb_b.float()
    loss_ce = F.cross_entropy(logits_b, yb, weight=class_weight)
    # Contrastive, copied from the training script's mathematical form.
    temperature = 0.1
    clogits = emb_b @ emb_b.T / temperature
    clogits = clogits - clogits.max(dim=1, keepdim=True).values.detach()
    eye = torch.eye(clogits.size(0), device=device, dtype=torch.bool)
    clogits = clogits.masked_fill(eye, -1e4)
    match = (yb[:, None] == yb[None, :]) & ~eye
    positive = match.sum(dim=1)
    log_prob = clogits - torch.logsumexp(clogits, dim=1, keepdim=True)
    keep = positive > 0
    mean_log_prob = (log_prob * match).sum(dim=1) / positive.clamp(min=1)
    loss_con = -mean_log_prob[keep].mean()
    target = emb_b.shape[1] ** -0.5
    loss_var = torch.relu(target - emb_b.std(dim=0)).mean()
    # Who contributes contrastive positives.
    y_np = yb.detach().cpu().numpy()
    keep_np = keep.detach().cpu().numpy()
    pos_counts = Counter(y_np[keep_np].tolist())
    n_pos_terms = int(positive[keep].sum().item()) if torch.any(keep) else 0
    the_pos_terms = int(positive[yb == the].sum().item()) if torch.any(yb == the) else 0

    # Gradient check. Prototypes must stay frozen.
    opt_loss = loss_ce + loss_con + 0.1 * loss_var
    model.zero_grad(set_to_none=True)
    opt_loss.backward()
    grad_norm = {}
    for name, param in model.named_parameters():
        if param.grad is None:
            grad_norm[name] = None
        else:
            grad_norm[name] = float(param.grad.detach().float().norm().item())
    groups = {
        "stem": 0.0,
        "encoder": 0.0,
        "emb": 0.0,
        "bypass": 0.0,
        "pos": 0.0,
    }
    for name, value in grad_norm.items():
        if value is None:
            continue
        if name.startswith("stem"):
            groups["stem"] += value ** 2
        elif name.startswith("encoder"):
            groups["encoder"] += value ** 2
        elif name.startswith("emb"):
            groups["emb"] += value ** 2
        elif name.startswith("bypass"):
            groups["bypass"] += value ** 2
        elif name.startswith("pos"):
            groups["pos"] += value ** 2
    groups = {k: float(v ** 0.5) for k, v in groups.items()}

    # Expected contrastive coverage under random batches.
    p = n_c / n_c.sum()
    # P(count>=2) for binomial(256, p). Use Poisson approximation for rare, exact-ish via scipy if present.
    from math import exp

    def p_at_least_two(prob: float, n: int = 256) -> float:
        # Poisson lambda = n*prob is accurate for small prob; for large prob use normal-free recursive.
        lam = n * prob
        if lam > 40:
            return 1.0
        p0 = exp(-lam)
        p1 = p0 * lam
        return 1.0 - p0 - p1

    coverage = np.array([p_at_least_two(float(pi)) for pi in p])
    expected_positive_mass = n_c * coverage  # proxy: class appears often enough to enter the loss
    # Better proxy: expected number of samples that have a partner ~ n_batch * (1 - (1-p)^(n-1)) * P(another)
    # Use simulation.
    rng = np.random.default_rng(42)
    sim_mass = np.zeros(len(vocabulary))
    trials = 200
    for _ in range(trials):
        draw = rng.choice(len(vocabulary), size=256, p=p)
        c = np.bincount(draw, minlength=len(vocabulary))
        sim_mass += c * (c >= 2)
    sim_mass /= trials

    history = json.loads(RESULT.read_text(encoding="utf-8"))["history"]
    gap = np.array([row["val_cosine_gap"] for row in history])
    top1 = np.array([row["val_top1"] for row in history])
    top5 = np.array([row["val_top5"] for row in history])
    ba = np.array([row["val_balanced_accuracy"] for row in history])
    f1 = np.array([row["val_macro_f1"] for row in history])

    def corr(a, b):
        if a.std() < 1e-12 or b.std() < 1e-12:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    reported = json.loads(RESULT.read_text(encoding="utf-8"))
    recomputed = ranking_metrics(y_test, test_logits)
    recomputed_sem = semantic_metrics(y_test, test_emb, prototypes)
    subjects = tables["subject"][parts["test"][0]]

    # Finite logits and argmax agreement with saved top1.
    payload = {
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "dataset": {
            "n": int(tables["n"]),
            "n_channels": int(tables["n_channels"]),
            "n_times": int(tables["n_times"]),
            "n_subjects": int(len(subject_set)),
            "subjects_sorted": sorted(subject_set),
            "split_disjoint": len(sets["train"] & sets["validation"]) == 0
            and len(sets["train"] & sets["test"]) == 0
            and len(sets["validation"] & sets["test"]) == 0,
            "split_covers_all": set(assigned) == subject_set,
            "empty_words": int(np.sum(tables["word"] == "")),
            "unique_nonempty_words": int(len(set(tables["word"].tolist()) - {""})),
            "duplicate_subject_sentence_word_keys": int(len(pair_keys) - len(set(pair_keys))),
            "in_vocab_rows": {k: int(len(v[1])) for k, v in parts.items()},
            "test_sentence_id_overlap_with_train": test_sentence_overlap,
            "vocab_matches_saved_vectors": saved_words == vocabulary,
            "vocab_built_from_train_subjects_only": vocab_payload["train"] == split["train"],
            "min_train_count": vocab_payload["min_train_count"],
            "n_missing_vectors": vocab_payload["n_missing_vectors"],
            "closed_class_in_vocab": int(sum(w in CLOSED_CLASS for w in vocabulary)),
        },
        "checkpoint": {
            "keys": sorted(ckpt.keys()),
            "missing_state": missing,
            "unexpected_state": unexpected,
            "prototype_max_abs_diff_vs_rebuilt": proto_diff,
            "n_params": int(n_params),
            "n_trainable": int(n_trainable),
            "prototypes_require_grad": proto_grad,
            "dummy_logits_shape": list(logits.shape),
            "dummy_embedding_shape": list(emb.shape),
            "dummy_token_shape": list(hidden_tokens.shape),
            "dummy_logits_finite": bool(torch.isfinite(logits).all()),
            "pos_shape": list(model.pos.shape),
        },
        "class_weights": {
            "the_count": int(n_c[the]),
            "the_inv_sqrt_weight": float(inv_sqrt[the]),
            "median_inv_sqrt_weight": float(np.median(inv_sqrt)),
            "rare20_inv_sqrt_weight": float(inv_sqrt[n_c == 20][0]) if np.any(n_c == 20) else None,
            "the_share_of_inv_sqrt_loss_mass": float(mass_sqrt[the] / mass_sqrt.sum()),
            "top10_share_of_inv_sqrt_loss_mass": float(np.sort(mass_sqrt)[-10:].sum() / mass_sqrt.sum()),
            "the_share_of_inv_freq_loss_mass": float(mass_freq[the] / mass_freq.sum()),
            "n_classes": int(len(vocabulary)),
        },
        "contrastive_sampling": {
            "simulated_batches": trials,
            "the_share_of_samples_that_have_a_positive": float(sim_mass[the] / sim_mass.sum()),
            "top10_share": float(np.sort(sim_mass)[-10:].sum() / sim_mass.sum()),
            "classes_with_expected_paired_samples_lt_0_1": int(np.sum(sim_mass < 0.1)),
            "batch_probe": {
                "loss_ce": float(loss_ce.item()),
                "loss_contrastive": float(loss_con.item()),
                "loss_variance": float(loss_var.item()),
                "weighted_sum_as_trained": float((loss_ce + loss_con + 0.1 * loss_var).item()),
                "samples_with_a_positive": int(keep.sum().item()),
                "positive_pair_slots": n_pos_terms,
                "the_positive_pair_slots": the_pos_terms,
                "unique_classes_in_batch": int(len(set(y_np.tolist()))),
                "unique_classes_contributing_to_contrastive": int(len(pos_counts)),
            },
        },
        "gradients": groups,
        "prototype_geometry": {
            "mean_offdiag_cosine": float(
                (np.sum(prototypes @ prototypes.T) - len(vocabulary)) / (len(vocabulary) * (len(vocabulary) - 1))
            ),
            "the_nearest": [
                {"word": vocabulary[int(i)], "cosine": float(sim[the, int(i)])} for i in the_order
            ],
            "top_eigenvalue_fractions": [float(v / evals.sum()) for v in evals[:5]],
        },
        "validation_predictions": prediction_summary(y_val, val_logits, vocabulary),
        "test_predictions": prediction_summary(y_test, test_logits, vocabulary),
        "validation_embeddings": embedding_stats(val_emb),
        "test_embeddings": embedding_stats(test_emb),
        "validation_cosine_definitions": cosine_variants(y_val, val_emb),
        "test_cosine_definitions": cosine_variants(y_test, test_emb),
        "recomputed_test_ranking": recomputed,
        "recomputed_test_semantic": recomputed_sem,
        "saved_test_classification": reported["test_classification"],
        "saved_test_semantic": reported["test_semantic_retrieval"],
        "subject_counts_test": {s: int(np.sum(subjects == s)) for s in sorted(set(subjects.tolist()))},
        "checkpoint_history": {
            "selected_epoch_by_max_gap": int(np.argmax(gap) + 1),
            "epoch_max_top1": int(np.argmax(top1) + 1),
            "epoch_max_top5": int(np.argmax(top5) + 1),
            "epoch_max_balanced_accuracy": int(np.argmax(ba) + 1),
            "epoch_max_macro_f1": int(np.argmax(f1) + 1),
            "corr_gap_top1": corr(gap, top1),
            "corr_gap_top5": corr(gap, top5),
            "corr_gap_balanced_accuracy": corr(gap, ba),
            "corr_gap_macro_f1": corr(gap, f1),
            "gap_at_selected": float(gap.max()),
            "top1_at_selected": float(top1[np.argmax(gap)]),
            "top1_at_best_top1": float(top1.max()),
            "ba_at_selected": float(ba[np.argmax(gap)]),
            "ba_at_best_ba": float(ba.max()),
            "f1_at_selected": float(f1[np.argmax(gap)]),
            "f1_at_best_f1": float(f1.max()),
        },
    }
    # Fix finite flag to be split-specific. embedding_stats used val_logits by mistake for both.
    payload["validation_embeddings"]["finite"] = bool(np.isfinite(val_emb).all() and np.isfinite(val_logits).all())
    payload["test_embeddings"]["finite"] = bool(np.isfinite(test_emb).all() and np.isfinite(test_logits).all())
    json.dump(payload, sys.stdout, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
