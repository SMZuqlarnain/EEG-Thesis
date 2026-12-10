"""Read-only checks for the E1_v2 follow-up. No training and no test-based selection."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))

from e1_v2.losses import class_weights, contrastive_loss, total_loss, variance_loss  # noqa: E402
from e1_v2.train import prepare_prototypes  # noqa: E402
from models.broadband import BroadbandEEGTransformer  # noqa: E402
from models.data import (  # noqa: E402
    encode_targets,
    indices_for,
    in_vocabulary,
    load_split,
    materialize,
    read_tables,
)
from models.paths import RESULTS_DIR, SEMANTIC_PATH, VOCAB_PATH  # noqa: E402

RESULTS = sorted(RESULTS_DIR.glob("E1v2_*.json"))


def history_table(payload):
    history = payload["validation_history"]
    keys = {
        "val_cosine_gap": "gap",
        "val_mrr": "mrr",
        "val_top1": "top1",
        "val_top5": "top5",
        "val_balanced_accuracy": "ba",
        "val_macro_f1": "macro_f1",
    }
    rows = []
    for metric, short in keys.items():
        values = np.array([row[metric] for row in history])
        epoch = int(values.argmax() + 1)
        chosen = history[epoch - 1]
        rows.append(
            {
                "rule": short,
                "epoch": epoch,
                "top1": chosen["val_top1"],
                "top5": chosen["val_top5"],
                "ba": chosen["val_balanced_accuracy"],
                "macro_f1": chosen["val_macro_f1"],
                "mrr": chosen["val_mrr"],
                "gap": chosen["val_cosine_gap"],
            }
        )
    saved = payload["selection"]["checkpoint_epoch"]
    at_saved = history[saved - 1]
    return rows, at_saved


def recall_rows(vocabulary, recall, true_counts, pred_counts, train_counts):
    hit = np.flatnonzero(recall > 0)
    order = hit[np.argsort(-recall[hit])]
    out = []
    for i in order:
        out.append(
            {
                "word": vocabulary[int(i)],
                "recall": float(recall[i]),
                "test_count": int(true_counts[i]),
                "predicted": int(pred_counts[i]),
                "train_count": int(train_counts[vocabulary[int(i)]]),
            }
        )
    return out


def main():
    vocab_payload = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    vocabulary = vocab_payload["vocabulary"]
    train_counts = vocab_payload["train_counts"]
    tables = read_tables()
    split = load_split()
    idx = indices_for(tables["subject"], split["test"], tables["word"])
    y_ref = encode_targets(tables["word"], idx, vocabulary)
    idx, y_ref = in_vocabulary(idx, y_ref)
    print("vocab", len(vocabulary), "the_index", vocabulary.index("the"))
    print("test classes present", int(len(np.unique(y_ref))), "of", len(vocabulary))

    val_idx = indices_for(tables["subject"], split["validation"], tables["word"])
    y_val = encode_targets(tables["word"], val_idx, vocabulary)
    val_idx, y_val = in_vocabulary(val_idx, y_val)
    print("val classes present", int(len(np.unique(y_val))), "of", len(vocabulary))

    # Balanced-batch pair coverage, analytical simulation.
    counts = np.array([train_counts[w] for w in vocabulary], dtype=np.float64)
    rng = np.random.default_rng(0)
    p = (1.0 / counts)
    p = p / p.sum()
    pair_slots = np.zeros(len(vocabulary))
    classes_used = []
    for _ in range(200):
        draw = rng.choice(len(vocabulary), size=256, p=p)
        c = np.bincount(draw, minlength=len(vocabulary))
        pair_slots += c * (c >= 2)
        classes_used.append(int(np.sum(c >= 2)))
    print(
        "balanced batch mean classes with a positive",
        float(np.mean(classes_used)),
        "the pair-sample share",
        float(pair_slots[vocabulary.index("the")] / pair_slots.sum()),
    )

    natural_p = counts / counts.sum()
    natural_slots = np.zeros(len(vocabulary))
    natural_used = []
    for _ in range(200):
        draw = rng.choice(len(vocabulary), size=256, p=natural_p)
        c = np.bincount(draw, minlength=len(vocabulary))
        natural_slots += c * (c >= 2)
        natural_used.append(int(np.sum(c >= 2)))
    print(
        "natural batch mean classes with a positive",
        float(np.mean(natural_used)),
        "the pair-sample share",
        float(natural_slots[vocabulary.index("the")] / natural_slots.sum()),
    )

    for path in RESULTS:
        payload = json.loads(path.read_text(encoding="utf-8"))
        name = payload["ablation"]
        cls = payload["test"]["classification"]
        sem = payload["test"]["semantic"]
        pred = payload["test"]["predictions"]
        rules, saved = history_table(payload)
        print("\n==", name)
        print(
            "saved_epoch",
            payload["selection"]["checkpoint_epoch"],
            "logit_top1",
            round(cls["top1"], 6),
            "semantic_top1",
            round(sem["semantic_top1"], 6),
            "top1_match",
            abs(cls["top1"] - sem["semantic_top1"]) < 1e-12,
            "top5",
            round(cls["top5"], 6),
            "semantic_top5",
            round(sem["semantic_top5"], 6),
            "n_classes_field",
            cls.get("balanced_accuracy_all_classes"),
        )
        print(
            "macro_present",
            cls["macro_f1_present"],
            "macro_all",
            cls["macro_f1_all_classes"],
            "ba",
            cls["balanced_accuracy"],
            "ba_all",
            cls["balanced_accuracy_all_classes"],
        )
        print("validation rules (metrics are validation, at the epoch that maximises that rule):")
        for row in rules:
            print(
                f"  {row['rule']:8} ep {row['epoch']:02d} top1 {row['top1']:.4f} top5 {row['top5']:.4f} "
                f"ba {row['ba']:.5f} macro {row['macro_f1']:.6f} mrr {row['mrr']:.4f} gap {row['gap']:+.5f}"
            )
        print(
            "epoch1",
            {k: round(payload["validation_history"][0][k], 5) for k in ("val_top1", "val_top5", "val_balanced_accuracy", "val_macro_f1", "val_mrr", "val_cosine_gap")},
        )
        print(
            "final_train",
            {k: round(payload["validation_history"][-1][k], 5) for k in ("train_loss", "train_ce", "train_contrastive", "train_variance")},
        )
        recall = np.array(pred["per_class_recall"])
        counts_pred = np.array(pred["prediction_counts"])
        true_counts = np.bincount(y_ref, minlength=len(vocabulary))
        print(
            "unique",
            pred["unique_predicted"],
            "pct_the",
            round(pred["majority_prediction_pct"], 4),
            "entropy",
            round(pred["prediction_entropy_nats"], 3),
            "recall>0",
            pred["n_classes_with_recall_gt_0"],
            "mean_recall_supported",
            round(float(recall[true_counts > 0].mean()), 6),
        )
        print(" hits", recall_rows(vocabulary, recall, true_counts, counts_pred, train_counts)[:12])
        print(" top_pred", pred["top_predicted"][:8])

    # Sklearn warning source on one saved prediction file, subject slice.
    loaded = np.load(RESULTS_DIR / "predictions" / "E1v2_replicate_20261207_115006.npz")
    y = loaded["y_true"]
    yhat = loaded["y_pred"]
    subjects = loaded["subject"]
    assert np.array_equal(y, y_ref)
    print("\npred index range", int(yhat.min()), int(yhat.max()), "y range", int(y.min()), int(y.max()))
    print("pred outside vocab", int(np.sum((yhat < 0) | (yhat >= len(vocabulary)))))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for subject in sorted(set(subjects.tolist())):
            mask = subjects == subject
            balanced_accuracy_score(y[mask], yhat[mask])
            f1_score(y[mask], yhat[mask], average="weighted", zero_division=0)
            f1_score(y[mask], yhat[mask], labels=np.unique(y[mask]), average="macro", zero_division=0)
        f1_score(y, yhat, labels=np.arange(len(vocabulary)), average="macro", zero_division=0)
        f1_score(y, yhat, average="weighted", zero_division=0)
    print("warning count", len(caught))
    for item in caught:
        print(" warn", item.category.__name__, str(item.message)[:140])
    extra = []
    for subject in sorted(set(subjects.tolist())):
        mask = subjects == subject
        true_set = set(y[mask].tolist())
        pred_set = set(yhat[mask].tolist())
        extra.append((subject, len(pred_set - true_set), len(true_set)))
    print("predicted classes absent from that subject's labels", extra)

    # Gradients at the saved checkpoints. One natural training batch, no update.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = np.load(SEMANTIC_PATH, allow_pickle=True)["vectors"].astype(np.float32)
    train_idx = indices_for(tables["subject"], split["train"], tables["word"])
    y_train = encode_targets(tables["word"], train_idx, vocabulary)
    train_idx, y_train = in_vocabulary(train_idx, y_train)
    x_train, _ = materialize(train_idx)
    g = torch.Generator().manual_seed(42)
    choice = torch.randperm(len(y_train), generator=g)[:256]
    xb = x_train[choice].to(device)
    yb = torch.tensor(y_train[choice.numpy()], dtype=torch.long, device=device)
    weight = class_weights(np.bincount(y_train, minlength=len(vocabulary)), "inv_sqrt").to(device)
    specs = {
        "replicate": ("E1v2_replicate_20261207_115006.pt", "uniform", 1.0, 0.1, "sample"),
        "classification_only": ("E1v2_classification_only_20261207_115328.pt", "uniform", 0.0, 0.0, "sample"),
        "class_contrastive": ("E1v2_class_contrastive_20261207_120113.pt", "uniform", 1.0, 0.1, "class"),
    }
    for name, (ckpt_name, center, cw, vw, reduction) in specs.items():
        prototypes = prepare_prototypes(raw, np.bincount(y_train, minlength=len(vocabulary)), center)
        model = BroadbandEEGTransformer(
            105, 250, len(vocabulary), torch.from_numpy(prototypes), d_model=128, n_heads=4, n_layers=3, dropout=0.15, temperature=0.1
        ).to(device)
        state = torch.load(ROOT / "checkpoints" / ckpt_name, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        model.train()
        logits, embedding = model(xb)
        loss, loss_ce, loss_con, loss_var = total_loss(
            logits.float(), embedding.float(), yb, weight, 0.1, cw, vw, reduction
        )
        # Functional terms, even when a run multiplied one of them by zero.
        functional_con = contrastive_loss(embedding.float(), yb, 0.1, reduction)
        functional_var = variance_loss(embedding.float())
        groups = {}
        for label, term in (("ce", loss_ce), ("contrastive", functional_con), ("variance", functional_var)):
            model.zero_grad(set_to_none=True)
            term.backward(retain_graph=True)
            buckets = {"stem": 0.0, "encoder": 0.0, "emb": 0.0, "bypass": 0.0, "pos": 0.0}
            for pname, param in model.named_parameters():
                if param.grad is None:
                    continue
                value = float(param.grad.detach().float().norm().item())
                key = pname.split(".")[0]
                if key in buckets:
                    buckets[key] += value ** 2
            groups[label] = {k: float(v ** 0.5) for k, v in buckets.items()}
        print(
            "\nGRAD",
            name,
            "ce",
            round(float(loss_ce), 4),
            "con_in_objective",
            round(float(loss_con), 4),
            "con_functional",
            round(float(functional_con), 4),
            "var_functional",
            round(float(functional_var), 4),
            "var_weight",
            vw,
            "total_as_trained",
            round(float(loss), 4),
        )
        for label, buckets in groups.items():
            print(" ", label, {k: round(v, 4) for k, v in buckets.items()})
        print(" prototypes_require_grad", bool(model.prototypes.requires_grad))


if __name__ == "__main__":
    main()
