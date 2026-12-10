"""S3 final check: shuffled training labels, validation-selected checkpoint, one test evaluation."""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common import classification_metrics, load_context, normalize_epochs, open_cache, partition_indices, seed_all, write_result
from models.broadband import BroadbandEEGTransformer
from models.data import normalize_word


class EpochDataset(Dataset):
    def __init__(self, cache, indices, labels):
        self.cache, self.indices, self.labels = cache, np.asarray(indices), np.asarray(labels)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x = normalize_epochs(self.cache[int(self.indices[i])][None])[0]
        return torch.from_numpy(x), int(self.labels[i])


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    logits, targets = [], []
    for x, y in loader:
        logits.append(model(x.to(device))[0].float().cpu())
        targets.append(y)
    return torch.cat(logits).numpy(), torch.cat(targets).numpy()


def main():
    seed = 42
    seed_all(seed)
    started = time.time()
    ctx = load_context()
    train_idx, train_y = partition_indices(ctx, "train")
    val_idx, val_y = partition_indices(ctx, "validation")
    test_idx, test_y = partition_indices(ctx, "test")
    # Only training labels are permuted. Validation/test labels stay attached to EEG.
    shuffled_y = train_y[np.random.default_rng(seed).permutation(len(train_y))]
    cache = open_cache(ctx)
    train_loader = DataLoader(EpochDataset(cache, train_idx, shuffled_y), batch_size=256, shuffle=True,
                              generator=torch.Generator().manual_seed(seed), num_workers=0)
    val_loader = DataLoader(EpochDataset(cache, val_idx, val_y), batch_size=512, shuffle=False, num_workers=0)
    test_loader = DataLoader(EpochDataset(cache, test_idx, test_y), batch_size=512, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BroadbandEEGTransformer(
        n_channels=ctx["tables"]["n_channels"], n_times=ctx["tables"]["n_times"],
        n_classes=len(ctx["vocabulary"]), prototypes=torch.from_numpy(ctx["prototypes"]),
        d_model=128, n_heads=4, n_layers=3, dropout=0.0, temperature=0.1,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    history, best_val_mrr, best_state = [], -1.0, None
    for epoch in range(1, 7):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_logits, _ = evaluate(model, val_loader, device)
        val_metrics = classification_metrics(val_y, val_logits, len(ctx["vocabulary"]))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "validation": val_metrics})
        if val_metrics["mrr"] > best_val_mrr:
            best_val_mrr = val_metrics["mrr"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test_logits, _ = evaluate(model, test_loader, device)
    test_metrics = classification_metrics(test_y, test_logits, len(ctx["vocabulary"]))
    train_counts = np.bincount(train_y, minlength=len(ctx["vocabulary"]))
    baseline_logits = np.broadcast_to(train_counts, (len(test_y), len(train_counts)))
    test_majority = classification_metrics(test_y, baseline_logits, len(ctx["vocabulary"]))
    predictions = np.argmax(test_logits, axis=1)
    vocabulary = ctx["vocabulary"]
    payload = {
        "check": "S3", "labels_permuted_within_training_rows": True,
        "split_evaluated": "original alphabetical subject-disjoint test partition; two subjects YSL/YTL",
        "test_used_for_tuning": False, "checkpoint_selection": "highest validation MRR from the fixed six-epoch control schedule",
        "criterion": "Shuffled-label test retrieval should approach the training-frequency-ranked majority baseline.",
        "best_validation_mrr": best_val_mrr,
        "test_metrics": test_metrics, "training_majority_baseline": test_majority,
        "predicted_word_counts": {vocabulary[int(i)]: int((predictions == i).sum()) for i in np.unique(predictions)},
        "history": history,
        "config": {"seed": seed, "epochs": 6, "batch_size": 256, "lr": 1e-3, "loss": "cross_entropy",
                   "model": "E1 BroadbandEEGTransformer", "device": str(device),
                   "training_labels_shuffled": True, "validation_test_labels_unmodified": True},
        "runtime_seconds": time.time() - started,
    }
    write_result("S3_shuffled_labels_test", payload)


if __name__ == "__main__":
    main()
