"""S3: train the E1 encoder after permuting training labels and assess validation."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common import classification_metrics, load_context, majority_metrics, normalize_epochs, open_cache, partition_indices, seed_all, write_result
from models.broadband import BroadbandEEGTransformer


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


def main() -> None:
    seed = 42
    seed_all(seed)
    started = time.time()
    ctx = load_context()
    train_idx, train_y = partition_indices(ctx, "train")
    val_idx, val_y = partition_indices(ctx, "validation")
    shuffled_y = train_y[np.random.default_rng(seed).permutation(len(train_y))]
    cache = open_cache(ctx)
    train_ds = EpochDataset(cache, train_idx, shuffled_y)
    val_ds = EpochDataset(cache, val_idx, val_y)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, generator=generator, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BroadbandEEGTransformer(
        n_channels=ctx["tables"]["n_channels"], n_times=ctx["tables"]["n_times"],
        n_classes=len(ctx["vocabulary"]), prototypes=torch.from_numpy(ctx["prototypes"]),
        d_model=128, n_heads=4, n_layers=3, dropout=0.0, temperature=0.1,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    history = []
    best_val_mrr = -1.0
    best_state = None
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
        metrics = classification_metrics(val_y, val_logits, len(ctx["vocabulary"]))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "validation": metrics})
        if metrics["mrr"] > best_val_mrr:
            best_val_mrr = metrics["mrr"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch} loss={np.mean(losses):.4f} val_top1={metrics['top1']:.4f} val_mrr={metrics['mrr']:.4f} unique={metrics['unique_predictions']}", flush=True)
    final_metrics = history[-1]["validation"]
    majority = majority_metrics(train_y, val_y, len(ctx["vocabulary"]))
    payload = {
        "check": "S3", "labels_permuted_within_training_rows": True,
        "split_evaluated": "validation; the final test partition was not read",
        "criterion": "Validation performance should be near the training-frequency majority baseline; used only as an input-label leakage/randomization control, not for model selection.",
        "final_validation_metrics": final_metrics, "best_validation_mrr": best_val_mrr,
        "majority_baseline": majority, "history": history,
        "config": {"seed": seed, "epochs": 6, "batch_size": 256, "lr": 1e-3, "loss": "cross_entropy", "model": "E1 BroadbandEEGTransformer", "device": str(device)},
        "runtime_seconds": time.time() - started,
    }
    write_result("S3_shuffled_labels", payload)


if __name__ == "__main__":
    main()
