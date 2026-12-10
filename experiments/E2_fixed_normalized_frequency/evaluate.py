"""Recompute test metrics from the saved validation-MRR checkpoint.

This script does not train and does not select a checkpoint. It refuses to
run until ``checkpoints/best_validation_mrr.pt`` exists.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))

from data_bundle import configure_runtime, load_verified_data  # noqa: E402
from metrics import embedding_collapse, metrics_from_logits, public_metrics, slice_metrics  # noqa: E402
from model import FixedNormalizedFrequencyModel, collect_outputs  # noqa: E402
from models.data import materialize  # noqa: E402


def main() -> None:
    checkpoint_path = OUT / "checkpoints" / "best_validation_mrr.pt"
    if not checkpoint_path.exists():
        raise SystemExit(f"Missing {checkpoint_path}. Train first; this script does not select a checkpoint.")
    config = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    bundle = load_verified_data()
    device = configure_runtime(config["seed"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = FixedNormalizedFrequencyModel(
        n_channels=105,
        n_times=250,
        n_classes=len(bundle["vocabulary"]),
        prototypes=torch.from_numpy(bundle["prototypes"]),
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        n_layers=config["n_layers"],
        dropout=config["dropout"],
        temperature=config["temperature"],
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    x_test, _ = materialize(bundle["parts"]["test"][0])
    y_test = bundle["parts"]["test"][1]
    subjects = bundle["subjects"]["test"]
    logits, embeddings = collect_outputs(model, x_test, device, config["eval_batch_size"])
    full = metrics_from_logits(y_test, logits, bundle["vocabulary"], config["temperature"])
    payload = {
        "checkpoint": str(checkpoint_path),
        "epoch": checkpoint.get("epoch"),
        "selection": checkpoint.get("selection"),
        "complete_test": public_metrics(full),
        "embedding_collapse": embedding_collapse(embeddings),
    }
    for subject in ("YSL", "YTL"):
        metrics = slice_metrics(y_test, logits, subjects, bundle["vocabulary"], config["temperature"], subject)
        mask = np.asarray(subjects) == subject
        metrics["embedding_collapse"] = embedding_collapse(embeddings[mask])
        payload[subject] = public_metrics(metrics)
    out = OUT / "results" / "test_reevaluation.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"epoch {payload['epoch']} top1 {full['top1']:.4f} top5 {full['top5']:.4f} mrr {full['mrr']:.4f}",
        flush=True,
    )
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
