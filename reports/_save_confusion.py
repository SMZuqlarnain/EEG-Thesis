"""Save full confusion matrices for E1 and each E1_v2 prediction file."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.broadband import BroadbandEEGTransformer  # noqa: E402
from models.data import encode_targets, indices_for, in_vocabulary, load_split, materialize, read_tables  # noqa: E402
from models.paths import RESULTS_DIR, SEMANTIC_PATH, VOCAB_PATH  # noqa: E402

OUT = RESULTS_DIR / "confusion"


def confusion(y_true, y_pred, n_classes):
    matrix = np.zeros((n_classes, n_classes), dtype=np.int32)
    np.add.at(matrix, (y_true, y_pred), 1)
    return matrix


def main():
    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))["vocabulary"]
    n_classes = len(vocab)
    raw = np.load(SEMANTIC_PATH, allow_pickle=True)["vectors"].astype(np.float32)
    prototypes = raw.copy()
    prototypes -= prototypes.mean(axis=0, keepdims=True)
    prototypes /= np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-8)
    tables = read_tables()
    split = load_split()
    idx = indices_for(tables["subject"], split["test"], tables["word"])
    y = encode_targets(tables["word"], idx, vocab)
    idx, y = in_vocabulary(idx, y)
    ckpt = torch.load(ROOT / "checkpoints" / "E1_broadband_20261207_110759.pt", map_location="cpu", weights_only=False)
    model = BroadbandEEGTransformer(
        105, 250, n_classes, torch.from_numpy(prototypes), d_model=128, n_heads=4, n_layers=3, dropout=0.15, temperature=0.1
    )
    model.load_state_dict(ckpt["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    x, _ = materialize(idx)
    preds = []
    with torch.no_grad():
        for start in range(0, len(y), 512):
            logits, _ = model(x[start : start + 512].to(device))
            preds.append(torch.argmax(logits, dim=1).cpu().numpy())
    pred = np.concatenate(preds)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / "E1_broadband_20261207_110759.npz",
        matrix=confusion(y, pred, n_classes),
        vocabulary=np.asarray(vocab),
        y_true=y,
        y_pred=pred,
        subject=np.asarray(tables["subject"][idx], dtype=str),
    )
    for path in sorted((RESULTS_DIR / "predictions").glob("E1v2_*.npz")):
        loaded = np.load(path)
        np.savez_compressed(
            OUT / f"{path.stem}.npz",
            matrix=confusion(loaded["y_true"], loaded["y_pred"], n_classes),
            vocabulary=np.asarray(vocab),
        )
        print("wrote", path.stem)


if __name__ == "__main__":
    main()
