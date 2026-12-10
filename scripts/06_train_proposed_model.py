"""E2–E5 entry point.

The broadband baseline is scripts/04_train_baseline.py. This file does not
train the frequency-specific model yet.

Named band filters would answer RQ1, but the 250 time points have no verified
sampling rate, resampling record, or preprocessing record. Running a theta,
alpha, beta, or gamma encoder now would make H1 uninterpretable.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.proposed import refuse_named_band_filter  # noqa: E402


def main() -> None:
    print("E2 individual frequency-band models: blocked")
    print("E3 frequency concatenation: implemented, not trained")
    print("E4 adaptive cross-frequency fusion: implemented, not trained")
    print("E5 subject-invariant learning: implemented, not trained")
    print("Run the E1 baseline first: python scripts/04_train_baseline.py")
    try:
        refuse_named_band_filter("canonical EEG band")
    except RuntimeError as exc:
        print(exc)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
