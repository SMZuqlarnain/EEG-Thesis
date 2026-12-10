"""Run the predeclared seed-42 Phase 2 validation sweep, recording failures."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from train_e1_recipe import RECIPES, run_recipe

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments_v2" / "phase2"


def main():
    recipes = [name for name in RECIPES if name != "plain_ce"]
    outcomes, failures = [], []
    for recipe in recipes:
        try:
            outcomes.append(run_recipe(recipe, seed=42, epochs=8, batch_size=256))
        except Exception as exc:
            failure = {
                "recipe": recipe, "seed": 42, "epochs": 8, "error": repr(exc),
                "time_utc": datetime.now(timezone.utc).isoformat(),
            }
            failures.append(failure)
            print("FAILED", json.dumps(failure), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "suite": "phase2_seed42_validation_sweep",
        "evaluation": "validation only; global test partition not loaded",
        "started_and_completed_utc": datetime.now(timezone.utc).isoformat(),
        "recipes": recipes,
        "outcomes": outcomes,
        "failures": failures,
    }
    (OUT / "suite_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", OUT / "suite_summary.json", flush=True)


if __name__ == "__main__":
    main()
