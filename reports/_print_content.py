import json
from pathlib import Path

for path in sorted(Path("results").glob("E1v2_*.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    content = payload["test"]["content_words"]
    full = content["full_candidate_set"]
    restricted = content["content_candidate_set"]
    print(
        payload["ablation"],
        "content_trials", content["n_trials"],
        "classes", content["n_content_classes"],
        "full_top1", round(full["top1"], 5),
        "full_top5", round(full["top5"], 5),
        "restricted_top1", round(restricted["top1"], 5),
        "restricted_top5", round(restricted["top5"], 5),
        "restricted_ba", round(restricted["balanced_accuracy"], 5),
    )
