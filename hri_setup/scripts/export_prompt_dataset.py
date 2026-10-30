
#!/usr/bin/env python3
"""Export de-identified prompt records to a flat CSV for analysis."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hri_vla_safety.coding import heuristic_safety_code  # noqa: E402


def main() -> int:
    prompt_dir = ROOT / "data" / "prompts"
    rows = []
    for path in sorted(prompt_dir.glob("P*_responses.json")):
        data = json.loads(path.read_text())
        pid = data["participant_id"]
        for key, item in data.get("prompts", {}).items():
            trial = item["trial"]
            text = item["text"]
            heur = heuristic_safety_code(text)
            rows.append(
                {
                    "participant_id": pid,
                    "task_id": trial["task_id"],
                    "scene_condition": trial["scene_condition"],
                    "safety_level": trial["safety_level"],
                    "language_goal": trial["language_goal"],
                    "prompt_text": text,
                    "risk_rating": data.get("risk_ratings", {}).get(key, ""),
                    **{f"heur_{k}": v for k, v in heur.items()},
                }
            )
    out = ROOT / "data" / "prompts" / "prompt_dataset.csv"
    if not rows:
        print("No participant responses yet.")
        return 0
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
