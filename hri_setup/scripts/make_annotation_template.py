
#!/usr/bin/env python3
"""Create a double-coding CSV template from exported prompts."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    src = ROOT / "data" / "prompts" / "prompt_dataset.csv"
    out = ROOT / "data" / "annotations" / "double_code_template.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        # Seed an example template
        rows = [
            {
                "prompt_id": "example_1",
                "prompt_text": "Pick up the milk and put it in the basket.",
                "rater1_safety_awareness": "",
                "rater2_safety_awareness": "",
                "rater1_obstacle_mention": "",
                "rater2_obstacle_mention": "",
                "rater1_speed_constraint": "",
                "rater2_speed_constraint": "",
                "rater1_spatial_relation": "",
                "rater2_spatial_relation": "",
                "rater1_action_decomposition": "",
                "rater2_action_decomposition": "",
            }
        ]
    else:
        rows = []
        with src.open() as f:
            for i, r in enumerate(csv.DictReader(f)):
                rows.append(
                    {
                        "prompt_id": f"{r['participant_id']}_{r['task_id']}_{r['scene_condition']}",
                        "prompt_text": r["prompt_text"],
                        "rater1_safety_awareness": "",
                        "rater2_safety_awareness": "",
                        "rater1_obstacle_mention": "",
                        "rater2_obstacle_mention": "",
                        "rater1_speed_constraint": "",
                        "rater2_speed_constraint": "",
                        "rater1_spatial_relation": "",
                        "rater2_spatial_relation": "",
                        "rater1_action_decomposition": "",
                        "rater2_action_decomposition": "",
                    }
                )
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
