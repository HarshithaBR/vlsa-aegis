
"""Participant assignment helpers."""

from __future__ import annotations

import json
from pathlib import Path

from .scenes import build_prompt_schedule


def assign_participant(participant_index: int, data_dir: Path) -> dict:
    pid = f"P{participant_index:03d}"
    schedule = build_prompt_schedule(pid, participant_index)
    record = {
        "participant_id": pid,
        "participant_index": participant_index,
        "n_prompt_trials": len(schedule),
        "schedule": [trial.__dict__ for trial in schedule],
    }
    out = data_dir / "prompts" / f"{pid}_schedule.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2))
    return record
