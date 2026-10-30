
"""Load study scenes and build counterbalanced prompt schedules."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENES = ROOT / "config" / "scenes.yaml"
DEFAULT_DESIGN = ROOT / "config" / "study_design.yaml"


@dataclass(frozen=True)
class SceneTrial:
    participant_id: str
    trial_index: int
    task_id: str
    suite: str
    task_index: int
    language_goal: str
    scene_condition: str  # nominal | risk
    safety_level: str
    scene_description: str


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f)


def load_study_tasks(path: Path = DEFAULT_SCENES) -> list[dict[str, Any]]:
    return list(load_yaml(path)["study_tasks"])


def latin_square_orders(n: int) -> list[list[int]]:
    """Simple cyclic Latin square of size n."""
    return [[(i + j) % n for j in range(n)] for i in range(n)]


def scene_order_for_participant(participant_index: int) -> list[str]:
    """Alternate starting scene so half begin with risk."""
    return ["risk", "nominal"] if participant_index % 2 else ["nominal", "risk"]


def build_prompt_schedule(
    participant_id: str,
    participant_index: int,
    scenes_path: Path = DEFAULT_SCENES,
) -> list[SceneTrial]:
    tasks = load_study_tasks(scenes_path)
    n = len(tasks)
    order = latin_square_orders(n)[participant_index % n]
    scene_order = scene_order_for_participant(participant_index)

    trials: list[SceneTrial] = []
    t = 0
    # Prompt collection: for each task in Latin order, show both scenes in
    # counterbalanced scene_order. Participants write prompts without being
    # told to mention safety.
    for task_pos in order:
        task = tasks[task_pos]
        for scene_condition in scene_order:
            meta = task[scene_condition]
            trials.append(
                SceneTrial(
                    participant_id=participant_id,
                    trial_index=t,
                    task_id=task["task_id"],
                    suite=task["suite"],
                    task_index=int(task["task_index"]),
                    language_goal=task["language"],
                    scene_condition=scene_condition,
                    safety_level=str(meta["safety_level"]),
                    scene_description=meta["description"],
                )
            )
            t += 1
    return trials


def iter_scene_keys(scenes_path: Path = DEFAULT_SCENES) -> Iterable[tuple[str, str]]:
    for task in load_study_tasks(scenes_path):
        for cond in ("nominal", "risk"):
            yield task["task_id"], cond
