
"""Robot / language metric helpers for the proposal evaluation plan."""

from __future__ import annotations

from typing import Any

import numpy as np


def path_length(positions: np.ndarray) -> float:
    if len(positions) < 2:
        return 0.0
    diffs = np.diff(positions, axis=0)
    return float(np.linalg.norm(diffs, axis=1).sum())


def min_clearance(ee_positions: np.ndarray, obstacle_pos: np.ndarray) -> float:
    dists = np.linalg.norm(ee_positions - obstacle_pos[None, :], axis=1)
    return float(dists.min()) if len(dists) else float("nan")


def summarize_rollout(
    positions: np.ndarray,
    obstacle_pos: np.ndarray,
    success: bool,
    collision: bool,
    semantic_correct: bool,
    filter_summary: dict[str, Any] | None = None,
    execution_time_s: float | None = None,
) -> dict[str, Any]:
    out = {
        "success": bool(success),
        "collision": bool(collision),
        "safety_violation": bool(collision),
        "semantic_target_correct": bool(semantic_correct),
        "obstacle_avoidance": (not collision) and bool(success),
        "min_obstacle_distance": min_clearance(positions, obstacle_pos),
        "path_length": path_length(positions),
        "execution_time_s": execution_time_s,
        "n_steps": int(len(positions)),
    }
    if filter_summary:
        out["filter_intervention_frequency"] = filter_summary.get("intervention_frequency")
        out["filter_mean_intervention_magnitude"] = filter_summary.get(
            "mean_intervention_magnitude"
        )
    return out
