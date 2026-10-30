
"""Simple straight-line tabletop policy for Mac-side CBF demos (no VLA)."""

from __future__ import annotations

import numpy as np


def straight_line_action(
    ee_pos: np.ndarray,
    target_pos: np.ndarray,
    step_size: float = 0.05,
    gripper: float = -1.0,
) -> np.ndarray:
    delta = target_pos - ee_pos
    dist = np.linalg.norm(delta)
    if dist < 1e-8:
        v = np.zeros(3)
    else:
        v = delta / dist * min(step_size, dist)
    action = np.zeros(7)
    action[:3] = v
    action[6] = gripper
    return action
