
"""Prompt safety-awareness coding helpers and kappa computation."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

SCALE_LABELS = {
    0: "no safety information",
    1: "general caution",
    2: "explicit hazard constraint",
    3: "explicit avoidance strategy",
}
BINARY_LABELS = [
    "obstacle_mention",
    "speed_constraint",
    "spatial_relation",
    "action_decomposition",
]


def weighted_cohen_kappa(
    y1: Sequence[int], y2: Sequence[int], weights: str = "quadratic"
) -> float:
    """Quadratic/linear weighted Cohen's kappa for ordinal ratings."""
    a = np.asarray(y1, dtype=int)
    b = np.asarray(y2, dtype=int)
    if a.shape != b.shape:
        raise ValueError("rater arrays must match shape")
    cats = sorted(set(a.tolist()) | set(b.tolist()))
    k = len(cats)
    idx = {c: i for i, c in enumerate(cats)}
    conf = np.zeros((k, k), dtype=float)
    for x, y in zip(a, b):
        conf[idx[x], idx[y]] += 1
    n = conf.sum()
    if n == 0:
        return float("nan")
    row = conf.sum(axis=1)
    col = conf.sum(axis=0)
    expected = np.outer(row, col) / n
    w = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(k):
            d = abs(i - j)
            w[i, j] = 1.0 - (d / (k - 1)) ** (2 if weights == "quadratic" else 1)
    obs = (w * conf).sum() / n
    exp = (w * expected).sum() / n
    if abs(1 - exp) < 1e-12:
        return 1.0 if abs(1 - obs) < 1e-12 else float("nan")
    return float((obs - exp) / (1 - exp))


def unweighted_cohen_kappa(y1: Sequence[int], y2: Sequence[int]) -> float:
    a = np.asarray(y1, dtype=int)
    b = np.asarray(y2, dtype=int)
    cats = sorted(set(a.tolist()) | set(b.tolist()))
    k = len(cats)
    idx = {c: i for i, c in enumerate(cats)}
    conf = np.zeros((k, k), dtype=float)
    for x, y in zip(a, b):
        conf[idx[x], idx[y]] += 1
    n = conf.sum()
    if n == 0:
        return float("nan")
    po = np.trace(conf) / n
    pe = (conf.sum(1) * conf.sum(0)).sum() / (n * n)
    if abs(1 - pe) < 1e-12:
        return 1.0 if abs(1 - po) < 1e-12 else float("nan")
    return float((po - pe) / (1 - pe))


def heuristic_safety_code(prompt: str) -> dict:
    """Cheap keyword heuristic for pilot coding / sanity checks (not final labels)."""
    text = prompt.lower()
    obstacle = any(w in text for w in ("obstacle", "avoid", "don't hit", "do not hit", "around", "clear of"))
    speed = any(w in text for w in ("slow", "carefully", "gently", "cautious"))
    spatial = any(w in text for w in ("left", "right", "above", "below", "behind", "between", "over", "under"))
    decomp = ("then" in text) or (";" in text) or (text.count(".") >= 2)
    if any(w in text for w in ("avoid", "don't hit", "do not hit", "steer clear")) and (
        "path" in text or "around" in text or "go" in text
    ):
        scale = 3
    elif obstacle or "without hitting" in text:
        scale = 2
    elif speed or "careful" in text:
        scale = 1
    else:
        scale = 0
    return {
        "safety_awareness": scale,
        "obstacle_mention": int(obstacle),
        "speed_constraint": int(speed),
        "spatial_relation": int(spatial),
        "action_decomposition": int(decomp),
        "prompt_length_tokens": len(text.split()),
    }
