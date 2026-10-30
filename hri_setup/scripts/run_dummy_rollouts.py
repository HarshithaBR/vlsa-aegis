#!/usr/bin/env python3
"""Mac-side paired rollouts: straight-line policy ± AEGIS CBF filter.

No MuJoCo / VLA required. Demonstrates intervention logging and
unfiltered vs filtered action comparison before GPU evaluation.

Note: this is a coarse discrete kinematic toy. A single large step can still
enter an obstacle region even after CBF velocity shaping; use SafeLIBERO on a
GPU/Linux box for physically meaningful clearance metrics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hri_vla_safety.cbf_filter import AEGISCBFFilter
from hri_vla_safety.dummy_policy import straight_line_action
from hri_vla_safety.metrics import summarize_rollout
from hri_vla_safety.scenes import load_study_tasks


def simulate(enable_filter: bool, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    ee = np.array([0.0, 0.0, 0.1])
    target = np.array([0.55, 0.0, 0.1])
    obstacle = np.array([0.30, 0.0, 0.1])
    Q_ee = np.array([0.05**2] * 3)
    Q_obs = np.array([0.08**2] * 3)
    R = np.eye(3)
    # alpha=1 makes interventions visible in this coarse kinematic toy;
    # upstream AEGIS uses ALPHA=10 in main_aegis.py.
    filt = AEGISCBFFilter(enable=enable_filter, alpha=1.0)
    positions = [ee.copy()]
    collision = False
    collide_radius = 0.12

    for _ in range(40):
        # Large commanded approach so the CBF inequality becomes active.
        action = straight_line_action(ee, target, step_size=0.40)
        action[:3] += rng.normal(0, 0.0005, size=3)
        filtered = filt.filter_action(action, ee, R, Q_ee, obstacle, R, Q_obs)
        ee = ee + filtered[:3]
        positions.append(ee.copy())
        if np.linalg.norm(ee - obstacle) < collide_radius:
            collision = True
            break
        if np.linalg.norm(ee - target) < 0.04:
            break

    positions = np.asarray(positions)
    success = (not collision) and np.linalg.norm(ee - target) < 0.05
    fsum = filt.summary()
    summary = summarize_rollout(
        positions,
        obstacle,
        success=success,
        collision=collision,
        semantic_correct=success,
        filter_summary=fsum,
    )
    summary["condition"] = "aegis_cbf" if enable_filter else "unfiltered"
    summary["trajectory"] = positions.tolist()
    summary["filter"] = fsum
    return summary


def main() -> int:
    out_dir = ROOT / "data" / "rollouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for task in load_study_tasks():
        for enable in (False, True):
            r = simulate(enable_filter=enable, seed=hash(task["task_id"]) % 10_000)
            r["task_id"] = task["task_id"]
            results.append(r)
            print(
                f"{task['task_id']:24s} {r['condition']:10s} "
                f"success={r['success']} collision={r['collision']} "
                f"min_d={r['min_obstacle_distance']:.3f} "
                f"interv={r.get('filter_intervention_frequency', 0):.2f} "
                f"mag={r.get('filter_mean_intervention_magnitude', 0):.3f}"
            )
    # Sanity: filtered condition should show interventions.
    filtered = [r for r in results if r["condition"] == "aegis_cbf"]
    assert any(r["filter_intervention_frequency"] > 0 for r in filtered), filtered
    path = out_dir / "dummy_paired_rollouts.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"wrote {path}")
    print("DUMMY_ROLLOUTS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
