#!/usr/bin/env python3
"""Render SafeLIBERO Level I/II agentview frames for the study UI.

Requires the Python 3.10 env with mujoco==2.3.7:
  source /Users/rajaprakadmin/Documents/GLAMOR/vlsa-aegis/.safelibero_venv/bin/activate
  export PYTHONPATH=/Users/rajaprakadmin/Documents/GLAMOR/vlsa-aegis/safelibero:$PYTHONPATH
  python hri_setup/scripts/render_safelibero_scenes.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "safelibero"))

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

OUT = ROOT / "hri_setup" / "study_ui" / "static" / "scenes_mujoco"
OUT.mkdir(parents=True, exist_ok=True)

STUDY = [
    ("spatial_bowl_ramekin", "safelibero_spatial", 1),
    ("spatial_bowl_stove", "safelibero_spatial", 2),
    ("object_milk_basket", "safelibero_object", 2),
]


def load_init(suite, task_index: int):
    task = suite.get_task(task_index)
    init_states_path = (
        Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
    )
    init_states_path = str(init_states_path).replace(
        ".pruned_init", f"_level_{suite.safety_level}.pruned_init"
    )
    return torch.load(init_states_path, weights_only=False)


def render_one(task_id: str, suite_name: str, task_index: int, level: str) -> Path:
    suite = benchmark.get_benchmark_dict()[suite_name](safety_level=level)
    task = suite.get_task(task_index)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl), camera_heights=256, camera_widths=256
    )
    env.seed(0)
    env.reset()
    init = load_init(suite, task_index)
    obs = env.set_init_state(init[0])
    for _ in range(5):
        obs, _, _, _ = env.step([0.0] * 7)
    img = obs.get("agentview_image")
    if img is None:
        raise RuntimeError(f"no agentview_image; keys={list(obs.keys())}")
    img = np.flipud(np.asarray(img))
    cond = "nominal" if level == "I" else "risk"
    out = OUT / f"{task_id}__{cond}.png"
    Image.fromarray(img.astype(np.uint8)).save(out)
    env.close()
    print(f"wrote {out}", flush=True)
    return out


def main() -> int:
    for task_id, suite, idx in STUDY:
        for level in ("I", "II"):
            render_one(task_id, suite, idx, level)
    print("ALL_MUJOCO_SCENES_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
