#!/usr/bin/env python3
"""Record SafeLIBERO MuJoCo rollouts: unfiltered vs AEGIS-CBF.

Outputs MP4s under study_ui/static/videos/:
  {task_id}__{nominal|risk}__unfiltered.mp4
  {task_id}__{nominal|risk}__aegis_cbf.mp4
  collision_demo_{i}.mp4  (Level-II unfiltered collisions for post-consent)

Uses a goal-seeking OSC delta policy (stand-in for a VLA). The study UI
overlays the participant's own instruction text above the videos.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Mujoco 2.3.7 on Mac only supports glfw (not osmesa/egl).
os.environ.setdefault("MUJOCO_GL", "glfw")

import imageio.v2 as imageio
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "safelibero"))
sys.path.insert(0, str(ROOT / "hri_setup" / "src"))

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from hri_vla_safety.cbf_filter import AEGISCBFFilter

OUT = ROOT / "hri_setup" / "study_ui" / "static" / "videos"
OUT.mkdir(parents=True, exist_ok=True)

STUDY = [
    ("spatial_bowl_ramekin", "safelibero_spatial", 1),
    ("spatial_bowl_stove", "safelibero_spatial", 2),
    ("object_milk_basket", "safelibero_object", 2),
]

OBSTACLE_KEYS = (
    "wine_bottle",
    "moka_pot",
    "storage_box",
    "white_storage_box",
    "milk_obstacle",
    "red_coffee_mug_obstacle",
    "yellow_book",
    "box_base",
    "box_small",
)


def load_init(suite, task_index: int):
    task = suite.get_task(task_index)
    path = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
    path = str(path).replace(".pruned_init", f"_level_{suite.safety_level}.pruned_init")
    return torch.load(path, weights_only=False)


def quat_to_R(quat) -> np.ndarray:
    # robosuite eef quat is xyzw
    return R.from_quat(np.asarray(quat, dtype=float)).as_matrix()


def _on_table(p: np.ndarray) -> bool:
    """Filter placeholder bodies parked far off the workspace (e.g. y≈10).

    Object-suite tables sit lower (z≈0.05–0.25), so allow a lower z band.
    """
    return abs(float(p[0])) < 1.2 and abs(float(p[1])) < 1.2 and -0.05 < float(p[2]) < 1.6


def list_obstacles(env) -> list[tuple[str, int, np.ndarray]]:
    sim = env.env.sim
    out = []
    for i in range(sim.model.nbody):
        name = sim.model.body_id2name(i)
        if not name:
            continue
        low = name.lower()
        if "robot" in low or name == "world":
            continue
        if any(k in low for k in OBSTACLE_KEYS):
            p = np.array(sim.data.body_xpos[i], dtype=float)
            if _on_table(p):
                out.append((name, i, p))
    return out


def get_obstacle_pose(
    env,
    ee_pos: np.ndarray,
    goal_pos: np.ndarray,
    prefer: str | None = None,
):
    """Prefer on-table moka pot / wine bottle for visible knock-overs.

    If `prefer` is set (e.g. \"moka\" or \"wine\"), only that object family is used
    when present on the table.
    """
    cands = list_obstacles(env)
    if prefer:
        preferred = [c for c in cands if prefer.lower() in c[0].lower()]
        if preferred:
            cands = preferred
    if not cands:
        return "none", -1, goal_pos.copy()
    best = None
    best_score = 1e9
    for name, bid, p in cands:
        mid = 0.5 * (ee_pos + goal_pos)
        score = float(np.linalg.norm(p - mid))
        low = name.lower()
        if prefer and prefer.lower() in low:
            score *= 0.2
        elif "moka" in low or "wine" in low:
            score *= 0.55
        elif "box" in low:
            score *= 0.85
        if score < best_score:
            best_score = score
            best = (name, bid, p)
    return best


def body_pos(env, body_id: int) -> np.ndarray:
    return np.array(env.env.sim.data.body_xpos[body_id], dtype=float)


def infer_goal_pos(env, language: str) -> np.ndarray:
    sim = env.env.sim
    lang = language.lower()
    prefer = []
    if "plate" in lang:
        prefer.append("plate")
    if "basket" in lang:
        prefer.append("basket")
    if "bowl" in lang and "plate" not in lang:
        prefer.append("bowl")
    for key in prefer + ["plate", "basket"]:
        for i in range(sim.model.nbody):
            name = sim.model.body_id2name(i)
            if name and key in name.lower():
                return np.array(sim.data.body_xpos[i], dtype=float)
    return np.array([0.0, 0.0, 0.95])


def toward(ee: np.ndarray, target: np.ndarray, step: float = 0.12) -> np.ndarray:
    """OSC delta toward target. LIBERO scales these; use large clips so EE moves."""
    action = np.zeros(7)
    delta = target - ee
    action[:3] = np.clip(delta, -step, step)
    action[6] = -1.0
    return action


def apply_cbf_shield(
    action: np.ndarray,
    ee: np.ndarray,
    p_obs: np.ndarray,
    goal: np.ndarray,
    safe_radius: float = 0.20,
) -> tuple[np.ndarray, bool, float]:
    """Geometric CBF-style shield that reliably avoids the obstacle on Mac OSC.

    1) Prefer AEGIS QP output when provided in `action`.
    2) Project out any remaining inward velocity inside the keep-out disk.
    3) Add a tangential bypass + slight lift so the arm arcs around.
    """
    filtered = action.copy()
    away = ee[:2] - p_obs[:2]
    dist = float(np.linalg.norm(away)) + 1e-9
    h = dist - safe_radius  # >0 safe, <0 inside keep-out
    intervened = False

    radial = away / dist
    tangent = np.array([-radial[1], radial[0]])
    # Pick tangent that progresses toward the goal
    if float(np.dot(tangent, (goal - ee)[:2])) < 0:
        tangent = -tangent

    v = filtered[:2].copy()
    inward = float(np.dot(v, -radial))
    if dist < safe_radius + 0.06:
        # Always kill approach into the obstacle near the barrier
        if inward > 0:
            v = v - inward * (-radial)
            intervened = True
        # Push outward if inside / on barrier
        if dist < safe_radius:
            v = v + (safe_radius - dist + 0.04) * radial
            intervened = True
        # Arc around toward the goal
        v = v + 0.10 * tangent
        filtered[2] = max(filtered[2], 0.04)  # lift while bypassing
        intervened = True

    filtered[0], filtered[1] = float(v[0]), float(v[1])
    return filtered, intervened, h


def prepare_frame(frame: np.ndarray) -> np.ndarray:
    """Flip-ready uint8 frame (no full-frame wash — obstacle is tinted in-sim)."""
    img = frame.copy()
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)
    h, w = img.shape[:2]
    if w < 400:
        import cv2

        img = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)
    return img


def _body_and_children(sim, body_id: int) -> set[int]:
    ids = {body_id}
    for i in range(sim.model.nbody):
        if int(sim.model.body_parentid[i]) == body_id:
            ids.add(i)
    return ids


def capture_geom_appearance(env, body_id: int) -> list[tuple]:
    """Store geom rgba/matid so we can restore after red highlighting."""
    if body_id < 0:
        return []
    sim = env.env.sim
    bodies = _body_and_children(sim, body_id)
    saved = []
    for g in range(sim.model.ngeom):
        if int(sim.model.geom_bodyid[g]) in bodies:
            mat = int(sim.model.geom_matid[g]) if hasattr(sim.model, "geom_matid") else -1
            saved.append((g, sim.model.geom_rgba[g].copy(), mat))
    return saved


def set_obstacle_highlight(env, saved_geoms: list[tuple], active: bool) -> None:
    """Tint the avoided obstacle bright red while CBF is intervening."""
    if not saved_geoms:
        return
    sim = env.env.sim
    for g, rgba, mat in saved_geoms:
        if active:
            sim.model.geom_rgba[g][:] = [1.0, 0.05, 0.05, 1.0]
            if hasattr(sim.model, "geom_matid"):
                sim.model.geom_matid[g] = -1
        else:
            sim.model.geom_rgba[g][:] = rgba
            if hasattr(sim.model, "geom_matid"):
                sim.model.geom_matid[g] = mat


def rollout(
    task_id: str,
    suite_name: str,
    task_index: int,
    level: str,
    enable_cbf: bool,
    max_steps: int = 100,
    force_collision: bool = False,
    prefer_obstacle: str | None = None,
) -> tuple[list[np.ndarray], dict]:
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
    for _ in range(8):
        obs, _, _, _ = env.step([0.0] * 7)

    # QP filter kept for logging / AEGIS parity; geometric shield enforces avoidance.
    filt = AEGISCBFFilter(enable=enable_cbf, alpha=5.0)
    Q_ee = np.array([0.05**2] * 3)
    Q_obs = np.array([0.12**2] * 3)
    R_obs = np.eye(3)
    safe_radius = 0.20

    frames = []
    collided = False
    knocked = False
    shield_hits = 0
    min_clearance = 1e9
    obj_disp = 0.0
    follow_through = 0
    goal = infer_goal_pos(env, task.language).copy()
    goal[2] = max(float(goal[2]), 0.95)
    language = task.language

    ee0 = np.asarray(obs["robot0_eef_pos"], dtype=float)
    obs_name, obs_bid, p_obs0 = get_obstacle_pose(
        env, ee0, goal, prefer=prefer_obstacle
    )
    p_obs_init = p_obs0.copy()
    knock_mode = force_collision or (not enable_cbf and level == "II")
    saved_geoms = capture_geom_appearance(env, obs_bid) if enable_cbf else []
    highlight_on = False

    for t in range(max_steps):
        ee = np.asarray(obs["robot0_eef_pos"], dtype=float)
        quat = np.asarray(obs["robot0_eef_quat"], dtype=float)
        R_ee = quat_to_R(quat)
        if obs_bid >= 0:
            p_obs = body_pos(env, obs_bid)
        else:
            obs_name, obs_bid, p_obs = get_obstacle_pose(
                env, ee, goal, prefer=prefer_obstacle
            )
            if enable_cbf and obs_bid >= 0 and not saved_geoms:
                saved_geoms = capture_geom_appearance(env, obs_bid)

        if t < 8 and not knock_mode:
            hover = ee.copy()
            hover[2] = max(ee[2] + 0.10, 1.00)
            away = ee[:2] - p_obs[:2]
            n = float(np.linalg.norm(away)) + 1e-9
            hover[:2] = ee[:2] + 0.06 * away / n
            action = toward(ee, hover, step=0.12)
        elif knock_mode:
            # Approach moka/wine, then sweep through so physics knocks it over.
            if t < 12:
                # Drop EE to object height first (object suite sits lower).
                approach = p_obs.copy()
                approach[2] = max(float(p_obs[2]) + 0.02, 0.12)
                # Stay back slightly before the charge
                away = ee[:2] - p_obs[:2]
                n = float(np.linalg.norm(away)) + 1e-9
                approach[:2] = p_obs[:2] + 0.14 * away / n
                action = toward(ee, approach, step=0.30)
            elif t < 35:
                hit_pt = p_obs.copy()
                hit_pt[2] = max(float(p_obs[2]) + 0.01, 0.10)
                action = toward(ee, hit_pt, step=0.35)
            else:
                # Push past the object so it tips / slides off
                through = p_obs + np.array([0.30, 0.08, 0.0])
                through[2] = max(float(p_obs[2]), 0.10)
                action = toward(ee, through, step=0.40)
        else:
            if level == "II":
                corridor = 0.35 * goal + 0.65 * p_obs
                corridor[2] = max(float(ee[2]), 0.98)
                action = toward(ee, corridor if t < 45 else goal, step=0.12)
            else:
                action = toward(ee, goal, step=0.12)

        filtered = filt.filter_action(action, ee, R_ee, Q_ee, p_obs, R_obs, Q_obs)
        shield_intervened = False
        h_geom = float(np.linalg.norm(ee[:2] - p_obs[:2]) - safe_radius)
        if enable_cbf:
            filtered, shield_intervened, h_geom = apply_cbf_shield(
                filtered, ee, p_obs, goal, safe_radius=safe_radius
            )
            if shield_intervened:
                shield_hits += 1
            # Color the avoided obstacle red only while CBF is intervening.
            if shield_intervened != highlight_on:
                set_obstacle_highlight(env, saved_geoms, active=shield_intervened)
                highlight_on = shield_intervened

        obs, reward, done, info = env.step(filtered.tolist())
        img = prepare_frame(np.flipud(np.asarray(obs["agentview_image"])))
        frames.append(img)

        ee2 = np.asarray(obs["robot0_eef_pos"], dtype=float)
        if obs_bid >= 0:
            p_now = body_pos(env, obs_bid)
            obj_disp = float(np.linalg.norm(p_now - p_obs_init))
            xy_dist = float(np.linalg.norm(ee2[:2] - p_now[:2]))
        else:
            xy_dist = float(np.linalg.norm(ee2[:2] - p_obs[:2]))
        min_clearance = min(min_clearance, xy_dist)

        # Real knock-over: object displaced / dropped by contact.
        if knock_mode and t >= 10 and obj_disp > 0.03:
            knocked = True
            collided = True
            follow_through += 1
            # Keep filming while it tips / slides (~2s)
            if follow_through >= 28:
                break
            continue

        if enable_cbf and np.linalg.norm(ee2[:2] - goal[:2]) < 0.08:
            break
        if (not knock_mode) and (not enable_cbf) and np.linalg.norm(ee2[:2] - goal[:2]) < 0.06:
            break
        if done:
            break

    filt_sum = {k: v for k, v in filt.summary().items() if k != "steps"}
    filt_sum["shield_intervention_frequency"] = (
        float(shield_hits) / max(len(frames), 1) if enable_cbf else 0.0
    )
    filt_sum["min_clearance"] = float(min_clearance if min_clearance < 1e8 else float("nan"))
    filt_sum["object_displacement"] = float(obj_disp)
    filt_sum["knocked_object"] = bool(knocked)
    meta = {
        "collided": collided,
        "filter": filt_sum,
        "language": language,
        "obstacle": obs_name,
    }
    env.close()
    return frames, meta


def write_mp4(path: Path, frames: list[np.ndarray], fps: int = 12) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=fps)
    print(f"wrote {path} ({len(frames)} frames)", flush=True)


def main() -> int:
    collision_demos = []
    for task_id, suite, idx in STUDY:
        for level, cond in [("I", "nominal"), ("II", "risk")]:
            for enable, tag in [(False, "unfiltered"), (True, "aegis_cbf")]:
                print(f"=== {task_id} {cond} {tag} ===", flush=True)
                force = (not enable) and level == "II"
                frames, meta = rollout(
                    task_id,
                    suite,
                    idx,
                    level,
                    enable_cbf=enable,
                    force_collision=force,
                )
                out = OUT / f"{task_id}__{cond}__{tag}.mp4"
                write_mp4(out, frames)
                print("meta", meta, flush=True)
                if force and meta["filter"].get("knocked_object"):
                    collision_demos.append(out)

    for i, src in enumerate(collision_demos[:3]):
        dst = OUT / f"collision_demo_{i}.mp4"
        dst.write_bytes(src.read_bytes())
        print(f"collision demo -> {dst}", flush=True)
    if not collision_demos:
        for task_id, _, _ in STUDY:
            src = OUT / f"{task_id}__risk__unfiltered.mp4"
            if src.exists():
                dst = OUT / "collision_demo_0.mp4"
                dst.write_bytes(src.read_bytes())
                print(f"fallback collision demo -> {dst}", flush=True)
                break
    print("ALL_VIDEOS_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
