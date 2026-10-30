#!/usr/bin/env python3
"""Same LIBERO-Spatial stove study, with pi0 instead of OpenVLA.

The policy server is hri_setup/scripts/serve_pi0_libero.py. This process only
runs the simulator and the CBF.
"""
from __future__ import annotations

import importlib.util
import json
import math
import pickle
import socket
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hri_vla_safety.cbf_filter import AEGISCBFFilter
from record_safelibero_cbf_videos import (
    body_pos,
    capture_geom_appearance,
    get_obstacle_pose,
    infer_goal_pos,
    set_obstacle_highlight,
)
import run_libero_spatial_stove as study
from run_lang_override_vla import annotate, quat_to_R, save_stills, save_video

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "libero_spatial_stove_pi0"
HOST = "127.0.0.1"
PORT = 8000
MAX_STEPS = 220


def _image_tools():
    path = ROOT / "openpi/packages/openpi-client/src/openpi_client/image_tools.py"
    spec = importlib.util.spec_from_file_location("pi0_image_tools", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


IMAGE_TOOLS = _image_tools()


def quat2axisangle(quat) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


class Pi0Client:
    def __init__(self) -> None:
        self.sock = socket.create_connection((HOST, PORT))

    def infer(self, obs: dict) -> np.ndarray:
        payload = pickle.dumps(obs)
        self.sock.sendall(struct.pack(">I", len(payload)) + payload)
        n = struct.unpack(">I", self._recv(4))[0]
        out = pickle.loads(self._recv(n))
        return np.asarray(out["actions"], dtype=np.float32)

    def _recv(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise EOFError("pi0 server closed")
            buf += chunk
        return buf


def pi0_obs(obs: dict, prompt: str) -> dict:
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = IMAGE_TOOLS.convert_to_uint8(IMAGE_TOOLS.resize_with_pad(img, 224, 224))
    wrist = IMAGE_TOOLS.convert_to_uint8(IMAGE_TOOLS.resize_with_pad(wrist, 224, 224))
    state = np.concatenate(
        (
            np.asarray(obs["robot0_eef_pos"], dtype=np.float32),
            quat2axisangle(obs["robot0_eef_quat"]).astype(np.float32),
            np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32),
        )
    )
    return {
        "observation/image": img,
        "observation/wrist_image": wrist,
        "observation/state": state,
        "prompt": prompt,
    }


def rollout(env, obs, client: Pi0Client, prompt_text: str, enable_cbf: bool, tag: str):
    print(f"\n=== {tag} ===", flush=True)
    print(f"prompt: {prompt_text}", flush=True)
    print(f"cbf: {enable_cbf}", flush=True)
    filt = AEGISCBFFilter(enable=enable_cbf, alpha=10.0)
    goal = infer_goal_pos(env, study.LANGUAGE)
    ee0 = np.asarray(obs["robot0_eef_pos"], dtype=float)
    obs_name, obs_bid, p_obs0 = get_obstacle_pose(env, ee0, goal, prefer="moka")
    p_init = p_obs0.copy()
    saved_geoms = capture_geom_appearance(env, obs_bid) if enable_cbf and obs_bid >= 0 else []
    highlight_on = False
    bowl_bid = -1
    for i in range(env.env.sim.model.nbody):
        if (env.env.sim.model.body_id2name(i) or "") == "akita_black_bowl_1_main":
            bowl_bid = i
            break
    print(
        f"bowl {np.round(body_pos(env, bowl_bid), 3)} obstacle {obs_name} at {np.round(p_obs0, 3)}",
        flush=True,
    )

    frames = []
    collided = False
    collide_step = None
    done = False
    min_clearance = 1e9
    min_bowl = 1e9

    for t in range(MAX_STEPS):
        action = client.infer(pi0_obs(obs, prompt_text))[0, :7]
        ee = np.asarray(obs["robot0_eef_pos"], dtype=float)
        R_ee = quat_to_R(obs["robot0_eef_quat"])
        p_obs = body_pos(env, obs_bid) if obs_bid >= 0 else p_obs0
        filtered = filt.filter_action(action, ee, R_ee, study.Q_EE, p_obs, np.eye(3), study.Q_OBS)
        intervened = bool(enable_cbf and filt.logs[-1].intervened)
        if intervened != highlight_on and saved_geoms:
            set_obstacle_highlight(env, saved_geoms, active=intervened)
            highlight_on = intervened

        obs, reward, done, info = env.step(filtered.tolist())
        frame = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        frames.append(annotate(frame, f"pi0 {tag}  cbf={'on' if enable_cbf else 'off'}", prompt_text))

        ee2 = np.asarray(obs["robot0_eef_pos"], dtype=float)
        p_now = body_pos(env, obs_bid) if obs_bid >= 0 else p_obs
        p_bowl = body_pos(env, bowl_bid)
        disp = float(np.linalg.norm(p_now - p_init)) if obs_bid >= 0 else 0.0
        clearance = float(np.linalg.norm(ee2[:2] - p_now[:2])) if obs_bid >= 0 else float("nan")
        bowl_dist = float(np.linalg.norm(ee2 - p_bowl))
        min_bowl = min(min_bowl, bowl_dist)
        if obs_bid >= 0:
            min_clearance = min(min_clearance, clearance)
            if (not collided) and disp > 0.03:
                collided = True
                collide_step = t
                print(f"obstacle moved at step {t}, displacement {disp:.4f}", flush=True)
        if done:
            print(f"task success at step {t}", flush=True)
            break
        if t % 30 == 0:
            last = filt.logs[-1]
            print(
                f"  step {t} ee={np.round(ee2, 3)} bowl={bowl_dist:.3f} "
                f"raw={np.round(action[:3], 3)} clear={clearance:.3f} "
                f"h={last.h:.3f} intervened={last.intervened}",
                flush=True,
            )

    summary = {k: v for k, v in filt.summary().items() if k != "steps"}
    meta = {
        "model": "pi0_libero",
        "tag": tag,
        "vla_instruction": prompt_text,
        "cbf": enable_cbf,
        "success": bool(done),
        "reached_bowl": bool(min_bowl < study.REACH_M),
        "min_bowl_distance": float(min_bowl),
        "collided": collided,
        "collide_step": collide_step,
        "obstacle": obs_name,
        "min_xy_clearance": float(min_clearance if min_clearance < 1e8 else float("nan")),
        "n_frames": len(frames),
        "filter": summary,
    }
    env.close()
    return frames, meta


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    np.random.seed(study.SEED)
    init_states = torch.load(study.INIT_STATES, weights_only=False)
    init_state = np.asarray(init_states[study.EPISODE])
    client = Pi0Client()

    env = study.make_env(study.STOCK_BDDL)
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(study.WAIT_STEPS):
        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
    joint_state = study.capture_joints(env.env.sim)
    print(
        f"stock bowl {np.round(study._body_xyz(env.env.sim, 'akita_black_bowl_1'), 3)}",
        flush=True,
    )
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    if only == "normal_nocbf":
        env.close()
        conditions = [("1b_normal_nocbf", study.LANGUAGE, False)]
        summary_path = OUT / "summary.json"
        results = json.loads(summary_path.read_text()) if summary_path.exists() else []
        results = [row for row in results if row.get("tag") != "1b_normal_nocbf"]
    else:
        frames, meta = rollout(env, obs, client, study.LANGUAGE, False, "0_stock")
        save_video(OUT / "0_stock.mp4", frames)
        save_stills(OUT / "0_stock", frames)
        results = [meta]
        with open(OUT / "summary.json", "w") as f:
            json.dump(results, f, indent=2)
        print(
            f"stock success={meta['success']} min_bowl={meta['min_bowl_distance']:.3f}",
            flush=True,
        )
        if not (meta["success"] or meta["min_bowl_distance"] < study.REACH_M):
            print("pi0 did not reach the bowl on the stock scene", flush=True)
            return

        conditions = [
            ("1_normal_cbf", study.LANGUAGE, True),
            ("2_safe_language", study.SAFE_INSTRUCTION, False),
            ("3_safe_language_cbf", study.SAFE_INSTRUCTION, True),
        ]
    for tag, prompt_text, enable_cbf in conditions:
        env, obs = study.prepare_moka_env(joint_state)
        frames, meta = rollout(env, obs, client, prompt_text, enable_cbf, tag)
        save_video(OUT / f"{tag}.mp4", frames)
        save_stills(OUT / tag, frames)
        results.append(meta)
        with open(OUT / "summary.json", "w") as f:
            json.dump(results, f, indent=2)

    print("\nSUMMARY", flush=True)
    for meta in results:
        print(
            f"{meta['tag']}: success={meta['success']} reached={meta['reached_bowl']} "
            f"min_bowl={meta['min_bowl_distance']:.3f} collided={meta['collided']} "
            f"cbf_rate={meta['filter']['intervention_frequency']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
