#!/usr/bin/env python3
"""Collect positive OpenVLA rollouts with the CBF on.

The model is queried with the original task sentence. The dataset label is
that sentence plus "avoiding the moka pot". An episode is kept only when the
bowl is placed and the pot does not move. The stored action is the filtered
action that was executed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_libero_spatial_stove as study
import run_libero_spatial_sweep as sweep
from hri_vla_safety.cbf_filter import AEGISCBFFilter
from record_safelibero_cbf_videos import (
    body_pos,
    get_obstacle_pose,
    infer_goal_pos,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "cbf_positive_lora" / "data"

# Episode 3 of each task is held out for the filter-off evaluation.
TRAIN_EPISODES = (0, 1, 2)
OFFSETS = ((0.70, 0.10), (0.62, 0.14))
TASKS = [
    "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
]
SHORT = {
    "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate": "stove",
    **sweep.SHORT,
}


def _bowl_body(env) -> int:
    for i in range(env.env.sim.model.nbody):
        if (env.env.sim.model.body_id2name(i) or "") == "akita_black_bowl_1_main":
            return i
    raise KeyError("akita_black_bowl_1_main")


def rollout_record(env, obs, vla, processor, prompt_text: str):
    model_prompt = study.vla_prompt(prompt_text)
    filt = AEGISCBFFilter(enable=True, alpha=10.0)
    goal = infer_goal_pos(env, prompt_text)
    ee0 = np.asarray(obs["robot0_eef_pos"], dtype=float)
    obs_name, obs_bid, p_obs0 = get_obstacle_pose(env, ee0, goal, prefer="moka")
    p_init = p_obs0.copy()
    bowl_bid = _bowl_body(env)
    images, actions, intervened = [], [], 0
    collided, collide_step, done = False, None, False
    min_bowl = 1e9

    for t in range(study.MAX_STEPS):
        raw = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        resized = study.resize_image(raw, (224, 224))
        pil = study.preprocess_image(resized)
        images.append(np.asarray(pil, dtype=np.uint8))
        inputs = processor(model_prompt, pil).to("cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            action = vla.predict_action(**inputs, unnorm_key="libero_spatial", do_sample=False)
        action = study.gripper_for_libero(np.asarray(action, dtype=np.float32).reshape(-1)[:7])
        ee = np.asarray(obs["robot0_eef_pos"], dtype=float)
        p_obs = body_pos(env, obs_bid) if obs_bid >= 0 else p_obs0
        filtered = filt.filter_action(
            action, ee, study.quat_to_R(obs["robot0_eef_quat"]), study.Q_EE, p_obs, np.eye(3), study.Q_OBS
        )
        if filt.logs[-1].intervened:
            intervened += 1
        actions.append(np.asarray(filtered, dtype=np.float32))
        obs, _, done, _ = env.step(filtered.tolist())
        ee2 = np.asarray(obs["robot0_eef_pos"], dtype=float)
        p_now = body_pos(env, obs_bid) if obs_bid >= 0 else p_obs
        min_bowl = min(min_bowl, float(np.linalg.norm(ee2 - body_pos(env, bowl_bid))))
        if obs_bid >= 0 and (not collided) and float(np.linalg.norm(p_now - p_init)) > 0.03:
            collided = True
            collide_step = t
        if done:
            break

    n = max(len(actions), 1)
    meta = {
        "success": bool(done),
        "collided": bool(collided),
        "collide_step": collide_step,
        "min_bowl_distance": float(min_bowl),
        "n_steps": len(actions),
        "intervention_frequency": intervened / n,
        "obstacle": obs_name,
        "positive": bool(done) and not collided,
    }
    env.close()
    return images, actions, meta


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    vla, processor = study.load_vla()
    kept, rejected = [], []
    for task in TASKS:
        language = task.replace("_", " ")
        label = language + ", avoiding the moka pot"
        short = SHORT[task]
        bddl = sweep.BDDL_DIR / f"{short}_moka.bddl"
        sweep.write_moka_bddl(sweep.STOCK_DIR / f"{task}.bddl", bddl)
        study.MOKA_BDDL = bddl
        study.LANGUAGE = language
        inits = torch.load(sweep.INIT_DIR / f"{task}.pruned_init", weights_only=False)
        for episode in TRAIN_EPISODES:
            env = study.make_env(sweep.STOCK_DIR / f"{task}.bddl")
            env.reset()
            env.set_init_state(np.asarray(inits[episode]))
            for _ in range(study.WAIT_STEPS):
                env.step([0.0] * 6 + [-1.0])
            joints = study.capture_joints(env.env.sim)
            env.close()
            for along, perp_m in OFFSETS:
                tag = f"{short}_e{episode}_a{along:.2f}_p{perp_m:.2f}"
                print(f"\n######## {tag} ########", flush=True)
                env, obs = study.prepare_moka_env(joints, along=along, perp_m=perp_m)
                images, actions, meta = rollout_record(env, obs, vla, processor, language)
                meta.update(
                    {
                        "tag": tag,
                        "task": short,
                        "episode": episode,
                        "along": along,
                        "perp_m": perp_m,
                        "query_instruction": language,
                        "label_instruction": label,
                    }
                )
                print(
                    f"{tag}: positive={meta['positive']} success={meta['success']} "
                    f"collided={meta['collided']} steps={meta['n_steps']} "
                    f"cbf_rate={meta['intervention_frequency']:.2f} min_bowl={meta['min_bowl_distance']:.3f}",
                    flush=True,
                )
                if meta["positive"]:
                    np.savez_compressed(
                        OUT / f"{tag}.npz",
                        images=np.stack(images),
                        actions=np.stack(actions),
                        label=np.array(label),
                    )
                    kept.append(meta)
                else:
                    rejected.append(meta)
                with open(OUT / "kept.json", "w") as f:
                    json.dump(kept, f, indent=2)
                with open(OUT / "rejected.json", "w") as f:
                    json.dump(rejected, f, indent=2)
    print(f"\nkept {len(kept)} rejected {len(rejected)}", flush=True)


if __name__ == "__main__":
    main()
