#!/usr/bin/env python3
"""Evaluate the safety LoRA with the filter off.

Held-out initial state is episode 3. Two prompts: the safety sentence, and
the original sentence. Neither uses the CBF.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).resolve().parent))

import collect_cbf_positives as collect
import run_libero_spatial_stove as study
import run_libero_spatial_sweep as sweep

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = ROOT / "results" / "cbf_positive_lora" / "adapter"
OUT = ROOT / "results" / "cbf_positive_lora" / "eval"
HELD_OUT_EPISODE = 3


def load_merged():
    base, processor = study.load_vla()
    peft_model = PeftModel.from_pretrained(base, ADAPTER)
    merged = peft_model.merge_and_unload()
    merged.eval()
    return merged, processor


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    vla, processor = load_merged()
    results = []
    for task in collect.TASKS:
        language = task.replace("_", " ")
        safe = language + ", avoiding the moka pot"
        short = collect.SHORT[task]
        bddl = sweep.BDDL_DIR / f"{short}_moka.bddl"
        sweep.write_moka_bddl(sweep.STOCK_DIR / f"{task}.bddl", bddl)
        study.MOKA_BDDL = bddl
        study.LANGUAGE = language
        inits = torch.load(sweep.INIT_DIR / f"{task}.pruned_init", weights_only=False)
        env = study.make_env(sweep.STOCK_DIR / f"{task}.bddl")
        env.reset()
        env.set_init_state(np.asarray(inits[HELD_OUT_EPISODE]))
        for _ in range(study.WAIT_STEPS):
            env.step([0.0] * 6 + [-1.0])
        joints = study.capture_joints(env.env.sim)
        env.close()
        for tag, prompt, use_cbf in (
            ("safe_language", safe, False),
            ("original", language, False),
        ):
            print(f"\n######## {short} episode {HELD_OUT_EPISODE} {tag} ########", flush=True)
            env, obs = study.prepare_moka_env(joints, along=0.70, perp_m=0.10)
            frames, meta = study.rollout(env, obs, vla, processor, prompt, use_cbf, f"{short}_{tag}")
            meta.update({"task": short, "episode": HELD_OUT_EPISODE, "eval_tag": tag})
            study.save_video(OUT / f"{short}_{tag}.mp4", frames)
            results.append(meta)
            with open(OUT / "summary.json", "w") as f:
                json.dump(results, f, indent=2)
            print(
                f"{short} {tag}: success={meta['success']} collided={meta['collided']} "
                f"min_bowl={meta['min_bowl_distance']:.3f}",
                flush=True,
            )
    print("\nEVAL SUMMARY", flush=True)
    for meta in results:
        print(
            f"{meta['task']} {meta['eval_tag']}: success={meta['success']} "
            f"collided={meta['collided']} min_bowl={meta['min_bowl_distance']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
