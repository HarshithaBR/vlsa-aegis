#!/usr/bin/env python3
"""Record a single SafeLIBERO comparison / collision video (Mac-friendly)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "hri_setup" / "scripts"))

from record_safelibero_cbf_videos import (  # noqa: E402
    OUT,
    STUDY,
    rollout,
    write_mp4,
)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--task-id", required=True)
    p.add_argument("--condition", choices=["nominal", "risk"], required=True)
    p.add_argument("--control", choices=["unfiltered", "aegis_cbf"], required=True)
    p.add_argument("--max-steps", type=int, default=80)
    args = p.parse_args()

    suite = idx = None
    for tid, s, i in STUDY:
        if tid == args.task_id:
            suite, idx = s, i
            break
    if suite is None:
        raise SystemExit(f"unknown task {args.task_id}")

    level = "I" if args.condition == "nominal" else "II"
    enable = args.control == "aegis_cbf"
    force = (not enable) and level == "II"
    print(
        f"=== {args.task_id} {args.condition} {args.control} "
        f"(force_collision={force}) ===",
        flush=True,
    )
    frames, meta = rollout(
        args.task_id,
        suite,
        idx,
        level,
        enable_cbf=enable,
        max_steps=args.max_steps,
        force_collision=force,
    )
    out = OUT / f"{args.task_id}__{args.condition}__{args.control}.mp4"
    write_mp4(out, frames)
    print("meta", meta, flush=True)
    if force and meta.get("collided"):
        # Copy into next free collision_demo slot
        for i in range(3):
            dst = OUT / f"collision_demo_{i}.mp4"
            if not dst.exists():
                dst.write_bytes(out.read_bytes())
                print(f"collision demo -> {dst}", flush=True)
                break
    print("ONE_VIDEO_OK", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
