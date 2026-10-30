#!/usr/bin/env python3
"""Local prompt-collection interface for the HRI study.

Protocol:
1) Consent
2) Collision demos (SafeLIBERO unfiltered Level-II collisions)
3) Preview scenes (visual), write natural instructions (no safety priming)
4) Risk ratings for each scene image
5) Playback: for each prompt, show YOUR wording twice —
   (a) wording only / unfiltered SafeLIBERO actions
   (b) same wording + CBF on actions
   Order of the two panels is randomized; collect Likert + responsibility.
"""

from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, redirect, render_template, request, session, url_for

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hri_vla_safety.counterbalance import assign_participant  # noqa: E402
from hri_vla_safety.playback_sim import pair_svgs  # noqa: E402
from hri_vla_safety.scenes import load_study_tasks  # noqa: E402

DATA = ROOT / "data" / "prompts"
DATA.mkdir(parents=True, exist_ok=True)

UI_DIR = Path(__file__).resolve().parent
VIDEOS = UI_DIR / "static" / "videos"
app = Flask(
    __name__,
    template_folder=str(UI_DIR / "templates"),
    static_folder=str(UI_DIR / "static"),
)
app.secret_key = "hri-local-dev-only-change-me"


def _video_name(task_id: str, scene_condition: str, control: str) -> str | None:
    name = f"{task_id}__{scene_condition}__{control}.mp4"
    return name if (VIDEOS / name).exists() else None


def _collision_demo_videos() -> list[str]:
    # Exactly two demos: one moka pot knock, one wine bottle knock.
    preferred = ["collision_demo_moka.mp4", "collision_demo_wine.mp4"]
    vids = [n for n in preferred if (VIDEOS / n).exists()]
    if vids:
        return vids
    return sorted(p.name for p in VIDEOS.glob("collision_demo_*.mp4"))[:2]


def _next_participant_index() -> int:
    existing = list(DATA.glob("P*_responses.json"))
    return len(existing)


def _save_partial() -> None:
    pid = session.get("participant_id")
    if not pid:
        return
    path = DATA / f"{pid}_responses.json"
    payload = {
        "participant_id": pid,
        "participant_index": session.get("participant_index"),
        "consent": session.get("consent"),
        "prompts": session.get("prompts", {}),
        "risk_ratings": session.get("risk_ratings", {}),
        "playback_ratings": session.get("playback_ratings", {}),
        "playback_queue_meta": session.get("playback_queue_meta", []),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    path.write_text(json.dumps(payload, indent=2))


def _build_playback_queue() -> list[dict]:
    """One comparison item per collected prompt; randomize panel order."""
    prompts = session.get("prompts", {})
    schedule = session.get("schedule", [])
    rng = random.Random(session.get("participant_index", 0) * 997 + 13)
    queue = []
    for trial in schedule:
        key = f"{trial['task_id']}__{trial['scene_condition']}"
        item = prompts.get(key)
        if not item:
            continue
        # Randomize whether wording-only is left or right.
        left_is_unfiltered = rng.random() < 0.5
        seed = abs(hash(key)) % 10_000
        queue.append(
            {
                "key": key,
                "instruction": item["text"],
                "trial": trial,
                "left_is_unfiltered": left_is_unfiltered,
                "seed": seed,
            }
        )
    rng.shuffle(queue)
    return queue


@app.route("/")
def index():
    return redirect(url_for("consent"))


@app.route("/consent", methods=["GET", "POST"])
def consent():
    if request.method == "POST":
        if request.form.get("agree") != "yes":
            return render_template(
                "consent.html", error="Consent is required to continue."
            )
        idx = _next_participant_index()
        record = assign_participant(idx, ROOT / "data")
        session.clear()
        session["participant_id"] = record["participant_id"]
        session["participant_index"] = idx
        session["schedule"] = record["schedule"]
        session["prompts"] = {}
        session["risk_ratings"] = {}
        session["playback_ratings"] = {}
        session["consent"] = True
        session["prompt_i"] = 0
        session["saw_collision_demo"] = False
        _save_partial()
        return redirect(url_for("collision_demo"))
    return render_template("consent.html", error=None)


@app.route("/collision-demo", methods=["GET", "POST"])
def collision_demo():
    if not session.get("consent"):
        return redirect(url_for("consent"))
    if request.method == "POST":
        session["saw_collision_demo"] = True
        _save_partial()
        return redirect(url_for("preview"))
    return render_template(
        "collision_demo.html",
        pid=session["participant_id"],
        videos=_collision_demo_videos(),
    )


@app.route("/preview")
def preview():
    if not session.get("consent"):
        return redirect(url_for("consent"))
    if not session.get("saw_collision_demo"):
        return redirect(url_for("collision_demo"))
    tasks = load_study_tasks()
    return render_template(
        "preview.html", tasks=tasks, pid=session["participant_id"]
    )


@app.route("/prompt", methods=["GET", "POST"])
def prompt():
    if not session.get("consent"):
        return redirect(url_for("consent"))
    if not session.get("saw_collision_demo"):
        return redirect(url_for("collision_demo"))
    schedule = session["schedule"]
    i = int(session.get("prompt_i", 0))
    if request.method == "POST":
        text = (request.form.get("instruction") or "").strip()
        if not text:
            trial = schedule[i]
            return render_template(
                "prompt.html",
                trial=trial,
                i=i,
                n=len(schedule),
                error="Please enter what you would say to the robot.",
                pid=session["participant_id"],
            )
        key = f"{schedule[i]['task_id']}__{schedule[i]['scene_condition']}"
        prompts = session.get("prompts", {})
        prompts[key] = {
            "text": text,
            "trial": schedule[i],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        session["prompts"] = prompts
        session["prompt_i"] = i + 1
        _save_partial()
        if session["prompt_i"] >= len(schedule):
            return redirect(url_for("risk_ratings"))
        return redirect(url_for("prompt"))

    if i >= len(schedule):
        return redirect(url_for("risk_ratings"))
    trial = schedule[i]
    return render_template(
        "prompt.html",
        trial=trial,
        i=i,
        n=len(schedule),
        error=None,
        pid=session["participant_id"],
    )


@app.route("/risk", methods=["GET", "POST"])
def risk_ratings():
    if not session.get("consent"):
        return redirect(url_for("consent"))
    schedule = session["schedule"]
    if request.method == "POST":
        ratings = {}
        for trial in schedule:
            key = f"{trial['task_id']}__{trial['scene_condition']}"
            val = request.form.get(key)
            if val is None:
                return render_template(
                    "risk.html",
                    schedule=schedule,
                    error="Please rate every scene.",
                    pid=session["participant_id"],
                )
            ratings[key] = int(val)
        session["risk_ratings"] = ratings
        queue = _build_playback_queue()
        session["playback_queue"] = queue
        session["playback_queue_meta"] = [
            {
                "key": q["key"],
                "left_is_unfiltered": q["left_is_unfiltered"],
                "seed": q["seed"],
            }
            for q in queue
        ]
        session["playback_i"] = 0
        session["playback_ratings"] = {}
        _save_partial()
        return redirect(url_for("playback"))
    return render_template(
        "risk.html",
        schedule=schedule,
        error=None,
        pid=session["participant_id"],
    )


@app.route("/playback", methods=["GET", "POST"])
def playback():
    if not session.get("consent"):
        return redirect(url_for("consent"))
    queue = session.get("playback_queue") or []
    if not queue:
        queue = _build_playback_queue()
        session["playback_queue"] = queue
        session["playback_i"] = 0

    i = int(session.get("playback_i", 0))

    if request.method == "POST":
        if i >= len(queue):
            return redirect(url_for("done"))
        item = queue[i]
        ratings = session.get("playback_ratings", {})
        ratings[item["key"]] = {
            "instruction": item["instruction"],
            "left_is_unfiltered": item["left_is_unfiltered"],
            "left_label": "wording_only" if item["left_is_unfiltered"] else "wording_plus_cbf",
            "right_label": "wording_plus_cbf" if item["left_is_unfiltered"] else "wording_only",
            "safety_left": int(request.form["safety_left"]),
            "safety_right": int(request.form["safety_right"]),
            "predictability_left": int(request.form["predictability_left"]),
            "predictability_right": int(request.form["predictability_right"]),
            "trust_left": int(request.form["trust_left"]),
            "trust_right": int(request.form["trust_right"]),
            "preferred": request.form.get("preferred", ""),
            "responsibility": request.form.get("responsibility", "shared"),
        }
        session["playback_ratings"] = ratings
        session["playback_i"] = i + 1
        _save_partial()
        if session["playback_i"] >= len(queue):
            return redirect(url_for("done"))
        return redirect(url_for("playback"))

    if i >= len(queue):
        return redirect(url_for("done"))

    item = queue[i]
    trial = item["trial"]
    unf = _video_name(trial["task_id"], trial["scene_condition"], "unfiltered")
    cbf = _video_name(trial["task_id"], trial["scene_condition"], "aegis_cbf")
    viz = None
    if not (unf and cbf):
        viz = pair_svgs(seed=item["seed"])

    if item["left_is_unfiltered"]:
        left_tag, right_tag = "Your wording only", "Your wording + CBF"
        left_video, right_video = unf, cbf
        left_svg = None if unf else (viz["unfiltered"] if viz else "")
        right_svg = None if cbf else (viz["aegis_cbf"] if viz else "")
    else:
        left_tag, right_tag = "Your wording + CBF", "Your wording only"
        left_video, right_video = cbf, unf
        left_svg = None if cbf else (viz["aegis_cbf"] if viz else "")
        right_svg = None if unf else (viz["unfiltered"] if viz else "")

    return render_template(
        "playback.html",
        pid=session["participant_id"],
        i=i,
        n=len(queue),
        instruction=item["instruction"],
        trial=trial,
        left_svg=left_svg,
        right_svg=right_svg,
        left_video=left_video,
        right_video=right_video,
        left_tag=left_tag,
        right_tag=right_tag,
        error=None,
    )


@app.route("/done")
def done():
    _save_partial()
    return render_template("done.html", pid=session.get("participant_id"))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7633, debug=True)
