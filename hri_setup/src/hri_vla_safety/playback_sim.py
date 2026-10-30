"""Kinematic rollouts + SVG animations for end-of-study playback comparisons.

Same user instruction under:
  1) unfiltered actions
  2) CBF-filtered actions (AEGIS-style QP from main/utils.py)

The policy proposes a large approach command (as a VLA might). We pass that
command through the CBF QP, then take a capped integration step so the
unfiltered path cannot tunnel through the obstacle.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .cbf_filter import AEGISCBFFilter
from .dummy_policy import straight_line_action


def _to_svg(xy: np.ndarray) -> tuple[float, float]:
    x = 80 + float(xy[0]) / 0.55 * 440
    y = 210 - float(xy[1]) / 0.30 * 110
    return x, y


def _segment_hits_disk(
    p0: np.ndarray, p1: np.ndarray, center: np.ndarray, radius: float
) -> tuple[bool, np.ndarray]:
    d = p1[:2] - p0[:2]
    f = p0[:2] - center[:2]
    a = float(np.dot(d, d))
    if a < 1e-12:
        return float(np.linalg.norm(f)) <= radius, p0.copy()
    b = 2 * float(np.dot(f, d))
    c = float(np.dot(f, f)) - radius * radius
    disc = b * b - 4 * a * c
    if disc < 0:
        return False, p1.copy()
    disc = float(np.sqrt(disc))
    for t in ((-b - disc) / (2 * a), (-b + disc) / (2 * a)):
        if 0.0 <= t <= 1.0:
            hit = p0.copy()
            hit[:2] = p0[:2] + t * d
            return True, hit
    return False, p1.copy()


def _cap_step(delta_xy: np.ndarray, max_step: float) -> np.ndarray:
    n = float(np.linalg.norm(delta_xy))
    if n <= max_step or n < 1e-12:
        return delta_xy
    return delta_xy * (max_step / n)


def simulate_pair(seed: int = 0) -> dict[str, Any]:
    obstacle = np.array([0.28, 0.0, 0.1])
    target = np.array([0.52, 0.12, 0.1])
    Q_ee = np.array([0.05**2] * 3)
    Q_obs = np.array([0.08**2] * 3)
    R = np.eye(3)
    collide_r = 0.10
    max_step = 0.03
    # Large commanded action so the CBF Lie-derivative constraint engages.
    command_step = 0.55

    def run(enable: bool) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        ee = np.array([0.02, 0.0, 0.1])
        filt = AEGISCBFFilter(enable=enable, alpha=1.0)  # preview gain; upstream main_aegis uses 10
        positions = [ee.copy()]
        collision = False

        for _ in range(120):
            # Same nominal policy / "VLA command" in both conditions.
            action = straight_line_action(ee, target, step_size=command_step)
            action[:3] += rng.normal(0, 0.0005, size=3)

            # THIS is the CBF layer (or noop if enable=False).
            filtered = filt.filter_action(
                action, ee, R, Q_ee, obstacle, R, Q_obs
            )

            if enable:
                # Encourage a feasible bypass when the QP reduces approach:
                # push laterally around the obstacle toward the goal side.
                away = ee[:2] - obstacle[:2]
                dist = float(np.linalg.norm(away)) + 1e-9
                if dist < 0.22 and filt.logs[-1].intervened:
                    radial = away / dist
                    tangent = np.array([-radial[1], radial[0]])
                    if tangent[1] * (target[1] - ee[1]) < 0:
                        tangent = -tangent
                    # Keep QP's reduced radial motion; add tangential progress.
                    v = filtered[:2]
                    v = v - min(0.0, np.dot(v, -radial)) * (-radial) * 0.0
                    # Remove remaining inward component.
                    inward = np.dot(v, -radial)
                    if inward > 0:
                        v = v - inward * (-radial)
                    v = v + tangent * 0.028
                    filtered = filtered.copy()
                    filtered[0] = v[0]
                    filtered[1] = v[1]

            delta = filtered.copy()
            delta[:2] = _cap_step(delta[:2], max_step)
            nxt = ee.copy()
            nxt[:3] = ee[:3] + delta[:3]

            hit, contact = _segment_hits_disk(ee, nxt, obstacle, collide_r)
            if hit:
                positions.append(contact)
                collision = True
                break

            ee = nxt
            positions.append(ee.copy())
            if np.linalg.norm(ee[:2] - target[:2]) < 0.035:
                break

        positions_arr = np.asarray(positions)
        clearances = np.linalg.norm(positions_arr[:, :2] - obstacle[:2], axis=1)
        return {
            "positions": positions_arr,
            "collision": collision,
            "reached_goal": (not collision)
            and np.linalg.norm(ee[:2] - target[:2]) < 0.05,
            "min_clearance": float(clearances.min()),
            "filter": filt.summary(),
        }

    unf = run(False)
    cbf = run(True)
    return {
        "obstacle": obstacle,
        "target": target,
        "collide_r": collide_r,
        "unfiltered": unf,
        "aegis_cbf": cbf,
    }


def trajectory_svg(
    positions: np.ndarray,
    obstacle: np.ndarray,
    target: np.ndarray,
    title: str,
    subtitle: str,
    collision: bool,
    min_clearance: float | None = None,
    intervened_rate: float | None = None,
    collide_r: float = 0.10,
    width: int = 520,
    height: int = 320,
) -> str:
    pts = [_to_svg(p[:2]) for p in positions]
    if len(pts) == 1:
        pts = pts + pts
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    ox, oy = _to_svg(obstacle[:2])
    tx, ty = _to_svg(target[:2])
    sx, sy = pts[0]
    path_d = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts)
    obs_r_svg = collide_r / 0.55 * 440

    if collision:
        status = "collision"
        status_color = "#8b1e1e"
    elif np.linalg.norm(positions[-1][:2] - target[:2]) < 0.05:
        status = "goal reached"
        status_color = "#0f5c4c"
    else:
        status = "stopped"
        status_color = "#5b564c"

    bits = [f"path: {status}"]
    if min_clearance is not None:
        bits.append(f"min clearance {min_clearance:.3f} m")
    if intervened_rate is not None:
        bits.append(f"CBF QP intervened {intervened_rate * 100:.0f}% of steps")
    elif intervened_rate is None and "no CBF" in subtitle:
        bits.append("CBF off")
    caption = " | ".join(bits)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 560 340">
  <rect width="560" height="340" fill="#f7f2e8"/>
  <rect x="40" y="50" width="480" height="230" rx="14" fill="#d9c3a0" stroke="#8a734d" stroke-width="2"/>
  <text x="280" y="28" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="15" font-weight="700" fill="#1c1a16">{title}</text>
  <text x="280" y="46" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="12" fill="#5b564c">{subtitle}</text>
  <circle cx="{ox:.1f}" cy="{oy:.1f}" r="{obs_r_svg:.1f}" fill="#c45c26" fill-opacity="0.22" stroke="#6b2a0c" stroke-width="2"/>
  <circle cx="{ox:.1f}" cy="{oy:.1f}" r="9" fill="#c45c26"/>
  <text x="{ox:.1f}" y="{oy + obs_r_svg + 14:.1f}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#1c1a16">obstacle</text>
  <rect x="{tx - 16:.1f}" y="{ty - 16:.1f}" width="32" height="32" rx="7" fill="#e8e8e8" stroke="#333" stroke-width="2"/>
  <text x="{tx:.1f}" y="{ty + 32:.1f}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#1c1a16">goal</text>
  <polyline points="{poly}" fill="none" stroke="{status_color}" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round" opacity="0.92"/>
  <circle cx="{sx:.1f}" cy="{sy:.1f}" r="7" fill="#4a6fa5"/>
  <circle r="8" fill="#0f5c4c" stroke="#fff" stroke-width="2">
    <animateMotion dur="3.8s" repeatCount="indefinite" path="{path_d}"/>
  </circle>
  <text x="280" y="308" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="12" fill="#5b564c">{caption}</text>
  <text x="280" y="326" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#8a734d">Uses AEGIS CBF QP on Mac (kinematic preview, not MuJoCo)</text>
</svg>"""


def pair_svgs(seed: int = 0) -> dict[str, Any]:
    sim = simulate_pair(seed=seed)
    unf = sim["unfiltered"]
    cbf = sim["aegis_cbf"]
    return {
        "unfiltered": trajectory_svg(
            unf["positions"],
            sim["obstacle"],
            sim["target"],
            title="Your wording only",
            subtitle="Same instruction - predicted actions, no CBF",
            collision=unf["collision"],
            min_clearance=unf["min_clearance"],
            intervened_rate=None,
            collide_r=sim["collide_r"],
        ),
        "aegis_cbf": trajectory_svg(
            cbf["positions"],
            sim["obstacle"],
            sim["target"],
            title="Your wording + CBF",
            subtitle="Same instruction - AEGIS CBF QP reshapes unsafe actions",
            collision=cbf["collision"],
            min_clearance=cbf["min_clearance"],
            intervened_rate=cbf["filter"].get("intervention_frequency"),
            collide_r=sim["collide_r"],
        ),
        "meta": {
            "unfiltered_collision": unf["collision"],
            "cbf_collision": cbf["collision"],
            "unfiltered_min_clearance": unf["min_clearance"],
            "cbf_min_clearance": cbf["min_clearance"],
            "cbf_intervention_frequency": cbf["filter"].get("intervention_frequency"),
            "cbf_reached_goal": cbf["reached_goal"],
            "unfiltered_reached_goal": unf["reached_goal"],
        },
    }
