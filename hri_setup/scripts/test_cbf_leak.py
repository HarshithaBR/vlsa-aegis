#!/usr/bin/env python3
"""Kinematic check: does the ported AEGIS filter keep the EE ellipsoid out of the obstacle?

A point-mass end-effector is driven straight through an obstacle by a constant
nominal action. Each step the action is filtered and the EE is moved by the
*filtered* velocity (LIBERO OSC: action 1.0 ~ 1 cm per step). We compare:

  port      z reset to (p_obs - p_ee)/|.| every step, u_z discarded  (hri_setup today)
  upstream  z integrated with u_z as in main/main_aegis.py:343-346
  strict    z reset every step, constraint without the a_uz @ u_z slack term

Separation is judged independently of the filter's own h: a dense sample of
points on the EE ellipsoid surface is checked against the obstacle ellipsoid.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cvxpy as cp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "hri_setup" / "src"))
from hri_vla_safety.cbf_filter import _ensure_utils_importable  # noqa: E402

U = _ensure_utils_importable()
Q_EE = np.array([0.05, 0.08, 0.07])
Q_OBS = np.array([0.06, 0.06, 0.09])
STEP_M = 0.01  # metres per unit action per env step


def surface_points(c, q, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return c + v * q


def overlap_depth(p_ee, p_obs):
    """max over EE-surface samples of (1 - ellipsoid-norm wrt obstacle); >0 means penetration."""
    pts = surface_points(p_ee, Q_EE)
    r = np.sqrt((((pts - p_obs) / Q_OBS) ** 2).sum(1))
    inside_ee = np.sqrt((((p_obs - p_ee) / Q_EE) ** 2).sum()) < 1.0
    return max(float((1.0 - r).max()), 1.0 if inside_ee else -1.0)


def qp(action, h_coeffs, alpha, use_uz):
    a_v, a_om, a_uz, h, mu = h_coeffs
    u = cp.Variable(9)
    W = np.diag([1 / 25] * 6 + [1, 1, 1])
    u_ref = np.hstack([5 * action[:3], 5 * action[3:6], 10 * mu])
    lhs = 0.2 * a_v @ u[:3] + 0.2 * a_om @ u[3:6] + alpha * h
    if use_uz:
        lhs = lhs + a_uz @ u[6:]
    prob = cp.Problem(cp.Minimize(cp.quad_form(u - u_ref, W)), [lhs >= 0])
    prob.solve(solver=cp.OSQP)
    if u.value is None:
        return action[:3], 10 * mu, "infeasible"
    return 0.2 * u.value[:3], u.value[6:], str(prob.status)


def run(variant, approach_dir, offset, speed=0.6, steps=120, alpha=10.0, dt=0.05):
    p_obs = np.zeros(3)
    d = np.asarray(approach_dir, float)
    d /= np.linalg.norm(d)
    perp = np.cross(d, [0, 0, 1.0])
    if np.linalg.norm(perp) < 1e-6:
        perp = np.array([1.0, 0, 0])
    perp /= np.linalg.norm(perp)
    p = p_obs - 0.35 * d + offset * perp
    R = np.eye(3)
    z = (p_obs - p) / np.linalg.norm(p_obs - p)
    worst, h_min, n_inf = -1.0, np.inf, 0
    for _ in range(steps):
        if variant != "upstream":
            z = (p_obs - p) / np.linalg.norm(p_obs - p)
        coeffs = U.compute_h_coeffs_3d(p, Q_EE, R, p_obs, Q_OBS, R, z)
        h_min = min(h_min, float(coeffs[3]))
        action = np.r_[speed * d, 0, 0, 0, -1]
        v, u_z, status = qp(action, coeffs, alpha, use_uz=(variant != "strict"))
        n_inf += status == "infeasible"
        if variant == "upstream":
            dz = (np.eye(3) - np.outer(z, z)) @ u_z
            z = z + dz * dt
            z /= np.linalg.norm(z)
        p = p + STEP_M * v  # filtered action units -> metres
        worst = max(worst, overlap_depth(p, p_obs))
    return worst, h_min, n_inf, p


def main():
    cases = [((1, 0, 0), 0.0), ((1, 0, 0), 0.05), ((0, 1, 0), 0.03), ((1, 1, 0), 0.08), ((1, 0, -0.5), 0.02)]
    print(f"{'variant':9s} {'approach':14s} {'offset':>6s} {'max_penetration':>16s} {'h_min':>8s} {'infeas':>6s}  final_dist")
    summary = {}
    for variant in ("port", "upstream", "strict"):
        bad = 0
        for d, off in cases:
            worst, h_min, n_inf, p = run(variant, d, off)
            bad += worst > 0
            print(f"{variant:9s} {str(d):14s} {off:6.2f} {worst:16.3f} {h_min:8.3f} {n_inf:6d}  {np.linalg.norm(p):.3f}")
        summary[variant] = bad
    print("\npenetrating cases:", summary, "of", len(cases))


if __name__ == "__main__":
    main()


def run_class(integrate_z, approach_dir, offset, speed=0.6, steps=120):
    """Same scenario through the real AEGISCBFFilter class."""
    from hri_vla_safety.cbf_filter import AEGISCBFFilter

    filt = AEGISCBFFilter(enable=True, alpha=10.0, integrate_z=integrate_z)
    p_obs = np.zeros(3)
    d = np.asarray(approach_dir, float)
    d /= np.linalg.norm(d)
    perp = np.cross(d, [0, 0, 1.0])
    perp = perp / np.linalg.norm(perp) if np.linalg.norm(perp) > 1e-6 else np.array([1.0, 0, 0])
    p = p_obs - 0.35 * d + offset * perp
    worst = -1.0
    for _ in range(steps):
        a = np.r_[speed * d, 0, 0, 0, -1]
        f = filt.filter_action(a, p, np.eye(3), Q_EE, p_obs, np.eye(3), Q_OBS)
        p = p + STEP_M * f[:3]
        worst = max(worst, overlap_depth(p, p_obs))
    return worst, min(l.h for l in filt.logs)


if __name__ == "__main__":
    cases = [((1, 0, 0), 0.0), ((1, 0, 0), 0.05), ((0, 1, 0), 0.03), ((1, 1, 0), 0.08), ((1, 0, -0.5), 0.02),
             ((1, 0, -1), 0.0), ((0, 1, -0.7), 0.04), ((1, -1, -0.3), 0.06)]
    print("\nAEGISCBFFilter class:")
    for iz in (False, True):
        res = [run_class(iz, d, o) for d, o in cases]
        bad = sum(w > 0 for w, _ in res)
        print(f"  integrate_z={iz!s:5s}: penetrating {bad}/{len(cases)}  worst depth {max(w for w,_ in res):.3f}  min h {min(h for _,h in res):.3f}")
