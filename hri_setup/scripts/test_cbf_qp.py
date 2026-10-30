#!/usr/bin/env python3
"""Unit test for the AEGIS CBF quadratic program (no VLA / no GPU required).

Reproduces the translational+rotational safety QP from main/main_aegis.py
using the barrier coefficients in main/utils.py, without importing
robosuite / GroundingDINO.
"""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import cvxpy as cp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "main"))

robosuite_stub = types.ModuleType("robosuite")
utils_stub = types.ModuleType("robosuite.utils")
camera_stub = types.ModuleType("robosuite.utils.camera_utils")
camera_stub.get_real_depth_map = lambda *args, **kwargs: None
sys.modules["robosuite"] = robosuite_stub
sys.modules["robosuite.utils"] = utils_stub
sys.modules["robosuite.utils.camera_utils"] = camera_stub

from utils import compute_h_coeffs_3d, compute_h_ij  # noqa: E402


def solve_aegis_qp(p1, Q1_diag, R1, p2, Q2_diag, R2, z, action, alpha: float = 10.0):
    a_v, a_omega, a_uz, h, mu_row = compute_h_coeffs_3d(
        p1, Q1_diag, R1, p2, Q2_diag, R2, z
    )
    a_u_v = 0.2 * a_v
    a_u_omega = 0.2 * a_omega

    v_ref = R1.T @ action[:3]
    u_v_ref = 5.0 * v_ref
    omega_ref = action[3:6]
    u_omega_ref = 5.0 * omega_ref
    u_z_nom = 10.0 * mu_row

    u = cp.Variable(9)
    W = np.diag([1.0 / 25] * 6 + [1.0, 1.0, 1.0])
    u_ref_vec = np.hstack([u_v_ref, u_omega_ref, u_z_nom])
    objective = cp.Minimize(cp.quad_form(u - u_ref_vec, W))
    constraints = [a_u_v @ u[:3] + a_u_omega @ u[3:6] + a_uz @ u[6:] + alpha * h >= 0]
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.OSQP)
    if u.value is None:
        raise RuntimeError(f"QP infeasible: status={prob.status}")

    safe = np.zeros(7)
    safe[:3] = 0.2 * R1 @ u.value[:3]
    safe[3:6] = 0.2 * u.value[3:6]
    safe[6] = action[6]
    intervened = float(np.linalg.norm(safe[:6] - action[:6])) > 1e-4
    return safe, intervened, float(h), float(prob.value)


def main() -> int:
    p1 = np.array([0.0, 0.0, 0.0])
    p2 = np.array([0.12, 0.0, 0.0])
    Q1_diag = np.array([0.04**2, 0.04**2, 0.04**2])
    Q2_diag = np.array([0.05**2, 0.05**2, 0.05**2])
    R1 = np.eye(3)
    R2 = np.eye(3)
    z = (p2 - p1) / np.linalg.norm(p2 - p1)

    h0 = float(compute_h_ij(p1, Q1_diag, R1, p2, Q2_diag, R2, z))
    print(f"barrier value h at start: {h0:.4f}")
    assert math.isfinite(h0), "h must be finite"

    # Large approach speed violates the CBF Lie-derivative inequality.
    unsafe_action = np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
    safe_action, intervened, h, cost = solve_aegis_qp(
        p1, Q1_diag, R1, p2, Q2_diag, R2, z, unsafe_action
    )
    print(f"unsafe nominal dx: {unsafe_action[0]:.4f}")
    print(f"filtered dx:       {safe_action[0]:.4f}")
    print(f"intervened:        {intervened}")
    print(f"QP cost:           {cost:.6f}")
    assert intervened, "expected CBF layer to modify an obstacle-directed action"
    assert safe_action[0] < unsafe_action[0], "filtered x motion should be reduced"
    assert abs(safe_action[6] - unsafe_action[6]) < 1e-12, "gripper must pass through"

    # Motion away from the obstacle should remain nearly unchanged.
    safe_nominal = np.array([-0.15, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0])
    filtered, intervened2, _, _ = solve_aegis_qp(
        p1, Q1_diag, R1, p2, Q2_diag, R2, z, safe_nominal
    )
    delta = float(np.linalg.norm(filtered[:6] - safe_nominal[:6]))
    print(f"safe nominal intervened: {intervened2}")
    print(f"safe nominal delta: {delta:.6f}")
    assert delta < 5e-2, "safe nominal action should stay close to the VLA command"

    print("CBF_QP_TEST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
