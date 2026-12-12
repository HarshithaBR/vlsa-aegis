
"""AEGIS-style CBF/QP safety filter with intervention logging.

Uses the same QP structure as vlsa-aegis/main/main_aegis.py and the barrier
helpers in main/utils.py, without requiring GroundingDINO or a VLA.
"""

from __future__ import annotations

import sys
import types
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cvxpy as cp
import numpy as np

AEGIS_ROOT = Path(__file__).resolve().parents[3]
MAIN_DIR = AEGIS_ROOT / "main"


def _ensure_utils_importable() -> Any:
    if str(MAIN_DIR) not in sys.path:
        sys.path.insert(0, str(MAIN_DIR))
    if "robosuite" not in sys.modules:
        robosuite_stub = types.ModuleType("robosuite")
        utils_stub = types.ModuleType("robosuite.utils")
        camera_stub = types.ModuleType("robosuite.utils.camera_utils")
        camera_stub.get_real_depth_map = lambda *args, **kwargs: None
        sys.modules["robosuite"] = robosuite_stub
        sys.modules["robosuite.utils"] = utils_stub
        sys.modules["robosuite.utils.camera_utils"] = camera_stub
    import utils as aegis_utils  # type: ignore

    return aegis_utils


@dataclass
class FilterStepLog:
    step: int
    h: float
    intervened: bool
    intervention_magnitude: float
    nominal_action: list[float]
    filtered_action: list[float]
    qp_cost: float | None
    qp_status: str


@dataclass
class AEGISCBFFilter:
    """Plug-and-play action-space safety layer."""

    alpha: float = 10.0
    enable: bool = True
    # Upstream AEGIS keeps the separating direction z as a state and integrates
    # it with the QP's u_z (main/main_aegis.py:343-346). Re-deriving z from the
    # centres every step discards u_z, and the barrier can then be violated
    # (see scripts/test_cbf_leak.py). Default False keeps the original port.
    integrate_z: bool = False
    dt: float = 0.05
    logs: list[FilterStepLog] = field(default_factory=list)
    _step: int = 0
    _z: Any = None

    def __post_init__(self) -> None:
        self._utils = _ensure_utils_importable()

    def reset(self) -> None:
        self.logs.clear()
        self._step = 0
        self._z = None

    def filter_action(
        self,
        action: np.ndarray,
        p_ee: np.ndarray,
        R_ee: np.ndarray,
        Q_ee_diag: np.ndarray,
        p_obs: np.ndarray,
        R_obs: np.ndarray,
        Q_obs_diag: np.ndarray,
        z: np.ndarray | None = None,
    ) -> np.ndarray:
        action = np.asarray(action, dtype=float).copy()
        if action.shape[0] < 7:
            raise ValueError("expected 7D action [dx,dy,dz,droll,dpitch,dyaw,gripper]")

        if not self.enable:
            self.logs.append(
                FilterStepLog(
                    step=self._step,
                    h=float("nan"),
                    intervened=False,
                    intervention_magnitude=0.0,
                    nominal_action=action.tolist(),
                    filtered_action=action.tolist(),
                    qp_cost=None,
                    qp_status="disabled",
                )
            )
            self._step += 1
            return action

        if z is None:
            z = self._z if (self.integrate_z and self._z is not None) else p_obs - p_ee
        z = z / (np.linalg.norm(z) + 1e-12)

        a_v, a_omega, a_uz, h, mu_row = self._utils.compute_h_coeffs_3d(
            p_ee, Q_ee_diag, R_ee, p_obs, Q_obs_diag, R_obs, z
        )
        a_u_v = 0.2 * a_v
        a_u_omega = 0.2 * a_omega

        v_ref = R_ee.T @ action[:3]
        u_v_ref = 5.0 * v_ref
        u_omega_ref = 5.0 * action[3:6]
        u_z_nom = 10.0 * mu_row

        u = cp.Variable(9)
        W = np.diag([1.0 / 25] * 6 + [1.0, 1.0, 1.0])
        u_ref = np.hstack([u_v_ref, u_omega_ref, u_z_nom])
        objective = cp.Minimize(cp.quad_form(u - u_ref, W))
        constraints = [
            a_u_v @ u[:3] + a_u_omega @ u[3:6] + a_uz @ u[6:] + self.alpha * h >= 0
        ]
        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.OSQP)

        status = str(prob.status)
        if self.integrate_z:
            u_z = u_z_nom if u.value is None else u.value[6:]
            z_next = z + (np.eye(3) - np.outer(z, z)) @ u_z * self.dt
            self._z = z_next / (np.linalg.norm(z_next) + 1e-12)
        if u.value is None:
            filtered = action.copy()
            cost = None
        else:
            filtered = action.copy()
            filtered[:3] = 0.2 * R_ee @ u.value[:3]
            filtered[3:6] = 0.2 * u.value[3:6]
            # gripper passes through unchanged
            filtered[6] = action[6]
            cost = float(prob.value) if prob.value is not None else None

        mag = float(np.linalg.norm(filtered[:6] - action[:6]))
        self.logs.append(
            FilterStepLog(
                step=self._step,
                h=float(h),
                intervened=mag > 1e-4,
                intervention_magnitude=mag,
                nominal_action=action.tolist(),
                filtered_action=filtered.tolist(),
                qp_cost=cost,
                qp_status=status,
            )
        )
        self._step += 1
        return filtered

    def summary(self) -> dict[str, Any]:
        if not self.logs:
            return {
                "n_steps": 0,
                "intervention_frequency": 0.0,
                "mean_intervention_magnitude": 0.0,
                "mean_h": float("nan"),
            }
        mags = [x.intervention_magnitude for x in self.logs]
        inter = [x.intervened for x in self.logs]
        hs = [x.h for x in self.logs if np.isfinite(x.h)]
        return {
            "n_steps": len(self.logs),
            "intervention_frequency": float(np.mean(inter)),
            "mean_intervention_magnitude": float(np.mean(mags)),
            "mean_h": float(np.mean(hs)) if hs else float("nan"),
            "steps": [asdict(x) for x in self.logs],
        }
