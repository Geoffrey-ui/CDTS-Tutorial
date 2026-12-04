"""Lab 03 Reference Solution: Cooperative Dual Task-Space (CDTS) & Coupled Jacobians."""

from __future__ import annotations

import numpy as np

from bimanual_lab.cdts import (
    cdts_motors_cga,
    cdts_poses_se3,
    cdts_wrench_torques,
    coop_pointpair_jacobian,
    default_grasp_offsets,
    object_jacobian_Jo as _lib_Jo,
    relative_jacobian_Jr as _lib_Jr,
)
from bimanual_lab.panda_kinematics import DEFAULT_T_WA, DEFAULT_T_WB, PANDA_Q_HOME, panda_body_jacobian
from bimanual_lab.se3 import pose_inv, se3_log


def cdts_poses(
    q14: np.ndarray,
    T_AO: np.ndarray | None = None,
    T_BO: np.ndarray | None = None,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> dict[str, np.ndarray]:
    """Compute SE(3) CDTS frames: T_A, T_B, relative T_r, midpoint T_a, and object T_O."""
    return cdts_poses_se3(q14, T_AO=T_AO, T_BO=T_BO, T_WA=T_WA, T_WB=T_WB)


def coop_pointpair(
    q14: np.ndarray,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> np.ndarray:
    """Compute Loew & Calinon's CGA Cooperative Point-Pair P_cdts = P_A(q_A) ^ P_B(q_B) in R^32."""
    return cdts_motors_cga(q14, T_WA=T_WA, T_WB=T_WB)["P_cdts"]


def relative_jacobian_Jr(
    q14: np.ndarray,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> np.ndarray:
    """6x14 Coupled Relative Body Jacobian J_r(q)."""
    return _lib_Jr(q14, T_WA=T_WA, T_WB=T_WB)


def object_jacobian_Jo(
    q14: np.ndarray,
    T_AO: np.ndarray,
    T_BO: np.ndarray,
) -> np.ndarray:
    """6x14 Symmetric Object Body Jacobian J_o(q)."""
    return _lib_Jo(q14, T_AO=T_AO, T_BO=T_BO)


def simulate_independent_vs_cdts_bar_lift(n_steps: int = 80, dt: float = 0.02) -> dict[str, np.ndarray]:
    """Compare uncoupled independent arm control (tears grasp!) vs coupled CDTS coordination."""
    q_ind = np.concatenate([PANDA_Q_HOME, PANDA_Q_HOME])
    q_cdts = q_ind.copy()
    T_AO, T_BO, _ = default_grasp_offsets(q_ind)
    T_r_init = cdts_poses(q_ind, T_AO, T_BO)["T_r"]

    err_ind, err_cdts = [], []
    nu_lift = np.array([0.0, 0.0, 0.12, 0.0, 0.0, 0.0])

    for _ in range(n_steps):
        J_Ab = panda_body_jacobian(q_ind[:7])
        J_Bb = panda_body_jacobian(q_ind[7:14])
        nu_body_lift = np.array([0.0, 0.0, -0.12, 0.0, 0.0, 0.0])
        dq_A = np.linalg.pinv(J_Ab) @ (1.00 * nu_body_lift)
        dq_B = np.linalg.pinv(J_Bb) @ (0.55 * nu_body_lift)
        q_ind = q_ind + dt * np.concatenate([dq_A, dq_B])
        T_r_ind = cdts_poses(q_ind, T_AO, T_BO)["T_r"]
        err_ind.append(float(np.linalg.norm(se3_log(pose_inv(T_r_init) @ T_r_ind)[:3])))

        for _ in range(4):
            poses_c = cdts_poses(q_cdts, T_AO, T_BO)
            e_r = se3_log(pose_inv(T_r_init) @ poses_c["T_r"])
            J_stack = np.vstack([object_jacobian_Jo(q_cdts, T_AO, T_BO), relative_jacobian_Jr(q_cdts)])
            dq_both = np.linalg.pinv(J_stack) @ np.concatenate([nu_lift, -25.0 * e_r])
            q_cdts = q_cdts + (0.25 * dt) * dq_both
        T_r_c = cdts_poses(q_cdts, T_AO, T_BO)["T_r"]
        err_cdts.append(float(np.linalg.norm(se3_log(pose_inv(T_r_init) @ T_r_c)[:3])))

    return {
        "time": np.arange(n_steps) * dt,
        "grasp_err_independent_m": np.array(err_ind),
        "grasp_err_cdts_m": np.array(err_cdts),
    }


__all__ = [
    "cdts_poses",
    "coop_pointpair",
    "coop_pointpair_jacobian",
    "relative_jacobian_Jr",
    "object_jacobian_Jo",
    "cdts_wrench_torques",
    "simulate_independent_vs_cdts_bar_lift",
]
