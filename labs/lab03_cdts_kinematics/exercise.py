"""Lab 03 Student Exercise: Cooperative Dual Task-Space (CDTS) Poses, Point-Pair, & Coupled Jacobians.

Run `pytest tests/test_lab03.py` to check your coupled Jacobians against central finite differences!
"""

from __future__ import annotations

import numpy as np

from bimanual_lab.cdts import (
    cdts_wrench_torques,
    coop_pointpair_jacobian,
    default_grasp_offsets,
    split_dual_joints,
)
from bimanual_lab.cga32 import E0, apply_motor, basis_blade, motor_from_pose, wedge
from bimanual_lab.panda_kinematics import (
    DEFAULT_T_WA,
    DEFAULT_T_WB,
    PANDA_Q_HOME,
    panda_body_jacobian,
    panda_fk_motor,
    panda_fk_se3,
)
from bimanual_lab.se3 import pose_inv, se3_adjoint, se3_exp, se3_log


def cdts_poses(
    q14: np.ndarray,
    T_AO: np.ndarray | None = None,
    T_BO: np.ndarray | None = None,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> dict[str, np.ndarray]:
    """Compute SE(3) CDTS frames: T_A, T_B, relative T_r, midpoint T_a, and object T_O.

    Definitions:
      - T_A = panda_fk_se3(q_A, T_WA),  T_B = panda_fk_se3(q_B, T_WB)
      - T_r = T_B^{-1} @ T_A
      - T_a = T_B @ exp(0.5 * log(T_r))
      - If T_AO and T_BO are provided, compute T_OA = T_A @ T_AO and T_OB = T_B @ T_BO,
        and set T_O = T_OB @ exp(0.5 * log(T_OB^{-1} @ T_OA)) (else T_O = T_a).
    """
    q_A, q_B = split_dual_joints(q14)
    # TODO(student): Compute and return {"T_A": T_A, "T_B": T_B, "T_r": T_r, "T_a": T_a, "T_O": T_O}.
    raise NotImplementedError("TODO(student): Implement cdts_poses in Lab 03 exercise.py")


def coop_pointpair(
    q14: np.ndarray,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> np.ndarray:
    """Compute Loew & Calinon's CGA Cooperative Point-Pair P_cdts = P_A(q_A) ^ P_B(q_B) in R^32.

    Hint:
      Compute `M_A = panda_fk_motor(q_A, motor_from_pose(T_WA))` (and `M_B`), sandwich `basis_blade(E0)`
      with `apply_motor` to get `P_A` and `P_B`, and take their outer product `wedge(P_A, P_B)`.
    """
    q_A, q_B = split_dual_joints(q14)
    # TODO(student): Compute P_cdts in R^32 (~6 lines).
    raise NotImplementedError("TODO(student): Implement coop_pointpair in Lab 03 exercise.py")


def relative_jacobian_Jr(
    q14: np.ndarray,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> np.ndarray:
    """Compute the 6x14 Coupled Relative Body Jacobian:

        J_r(q) = [ J_A^b(q_A),  -Ad_{T_r^{-1}} @ J_B^b(q_B) ]
    """
    q_A, q_B = split_dual_joints(q14)
    # TODO(student): Assemble the 6x14 relative body Jacobian using `panda_body_jacobian` and `se3_adjoint`.
    raise NotImplementedError("TODO(student): Implement relative_jacobian_Jr in Lab 03 exercise.py")


def object_jacobian_Jo(
    q14: np.ndarray,
    T_AO: np.ndarray,
    T_BO: np.ndarray,
) -> np.ndarray:
    """Compute the 6x14 Symmetric Object Body Jacobian:

        J_o(q) = 0.5 * [ Ad_{T_AO^{-1}} @ J_A^b(q_A),   Ad_{T_BO^{-1}} @ J_B^b(q_B) ]
    """
    q_A, q_B = split_dual_joints(q14)
    # TODO(student): Assemble the 6x14 symmetric object body Jacobian (~5 lines).
    raise NotImplementedError("TODO(student): Implement object_jacobian_Jo in Lab 03 exercise.py")


def simulate_independent_vs_cdts_bar_lift(n_steps: int = 80, dt: float = 0.02) -> dict[str, np.ndarray]:
    """FAILURE DEMO vs FIX: Uncoupled Asymmetric IK vs Coupled CDTS Bar Lift.

    Simulates commanding a +12 cm/s vertical bar lift when Arm B has lower actuator responsiveness
    (or uncoupled gain mismatch K_A = 1.0 vs K_B = 0.55) vs coupled CDTS coordination.
    """
    q_ind = np.concatenate([PANDA_Q_HOME, PANDA_Q_HOME])
    q_cdts = q_ind.copy()
    T_AO, T_BO, _ = default_grasp_offsets(q_ind)
    T_r_init = cdts_poses(q_ind, T_AO, T_BO)["T_r"]

    err_ind, err_cdts = [], []
    nu_lift = np.array([0.0, 0.0, 0.12, 0.0, 0.0, 0.0])

    for _ in range(n_steps):
        # 1. Naive Independent Arms (unaware of partner lag -> tears the held bar!)
        J_Ab = panda_body_jacobian(q_ind[:7])
        J_Bb = panda_body_jacobian(q_ind[7:14])
        # Body z-axis points down (-z_W), so lifting +z_W is -0.12 along body z:
        nu_body_lift = np.array([0.0, 0.0, -0.12, 0.0, 0.0, 0.0])
        dq_A = np.linalg.pinv(J_Ab) @ (1.00 * nu_body_lift)
        dq_B = np.linalg.pinv(J_Bb) @ (0.55 * nu_body_lift)
        q_ind = q_ind + dt * np.concatenate([dq_A, dq_B])
        T_r_ind = cdts_poses(q_ind, T_AO, T_BO)["T_r"]
        err_ind.append(float(np.linalg.norm(se3_log(pose_inv(T_r_init) @ T_r_ind)[:3])))

        # 2. Coupled CDTS (locks J_r dq = -K_r e_r while driving J_o dq = nu_lift via 4 micro-steps!)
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
