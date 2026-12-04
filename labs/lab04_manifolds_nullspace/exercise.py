"""Lab 04 Student Exercise: Curved Constraint Manifolds, Drift Retraction, & Smooth QR Null Space.

Run `pytest tests/test_lab04.py` to test manifold drift retraction and smooth QR basis continuity!
"""

from __future__ import annotations

import numpy as np

from bimanual_lab.cdts import (
    cdts_poses_se3,
    default_grasp_offsets,
    object_jacobian_Jo,
    planar_bimanual_fk,
    planar_relative_error,
    planar_relative_jacobian,
    relative_jacobian_Jr,
    solve_planar_manifold_grid,
)
from bimanual_lab.panda_kinematics import PANDA_Q_HOME
from bimanual_lab.se3 import pose_inv, se3_log


def planar_manifold_rollout(
    q0: np.ndarray,
    desired_offset_xy: np.ndarray,
    n_steps: int = 45,
    dt: float = 0.06,
    k_retract: float = 12.0,
) -> dict[str, np.ndarray]:
    """Roll out a motion along null(J_r) on the 4-DOF planar robot WITH vs WITHOUT manifold retraction.

    At each step k:
      1. Compute 2x4 Jacobian `J_r = planar_relative_jacobian(q)` and null projector `N_r = I_4 - pinv(J_r) @ J_r`.
      2. Pick desired joint velocity direction `v_nom = np.array([0.8, -0.6, 0.4, 0.0])` and project it
         onto the tangent plane: `dq_tan = N_r @ v_nom`.
      3. For the UNPROJECTED drift rollout (`k_retract == 0`), step `q_next = q + dt * dq_tan`.
      4. For the RETRACTED rollout, add `dq_corr = pinv(J_r) @ (-k_retract * planar_relative_error(q, desired_offset_xy))`
         so `q_next = q + dt * (dq_tan + dq_corr)`.

    Returns dict with keys:
      - `"traj_drift"`   : (n_steps + 1, 4) trajectory with pure tangent Euler steps
      - `"traj_retract"` : (n_steps + 1, 4) trajectory with `-k_retract * e_r` drift correction
      - `"err_drift"`    : (n_steps + 1,) norm of `e_r(q)` along `traj_drift`
      - `"err_retract"`  : (n_steps + 1,) norm of `e_r(q)` along `traj_retract`
    """
    q0 = np.asarray(q0, dtype=np.float64)
    # TODO(student): Implement both rollouts and record trajectories & constraint error norms (~22 lines).
    raise NotImplementedError("TODO(student): Implement planar_manifold_rollout in Lab 04 exercise.py")


def svd_nullspace(J_o: np.ndarray, J_r: np.ndarray) -> np.ndarray:
    """BREAK IT: Compute a 14x2 orthonormal basis for null([J_o; J_r]) using `np.linalg.svd`.

    Hint: Stack `J = np.vstack([J_o, J_r])` (12x14), call `_, _, Vt = np.linalg.svd(J, full_matrices=True)`,
    and return the transpose of the last 2 rows `Vt[-2:, :].T`.
    """
    # TODO(student): Implement naive 14x2 SVD null-space basis (~3 lines).
    raise NotImplementedError("TODO(student): Implement svd_nullspace in Lab 04 exercise.py")


def smooth_qr_nullspace(J_o: np.ndarray, J_r: np.ndarray) -> np.ndarray:
    """FIX IT (`CTS_PPO_design_v2.md` Sec. 5.4): Smooth Joint-3 Projected Gram-Schmidt Basis (14x2).

    Steps:
      1. Stack `J = np.vstack([J_o, J_r])` (12x14) and form regularized null-space projector:
             N_ro = I_14 - J^T (J J^T + 1e-9 I_12)^{-1} J
      2. Anchor two 14D unit vectors at Joint 3 of Arm A (index 2) and Joint 3 of Arm B (index 9),
         and project into the null space: `V = N_ro @ anchors`.
      3. Normalize column 0 to `q1` (enforcing `q1[2] > 0` sign!), orthogonalize column 1 against `q1`
         (`u2 = N_ro @ (V[:, 1] - (q1 @ V[:, 1]) * q1)`, then remove any tiny `q1` component),
         normalize to `q2` (enforcing `q2[9] > 0` sign!), and return `np.column_stack([q1, q2])`.
    """
    # TODO(student): Implement smooth 14x2 Joint-3 projected Gram-Schmidt basis (~20 lines).
    raise NotImplementedError("TODO(student): Implement smooth_qr_nullspace in Lab 04 exercise.py")


def evaluate_nullspace_continuity(n_steps: int = 50, dt: float = 0.025) -> dict[str, np.ndarray]:
    """Sweep dual-Panda elbows over `n_steps` and record det(P(t)^T P(t+1)) for SVD vs Smooth QR."""
    q = np.concatenate([PANDA_Q_HOME, PANDA_Q_HOME])
    T_AO, T_BO, _ = default_grasp_offsets(q)
    T_r0 = cdts_poses_se3(q, T_AO, T_BO)["T_r"]
    T_O0 = cdts_poses_se3(q, T_AO, T_BO)["T_O"]

    det_svd, det_qr = [], []
    obj_errs, grasp_errs = [], []
    P_svd_prev, P_qr_prev = None, None

    for k in range(n_steps):
        J_r = relative_jacobian_Jr(q)
        J_o = object_jacobian_Jo(q, T_AO, T_BO)
        P_s = svd_nullspace(J_o, J_r)
        P_q = smooth_qr_nullspace(J_o, J_r)

        if P_svd_prev is not None:
            det_svd.append(float(np.linalg.det(P_svd_prev.T @ P_s)))
            det_qr.append(float(np.linalg.det(P_qr_prev.T @ P_q)))
        P_svd_prev, P_qr_prev = P_s, P_q

        # Move elbows smoothly inside the 2D posture null space (4 micro-steps keep drift < 2e-6 m!)
        z_cmd = np.array([np.cos(0.12 * k), -0.8 * np.sin(0.10 * k)])
        for _ in range(4):
            J_rs = relative_jacobian_Jr(q)
            J_os = object_jacobian_Jo(q, T_AO, T_BO)
            P_qs = smooth_qr_nullspace(J_os, J_rs)
            poses = cdts_poses_se3(q, T_AO, T_BO)
            e_o = se3_log(pose_inv(T_O0) @ poses["T_O"])
            e_r = se3_log(pose_inv(T_r0) @ poses["T_r"])
            dq_corr = np.linalg.pinv(np.vstack([J_os, J_rs])) @ (-35.0 * np.concatenate([e_o, e_r]))
            q = q + (0.25 * dt) * (P_qs @ z_cmd + dq_corr)

        poses_after = cdts_poses_se3(q, T_AO, T_BO)
        obj_errs.append(float(np.linalg.norm(poses_after["T_O"][:3, 3] - T_O0[:3, 3])))
        grasp_errs.append(float(np.linalg.norm(se3_log(pose_inv(T_r0) @ poses_after["T_r"])[:3])))

    return {
        "det_svd": np.array(det_svd),
        "det_qr": np.array(det_qr),
        "obj_pos_err_m": np.array(obj_errs),
        "grasp_pos_err_m": np.array(grasp_errs),
    }


__all__ = [
    "planar_bimanual_fk",
    "planar_relative_error",
    "planar_relative_jacobian",
    "solve_planar_manifold_grid",
    "planar_manifold_rollout",
    "svd_nullspace",
    "smooth_qr_nullspace",
    "evaluate_nullspace_continuity",
]
