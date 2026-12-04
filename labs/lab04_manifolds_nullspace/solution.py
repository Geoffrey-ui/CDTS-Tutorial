"""Lab 04 Reference Solution: Constraint Manifolds, Drift Retraction, & Smooth QR Null Space."""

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
    smooth_qr_posture_nullspace,
    solve_planar_manifold_grid,
    svd_posture_nullspace,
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
    """Roll out a motion along null(J_r) on the 4-DOF planar robot WITH vs WITHOUT manifold retraction."""
    q_drift = np.asarray(q0, dtype=np.float64).copy()
    q_retract = q_drift.copy()
    v_nom = np.array([0.8, -0.6, 0.4, 0.0], dtype=np.float64)

    traj_drift = [q_drift.copy()]
    traj_retract = [q_retract.copy()]
    err_drift = [float(np.linalg.norm(planar_relative_error(q_drift, desired_offset_xy)))]
    err_retract = [float(np.linalg.norm(planar_relative_error(q_retract, desired_offset_xy)))]

    for _ in range(n_steps):
        # 1. Unprojected tangent Euler step (peels off curved manifold M!)
        J_d = planar_relative_jacobian(q_drift)
        J_d_pinv = np.linalg.pinv(J_d)
        dq_tan_d = (np.eye(4) - J_d_pinv @ J_d) @ v_nom
        q_drift = q_drift + dt * dq_tan_d
        traj_drift.append(q_drift.copy())
        err_drift.append(float(np.linalg.norm(planar_relative_error(q_drift, desired_offset_xy))))

        # 2. Manifold-retracted step (-k_retract * e_r pulls trajectory back onto M!)
        J_r = planar_relative_jacobian(q_retract)
        J_r_pinv = np.linalg.pinv(J_r)
        dq_tan_r = (np.eye(4) - J_r_pinv @ J_r) @ v_nom
        e_r = planar_relative_error(q_retract, desired_offset_xy)
        dq_corr = J_r_pinv @ (-k_retract * e_r)
        q_retract = q_retract + dt * (dq_tan_r + dq_corr)
        traj_retract.append(q_retract.copy())
        err_retract.append(float(np.linalg.norm(planar_relative_error(q_retract, desired_offset_xy))))

    return {
        "traj_drift": np.array(traj_drift),
        "traj_retract": np.array(traj_retract),
        "err_drift": np.array(err_drift),
        "err_retract": np.array(err_retract),
    }


def svd_nullspace(J_o: np.ndarray, J_r: np.ndarray) -> np.ndarray:
    """Naive 14x2 SVD null-space basis (exhibits random rotations & sign flips!)."""
    return svd_posture_nullspace(J_o, J_r)


def smooth_qr_nullspace(J_o: np.ndarray, J_r: np.ndarray) -> np.ndarray:
    """Smooth Joint-3 projected Gram-Schmidt basis in R^{14x2} (det > +0.99 everywhere)."""
    return smooth_qr_posture_nullspace(J_o, J_r)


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
