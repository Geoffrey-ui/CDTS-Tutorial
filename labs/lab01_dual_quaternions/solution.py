"""Lab 01 Reference Solution: Unit Dual Quaternions, Hamilton Operators, Screw Exp/Log, & FK Jacobian."""

from __future__ import annotations

import numpy as np

from bimanual_lab.dual_quat import (
    dq_conj,
    dq_from_pose,
    dq_from_quat_pos,
    dq_hemisphere,
    dq_identity,
    dq_manifold_constraints,
    dq_normalize,
    dq_to_pose,
    quat_hamilton_minus,
    quat_hamilton_plus,
)
from bimanual_lab.panda_kinematics import DQ_7E, PANDA_MDH_TABLE, mdh_transform_se3
from bimanual_lab.se3 import (
    quat_conj,
    quat_mul,
    quat_normalize,
    se3_interp_euler_lerp,
    se3_interp_linear_matrix,
)


def hamilton_plus(dq: np.ndarray) -> np.ndarray:
    """8x8 left Hamilton operator H+(dq) such that dq * p == H+(dq) @ p."""
    dq = np.asarray(dq, dtype=np.float64)
    Hp_r = quat_hamilton_plus(dq[:4])
    Hp_d = quat_hamilton_plus(dq[4:8])
    H = np.zeros((8, 8), dtype=np.float64)
    H[:4, :4] = Hp_r
    H[4:8, :4] = Hp_d
    H[4:8, 4:8] = Hp_r
    return H


def hamilton_minus(dq: np.ndarray) -> np.ndarray:
    """8x8 right Hamilton operator H-(dq) such that p * dq == H-(dq) @ p."""
    dq = np.asarray(dq, dtype=np.float64)
    Hm_r = quat_hamilton_minus(dq[:4])
    Hm_d = quat_hamilton_minus(dq[4:8])
    H = np.zeros((8, 8), dtype=np.float64)
    H[:4, :4] = Hm_r
    H[4:8, :4] = Hm_d
    H[4:8, 4:8] = Hm_r
    return H


def dq_mul(dq1: np.ndarray, dq2: np.ndarray) -> np.ndarray:
    """Dual quaternion multiplication via 8x8 left Hamilton matrix."""
    return hamilton_plus(dq1) @ np.asarray(dq2, dtype=np.float64)


def dq_exp(twist: np.ndarray) -> np.ndarray:
    """Closed-form Dual Quaternion exponential mapping twist = [v, omega] in R^6 to dq in R^8."""
    twist = np.asarray(twist, dtype=np.float64)
    v, omega = twist[:3], twist[3:6]
    theta = float(np.linalg.norm(omega))

    if theta < 1e-7:
        half = 0.5 * theta
        sinc_half = 0.5 * (1.0 - half * half / 6.0)
        q_r = quat_normalize(np.array([np.cos(half), *(sinc_half * omega)]))
        t = v + 0.5 * np.cross(omega, v) + (1.0 / 6.0) * np.cross(omega, np.cross(omega, v))
        return dq_from_quat_pos(q_r, t)

    u = omega / theta
    d = float(np.dot(u, v))
    m = (v - d * u) / theta
    half = 0.5 * theta
    c, s = np.cos(half), np.sin(half)

    q_r = np.array([c, *(s * u)], dtype=np.float64)
    q_d = np.array([-0.5 * d * s, *(0.5 * d * c * u + s * m)], dtype=np.float64)
    return dq_normalize(np.concatenate([q_r, q_d]))


def dq_log(dq: np.ndarray) -> np.ndarray:
    """Closed-form Dual Quaternion logarithm mapping dq in R^8 to twist = [v, omega] in R^6."""
    dq_u = dq_hemisphere(dq_normalize(dq))
    w = float(np.clip(dq_u[0], -1.0, 1.0))
    vec_r = dq_u[1:4]
    sin_half = float(np.linalg.norm(vec_r))

    if sin_half < 1e-7:
        t_pure = 2.0 * quat_mul(dq_u[4:8], quat_conj(dq_u[:4]))
        omega = 2.0 * vec_r
        v = t_pure[1:4] - 0.5 * np.cross(omega, t_pure[1:4])
        return np.concatenate([v, omega])

    theta = 2.0 * float(np.arctan2(sin_half, w))
    u = vec_r / sin_half
    d = -2.0 * float(dq_u[4]) / sin_half
    m = (dq_u[5:8] - 0.5 * d * w * u) / sin_half
    v = d * u + theta * m
    return np.concatenate([v, theta * u])


def dq_sclerp(dq1: np.ndarray, dq2: np.ndarray, alpha: float) -> np.ndarray:
    """Screw Linear Interpolation: dq(alpha) = dq1 * exp(alpha * log(dq1* * dq2))."""
    dq_rel = dq_hemisphere(dq_mul(dq_conj(dq1), dq2))
    return dq_normalize(dq_mul(dq1, dq_exp(alpha * dq_log(dq_rel))))


def panda_fk_dq_student(q: np.ndarray, dq_base: np.ndarray | None = None) -> np.ndarray:
    """Forward kinematics of 7-DOF Franka Panda using Dual Quaternion composition."""
    dq = dq_identity() if dq_base is None else np.asarray(dq_base, dtype=np.float64).copy()
    for i in range(7):
        a, d, alpha = PANDA_MDH_TABLE[i]
        dq = dq_mul(dq, dq_from_pose(mdh_transform_se3(a, d, alpha, float(q[i]))))
    return dq_mul(dq, DQ_7E)


def dq_jacobian(q: np.ndarray, dq_base: np.ndarray | None = None) -> np.ndarray:
    """Analytical 8x7 Dual Quaternion Jacobian d(dq_WE)/dq via Hamilton operators."""
    q = np.asarray(q, dtype=np.float64)
    dq_0 = dq_identity() if dq_base is None else np.asarray(dq_base, dtype=np.float64).copy()

    link_dqs = []
    for i in range(7):
        a, d, alpha = PANDA_MDH_TABLE[i]
        dq_pre = dq_from_pose(mdh_transform_se3(a, 0.0, alpha, 0.0))
        dq_rot_d = dq_from_pose(mdh_transform_se3(0.0, d, 0.0, float(q[i])))
        link_dqs.append((dq_pre, dq_rot_d))

    half_k = np.array([0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    J_dq = np.zeros((8, 7), dtype=np.float64)
    dq_prefix = dq_0.copy()

    for i in range(7):
        dq_pre_i, dq_rot_d_i = link_dqs[i]
        dq_before = dq_mul(dq_prefix, dq_pre_i)
        dq_suffix = dq_rot_d_i.copy()
        for j in range(i + 1, 7):
            dq_suffix = dq_mul(dq_suffix, dq_mul(link_dqs[j][0], link_dqs[j][1]))
        dq_suffix = dq_mul(dq_suffix, DQ_7E)

        J_dq[:, i] = hamilton_minus(dq_suffix) @ (hamilton_plus(dq_before) @ half_k)
        dq_prefix = dq_mul(dq_before, dq_rot_d_i)

    return J_dq


def compare_interpolations(
    T1: np.ndarray, T2: np.ndarray, alphas: np.ndarray
) -> dict[str, list[np.ndarray] | np.ndarray]:
    """Compare (a) Naive 4x4 Linear Blend, (b) ZYX Euler + LERP, and (c) Dual Quaternion ScLERP."""
    dq1, dq2 = dq_from_pose(T1), dq_from_pose(T2)
    mats_linear, mats_euler, mats_sclerp = [], [], []
    det_linear, det_sclerp = [], []

    for a in alphas:
        T_lin = se3_interp_linear_matrix(T1, T2, float(a))
        T_eul = se3_interp_euler_lerp(T1, T2, float(a))
        T_scl = dq_to_pose(dq_sclerp(dq1, dq2, float(a)))
        mats_linear.append(T_lin)
        mats_euler.append(T_eul)
        mats_sclerp.append(T_scl)
        det_linear.append(float(np.linalg.det(T_lin[:3, :3])))
        det_sclerp.append(float(np.linalg.det(T_scl[:3, :3])))

    return {
        "linear": mats_linear,
        "euler": mats_euler,
        "sclerp": mats_sclerp,
        "det_linear": np.array(det_linear),
        "det_sclerp": np.array(det_sclerp),
    }


__all__ = [
    "hamilton_plus",
    "hamilton_minus",
    "dq_mul",
    "dq_exp",
    "dq_log",
    "dq_sclerp",
    "panda_fk_dq_student",
    "dq_jacobian",
    "compare_interpolations",
    "dq_manifold_constraints",
]
