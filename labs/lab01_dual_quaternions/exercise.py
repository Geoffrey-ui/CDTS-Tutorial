"""Lab 01 Student Exercise: Unit Dual Quaternions, Hamilton Matrices, Screw Exp/Log, & Panda FK Jacobian.

Run `pytest tests/test_lab01.py` to check your implementations!
Set `USE_SOLUTION=1` when running `vis_lab01.py` to preview the reference visuals first.
"""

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
    """Build the 8x8 left Hamilton matrix H+(dq) such that dq * p == H+(dq) @ p.

    Args:
        dq: (8,) dual quaternion [q_r (4), q_d (4)].
    Returns:
        H_plus: (8, 8) block lower-triangular matrix:
                [[ H4+(q_r),    0    ],
                 [ H4+(q_d), H4+(q_r)]]
    """
    dq = np.asarray(dq, dtype=np.float64)
    # TODO(student): Construct the 8x8 matrix using `quat_hamilton_plus(dq[:4])` and `quat_hamilton_plus(dq[4:8])`.
    raise NotImplementedError("TODO(student): Implement hamilton_plus in Lab 01 exercise.py")


def hamilton_minus(dq: np.ndarray) -> np.ndarray:
    """Build the 8x8 right Hamilton matrix H-(dq) such that p * dq == H-(dq) @ p.

    Args:
        dq: (8,) dual quaternion [q_r (4), q_d (4)].
    Returns:
        H_minus: (8, 8) block lower-triangular matrix:
                 [[ H4-(q_r),    0    ],
                  [ H4-(q_d), H4-(q_r)]]
    """
    dq = np.asarray(dq, dtype=np.float64)
    # TODO(student): Construct the 8x8 matrix using `quat_hamilton_minus(dq[:4])` and `quat_hamilton_minus(dq[4:8])`.
    raise NotImplementedError("TODO(student): Implement hamilton_minus in Lab 01 exercise.py")


def dq_mul(dq1: np.ndarray, dq2: np.ndarray) -> np.ndarray:
    """Multiply two 8D dual quaternions using your `hamilton_plus` operator!"""
    # TODO(student): Multiply `dq1` and `dq2` as an ordinary matrix-vector product.
    raise NotImplementedError("TODO(student): Implement dq_mul in Lab 01 exercise.py")


def dq_exp(twist: np.ndarray) -> np.ndarray:
    """Map a 6D screw twist [v_x, v_y, v_z, w_x, w_y, w_z] to an 8D Unit Dual Quaternion.

    Hints (Mozzi-Chasles dual half-angle):
      1. Split `v = twist[:3]` and `omega = twist[3:6]`, with `theta = np.linalg.norm(omega)`.
      2. If `theta < 1e-7` (pure translation), `q_r = [1, 0, 0, 0]` (or Taylor series) and `t = v`;
         return `dq_from_quat_pos(q_r, t)`.
      3. Otherwise, compute unit axis `u = omega / theta`, slide `d = np.dot(u, v)`,
         and screw moment `m = (v - d * u) / theta`.
      4. With `half = 0.5 * theta`, `c = np.cos(half)`, `s = np.sin(half)`:
             q_r = [c, *(s * u)]
             q_d = [-0.5 * d * s, *(0.5 * d * c * u + s * m)]
    """
    twist = np.asarray(twist, dtype=np.float64)
    # TODO(student): Implement closed-form Dual Quaternion exponential (~15 lines).
    raise NotImplementedError("TODO(student): Implement dq_exp in Lab 01 exercise.py")


def dq_log(dq: np.ndarray) -> np.ndarray:
    """Map an 8D Unit Dual Quaternion back to its 6D screw twist [v, omega] in R^6.

    Hints:
      1. First call `dq_u = dq_hemisphere(dq_normalize(dq))` so w >= 0 and theta in [0, pi]!
      2. Let `sin_half = np.linalg.norm(dq_u[1:4])`. If `sin_half < 1e-7`, extract pure translation
         via `t_pure = 2.0 * quat_mul(dq_u[4:8], quat_conj(dq_u[:4]))` and return `[t_pure[1:4], 2*dq_u[1:4]]`.
      3. Otherwise:
             theta = 2.0 * np.arctan2(sin_half, dq_u[0])
             u     = dq_u[1:4] / sin_half
             d     = -2.0 * dq_u[4] / sin_half
             m     = (dq_u[5:8] - 0.5 * d * dq_u[0] * u) / sin_half
             v     = d * u + theta * m
         Return `np.concatenate([v, theta * u])`.
    """
    # TODO(student): Implement closed-form Dual Quaternion logarithm (~15 lines).
    raise NotImplementedError("TODO(student): Implement dq_log in Lab 01 exercise.py")


def dq_sclerp(dq1: np.ndarray, dq2: np.ndarray, alpha: float) -> np.ndarray:
    """Screw Linear Interpolation: dq(alpha) = dq1 * exp(alpha * log(dq1* * dq2))."""
    dq_rel = dq_hemisphere(dq_mul(dq_conj(dq1), dq2))
    return dq_normalize(dq_mul(dq1, dq_exp(alpha * dq_log(dq_rel))))


def panda_fk_dq_student(q: np.ndarray, dq_base: np.ndarray | None = None) -> np.ndarray:
    """Forward kinematics of 7-DOF Franka Panda using your `dq_mul`."""
    dq = dq_identity() if dq_base is None else np.asarray(dq_base, dtype=np.float64).copy()
    for i in range(7):
        a, d, alpha = PANDA_MDH_TABLE[i]
        dq = dq_mul(dq, dq_from_pose(mdh_transform_se3(a, d, alpha, float(q[i]))))
    return dq_mul(dq, DQ_7E)


def dq_jacobian(q: np.ndarray, dq_base: np.ndarray | None = None) -> np.ndarray:
    """Analytical 8x7 Dual Quaternion Jacobian d(dq_WE)/dq using Hamilton operators + chain rule.

    Hint:
      Each joint i rotates around its local z-axis (`half_k = [0, 0, 0, 0.5, 0, 0, 0, 0]`).
      Factor link i's MDH transform into `dq_pre_i` (alpha_{i-1}, a_{i-1}) and `dq_rot_d_i` (q_i, d_i).
      Then column i is `dq_before_rot * half_k * dq_suffix`, written via Hamilton matrices as:
          hamilton_minus(dq_suffix) @ (hamilton_plus(dq_before_rot) @ half_k)
    """
    q = np.asarray(q, dtype=np.float64)
    # TODO(student): Implement the 8x7 analytical Jacobian (~20 lines).
    raise NotImplementedError("TODO(student): Implement dq_jacobian in Lab 01 exercise.py")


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
