"""7-DOF Franka Emika Panda Forward Kinematics & Analytical Jacobians (SE(3), DQA, CGA).

Uses the exact Craig Modified Denavit-Hartenberg (MDH) kinematic chain shared with
our self-contained MuJoCo assets (`assets/dual_panda_bar.xml`, `assets/dual_panda_peg_hole.xml`)
and `dualarm_insert` (`src/dualarm_insert/kinematics/panda_fk.py`), guaranteeing
analytical FK matches MuJoCo `site_xpos` / `site_xmat` to machine precision (< 1e-12 m).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from bimanual_lab.cga32 import (
    BIVECTOR_INDICES,
    E12,
    E3INF,
    SCALAR,
    gp,
    motor_from_pose,
    motor_identity,
)
from bimanual_lab.dual_quat import (
    dq_from_pose,
    dq_hamilton_minus,
    dq_hamilton_plus,
    dq_identity,
    dq_mul,
)
from bimanual_lab.se3 import make_pose, pose_inv, se3_adjoint, so3_exp

# ---------------------------------------------------------------------------
# 1. Franka Emika Panda Constants, Joint Limits, and Dual-Arm Base Poses
# ---------------------------------------------------------------------------

# Craig Modified DH rows: (a_{i-1} [m], d_i [m], alpha_{i-1} [rad])
PANDA_MDH_TABLE = np.array(
    [
        [0.0, 0.333, 0.0],
        [0.0, 0.0, -np.pi / 2.0],
        [0.0, 0.316, +np.pi / 2.0],
        [0.0825, 0.0, +np.pi / 2.0],
        [-0.0825, 0.384, -np.pi / 2.0],
        [0.0, 0.0, +np.pi / 2.0],
        [0.088, 0.0, +np.pi / 2.0],
    ],
    dtype=np.float64,
)

# Fixed flange + Franka Hand TCP offset from Frame 7 to gripper fingertip site E:
# d_flange (0.107 m) + d_hand_tcp (0.1034 m) = 0.2104 m, rotated -45 deg around z.
PANDA_FLANGE_TCP_Z = 0.2104
PANDA_FLANGE_TCP_YAW = -np.pi / 4.0

PANDA_Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float64)
PANDA_Q_MAX = np.array([+2.8973, +1.7628, +2.8973, -0.0698, +2.8973, +3.7525, +2.8973], dtype=np.float64)
PANDA_Q_MID = 0.5 * (PANDA_Q_MIN + PANDA_Q_MAX)
PANDA_DQ_MAX = np.array([2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100], dtype=np.float64)

# Standard Panda joint-space impedance gains (matching Lab 05 & CTS_PPO_design_v2.md)
PANDA_KP = np.array([300.0, 300.0, 300.0, 250.0, 120.0, 80.0, 50.0], dtype=np.float64)
PANDA_KD = np.array([35.0, 35.0, 35.0, 30.0, 15.0, 12.0, 8.0], dtype=np.float64)

PANDA_Q_HOME = np.array([0.0, -0.55, 0.0, -2.15, 0.0, 1.60, np.pi / 4.0], dtype=np.float64)

# Default dual-arm tabletop layout: Arm A at y = +0.52 m facing -y, Arm B at y = -0.52 m facing +y
DEFAULT_T_WA = make_pose(so3_exp(np.array([0.0, 0.0, -np.pi / 2.0])), np.array([0.0, +0.52, 0.0]))
DEFAULT_T_WB = make_pose(so3_exp(np.array([0.0, 0.0, +np.pi / 2.0])), np.array([0.0, -0.52, 0.0]))


def panda_tcp_offset() -> np.ndarray:
    """Fixed 4x4 transform T_{7, E} from joint-7 frame to gripper TCP site."""
    Rz = so3_exp(np.array([0.0, 0.0, PANDA_FLANGE_TCP_YAW]))
    return make_pose(Rz, np.array([0.0, 0.0, PANDA_FLANGE_TCP_Z]))


T_7E = panda_tcp_offset()
DQ_7E = dq_from_pose(T_7E)
MOTOR_7E = motor_from_pose(T_7E)


# ---------------------------------------------------------------------------
# 2. Modified DH Link Transforms in SE(3), Dual Quaternions, and CGA Motors
# ---------------------------------------------------------------------------


def mdh_transform_se3(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    """Craig Modified DH transform: Rot_x(alpha) @ Trans_x(a) @ Rot_z(theta) @ Trans_z(d)."""
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array(
        [
            [ct, -st, 0.0, a],
            [st * ca, ct * ca, -sa, -d * sa],
            [st * sa, ct * sa, ca, d * ca],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def panda_fk_all_frames(
    q: np.ndarray, T_base: np.ndarray | None = None
) -> list[np.ndarray]:
    """Return [T_W0, T_W1, ..., T_W7, T_WE] for all 7 joints plus TCP frame E."""
    q = np.asarray(q, dtype=np.float64)
    T = np.eye(4, dtype=np.float64) if T_base is None else np.asarray(T_base, dtype=np.float64).copy()
    frames = [T.copy()]
    for i in range(7):
        a, d, alpha = PANDA_MDH_TABLE[i]
        T = T @ mdh_transform_se3(a, d, alpha, float(q[i]))
        frames.append(T.copy())
    frames.append(T @ T_7E)
    return frames


def panda_fk_se3(q: np.ndarray, T_base: np.ndarray | None = None) -> np.ndarray:
    """7-DOF Franka Panda forward kinematics returning 4x4 pose T_WE in SE(3)."""
    return panda_fk_all_frames(q, T_base=T_base)[-1]


def panda_fk_dq(q: np.ndarray, dq_base: np.ndarray | None = None) -> np.ndarray:
    """7-DOF Franka Panda forward kinematics computed purely via Dual Quaternion products!"""
    q = np.asarray(q, dtype=np.float64)
    dq = dq_identity() if dq_base is None else np.asarray(dq_base, dtype=np.float64).copy()
    for i in range(7):
        a, d, alpha = PANDA_MDH_TABLE[i]
        dq_link = dq_from_pose(mdh_transform_se3(a, d, alpha, float(q[i])))
        dq = dq_mul(dq, dq_link)
    return dq_mul(dq, DQ_7E)


def panda_fk_motor(q: np.ndarray, M_base: np.ndarray | None = None) -> np.ndarray:
    """7-DOF Franka Panda forward kinematics computed purely as a product of CGA Motors!"""
    q = np.asarray(q, dtype=np.float64)
    M = motor_identity() if M_base is None else np.asarray(M_base, dtype=np.float64).copy()
    for i in range(7):
        a, d, alpha = PANDA_MDH_TABLE[i]
        M_link = motor_from_pose(mdh_transform_se3(a, d, alpha, float(q[i])))
        M = gp(M, M_link)
    return gp(M, MOTOR_7E)


# ---------------------------------------------------------------------------
# 3. Analytical Jacobians: Body Twist (6x7), Space Twist (6x7), DQA (8x7), CGA (32x7)
# ---------------------------------------------------------------------------


def panda_space_jacobian(q: np.ndarray, T_base: np.ndarray | None = None) -> np.ndarray:
    """6x7 Spatial Jacobian J_s(q) in world frame W for twist = [v_s, omega_s]."""
    frames = panda_fk_all_frames(q, T_base=T_base)
    J_s = np.zeros((6, 7), dtype=np.float64)
    # In Craig MDH, joint i rotates around the z-axis of Frame i (which coincides with z_i after alpha_{i-1}, a_{i-1})!
    for i in range(7):
        T_Wi = frames[i + 1]
        z_i = T_Wi[:3, 2]
        p_i = T_Wi[:3, 3]
        J_s[:3, i] = -np.cross(z_i, p_i)
        J_s[3:6, i] = z_i
    return J_s


def panda_body_jacobian(q: np.ndarray) -> np.ndarray:
    """6x7 Body Jacobian J_b(q) in end-effector TCP frame E for twist = [v_b, omega_b].

    Note: Body Jacobian is invariant to the arm's world base pose T_base!
    Satisfies T_WE^{-1} d(T_WE)/dt = hat(J_b(q) @ dq/dt).
    """
    frames = panda_fk_all_frames(q, T_base=None)
    T_0E = frames[-1]
    p_E = T_0E[:3, 3]
    R_0E = T_0E[:3, :3]
    J_b = np.zeros((6, 7), dtype=np.float64)
    for i in range(7):
        T_0i = frames[i + 1]
        z_i = T_0i[:3, 2]
        p_i = T_0i[:3, 3]
        # Geometric Jacobian at point p_E expressed in frame 0, then rotated into frame E:
        v_0 = np.cross(z_i, p_E - p_i)
        J_b[:3, i] = R_0E.T @ v_0
        J_b[3:6, i] = R_0E.T @ z_i
    return J_b


def panda_dq_jacobian(q: np.ndarray, dq_base: np.ndarray | None = None) -> np.ndarray:
    """8x7 Analytical Dual Quaternion Jacobian J_dq(q) = d(dq_WE)/dq via Hamilton chain rule!

    Since dq_WE = dq_0 * dq_{0,1}(q1) * ... * dq_{6,7}(q7) * dq_{7,E}, differentiating
    factor i with respect to q_i (rotation around local z_i: d/dq_i [exp(q_i/2 k)] = dq_link * (0.5 k))
    gives:
        col_i = dq_prefix_i * (0.5 * k_pure) * dq_suffix_i
              = H-(dq_suffix_i) @ H+(dq_prefix_i) @ [0, 0, 0, 0.5, 0, 0, 0, 0]^T
    """
    q = np.asarray(q, dtype=np.float64)
    dq_0 = dq_identity() if dq_base is None else np.asarray(dq_base, dtype=np.float64).copy()

    link_dqs = []
    for i in range(7):
        a, d, alpha = PANDA_MDH_TABLE[i]
        # Factor MDH into constant pre-offset Rot_x(alpha)*Trans_x(a), variable Rot_z(q_i), constant Trans_z(d)
        T_pre = mdh_transform_se3(a, 0.0, alpha, 0.0)
        T_rot_d = mdh_transform_se3(0.0, d, 0.0, float(q[i]))
        link_dqs.append((dq_from_pose(T_pre), dq_from_pose(T_rot_d)))

    # Pure unit z-axis generator in dual quaternion space: 0.5 * k = [0, 0, 0, 0.5, 0, 0, 0, 0]
    half_k = np.array([0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    J_dq = np.zeros((8, 7), dtype=np.float64)
    dq_prefix = dq_0.copy()
    for i in range(7):
        dq_pre_i, dq_rot_d_i = link_dqs[i]
        dq_before_rot = dq_mul(dq_prefix, dq_pre_i)
        # Suffix includes dq_rot_d_i (since Rot_z(q_i) and Trans_z(d_i) commute with k!) and all later links
        dq_suffix = dq_rot_d_i.copy()
        for j in range(i + 1, 7):
            dq_suffix = dq_mul(dq_suffix, dq_mul(link_dqs[j][0], link_dqs[j][1]))
        dq_suffix = dq_mul(dq_suffix, DQ_7E)

        J_dq[:, i] = dq_hamilton_minus(dq_suffix) @ (dq_hamilton_plus(dq_before_rot) @ half_k)
        dq_prefix = dq_mul(dq_before_rot, dq_rot_d_i)

    return J_dq


def panda_motor_jacobian(q: np.ndarray, M_base: np.ndarray | None = None) -> np.ndarray:
    """32x7 Analytical CGA Motor Jacobian J^A(q) = dM(q)/dq (Loew & Calinon Eq. 5)."""
    q = np.asarray(q, dtype=np.float64)
    M_0 = motor_identity() if M_base is None else np.asarray(M_base, dtype=np.float64).copy()

    link_motors = []
    for i in range(7):
        a, d, alpha = PANDA_MDH_TABLE[i]
        T_pre = mdh_transform_se3(a, 0.0, alpha, 0.0)
        T_rot_d = mdh_transform_se3(0.0, d, 0.0, float(q[i]))
        link_motors.append((motor_from_pose(T_pre), motor_from_pose(T_rot_d)))

    # Generator of Rot_z(q_i) in CGA is B_z = -0.5 * e12
    B_z = np.zeros(32, dtype=np.float64)
    B_z[E12] = -0.5

    J_M = np.zeros((32, 7), dtype=np.float64)
    M_prefix = M_0.copy()
    for i in range(7):
        M_pre_i, M_rot_d_i = link_motors[i]
        M_before = gp(M_prefix, M_pre_i)
        M_suffix = M_rot_d_i.copy()
        for j in range(i + 1, 7):
            M_suffix = gp(M_suffix, gp(link_motors[j][0], link_motors[j][1]))
        M_suffix = gp(M_suffix, MOTOR_7E)

        J_M[:, i] = gp(gp(M_before, B_z), M_suffix)
        M_prefix = gp(M_before, M_rot_d_i)

    return J_M


# ---------------------------------------------------------------------------
# 4. Reusable Central Finite-Difference Verification Helper
# ---------------------------------------------------------------------------


def finite_diff_jacobian(
    fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute central finite-difference Jacobian (f(x+e_j) - f(x-e_j)) / (2*eps).

    Reusable across all labs so students can numerically sanity-check any analytical Jacobian!
    """
    x = np.asarray(x, dtype=np.float64)
    y0 = np.asarray(fn(x), dtype=np.float64).ravel()
    J_num = np.zeros((y0.size, x.size), dtype=np.float64)
    for j in range(x.size):
        dx = np.zeros_like(x)
        dx[j] = eps
        y_plus = np.asarray(fn(x + dx), dtype=np.float64).ravel()
        y_minus = np.asarray(fn(x - dx), dtype=np.float64).ravel()
        J_num[:, j] = (y_plus - y_minus) / (2.0 * eps)
    return J_num
