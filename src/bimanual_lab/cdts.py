"""Cooperative Dual Task-Space (CDTS), Coupled Jacobians, Null Spaces, and Priority Control.

Unifies:
1. SE(3) CDTS (`T_r`, `T_a`, `T_O`) and coupled 6x14 body Jacobians `J_r`, `J_o`
   (matching `CTS_PPO_design_v2.md` and `dualarm_insert`).
2. Dual-Quaternion CDTS (`dq_r`, `dq_a`, relative & distance Jacobians from Adorno et al., 2010).
3. CGA CDTS (`M_r`, `M_a`, Cooperative Point-Pair `P_cdts = P_A ^ P_B` from Loew & Calinon, 2023).
4. Smooth QR Posture Null-Space Basis (`P_null` in R^{14x2}) vs naive SVD sign-flipping basis.
5. Singularity-robust 3-tier Task-Priority DLS solver & uniform directional velocity scaling.
"""

from __future__ import annotations

import numpy as np

from bimanual_lab.cga32 import (
    E0,
    apply_motor,
    basis_blade,
    gp,
    motor_exp,
    motor_from_pose,
    motor_log,
    reverse,
    wedge,
)
from bimanual_lab.dual_quat import (
    DQ_CONJ_DIAG,
    dq_conj,
    dq_exp,
    dq_from_pose,
    dq_hamilton_minus,
    dq_hamilton_plus,
    dq_hemisphere,
    dq_log,
    dq_mul,
    dq_normalize,
    dq_to_quat_pos,
    quat_hamilton_minus,
    quat_hamilton_plus,
)
from bimanual_lab.panda_kinematics import (
    DEFAULT_T_WA,
    DEFAULT_T_WB,
    PANDA_DQ_MAX,
    PANDA_Q_HOME,
    panda_body_jacobian,
    panda_dq_jacobian,
    panda_fk_dq,
    panda_fk_motor,
    panda_fk_se3,
    panda_motor_jacobian,
)
from bimanual_lab.se3 import make_pose, pose_inv, se3_adjoint, se3_exp, se3_log


# ---------------------------------------------------------------------------
# 1. SE(3), Dual-Quaternion, and CGA Cooperative Dual Task-Space Kinematics
# ---------------------------------------------------------------------------


def split_dual_joints(q14: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split 14-DOF dual-Panda joint vector q into (q_A, q_B) of shape (7,) each."""
    q14 = np.asarray(q14, dtype=np.float64)
    return q14[:7], q14[7:14]


def default_grasp_offsets(
    q_init: np.ndarray | None = None,
    T_WO_init: np.ndarray | None = None,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute rigid grasp offsets (T_AO, T_BO, T_WO_init) at initial grasp configuration.

    T_AO = T_A(q0)^{-1} T_O(0),   T_BO = T_B(q0)^{-1} T_O(0)
    so that T_A(q) @ T_AO == T_B(q) @ T_BO == T_O(q) whenever the grasp constraint holds!
    """
    if q_init is None:
        q_init = np.concatenate([PANDA_Q_HOME, PANDA_Q_HOME])
    q_A, q_B = split_dual_joints(q_init)
    T_A0 = panda_fk_se3(q_A, T_WA)
    T_B0 = panda_fk_se3(q_B, T_WB)
    if T_WO_init is None:
        T_WO_init = np.eye(4, dtype=np.float64)
        T_WO_init[:3, 3] = 0.5 * (T_A0[:3, 3] + T_B0[:3, 3])
    T_AO = pose_inv(T_A0) @ T_WO_init
    T_BO = pose_inv(T_B0) @ T_WO_init
    return T_AO, T_BO, T_WO_init


def cdts_poses_se3(
    q14: np.ndarray,
    T_AO: np.ndarray | None = None,
    T_BO: np.ndarray | None = None,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> dict[str, np.ndarray]:
    """Compute SE(3) CDTS poses: individual (T_A, T_B), relative T_r, midpoint T_a, and object T_O.

    Relative pose: T_r = T_B^{-1} T_A  (pose of Gripper A seen from Gripper B).
    Absolute pose: T_a = T_B @ exp(0.5 * log(T_r))  (geodesic halfway frame between hands).
    Object pose:   symmetric geodesic average of T_A @ T_AO and T_B @ T_BO when offsets are given.
    """
    q_A, q_B = split_dual_joints(q14)
    T_A = panda_fk_se3(q_A, T_WA)
    T_B = panda_fk_se3(q_B, T_WB)
    T_r = pose_inv(T_B) @ T_A
    T_a = T_B @ se3_exp(0.5 * se3_log(T_r))

    if T_AO is not None and T_BO is not None:
        T_OA = T_A @ T_AO
        T_OB = T_B @ T_BO
        # Geodesic midpoint of the two arms' object estimates (matches symmetric J_o!)
        T_O = T_OB @ se3_exp(0.5 * se3_log(pose_inv(T_OB) @ T_OA))
    else:
        T_O = T_a.copy()

    return {"T_A": T_A, "T_B": T_B, "T_r": T_r, "T_a": T_a, "T_O": T_O}


def cdts_poses_dq(
    q14: np.ndarray,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> dict[str, np.ndarray]:
    """Compute Dual-Quaternion CDTS variables (Adorno et al., IROS 2010, Definition 1, Eq. 5-8).

    dq_r = dq_B* * dq_A
    dq_a = dq_B * exp(0.5 * log(dq_r))
    """
    q_A, q_B = split_dual_joints(q14)
    dq_A = panda_fk_dq(q_A, dq_from_pose(T_WA))
    dq_B = panda_fk_dq(q_B, dq_from_pose(T_WB))
    dq_r = dq_hemisphere(dq_normalize(dq_mul(dq_conj(dq_B), dq_A)))
    dq_r_half = dq_exp(0.5 * dq_log(dq_r))
    dq_a = dq_normalize(dq_mul(dq_B, dq_r_half))
    return {"dq_A": dq_A, "dq_B": dq_B, "dq_r": dq_r, "dq_a": dq_a}


def cdts_motors_cga(
    q14: np.ndarray,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> dict[str, np.ndarray]:
    """Compute CGA-CDTS Motors and Cooperative Point-Pair (Loew & Calinon, 2023, Eq. 6-11).

    M_r    = ~M_B M_A
    M_a    = M_B exp(0.5 * log(M_r))
    P_cdts = (M_A e0 ~M_A) ^ (M_B e0 ~M_B)
    """
    q_A, q_B = split_dual_joints(q14)
    M_A = panda_fk_motor(q_A, motor_from_pose(T_WA))
    M_B = panda_fk_motor(q_B, motor_from_pose(T_WB))
    M_r = gp(reverse(M_B), M_A)
    if M_r[0] < 0.0:
        M_r = -M_r
    M_a = gp(M_B, motor_exp(0.5 * motor_log(M_r)))

    e0 = basis_blade(E0)
    P_A = apply_motor(M_A, e0)
    P_B = apply_motor(M_B, e0)
    P_cdts = wedge(P_A, P_B)
    return {"M_A": M_A, "M_B": M_B, "M_r": M_r, "M_a": M_a, "P_A": P_A, "P_B": P_B, "P_cdts": P_cdts}


# ---------------------------------------------------------------------------
# 2. Coupled 6x14 CDTS Body Jacobians, DQA Jacobians, and CGA Point-Pair Jacobian
# ---------------------------------------------------------------------------


def relative_jacobian_Jr(
    q14: np.ndarray,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> np.ndarray:
    """Coupled 6x14 Relative Body Jacobian J_r(q) for T_r = T_B^{-1} T_A.

    Maps [dq_A; dq_B] to body twist nu_r^b = (T_r^{-1} dT_r/dt)^vee:
        J_r(q) = [ J_A^b(q_A),   -Ad_{T_r^{-1}} J_B^b(q_B) ]  in R^{6 x 14}
    """
    q_A, q_B = split_dual_joints(q14)
    T_A = panda_fk_se3(q_A, T_WA)
    T_B = panda_fk_se3(q_B, T_WB)
    T_r = pose_inv(T_B) @ T_A

    J_Ab = panda_body_jacobian(q_A)
    J_Bb = panda_body_jacobian(q_B)
    Ad_Tr_inv = se3_adjoint(pose_inv(T_r))
    return np.hstack([J_Ab, -(Ad_Tr_inv @ J_Bb)])


def object_jacobian_Jo(
    q14: np.ndarray,
    T_AO: np.ndarray,
    T_BO: np.ndarray,
) -> np.ndarray:
    """Symmetric 6x14 Object Body Jacobian J_o(q) in the shared object frame O.

    Maps [dq_A; dq_B] to the symmetric body twist nu_O^b of the held object:
        J_o(q) = 0.5 * [ Ad_{T_AO^{-1}} J_A^b(q_A),   Ad_{T_BO^{-1}} J_B^b(q_B) ]  in R^{6 x 14}
    """
    q_A, q_B = split_dual_joints(q14)
    J_Ab = panda_body_jacobian(q_A)
    J_Bb = panda_body_jacobian(q_B)
    Ad_AO_inv = se3_adjoint(pose_inv(T_AO))
    Ad_BO_inv = se3_adjoint(pose_inv(T_BO))
    return 0.5 * np.hstack([Ad_AO_inv @ J_Ab, Ad_BO_inv @ J_Bb])


def adorno_relative_dq_jacobians(
    q14: np.ndarray,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> dict[str, np.ndarray]:
    """Adorno et al. (IROS 2010) analytical dual-quaternion CDTS Jacobians (Eq. 14, 19, 22).

    Returns:
      - `J_dq_r`      (8x14): analytical Jacobian of dq_r = dq_B* * dq_A
      - `J_cartesian` (3x14): Jacobian of relative translation t_r in frame B
      - `J_dist_sq`   (1x14): singularity-free Jacobian of ||t_r||^2
    """
    q_A, q_B = split_dual_joints(q14)
    dq_WA = dq_from_pose(T_WA)
    dq_WB = dq_from_pose(T_WB)
    dq_A = panda_fk_dq(q_A, dq_WA)
    dq_B = panda_fk_dq(q_B, dq_WB)
    J_A = panda_dq_jacobian(q_A, dq_WA)
    J_B = panda_dq_jacobian(q_B, dq_WB)

    dq_r_raw = dq_mul(dq_conj(dq_B), dq_A)
    sign = -1.0 if dq_r_raw[0] < -1e-12 else 1.0
    dq_r = sign * dq_r_raw

    # Eq. (14): J_qr = [ H+(dq_B*) J_A,   H-(dq_A) J*_B ]
    left_blk = dq_hamilton_plus(dq_conj(dq_B)) @ J_A
    right_blk = dq_hamilton_minus(dq_A) @ (DQ_CONJ_DIAG @ J_B)
    J_dq_r = sign * np.hstack([left_blk, right_blk])

    # Eq. (19): t_r_pure = 2 * q_r' * q_r*  =>  dt_r = 2 H-(q_r*) J_{q_r'} + 2 H+(q_r') J*_{q_r}
    q_real = dq_r[:4]
    q_dual = dq_r[4:8]
    q_conj_4 = np.diag([1.0, -1.0, -1.0, -1.0])
    J_r_real = J_dq_r[:4, :]
    J_r_dual = J_dq_r[4:8, :]
    J_t_pure = 2.0 * (
        quat_hamilton_minus(np.array([q_real[0], -q_real[1], -q_real[2], -q_real[3]])) @ J_r_dual
        + quat_hamilton_plus(q_dual) @ (q_conj_4 @ J_r_real)
    )
    J_cartesian = J_t_pure[1:4, :]  # 3x14 vector part
    _, t_r = dq_to_quat_pos(dq_r)
    J_dist_sq = 2.0 * (t_r.reshape(1, 3) @ J_cartesian)
    return {"J_dq_r": J_dq_r, "J_cartesian": J_cartesian, "J_dist_sq": J_dist_sq}


def coop_pointpair_jacobian(
    q14: np.ndarray,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> np.ndarray:
    """Analytical 32x14 Jacobian of the CGA Cooperative Point-Pair P_cdts = P_A ^ P_B (Loew Eq. 12-14)."""
    q_A, q_B = split_dual_joints(q14)
    M_WA = motor_from_pose(T_WA)
    M_WB = motor_from_pose(T_WB)
    M_A = panda_fk_motor(q_A, M_WA)
    M_B = panda_fk_motor(q_B, M_WB)
    J_MA = panda_motor_jacobian(q_A, M_WA)  # (32, 7)
    J_MB = panda_motor_jacobian(q_B, M_WB)  # (32, 7)

    e0 = basis_blade(E0)
    P_A = apply_motor(M_A, e0)
    P_B = apply_motor(M_B, e0)
    M_A_rev = reverse(M_A)
    M_B_rev = reverse(M_B)

    J_Pcdts = np.zeros((32, 14), dtype=np.float64)
    for j in range(7):
        dM_A = J_MA[:, j]
        dP_A = gp(gp(dM_A, e0), M_A_rev) + gp(gp(M_A, e0), reverse(dM_A))
        J_Pcdts[:, j] = wedge(dP_A, P_B)

        dM_B = J_MB[:, j]
        dP_B = gp(gp(dM_B, e0), M_B_rev) + gp(gp(M_B, e0), reverse(dM_B))
        J_Pcdts[:, 7 + j] = wedge(P_A, dP_B)

    return J_Pcdts


# ---------------------------------------------------------------------------
# 3. Force-Velocity Duality: External Object Wrench vs Internal Grasp Wrench
# ---------------------------------------------------------------------------


def cdts_wrench_torques(
    J_o: np.ndarray,
    J_r: np.ndarray,
    W_o: np.ndarray,
    W_r: np.ndarray,
) -> np.ndarray:
    """Map external object body wrench W_o and internal grasp wrench W_r to 14 joint torques:

        tau = J_o^T W_o + J_r^T W_r
    """
    return J_o.T @ np.asarray(W_o, dtype=np.float64) + J_r.T @ np.asarray(W_r, dtype=np.float64)


# ---------------------------------------------------------------------------
# 4. Planar 2D Bimanual Robot Manifold Helpers (Lab 04 Part A)
# ---------------------------------------------------------------------------

PLANAR_BASE_L = np.array([-0.35, 0.0], dtype=np.float64)
PLANAR_BASE_R = np.array([+0.35, 0.0], dtype=np.float64)
PLANAR_L1 = 0.35
PLANAR_L2 = 0.30


def planar_bimanual_fk(q4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2D planar positions (tip_L, tip_R) in R^2 for 4-joint planar robot [q_L1, q_L2, q_R1, q_R2]."""
    q_L1, q_L2, q_R1, q_R2 = [float(x) for x in q4]
    tip_L = PLANAR_BASE_L + np.array(
        [
            PLANAR_L1 * np.cos(q_L1) + PLANAR_L2 * np.cos(q_L1 + q_L2),
            PLANAR_L1 * np.sin(q_L1) + PLANAR_L2 * np.sin(q_L1 + q_L2),
        ]
    )
    tip_R = PLANAR_BASE_R + np.array(
        [
            PLANAR_L1 * np.cos(q_R1) + PLANAR_L2 * np.cos(q_R1 + q_R2),
            PLANAR_L1 * np.sin(q_R1) + PLANAR_L2 * np.sin(q_R1 + q_R2),
        ]
    )
    return tip_L, tip_R


def planar_relative_error(q4: np.ndarray, desired_offset_xy: np.ndarray) -> np.ndarray:
    """2D relative tip constraint residual e_r(q) = (tip_R - tip_L) - desired_offset_xy in R^2."""
    tip_L, tip_R = planar_bimanual_fk(q4)
    return (tip_R - tip_L) - np.asarray(desired_offset_xy, dtype=np.float64)


def planar_relative_jacobian(q4: np.ndarray) -> np.ndarray:
    """2x4 Jacobian J_r(q) = de_r/dq for the planar bimanual grasp constraint."""
    q_L1, q_L2, q_R1, q_R2 = [float(x) for x in q4]
    sL1, cL1 = np.sin(q_L1), np.cos(q_L1)
    sL12, cL12 = np.sin(q_L1 + q_L2), np.cos(q_L1 + q_L2)
    sR1, cR1 = np.sin(q_R1), np.cos(q_R1)
    sR12, cR12 = np.sin(q_R1 + q_R2), np.cos(q_R1 + q_R2)

    J_L = np.array(
        [
            [-PLANAR_L1 * sL1 - PLANAR_L2 * sL12, -PLANAR_L2 * sL12],
            [+PLANAR_L1 * cL1 + PLANAR_L2 * cL12, +PLANAR_L2 * cL12],
        ]
    )
    J_R = np.array(
        [
            [-PLANAR_L1 * sR1 - PLANAR_L2 * sR12, -PLANAR_L2 * sR12],
            [+PLANAR_L1 * cR1 + PLANAR_L2 * cR12, +PLANAR_L2 * cR12],
        ]
    )
    return np.hstack([-J_L, J_R])


def solve_planar_manifold_grid(
    q_L1_vals: np.ndarray,
    q_L2_vals: np.ndarray,
    desired_offset_xy: np.ndarray = np.array([0.24, 0.0]),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 2D curved constraint manifold M inside 3D joint slice (q_L1, q_L2, q_R1)!

    For each (q_L1, q_L2), tip_L is determined, fixing tip_R = tip_L + desired_offset_xy;
    2-link analytical elbow-down IK solves smoothly for (q_R1, q_R2), exposing q_R1(q_L1, q_L2)
    as an explicit smooth curved surface in 3D joint space!
    """
    Q1, Q2 = np.meshgrid(q_L1_vals, q_L2_vals, indexing="ij")
    Q3 = np.full_like(Q1, np.nan, dtype=np.float64)
    for i in range(Q1.shape[0]):
        for j in range(Q1.shape[1]):
            tip_L, _ = planar_bimanual_fk(np.array([Q1[i, j], Q2[i, j], 0.0, 0.0]))
            target_R = tip_L + desired_offset_xy - PLANAR_BASE_R
            r_sq = float(np.dot(target_R, target_R))
            cos_q4 = (r_sq - PLANAR_L1**2 - PLANAR_L2**2) / (2.0 * PLANAR_L1 * PLANAR_L2)
            if abs(cos_q4) <= 0.995:
                q_R2 = +np.arccos(cos_q4)  # consistent elbow branch
                k1 = PLANAR_L1 + PLANAR_L2 * np.cos(q_R2)
                k2 = PLANAR_L2 * np.sin(q_R2)
                Q3[i, j] = np.arctan2(target_R[1], target_R[0]) - np.arctan2(k2, k1)
    return Q1, Q2, Q3


# ---------------------------------------------------------------------------
# 5. SVD Sign-Flip Demo vs Smooth Projected Joint-3 QR Null-Space Basis (Lab 04B)
# ---------------------------------------------------------------------------


def svd_posture_nullspace(J_o: np.ndarray, J_r: np.ndarray) -> np.ndarray:
    """FAILURE DEMO (Lab 04B): Naive 14x2 posture null space from `np.linalg.svd`.

    Because the last two singular values of [J_o; J_r] (12x14) are BOTH identically zero
    (degenerate 2D eigenspace of J^T J), LAPACK's SVD picks arbitrary basis rotations and
    random +-1 column signs at every slightly perturbed configuration, causing violent jumps!
    """
    J_stack = np.vstack([J_o, J_r])  # (12, 14)
    _, _, Vt = np.linalg.svd(J_stack, full_matrices=True)
    return Vt[-2:, :].T.copy()  # (14, 2)


def smooth_qr_posture_nullspace(J_o: np.ndarray, J_r: np.ndarray) -> np.ndarray:
    """FIX (Lab 04B & `CTS_PPO_design_v2.md` Sec. 5.4): Smooth Joint-3 Projected Gram-Schmidt Basis.

    Projects the canonical Panda elbow-swivel unit vectors e_{3,A} (index 2) and e_{3,B} (index 9)
    into null([J_o; J_r]) and orthonormalizes via deterministic positive-diagonal Gram-Schmidt / QR!
    Guarantees det(P_null(t)^T P_null(t+1)) > +0.99 across smooth trajectories!
    """
    J_stack = np.vstack([J_o, J_r])  # (12, 14)
    # Regularized projector onto null(J_stack): N_ro = I - J^T (J J^T + eps I)^{-1} J
    JJt = J_stack @ J_stack.T + 1e-9 * np.eye(12)
    J_pinv = J_stack.T @ np.linalg.solve(JJt, np.eye(12))
    N_ro = np.eye(14) - J_pinv @ J_stack

    # Anchor columns to Joint 3 of Arm A (idx 2) and Joint 3 of Arm B (idx 9)
    anchors = np.zeros((14, 2), dtype=np.float64)
    anchors[2, 0] = 1.0
    anchors[9, 1] = 1.0
    V = N_ro @ anchors  # (14, 2)

    # Deterministic modified Gram-Schmidt (equivalent to QR with R_ii > 0 enforced!)
    u1 = V[:, 0]
    n1 = float(np.linalg.norm(u1))
    q1 = u1 / max(n1, 1e-12)
    if q1[2] < 0.0:
        q1 = -q1

    u2 = V[:, 1] - np.dot(q1, V[:, 1]) * q1
    # Re-project once for machine-precision orthogonality to J_stack
    u2 = N_ro @ u2
    u2 = u2 - np.dot(q1, u2) * q1
    n2 = float(np.linalg.norm(u2))
    q2 = u2 / max(n2, 1e-12)
    if q2[9] < 0.0:
        q2 = -q2

    return np.column_stack([q1, q2])


# ---------------------------------------------------------------------------
# 6. Adaptive DLS Pseudoinverse, 3-Tier Priority Solver, & Velocity Scaling (Lab 05)
# ---------------------------------------------------------------------------


def damped_pinv(
    J: np.ndarray,
    lambda_max: float = 0.08,
    sigma_thresh: float = 0.06,
) -> tuple[np.ndarray, float]:
    """Singularity-robust Damped Least Squares pseudoinverse J^# = J^T (J J^T + lam^2 I)^{-1}.

    Uses Nakamura-Hanafusa smooth adaptive damping:
      - lam = 0 when sigma_min >= sigma_thresh (exact zero steady-state bias!)
      - lam smoothly rises to lambda_max as sigma_min -> 0 near kinematic singularities.
    Returns (J_dls, sigma_min).
    """
    svals = np.linalg.svd(J, compute_uv=False)
    sigma_min = float(svals[-1]) if svals.size > 0 else 0.0
    if sigma_min < sigma_thresh:
        ratio = sigma_min / max(sigma_thresh, 1e-12)
        lam_sq = (lambda_max * lambda_max) * (1.0 - ratio * ratio)
    else:
        lam_sq = 1e-10
    m = J.shape[0]
    JJt_reg = J @ J.T + lam_sq * np.eye(m, dtype=np.float64)
    J_dls = J.T @ np.linalg.solve(JJt_reg, np.eye(m, dtype=np.float64))
    return J_dls, sigma_min


def prioritized_cdts_velocity(
    q14: np.ndarray,
    nu_r: np.ndarray,
    nu_o: np.ndarray,
    q_dot_posture: np.ndarray | None = None,
    T_AO: np.ndarray | None = None,
    T_BO: np.ndarray | None = None,
    lambda_max: float = 0.06,
    sigma_thresh: float = 0.05,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> tuple[np.ndarray, dict[str, float]]:
    """Strict 3-Tier Hierarchical Task-Priority CDTS Solver (Lab 05 & `CTS_PPO_design_v2.md` Sec. 5.4).

    Priority 1 (Highest -- Grasp integrity):      J_r q_dot = nu_r
    Priority 2 (Medium  -- Object trajectory):    (J_o N_r) q_dot = nu_o - J_o q_dot_1
    Priority 3 (Lowest  -- Posture / Elbow null): N_ro q_dot_posture
    """
    if T_AO is None or T_BO is None:
        T_AO, T_BO, _ = default_grasp_offsets(T_WA=T_WA, T_WB=T_WB)

    J_r = relative_jacobian_Jr(q14, T_WA=T_WA, T_WB=T_WB)
    J_o = object_jacobian_Jo(q14, T_AO, T_BO)

    # Tier 1: Relative grasp constraint
    J_r_pinv, sigma_min_r = damped_pinv(J_r, lambda_max=lambda_max, sigma_thresh=sigma_thresh)
    q_dot_1 = J_r_pinv @ np.asarray(nu_r, dtype=np.float64)
    N_r = np.eye(14) - J_r_pinv @ J_r

    # Tier 2: Object motion projected into null(J_r) so it CANNOT disturb the grasp!
    J_o_proj = J_o @ N_r
    J_o_proj_pinv, sigma_min_o = damped_pinv(J_o_proj, lambda_max=lambda_max, sigma_thresh=sigma_thresh)
    q_dot_2 = q_dot_1 + N_r @ (J_o_proj_pinv @ (np.asarray(nu_o, dtype=np.float64) - J_o @ q_dot_1))

    # Tier 3: Posture / joint-centering / elbow-swivel in joint null space N_ro
    if q_dot_posture is not None:
        N_ro = N_r @ (np.eye(14) - J_o_proj_pinv @ J_o_proj)
        q_dot = q_dot_2 + N_ro @ np.asarray(q_dot_posture, dtype=np.float64)
    else:
        q_dot = q_dot_2

    info = {
        "sigma_min_r": sigma_min_r,
        "sigma_min_o": sigma_min_o,
        "sigma_min": min(sigma_min_r, sigma_min_o),
    }
    return q_dot, info


def clip_joint_velocity_elementwise(
    q_dot: np.ndarray, v_max: np.ndarray | None = None
) -> np.ndarray:
    """FAILURE DEMO (Lab 05): Naive `np.clip(q_dot, -v_max, v_max)` rotates q_dot out of null(J_r)!"""
    limit = np.concatenate([PANDA_DQ_MAX, PANDA_DQ_MAX]) if v_max is None else np.asarray(v_max, dtype=np.float64)
    return np.clip(q_dot, -limit, +limit)


def scale_joint_velocity_uniform(
    q_dot: np.ndarray, v_max: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    """FIX (Lab 05 & `CTS_PPO_design_v2.md`): Uniform scalar velocity scaling s_vel * q_dot.

    Preserves the exact direction of q_dot in R^14 so if q_dot lies in null(J_r),
    s_vel * q_dot ALSO lies strictly in null(J_r) (zero grasp tearing under saturation!).
    """
    q_dot = np.asarray(q_dot, dtype=np.float64)
    limit = np.concatenate([PANDA_DQ_MAX, PANDA_DQ_MAX]) if v_max is None else np.asarray(v_max, dtype=np.float64)
    ratios = np.abs(q_dot) / np.maximum(limit, 1e-9)
    max_ratio = float(np.max(ratios))
    s_vel = 1.0 / max_ratio if max_ratio > 1.0 else 1.0
    return s_vel * q_dot, s_vel
