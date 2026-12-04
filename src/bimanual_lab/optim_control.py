"""Geometric Optimal Control: Damped Gauss-Newton IK & 100 Hz Receding-Horizon iLQR / MPC.

Implements Loew & Calinon (2023), Sections III-C and IV (Experiments A, B, C, D):
1. Cooperative Point Reaching (Eq. 22): min ||P_target ^ P_cdts(q)||_2^2  (emergent arm selection!)
2. Cooperative Circle Grasping (Eq. 23): min ||log(~M_r(q0) M_r(q))||_2^2  s.t. C x P_cdts(q) = 0
3. Axis / Line Alignment (Eq. 24-25) & Compliant Plate Balancing via 100 Hz iLQR / MPC (Eq. 26).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from bimanual_lab.cdts import (
    cdts_motors_cga,
    cdts_poses_se3,
    coop_pointpair_jacobian,
    default_grasp_offsets,
    object_jacobian_Jo,
    relative_jacobian_Jr,
    split_dual_joints,
)
from bimanual_lab.cga32 import (
    E0,
    E13,
    E1INF,
    E23,
    E2INF,
    E3,
    E3INF,
    EINF,
    apply_motor,
    basis_blade,
    commutator,
    commutator_left_matrix,
    gp,
    motor_from_pose,
    motor_log_vec6,
    motor_translator_part,
    pose_from_motor,
    reverse,
    span_line,
    up_project_point,
    wedge,
    wedge_left_matrix,
)
from bimanual_lab.panda_kinematics import (
    DEFAULT_T_WA,
    DEFAULT_T_WB,
    PANDA_Q_MAX,
    PANDA_Q_MIN,
    panda_fk_motor,
    panda_motor_jacobian,
)
from bimanual_lab.se3 import pose_inv, se3_log, skew

ResidualFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


# ---------------------------------------------------------------------------
# 1. CGA-CDTS Geometric Task Residuals & Analytical Jacobians (Loew & Calinon Sec. III-C, IV)
# ---------------------------------------------------------------------------


def cga_point_reaching_residual(
    q14: np.ndarray,
    x_target: np.ndarray,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> tuple[np.ndarray, np.ndarray]:
    """Loew & Calinon Eq. (17)-(18), (22): Cooperative Point Reaching via Outer Product.

    E(q) = P(x_target) ^ P_cdts(q)  in R^32
    J(q) = P(x_target) ^ J_{P_cdts}(q)  in R^{32 x 14}

    Why does the closer arm automatically reach with zero `if/else`?
    Because ||P_target ^ P_A ^ P_B||_2 is proportional to the area of triangle (x_target, x_A, x_B),
    whose steepest gradient moves whichever endpoint (x_A or x_B) has the larger leverage/shorter
    distance to collapse the triangle area to zero!
    """
    P_target = up_project_point(x_target)
    cga_state = cdts_motors_cga(q14, T_WA=T_WA, T_WB=T_WB)
    P_cdts = cga_state["P_cdts"]
    J_Pcdts = coop_pointpair_jacobian(q14, T_WA=T_WA, T_WB=T_WB)

    E = wedge(P_target, P_cdts)
    J_E = wedge_left_matrix(P_target) @ J_Pcdts
    return E, J_E


def cga_circle_containment_residual(
    q14: np.ndarray,
    C_target: np.ndarray,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> tuple[np.ndarray, np.ndarray]:
    """Loew & Calinon Eq. (19)-(20), (23): Circle Containment via Commutator Product.

    E(q) = C_target x P_cdts(q)  in R^32
    J(q) = C_target x J_{P_cdts}(q)  in R^{32 x 14}
    Vanishes when BOTH end-effector points P_A and P_B lie on the 3D circle C_target!
    """
    # Normalize circle multivector for well-scaled optimization residuals
    c_norm = max(float(np.linalg.norm(C_target)), 1e-12)
    C_unit = C_target / c_norm

    cga_state = cdts_motors_cga(q14, T_WA=T_WA, T_WB=T_WB)
    P_cdts = cga_state["P_cdts"]
    J_Pcdts = coop_pointpair_jacobian(q14, T_WA=T_WA, T_WB=T_WB)

    E = commutator(C_unit, P_cdts)
    J_E = commutator_left_matrix(C_unit) @ J_Pcdts
    return E, J_E


def _se3_right_jacobian_inv_approx(xi: np.ndarray) -> np.ndarray:
    """First-order right-trivialized SE(3) log Jacobian inverse I_6 + 0.5 * ad_{xi}."""
    v, w = xi[:3], xi[3:6]
    ad = np.zeros((6, 6), dtype=np.float64)
    W = skew(w)
    ad[:3, :3] = W
    ad[:3, 3:6] = skew(v)
    ad[3:6, 3:6] = W
    return np.eye(6, dtype=np.float64) + 0.5 * ad


def cga_relative_motor_residual(
    q14: np.ndarray,
    M_r_target: np.ndarray,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> tuple[np.ndarray, np.ndarray]:
    """Loew & Calinon Eq. (15), (23): Relative Motor Log Residual E_M(q) = log(~M_r_target M_r(q)) in R^6."""
    T_r_target = pose_from_motor(M_r_target)
    T_r_cur = cdts_poses_se3(q14, T_WA=T_WA, T_WB=T_WB)["T_r"]
    E = se3_log(pose_inv(T_r_target) @ T_r_cur)
    J_r = relative_jacobian_Jr(q14, T_WA=T_WA, T_WB=T_WB)
    J_E = _se3_right_jacobian_inv_approx(E) @ J_r
    return E, J_E


def cga_line_alignment_residual(
    q14: np.ndarray,
    axis_body: np.ndarray = np.array([0.0, 0.0, 1.0]),
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> tuple[np.ndarray, np.ndarray]:
    """Loew & Calinon Eq. (24): Collinear Line Alignment M_A L ~M_A  x  M_B L ~M_B."""
    L_body = span_line(np.zeros(3), np.asarray(axis_body, dtype=np.float64))
    q_A, q_B = split_dual_joints(q14)
    M_WA = motor_from_pose(T_WA)
    M_WB = motor_from_pose(T_WB)
    M_A = panda_fk_motor(q_A, M_WA)
    M_B = panda_fk_motor(q_B, M_WB)
    J_MA = panda_motor_jacobian(q_A, M_WA)
    J_MB = panda_motor_jacobian(q_B, M_WB)

    L_A = apply_motor(M_A, L_body)
    L_B = apply_motor(M_B, L_body)
    E = commutator(L_A, L_B)

    J_E = np.zeros((32, 14), dtype=np.float64)
    M_A_rev = reverse(M_A)
    M_B_rev = reverse(M_B)
    for j in range(7):
        dM_A = J_MA[:, j]
        dL_A = gp(gp(dM_A, L_body), M_A_rev) + gp(gp(M_A, L_body), reverse(dM_A))
        J_E[:, j] = commutator(dL_A, L_B)

        dM_B = J_MB[:, j]
        dL_B = gp(gp(dM_B, L_body), M_B_rev) + gp(gp(M_B, L_body), reverse(dM_B))
        J_E[:, 7 + j] = commutator(L_A, dL_B)

    return E, J_E


def cga_plate_balancing_residual(
    q14: np.ndarray,
    M_r_grasp: np.ndarray,
    z_height_target: float | None = None,
    w_grasp: float = 12.0,
    w_level: float = 10.0,
    w_height: float = 4.0,
    T_AO: np.ndarray | None = None,
    T_BO: np.ndarray | None = None,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> tuple[np.ndarray, np.ndarray]:
    """Loew & Calinon Section IV-D (Eq. 24-26): Fast Analytical Compliant Plate-Balancing Residual!

    Combines:
      1. Fixed relative grasp geometry on the tray handles: log(~M_r_grasp M_r(q)) = 0
      2. Horizontal tray constraint (Eq. 25): T_a(q) L_z ~T_a(q)  x  M_a(q) L_z ~M_a(q) = 0
         Exact CGA nonzero multivector entries [E13, E23, E1INF, E2INF, E3INF] with closed-form
         analytical Jacobian via J_o(q)! Notice tray (x, y) position and yaw around z are FREE,
         so pushing Arm A by hand causes Arm B to compliantly flex while keeping the tray horizontal!
      3. Optional gentle height regulation around z_height_target.
    """
    if T_AO is None or T_BO is None:
        T_AO, T_BO, _ = default_grasp_offsets(T_WA=T_WA, T_WB=T_WB)

    poses = cdts_poses_se3(q14, T_AO=T_AO, T_BO=T_BO, T_WA=T_WA, T_WB=T_WB)
    T_r = poses["T_r"]
    T_O = poses["T_O"]

    # 1. Relative grasp residual (6D) & analytical Jacobian
    T_r_target = pose_from_motor(M_r_grasp)
    xi_r = se3_log(pose_inv(T_r_target) @ T_r)
    e_grasp = w_grasp * xi_r
    J_r = relative_jacobian_Jr(q14, T_WA=T_WA, T_WB=T_WB)
    J_grasp = w_grasp * (_se3_right_jacobian_inv_approx(xi_r) @ J_r)

    # 2. Exact CGA Vertical Line Commutator T_a L_z ~T_a x M_a L_z ~M_a (5 nonzero blades!)
    R_O = T_O[:3, :3]
    p_O = T_O[:3, 3]
    z_O = R_O[:, 2]
    z_W = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    tau_tilt = np.cross(z_W, z_O)  # [-z_Oy, +z_Ox, 0]
    moment_tilt = np.cross(p_O, tau_tilt)

    # Exact nonzero components of commutator(apply_motor(T_a, L_z), apply_motor(M_a, L_z)):
    # [index E13 (-tau_y), index E23 (+tau_x), E1INF, E2INF, E3INF]
    e_level = w_level * np.array(
        [-tau_tilt[1], +tau_tilt[0], moment_tilt[0], moment_tilt[1], moment_tilt[2]],
        dtype=np.float64,
    )

    J_o = object_jacobian_Jo(q14, T_AO, T_BO)
    dp_dq = R_O @ J_o[:3, :]               # (3, 14) world linear velocity Jacobian of tray center
    omega_W_dq = R_O @ J_o[3:6, :]         # (3, 14) world angular velocity Jacobian of tray
    dz_dq = -skew(z_O) @ omega_W_dq        # d(z_O)/dq = omega_W x z_O = -[z_O]_x omega_W
    dtau_dq = skew(z_W) @ dz_dq            # (3, 14)
    dmom_dq = -skew(tau_tilt) @ dp_dq + skew(p_O) @ dtau_dq  # d(p x tau)/dq

    J_level = w_level * np.vstack([-dtau_dq[1:2, :], dtau_dq[0:1, :], dmom_dq])

    if z_height_target is not None:
        e_h = np.array([w_height * (p_O[2] - z_height_target)], dtype=np.float64)
        J_h = w_height * dp_dq[2:3, :]
        return np.concatenate([e_grasp, e_level, e_h]), np.vstack([J_grasp, J_level, J_h])

    return np.concatenate([e_grasp, e_level]), np.vstack([J_grasp, J_level])


# ---------------------------------------------------------------------------
# 2. Damped Gauss-Newton / Levenberg-Marquardt Solvers (Unconstrained & Constrained)
# ---------------------------------------------------------------------------


def damped_gauss_newton_step(
    E: np.ndarray,
    J_E: np.ndarray,
    damping: float = 1e-2,
    W_q: np.ndarray | None = None,
    q_reg_grad: np.ndarray | None = None,
) -> np.ndarray:
    """Single Levenberg-Marquardt / Gauss-Newton step from Calc III 1st-order Taylor expansion:

        E(q + dq) ~= E(q) + J_E dq = 0
        => dq = -(J_E^T J_E + damping^2 I + W_q)^{-1} (J_E^T E + q_reg_grad)
    """
    n = J_E.shape[1]
    H = J_E.T @ J_E + (damping * damping) * np.eye(n, dtype=np.float64)
    if W_q is not None:
        H = H + W_q
    g = J_E.T @ E
    if q_reg_grad is not None:
        g = g + q_reg_grad
    return -np.linalg.solve(H, g)


def solve_gauss_newton_ik(
    residual_fn: ResidualFn,
    q_init: np.ndarray,
    max_iters: int = 100,
    tol: float = 1e-7,
    damping: float = 0.8,
    w_posture: float = 2e-7,
    max_step: float = 0.18,
) -> tuple[np.ndarray, list[float]]:
    """Iterative Levenberg-Marquardt / Gauss-Newton IK with minimum-norm posture regularization."""
    q = np.asarray(q_init, dtype=np.float64).copy()
    q_ref = q.copy()
    q_min14 = np.concatenate([PANDA_Q_MIN, PANDA_Q_MIN])
    q_max14 = np.concatenate([PANDA_Q_MAX, PANDA_Q_MAX])
    W_q = w_posture * np.eye(q.size, dtype=np.float64) if w_posture > 0.0 else None

    cost_history: list[float] = []
    for _ in range(max_iters):
        E, J_E = residual_fn(q)
        res_norm = float(np.linalg.norm(E))
        cost = 0.5 * float(np.dot(E, E))
        cost_history.append(cost)
        if res_norm < tol and (w_posture == 0.0 or np.linalg.norm(J_E.T @ E + w_posture * (q - q_ref)) < 1e-7):
            break

        # Adaptive Levenberg-Marquardt damping + tiny posture pull ensures redundant unused
        # DOFs (like the farther arm in cooperative point reaching!) stay cleanly at q_init!
        lam_eff = max(5e-4, damping * res_norm)
        reg_grad = w_posture * (q - q_ref) if w_posture > 0.0 else None
        dq = damped_gauss_newton_step(
            E, J_E, damping=lam_eff, W_q=W_q, q_reg_grad=reg_grad
        )
        step_norm = float(np.linalg.norm(dq))
        if step_norm > max_step:
            dq = dq * (max_step / step_norm)

        # Backtracking line search ensuring monotone residual decrease
        alpha = 1.0
        for _ in range(6):
            q_cand = np.clip(q + alpha * dq, q_min14, q_max14)
            E_cand, _ = residual_fn(q_cand)
            if 0.5 * float(np.dot(E_cand, E_cand)) < cost or alpha < 0.05:
                q = q_cand
                break
            alpha *= 0.5

        if np.linalg.norm(alpha * dq) < 1e-7:
            break

    return q, cost_history


def solve_constrained_gauss_newton_ik(
    objective_fn: ResidualFn,
    constraint_fn: ResidualFn,
    q_init: np.ndarray,
    outer_iters: int = 8,
    inner_iters: int = 30,
    rho_init: float = 20.0,
    rho_scale: float = 6.0,
    tol_constraint: float = 1e-7,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Augmented-Lagrangian Gauss-Newton solver for constrained CGA tasks (Task 6B, Eq. 23):

        min_q ||E_obj(q)||_2^2    subject to    E_con(q) = 0
    """
    q = np.asarray(q_init, dtype=np.float64).copy()
    E_c0, _ = constraint_fn(q)
    lam = np.zeros_like(E_c0)
    rho = rho_init

    obj_hist: list[float] = []
    con_hist: list[float] = []

    for _ in range(outer_iters):
        sqrt_rho = np.sqrt(rho)

        def _aug_residual(q_: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            E_o, J_o = objective_fn(q_)
            E_c, J_c = constraint_fn(q_)
            E_aug = np.concatenate([E_o, sqrt_rho * (E_c + lam / rho)])
            J_aug = np.vstack([J_o, sqrt_rho * J_c])
            return E_aug, J_aug

        q, _ = solve_gauss_newton_ik(
            _aug_residual, q, max_iters=inner_iters, tol=1e-7, damping=1e-4, w_posture=0.0
        )
        E_o, _ = objective_fn(q)
        E_c, J_c = constraint_fn(q)
        # Exact tangent feasibility polish onto the constraint manifold E_c(q) = 0:
        if np.linalg.norm(E_c) < 1e-2:
            dq_proj = damped_gauss_newton_step(E_c, J_c, damping=1e-5)
            q_min14 = np.concatenate([PANDA_Q_MIN, PANDA_Q_MIN])
            q_max14 = np.concatenate([PANDA_Q_MAX, PANDA_Q_MAX])
            q = np.clip(q + dq_proj, q_min14, q_max14)
            E_o, _ = objective_fn(q)
            E_c, _ = constraint_fn(q)
        obj_hist.append(float(np.linalg.norm(E_o)))
        con_hist.append(float(np.linalg.norm(E_c)))
        if con_hist[-1] < tol_constraint:
            break
        lam = lam + rho * E_c
        rho *= rho_scale

    return q, {"objective_norm": obj_hist, "constraint_norm": con_hist}


# ---------------------------------------------------------------------------
# 3. Finite-Horizon Discrete-Time iLQR / Receding-Horizon MPC (Loew & Calinon Eq. 26)
# ---------------------------------------------------------------------------


def double_integrator_step(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    """Discrete-time second-order joint dynamics x = [q; dq] in R^{2n}, u = ddq in R^n."""
    n = u.size
    q = x[:n]
    dq = x[n:]
    q_next = q + dt * dq + 0.5 * (dt * dt) * u
    dq_next = dq + dt * u
    return np.concatenate([q_next, dq_next])


def double_integrator_matrices(n_dof: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact linear state-transition matrices (A, B) such that x_{k+1} = A x_k + B u_k."""
    I_n = np.eye(n_dof, dtype=np.float64)
    Z_n = np.zeros((n_dof, n_dof), dtype=np.float64)
    A = np.block([[I_n, dt * I_n], [Z_n, I_n]])
    B = np.vstack([0.5 * (dt * dt) * I_n, dt * I_n])
    return A, B


def solve_ilqr_mpc(
    x0: np.ndarray,
    residual_fn: ResidualFn,
    horizon: int = 10,
    dt: float = 0.01,
    r_ctrl: float = 0.02,
    w_vel: float = 0.25,
    w_posture: float = 0.02,
    q_posture_ref: np.ndarray | None = None,
    u_init: np.ndarray | None = None,
    max_iters: int = 2,
    u_max: float = 18.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Receding-Horizon Gauss-Newton iLQR solver (Loew & Calinon Eq. 26, N=10, dt=0.01 s -> 100 Hz).

    Minimizes:
        ||E_N(q_N)||_2^2 + sum_{k=0}^{N-1} ( ||E_k(q_k)||_2^2 + w_vel ||dq_k||^2 + r_ctrl ||u_k||^2 )
    subject to x_{k+1} = A x_k + B u_k, returning (u0_opt, U_traj, X_traj).
    """
    x0 = np.asarray(x0, dtype=np.float64)
    n_dof = x0.size // 2
    if q_posture_ref is None:
        q_posture_ref = x0[:n_dof].copy()

    A, B = double_integrator_matrices(n_dof, dt)
    R = r_ctrl * np.eye(n_dof, dtype=np.float64)

    U = np.zeros((horizon, n_dof), dtype=np.float64) if u_init is None else np.asarray(u_init, dtype=np.float64).copy()
    X = np.zeros((horizon + 1, 2 * n_dof), dtype=np.float64)
    X[0] = x0
    for k in range(horizon):
        X[k + 1] = A @ X[k] + B @ U[k]

    def _traj_cost(X_tr: np.ndarray, U_tr: np.ndarray) -> float:
        total = 0.0
        for k in range(horizon + 1):
            qk, dqk = X_tr[k, :n_dof], X_tr[k, n_dof:]
            Ek, _ = residual_fn(qk)
            w_term = 2.5 if k == horizon else 1.0
            total += w_term * float(np.dot(Ek, Ek))
            total += w_vel * float(np.dot(dqk, dqk))
            total += w_posture * float(np.dot(qk - q_posture_ref, qk - q_posture_ref))
            if k < horizon:
                total += r_ctrl * float(np.dot(U_tr[k], U_tr[k]))
        return total

    for _ in range(max_iters):
        # Quadraticize terminal cost around X[N]
        qN, dqN = X[horizon, :n_dof], X[horizon, n_dof:]
        EN, JEN = residual_fn(qN)
        V_x = np.zeros(2 * n_dof, dtype=np.float64)
        V_xx = np.zeros((2 * n_dof, 2 * n_dof), dtype=np.float64)
        V_x[:n_dof] = 2.0 * (2.5 * (JEN.T @ EN) + w_posture * (qN - q_posture_ref))
        V_x[n_dof:] = 2.0 * w_vel * dqN
        V_xx[:n_dof, :n_dof] = 2.0 * (2.5 * (JEN.T @ JEN) + w_posture * np.eye(n_dof))
        V_xx[n_dof:, n_dof:] = 2.0 * w_vel * np.eye(n_dof)

        k_ff = np.zeros((horizon, n_dof), dtype=np.float64)
        K_fb = np.zeros((horizon, n_dof, 2 * n_dof), dtype=np.float64)

        # Riccati backward pass from k = N - 1 down to 0
        # NOTE: Because residual_fn(q_k) often shares the same geometric structure across neighboring
        # short-horizon states, we evaluate exact J_E at k=0 and k=N and reuse or evaluate cleanly!
        E0, JE0 = residual_fn(X[0, :n_dof])
        for k in range(horizon - 1, -1, -1):
            qk, dqk = X[k, :n_dof], X[k, n_dof:]
            if k == 0:
                Ek, JEk = E0, JE0
            else:
                Ek, JEk = residual_fn(qk)

            l_x = np.zeros(2 * n_dof, dtype=np.float64)
            l_xx = np.zeros((2 * n_dof, 2 * n_dof), dtype=np.float64)
            l_x[:n_dof] = 2.0 * (JEk.T @ Ek + w_posture * (qk - q_posture_ref))
            l_x[n_dof:] = 2.0 * w_vel * dqk
            l_xx[:n_dof, :n_dof] = 2.0 * (JEk.T @ JEk + w_posture * np.eye(n_dof))
            l_xx[n_dof:, n_dof:] = 2.0 * w_vel * np.eye(n_dof)

            l_u = 2.0 * (R @ U[k])
            l_uu = 2.0 * R

            Q_x = l_x + A.T @ V_x
            Q_u = l_u + B.T @ V_x
            Q_xx = l_xx + A.T @ V_xx @ A
            Q_ux = B.T @ V_xx @ A
            Q_uu = l_uu + B.T @ V_xx @ B + 1e-6 * np.eye(n_dof)

            k_ff[k] = -np.linalg.solve(Q_uu, Q_u)
            K_fb[k] = -np.linalg.solve(Q_uu, Q_ux)

            V_x = Q_x + K_fb[k].T @ Q_uu @ k_ff[k] + K_fb[k].T @ Q_u + Q_ux.T @ k_ff[k]
            V_xx = Q_xx + K_fb[k].T @ Q_uu @ K_fb[k] + K_fb[k].T @ Q_ux + Q_ux.T @ K_fb[k]
            V_xx = 0.5 * (V_xx + V_xx.T)

        # Forward rollout with simple line search
        base_cost = _traj_cost(X, U)
        for alpha in (1.0, 0.5, 0.25):
            X_new = np.zeros_like(X)
            U_new = np.zeros_like(U)
            X_new[0] = x0
            for k in range(horizon):
                dx = X_new[k] - X[k]
                u_cand = U[k] + alpha * k_ff[k] + K_fb[k] @ dx
                U_new[k] = np.clip(u_cand, -u_max, +u_max)
                X_new[k + 1] = A @ X_new[k] + B @ U_new[k]
            if _traj_cost(X_new, U_new) <= base_cost or alpha == 0.25:
                X, U = X_new, U_new
                break

    return U[0].copy(), U, X
