"""Lab 06 Reference Solution: CGA-CDTS Gauss-Newton IK & 10-Step 100 Hz iLQR / MPC Plate Balancing."""

from __future__ import annotations

import mujoco
import numpy as np

from bimanual_lab.assets_builder import ASSETS_DIR
from bimanual_lab.cdts import cdts_motors_cga, default_grasp_offsets
from bimanual_lab.cga32 import span_circle
from bimanual_lab.optim_control import (
    ResidualFn,
    cga_circle_containment_residual,
    cga_plate_balancing_residual,
    cga_point_reaching_residual,
    cga_relative_motor_residual,
    damped_gauss_newton_step,
    double_integrator_matrices,
    solve_constrained_gauss_newton_ik,
    solve_gauss_newton_ik,
)
from bimanual_lab.panda_kinematics import DEFAULT_T_WA, DEFAULT_T_WB


def gauss_newton_step(
    E: np.ndarray,
    J_E: np.ndarray,
    damping: float = 1e-2,
    W_q: np.ndarray | None = None,
) -> np.ndarray:
    """Single damped Gauss-Newton / Levenberg-Marquardt joint update."""
    return damped_gauss_newton_step(E, J_E, damping=damping, W_q=W_q)


def point_reaching_residual(
    q14: np.ndarray,
    x_target: np.ndarray,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> tuple[np.ndarray, np.ndarray]:
    """Task 6A (Eq. 22): Emergent Cooperative Point Reaching via P_target ^ P_cdts(q)."""
    return cga_point_reaching_residual(q14, x_target, T_WA=T_WA, T_WB=T_WB)


def circle_containment_residual(
    q14: np.ndarray,
    C_target: np.ndarray,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> tuple[np.ndarray, np.ndarray]:
    """Task 6B (Eq. 23): Cooperative Circle Containment via C_target x P_cdts(q)."""
    return cga_circle_containment_residual(q14, C_target, T_WA=T_WA, T_WB=T_WB)


def ilqr_mpc_step(
    x0: np.ndarray,
    residual_fn: ResidualFn,
    horizon: int = 10,
    dt: float = 0.01,
    r_ctrl: float = 0.012,
    w_vel: float = 0.30,
    u_max: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """10-Step Receding-Horizon Gauss-Newton RTI-iLQR Solver (< 2 ms per 100 Hz step on CPU!)."""
    x0 = np.asarray(x0, dtype=np.float64)
    n = x0.size // 2
    q0 = x0[:n]
    A, B = double_integrator_matrices(n, dt)
    R = r_ctrl * np.eye(n, dtype=np.float64)

    # Nominal zero-acceleration rollout over the 0.10 s lookahead horizon
    X_nom = np.zeros((horizon + 1, 2 * n), dtype=np.float64)
    X_nom[0] = x0
    for k in range(horizon):
        X_nom[k + 1] = A @ X_nom[k]

    # Gauss-Newton linearization of geometric task residual around current state q0:
    E0, J0 = residual_fn(q0)
    H_q = J0.T @ J0

    # Terminal value function quadraticization at k = N
    qN, dqN = X_nom[horizon, :n], X_nom[horizon, n:]
    EN_lin = E0 + J0 @ (qN - q0)
    V_x = np.zeros(2 * n, dtype=np.float64)
    V_xx = np.zeros((2 * n, 2 * n), dtype=np.float64)
    V_x[:n] = 2.0 * 2.5 * (J0.T @ EN_lin)
    V_x[n:] = 2.0 * w_vel * dqN
    V_xx[:n, :n] = 2.0 * 2.5 * H_q
    V_xx[n:, n:] = 2.0 * w_vel * np.eye(n)

    k_ff = np.zeros((horizon, n), dtype=np.float64)
    K_fb = np.zeros((horizon, n, 2 * n), dtype=np.float64)

    # Riccati backward pass k = N-1 .. 0
    for k in range(horizon - 1, -1, -1):
        qk, dqk = X_nom[k, :n], X_nom[k, n:]
        Ek_lin = E0 + J0 @ (qk - q0)

        l_x = np.zeros(2 * n, dtype=np.float64)
        l_xx = np.zeros((2 * n, 2 * n), dtype=np.float64)
        l_x[:n] = 2.0 * (J0.T @ Ek_lin)
        l_x[n:] = 2.0 * w_vel * dqk
        l_xx[:n, :n] = 2.0 * H_q
        l_xx[n:, n:] = 2.0 * w_vel * np.eye(n)

        Q_x = l_x + A.T @ V_x
        Q_u = B.T @ V_x
        Q_xx = l_xx + A.T @ V_xx @ A
        Q_ux = B.T @ V_xx @ A
        Q_uu = 2.0 * R + B.T @ V_xx @ B + 1e-6 * np.eye(n)

        k_ff[k] = -np.linalg.solve(Q_uu, Q_u)
        K_fb[k] = -np.linalg.solve(Q_uu, Q_ux)

        V_x = Q_x + K_fb[k].T @ Q_uu @ k_ff[k] + K_fb[k].T @ Q_u + Q_ux.T @ k_ff[k]
        V_xx = Q_xx + K_fb[k].T @ Q_uu @ K_fb[k] + K_fb[k].T @ Q_ux + Q_ux.T @ K_fb[k]
        V_xx = 0.5 * (V_xx + V_xx.T)

    # Forward rollout
    X_opt = np.zeros_like(X_nom)
    U_opt = np.zeros((horizon, n), dtype=np.float64)
    X_opt[0] = x0
    for k in range(horizon):
        dx = X_opt[k] - X_nom[k]
        U_opt[k] = np.clip(k_ff[k] + K_fb[k] @ dx, -u_max, +u_max)
        X_opt[k + 1] = A @ X_opt[k] + B @ U_opt[k]

    return U_opt[0].copy(), X_opt


def run_plate_balancing_push_experiment(
    push_force_N: float = 15.0,
    duration_s: float = 1.6,
) -> dict[str, np.ndarray]:
    """Task 6C Closed-Chain Physics Benchmark: 100 Hz MPC + 1 kHz Inverse Dynamics under a 15 N Push!"""
    model = mujoco.MjModel.from_xml_path(str(ASSETS_DIR / "dual_panda_bar.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    q_init = data.qpos[:14].copy()
    T_AO, T_BO, T_O0 = default_grasp_offsets(q_init)
    M_r0 = cdts_motors_cga(q_init)["M_r"]
    z_target = float(T_O0[2, 3])

    push_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "panda_a_link5")
    obj_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "held_object")

    dt_mpc = 0.01
    decim = int(round(dt_mpc / model.opt.timestep))
    n_mpc_steps = int(round(duration_s / dt_mpc))

    def _plate_res(q_: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return cga_plate_balancing_residual(
            q_, M_r0, z_height_target=z_target, w_grasp=12.0, w_level=22.0, w_height=4.0, T_AO=T_AO, T_BO=T_BO
        )

    times, tilt_deg_hist, tray_x_hist, push_hist = [], [], [], []
    qacc_des_full = np.zeros(model.nv, dtype=np.float64)
    m_qacc = np.zeros(model.nv, dtype=np.float64)

    for step_k in range(n_mpc_steps):
        t = step_k * dt_mpc
        x_meas = np.concatenate([data.qpos[:14].copy(), data.qvel[:14].copy()])
        ddq_cmd, _ = ilqr_mpc_step(x_meas, _plate_res, horizon=10, dt=dt_mpc, r_ctrl=0.08, w_vel=1.2, u_max=25.0)
        E_cur, J_cur = _plate_res(x_meas[:14])

        f_push = push_force_N if (0.30 <= t <= 1.05) else 0.0

        for _ in range(decim):
            data.xfrc_applied[push_body, :3] = np.array([f_push, 0.0, 0.0])
            mujoco.mj_forward(model, data)
            E_sub = E_cur + J_cur @ (data.qpos[:14] - x_meas[:14])
            Edot_sub = J_cur @ data.qvel[:14]

            qacc_des_full[:] = 0.0
            qacc_des_full[:14] = ddq_cmd - 5.0 * data.qvel[:14]
            mujoco.mj_mulM(model, data, m_qacc, qacc_des_full)
            data.ctrl[:14] = data.qfrc_bias[:14] + m_qacc[:14] - J_cur.T @ (4.5 * E_sub + 0.45 * Edot_sub)
            mujoco.mj_step(model, data)

        mujoco.mj_forward(model, data)
        R_WO = data.xmat[obj_body].reshape(3, 3)
        cos_tilt = float(np.clip(R_WO[2, 2], -1.0, 1.0))
        tilt_deg = float(np.degrees(np.arccos(cos_tilt)))

        times.append(t + dt_mpc)
        tilt_deg_hist.append(tilt_deg)
        tray_x_hist.append(float(data.xpos[obj_body, 0]))
        push_hist.append(f_push)

    return {
        "time": np.array(times),
        "tilt_deg": np.array(tilt_deg_hist),
        "tray_x_m": np.array(tray_x_hist),
        "push_force_N": np.array(push_hist),
    }


__all__ = [
    "gauss_newton_step",
    "point_reaching_residual",
    "circle_containment_residual",
    "cga_relative_motor_residual",
    "cga_plate_balancing_residual",
    "solve_gauss_newton_ik",
    "solve_constrained_gauss_newton_ik",
    "ilqr_mpc_step",
    "run_plate_balancing_push_experiment",
    "span_circle",
]
