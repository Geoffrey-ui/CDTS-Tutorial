"""Lab 06 Student Exercise: CGA-CDTS Gauss-Newton IK & 10-Step 100 Hz iLQR / MPC Plate Balancing.

Run `pytest tests/test_lab06.py` to test emergent point reaching, circle rim grasping, and < 2 deg tray tilt!
"""

from __future__ import annotations

import mujoco
import numpy as np

from bimanual_lab.assets_builder import ASSETS_DIR
from bimanual_lab.cdts import (
    cdts_motors_cga,
    cdts_poses_se3,
    coop_pointpair_jacobian,
    default_grasp_offsets,
)
from bimanual_lab.cga32 import (
    commutator,
    commutator_left_matrix,
    span_circle,
    up_project_point,
    wedge,
    wedge_left_matrix,
)
from bimanual_lab.optim_control import (
    ResidualFn,
    cga_plate_balancing_residual,
    cga_relative_motor_residual,
    double_integrator_matrices,
    solve_constrained_gauss_newton_ik,
    solve_gauss_newton_ik,
)
from bimanual_lab.panda_kinematics import DEFAULT_T_WA, DEFAULT_T_WB, PANDA_Q_HOME


def gauss_newton_step(
    E: np.ndarray,
    J_E: np.ndarray,
    damping: float = 1e-2,
    W_q: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a single damped Gauss-Newton / Levenberg-Marquardt joint update:

        dq = -(J_E^T J_E + damping^2 * I + W_q)^{-1} (J_E^T E)
    """
    # TODO(student): Solve the regularized normal equations using `np.linalg.solve` (~5 lines).
    raise NotImplementedError("TODO(student): Implement gauss_newton_step in Lab 06 exercise.py")


def point_reaching_residual(
    q14: np.ndarray,
    x_target: np.ndarray,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> tuple[np.ndarray, np.ndarray]:
    """Task 6A (Loew & Calinon Eq. 17-18, 22): Emergent Cooperative Point Reaching.

    Compute:
      E   = P(x_target) ^ P_cdts(q14)         in R^32
      J_E = wedge_left_matrix(P_target) @ J_Pcdts(q14)  in R^{32 x 14}
    """
    # TODO(student): Implement E and J_E using `up_project_point`, `cdts_motors_cga`, `coop_pointpair_jacobian`,
    # `wedge`, and `wedge_left_matrix` (~6 lines).
    raise NotImplementedError("TODO(student): Implement point_reaching_residual in Lab 06 exercise.py")


def circle_containment_residual(
    q14: np.ndarray,
    C_target: np.ndarray,
    T_WA: np.ndarray = DEFAULT_T_WA,
    T_WB: np.ndarray = DEFAULT_T_WB,
) -> tuple[np.ndarray, np.ndarray]:
    """Task 6B (Loew & Calinon Eq. 19-20, 23): Cooperative Circle Containment Residual.

    Normalize `C_unit = C_target / np.linalg.norm(C_target)` and compute:
      E   = commutator(C_unit, P_cdts(q14))               in R^32
      J_E = commutator_left_matrix(C_unit) @ J_Pcdts(q14) in R^{32 x 14}
    """
    # TODO(student): Implement E and J_E (~6 lines).
    raise NotImplementedError("TODO(student): Implement circle_containment_residual in Lab 06 exercise.py")


def ilqr_mpc_step(
    x0: np.ndarray,
    residual_fn: ResidualFn,
    horizon: int = 10,
    dt: float = 0.01,
    r_ctrl: float = 0.012,
    w_vel: float = 0.30,
    u_max: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """10-Step Receding-Horizon Gauss-Newton iLQR / RTI-MPC Solver (Loew & Calinon Eq. 26).

    Hints:
      1. Let `n = x0.size // 2` (14 joints), `[A, B] = double_integrator_matrices(n, dt)`.
      2. Linearize `E0, J0 = residual_fn(x0[:n])` around `q0 = x0[:n]` so along the short 0.1 s
         horizon `E(q_k) ~= E0 + J0 @ (q_k - q0)` (Real-Time Iteration Gauss-Newton!).
      3. Run the Riccati backward pass from `k = horizon - 1` down to `0` starting from terminal
         cost gradient `V_x` and Hessian `V_xx` (weight 2.5 * J0^T J0 on q_N, w_vel * I on dq_N),
         computing `k_ff[k] = -Q_uu^{-1} Q_u` and `K_fb[k] = -Q_uu^{-1} Q_ux`.
      4. Roll forward from `X[0] = x0` with `u_k = clip(k_ff[k] + K_fb[k] @ (X[k] - x_nom_k), -u_max, u_max)`
         (where nominal rollout starts from `U_nom = 0`, `X_nom[k+1] = A @ X_nom[k]`), and return `(U[0], X)`.
    """
    x0 = np.asarray(x0, dtype=np.float64)
    # TODO(student): Implement the 10-step Riccati backward pass + forward rollout (~30 lines).
    raise NotImplementedError("TODO(student): Implement ilqr_mpc_step in Lab 06 exercise.py")


def run_plate_balancing_push_experiment(
    push_force_N: float = 15.0,
    duration_s: float = 1.6,
) -> dict[str, np.ndarray]:
    """Task 6C Closed-Chain Physics Benchmark: 100 Hz MPC + 1 kHz Inverse Dynamics under a 15 N Push!

    Applies a 15 N lateral push directly to Arm A's forearm/wrist (`panda_a_link5`) during t in [0.3, 1.0] s.
    Verifies that Arm B compliantly flexes in sympathy while keeping tray tilt < 2 degrees!
    """
    model = mujoco.MjModel.from_xml_path(str(ASSETS_DIR / "dual_panda_bar.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    q_init = data.qpos[:14].copy()
    T_AO, T_BO, T_O0 = default_grasp_offsets(q_init)
    M_r0 = cdts_motors_cga(q_init)["M_r"]
    z_target = float(T_O0[2, 3])  # Hold initial lifted height while leaving (x, y, yaw) compliant!

    push_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "panda_a_link5")
    obj_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "held_object")

    dt_mpc = 0.01  # 100 Hz MPC
    decim = int(round(dt_mpc / model.opt.timestep))  # 10 substeps at 1 kHz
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

        # Apply external 15 N human push on Arm A during t in [0.30, 1.05] s
        f_push = push_force_N if (0.30 <= t <= 1.05) else 0.0

        for _ in range(decim):
            data.xfrc_applied[push_body, :3] = np.array([f_push, 0.0, 0.0])
            mujoco.mj_forward(model, data)
            E_sub = E_cur + J_cur @ (data.qpos[:14] - x_meas[:14])
            Edot_sub = J_cur @ data.qvel[:14]

            # 1 kHz Inverse Dynamics + critically damped CGA residual impedance (zero drag on compliant xy/yaw!):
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
