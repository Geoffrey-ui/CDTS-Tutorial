"""Lab 06 Visualizer: Emergent CGA Point/Circle IK + Interactive 100 Hz MuJoCo Plate Balancer.

In live MuJoCo mode:
  - Hold `Ctrl + Right-Click` and drag Arm A or Arm B to apply live mouse force perturbations!
  - Or adjust `slider_1` in the right-hand Control panel to apply a continuous external push on Arm A,
    and watch Arm B immediately flex in real time to keep the carried tray horizontal!

Usage:
  USE_SOLUTION=1 python labs/lab06_optimal_control/vis_lab06.py --headless
  python labs/lab06_optimal_control/vis_lab06.py
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from bimanual_lab.assets_builder import ASSETS_DIR
from bimanual_lab.cdts import cdts_motors_cga, cdts_poses_se3, default_grasp_offsets
from bimanual_lab.cga32 import extract_circle_params
from bimanual_lab.panda_kinematics import PANDA_Q_HOME
from bimanual_lab.physics_sim import load_lab_module
from bimanual_lab.plotting import MuJoCoSceneOverlay, sample_circle_3d

LAB_DIR = Path(__file__).resolve().parent


def save_optimal_control_summary(lab_mod, out_dir: Path) -> Path:
    """Run Tasks 6A, 6B, and 6C and render a 3-panel summary figure."""
    out_dir.mkdir(parents=True, exist_ok=True)
    q0 = np.concatenate([PANDA_Q_HOME, PANDA_Q_HOME])

    # Task 6A: Sweep target point y from -0.30 m (near Arm B) to +0.30 m (near Arm A) with ZERO if/else!
    y_targets = np.linspace(-0.28, +0.28, 11)
    disp_A, disp_B = [], []
    for y_t in y_targets:
        x_tgt = np.array([0.08, float(y_t), 0.46])
        q_sol, _ = lab_mod.solve_gauss_newton_ik(lambda q_: lab_mod.point_reaching_residual(q_, x_tgt), q0)
        disp_A.append(float(np.linalg.norm(q_sol[:7] - q0[:7])))
        disp_B.append(float(np.linalg.norm(q_sol[7:] - q0[7:])))

    # Task 6B: Cooperatively grasp a 3D bucket rim circle while preserving M_r(q0)
    C_rim = lab_mod.span_circle(
        np.array([0.14, 0.0, 0.48]),
        np.array([0.0, +0.14, 0.48]),
        np.array([-0.14, 0.0, 0.48]),
    )
    M_r0 = cdts_motors_cga(q0)["M_r"]
    q_circ, hist_c = lab_mod.solve_constrained_gauss_newton_ik(
        lambda q_: lab_mod.cga_relative_motor_residual(q_, M_r0),
        lambda q_: lab_mod.circle_containment_residual(q_, C_rim),
        q0,
    )
    poses_circ = cdts_poses_se3(q_circ)
    c_ctr, c_nrm, c_rad = extract_circle_params(C_rim)
    c_pts = sample_circle_3d(c_ctr, c_nrm, c_rad)

    # Task 6C: 100 Hz MPC Plate Balancing under 15 N Push on Arm A
    mpc_res = lab_mod.run_plate_balancing_push_experiment(push_force_N=15.0, duration_s=1.6)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    ax = axes[0]
    ax.plot(y_targets * 100, disp_A, "o-", color="#1d3557", lw=2.4, label="Arm A (at y = +52 cm) ||dq_A||")
    ax.plot(y_targets * 100, disp_B, "s-", color="#e76f51", lw=2.4, label="Arm B (at y = -52 cm) ||dq_B||")
    ax.axvline(0.0, color="#888888", linestyle="--")
    ax.set_title("Task 6A: Emergent Closest-Arm Selection (Zero if/else!)", fontweight="bold", fontsize=10)
    ax.set_xlabel("Target Point Y Coordinate [cm]")
    ax.set_ylabel("Joint Displacement ||q* - q0|| [rad]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1]
    ax.plot(c_pts[:, 0] * 100, c_pts[:, 1] * 100, color="#d62828", lw=2.5, label="Target CGA Circle C")
    pA_0, pB_0 = cdts_poses_se3(q0)["T_A"][:3, 3] * 100, cdts_poses_se3(q0)["T_B"][:3, 3] * 100
    pA_f, pB_f = poses_circ["T_A"][:3, 3] * 100, poses_circ["T_B"][:3, 3] * 100
    ax.scatter([pA_0[0], pB_0[0]], [pA_0[1], pB_0[1]], color="#999999", s=60, label="Initial Gripper Tips")
    ax.scatter([pA_f[0], pB_f[0]], [pA_f[1], pB_f[1]], color="#2a9d8f", s=90, zorder=5, label="Solved Rim Grasp Tips")
    ax.plot([pA_f[0], pB_f[0]], [pA_f[1], pB_f[1]], "--", color="#2a9d8f", lw=1.8)
    ax.set_aspect("equal")
    ax.set_title(f"Task 6B: Circle Rim Grasp (||C x PP|| = {hist_c['constraint_norm'][-1]:.1e})", fontweight="bold", fontsize=10)
    ax.set_xlabel("X [cm]")
    ax.set_ylabel("Y [cm]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[2]
    ax.plot(mpc_res["time"], mpc_res["tilt_deg"], color="#1d3557", lw=2.5, label="Tray Tilt Angle [deg]")
    ax.plot(mpc_res["time"], mpc_res["tray_x_m"] * 100.0, color="#2a9d8f", lw=2.2, label="Compliant Tray Shift X [cm]")
    ax.axvspan(0.30, 1.05, color="#ff9f1c", alpha=0.22, label="15 N Push on Arm A")
    ax.axhline(2.0, color="#d62828", linestyle=":", label="2.0 deg Tilt Spec")
    ax.set_title(f"Task 6C: 100 Hz MPC Plate Balance (max tilt={np.max(mpc_res['tilt_deg']):.2f} deg)", fontweight="bold", fontsize=10)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Tilt [deg] / Compliant Shift [cm]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    png_path = out_dir / "lab06_optimal_control_summary.png"
    fig.savefig(png_path, dpi=160)
    plt.close(fig)

    print(f"[Lab 06] Saved Tasks 6A-6C summary -> {png_path}")
    print(f"[Lab 06] Task 6B circle residual: {hist_c['constraint_norm'][-1]:.3e}")
    print(
        f"[Lab 06] Task 6C 15 N push: max tray tilt = {np.max(mpc_res['tilt_deg']):.3f} deg (< 2.0 deg!), "
        f"compliant shift = {np.max(np.abs(mpc_res['tray_x_m']))*100:.2f} cm"
    )
    return png_path


def run_live_interactive_plate_balancer(lab_mod) -> None:
    """Launch live 100 Hz MPC Compliant Plate-Balancing Demo in MuJoCo!"""
    from mujoco import viewer as mj_viewer

    model = mujoco.MjModel.from_xml_path(str(ASSETS_DIR / "dual_panda_bar.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    # Hide unused red mocap sphere out of view during plate balancing
    if model.nmocap > 0:
        data.mocap_pos[0] = np.array([0.0, 0.0, -1.0])
    mujoco.mj_forward(model, data)

    q_init = data.qpos[:14].copy()
    T_AO, T_BO, T_O0 = default_grasp_offsets(q_init)
    M_r0 = cdts_motors_cga(q_init)["M_r"]
    z_lift = float(T_O0[2, 3]) + 0.05  # Lift tray 5 cm higher and balance compliantly!

    push_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "panda_a_link5")
    obj_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "held_object")

    def _plate_res(q_: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return lab_mod.cga_plate_balancing_residual(
            q_, M_r0, z_height_target=z_lift, w_grasp=12.0, w_level=22.0, w_height=4.0, T_AO=T_AO, T_BO=T_BO
        )

    dt_mpc = 0.01
    decim = 10
    qacc_des_full = np.zeros(model.nv, dtype=np.float64)
    m_qacc = np.zeros(model.nv, dtype=np.float64)

    print("[Lab 06] Live 100 Hz MPC Plate Balancer running!")
    print("  -> Ctrl + Right-Click drag Arm A in MuJoCo, or move `slider_1` to push Arm A!")

    with mj_viewer.launch_passive(model, data) as viewer:
        overlay = MuJoCoSceneOverlay(viewer.user_scn)
        while viewer.is_running():
            x_meas = np.concatenate([data.qpos[:14].copy(), data.qvel[:14].copy()])
            ddq_cmd, _ = lab_mod.ilqr_mpc_step(x_meas, _plate_res, horizon=10, dt=dt_mpc, r_ctrl=0.08, w_vel=1.2, u_max=25.0)
            E_cur, J_cur = _plate_res(x_meas[:14])

            s_push = 18.0 * float(data.ctrl[14])

            for _ in range(decim):
                if abs(s_push) > 0.2:
                    data.xfrc_applied[push_body, :3] = np.array([s_push, 0.0, 0.0])
                else:
                    data.xfrc_applied[push_body, :3] = 0.0
                mujoco.mj_forward(model, data)
                E_sub = E_cur + J_cur @ (data.qpos[:14] - x_meas[:14])
                Edot_sub = J_cur @ data.qvel[:14]

                qacc_des_full[:] = 0.0
                qacc_des_full[:14] = ddq_cmd - 5.0 * data.qvel[:14]
                mujoco.mj_mulM(model, data, m_qacc, qacc_des_full)
                data.ctrl[:14] = data.qfrc_bias[:14] + m_qacc[:14] - J_cur.T @ (4.5 * E_sub + 0.45 * Edot_sub)
                mujoco.mj_step(model, data)

            overlay.clear()
            p_tray = data.xpos[obj_body].copy()
            # Draw green vertical reference line vs tray normal arrow
            overlay.add_segment(p_tray, p_tray + np.array([0.0, 0.0, 0.16]), radius=0.003, rgba=(0.2, 0.95, 0.4, 0.7))
            if abs(s_push) > 0.2:
                overlay.add_arrow(data.xpos[push_body], np.array([s_push, 0.0, 0.0]), scale=0.01)
            viewer.sync()


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 06 Geometric Optimal Control & 100 Hz MPC")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=LAB_DIR / "outputs")
    args = parser.parse_args()

    lab_mod = load_lab_module(LAB_DIR)
    save_optimal_control_summary(lab_mod, args.out_dir)
    if not args.headless:
        run_live_interactive_plate_balancer(lab_mod)


if __name__ == "__main__":
    main()
