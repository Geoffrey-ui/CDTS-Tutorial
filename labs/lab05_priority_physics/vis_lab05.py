"""Lab 05 Visualizer: Real-Time Closed-Chain MuJoCo Tracking + 4-Panel Telemetry Dashboard.

Compares 25 Hz Zero-Order Hold PD (leaking > 25 N internal weld squeezing force!) against
1 kHz Interpolated Ramp + Velocity Feed-Forward Impedance (< 2 N internal force!), plus
visualizes elementwise `np.clip` grasp tearing vs uniform scalar scaling `s_vel`.

Usage:
  USE_SOLUTION=1 python labs/lab05_priority_physics/vis_lab05.py --headless
  python labs/lab05_priority_physics/vis_lab05.py
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from bimanual_lab.assets_builder import ASSETS_DIR
from bimanual_lab.cdts import cdts_poses_se3, default_grasp_offsets, relative_jacobian_Jr
from bimanual_lab.panda_kinematics import PANDA_KD, PANDA_KP, PANDA_Q_HOME, PANDA_Q_MID
from bimanual_lab.physics_sim import extract_weld_wrenches, load_lab_module
from bimanual_lab.plotting import MuJoCoSceneOverlay
from bimanual_lab.se3 import pose_inv, se3_log

LAB_DIR = Path(__file__).resolve().parent


def save_telemetry_dashboard(lab_mod, out_dir: Path) -> Path:
    """Run closed-chain physics comparison & save 4-panel Matplotlib telemetry dashboard."""
    out_dir.mkdir(parents=True, exist_ok=True)
    res = lab_mod.run_closed_chain_figure8_comparison(n_outer_steps=75, decimation=40)
    zoh, ff = res["zoh"], res["ff_1khz"]

    # Also quantify elementwise clipping vs uniform scaling under aggressive object command:
    q0 = np.concatenate([PANDA_Q_HOME, PANDA_Q_HOME])
    T_AO, T_BO, _ = default_grasp_offsets(q0)
    q_dot_fast, _ = lab_mod.prioritized_dls_solver(
        q0, np.zeros(6), np.array([1.8, 0.0, 1.5, 0.0, 0.0, 0.0]), None, T_AO, T_BO
    )
    J_r0 = relative_jacobian_Jr(q0)
    q_clip = lab_mod.clip_joint_velocity_elementwise(q_dot_fast)
    q_unif, s_v = lab_mod.scale_velocity_uniform(q_dot_fast)
    tear_clip = float(np.linalg.norm(J_r0 @ q_clip))
    tear_unif = float(np.linalg.norm(J_r0 @ q_unif))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(zoh["time"], zoh["internal_force_N"], color="#d62828", lw=2.3, label=f"25 Hz ZOH PD (max={np.max(zoh['internal_force_N']):.1f} N)")
    ax.plot(ff["time"], ff["internal_force_N"], color="#2a9d8f", lw=2.5, label=f"1 kHz Ramp + FF (max={np.max(ff['internal_force_N']):.2f} N)")
    ax.set_title("Closed-Chain Internal Weld Squeezing Force ||W_internal|| [N]", fontweight="bold")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Internal Force [N]")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(zoh["time"], zoh["grasp_err_m"] * 1000.0, color="#d62828", lw=2.2, label="25 Hz ZOH PD")
    ax.plot(ff["time"], ff["grasp_err_m"] * 1000.0, color="#2a9d8f", lw=2.4, label="1 kHz Ramp + FF")
    ax.set_title("Relative Grasp Error ||e_r|| [mm]", fontweight="bold")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("||e_r|| [mm]")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1, 0]
    ax.plot(ff["time"], ff["sigma_min"], color="#1d3557", lw=2.3, label="min(sigma_min(Jr), sigma_min(Jo Nr))")
    ax.plot(ff["time"], ff["s_vel"], color="#ff9f1c", lw=2.0, linestyle="--", label="Uniform Velocity Scale s_vel")
    ax.set_title("Manipulability sigma_min & Velocity Scale Factor s_vel", fontweight="bold")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Dimensionless")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    bars = ax.bar(
        ["Elementwise np.clip\n(Rotates out of null(Jr)!)", f"Uniform Scaling s_vel={s_v:.2f}\n(Stays inside null(Jr)!)"],
        [tear_clip, max(tear_unif, 1e-15)],
        color=["#d62828", "#2a9d8f"],
        width=0.48,
    )
    ax.set_yscale("log")
    ax.set_ylim(1e-16, 40.0)
    ax.set_title("Velocity Saturation Trap: Grasp Tear Rate ||J_r q_dot||", fontweight="bold")
    ax.set_ylabel("||J_r q_dot|| (log scale)")
    ax.grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars, [tear_clip, tear_unif]):
        ax.text(bar.get_x() + bar.get_width() / 2, max(val, 1e-15) * 2.2, f"{val:.2e}", ha="center", fontweight="bold")

    png_path = out_dir / "lab05_telemetry_dashboard.png"
    fig.savefig(png_path, dpi=160)
    plt.close(fig)

    print(f"[Lab 05] Saved 4-panel closed-chain telemetry dashboard -> {png_path}")
    print(
        f"[Lab 05] Peak internal weld force: 25 Hz ZOH = {np.max(zoh['internal_force_N']):.2f} N vs "
        f"1 kHz FF = {np.max(ff['internal_force_N']):.2f} N"
    )
    print(f"[Lab 05] Saturation grasp tear ||J_r q_dot||: np.clip = {tear_clip:.3e} vs uniform = {tear_unif:.3e}")
    return png_path


def run_live_mujoco_figure8(lab_mod) -> None:
    """Launch live 1 kHz closed-chain MuJoCo figure-8 tracking with force/trajectory overlays."""
    from mujoco import viewer as mj_viewer

    model = mujoco.MjModel.from_xml_path(str(ASSETS_DIR / "dual_panda_bar.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    kp14 = np.concatenate([PANDA_KP, PANDA_KP])
    kd14 = np.concatenate([PANDA_KD, PANDA_KD])
    q_mid14 = np.concatenate([PANDA_Q_MID, PANDA_Q_MID])

    q_des = data.qpos[:14].copy()
    T_AO, T_BO, T_O0 = default_grasp_offsets(q_des)
    T_r0 = cdts_poses_se3(q_des, T_AO, T_BO)["T_r"]
    decimation = 20
    dt_sub = float(model.opt.timestep)
    dt_ctrl = decimation * dt_sub
    omega = 2.0 * np.pi * 0.45

    with mj_viewer.launch_passive(model, data) as viewer:
        overlay = MuJoCoSceneOverlay(viewer.user_scn)
        step_idx = 0
        while viewer.is_running():
            t = step_idx * dt_ctrl
            poses = cdts_poses_se3(q_des, T_AO, T_BO)
            T_des = T_O0.copy()
            T_des[0, 3] += 0.08 * np.sin(omega * t)
            T_des[2, 3] += 0.06 * np.sin(2.0 * omega * t)
            v_ff = np.array([0.08 * omega * np.cos(omega * t), 0.0, 0.12 * omega * np.cos(2.0 * omega * t), 0.0, 0.0, 0.0])

            e_r = se3_log(pose_inv(T_r0) @ poses["T_r"])
            e_o = se3_log(pose_inv(poses["T_O"]) @ T_des)
            q_dot_raw, _ = lab_mod.prioritized_dls_solver(
                q_des, -12.0 * e_r, v_ff + 6.0 * e_o, -0.4 * (q_des - q_mid14), T_AO, T_BO
            )
            q_dot_cmd, _ = lab_mod.scale_velocity_uniform(q_dot_raw)

            for _ in range(decimation):
                q_des = q_des + dt_sub * q_dot_cmd
                mujoco.mj_forward(model, data)
                data.ctrl[:14] = lab_mod.compute_1khz_ff_substep_torques(
                    q_des, data.qpos[:14], data.qvel[:14], q_dot_cmd, data.qfrc_bias[:14], kp14, kd14
                )
                mujoco.mj_step(model, data)

            w_info = extract_weld_wrenches(model, data, obj_body_name="held_object")
            overlay.clear()
            overlay.add_triad(T_des, scale=0.09)
            overlay.add_sphere(T_des[:3, 3], radius=0.012, rgba=(0.2, 0.95, 0.4, 0.8))
            overlay.add_arrow(data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "held_object")], w_info["W_internal"][:3], scale=0.02)
            viewer.sync()
            time.sleep(dt_ctrl * 0.8)
            step_idx += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 05 Priority Control & Closed-Chain Physics")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=LAB_DIR / "outputs")
    args = parser.parse_args()

    lab_mod = load_lab_module(LAB_DIR)
    save_telemetry_dashboard(lab_mod, args.out_dir)
    if not args.headless:
        run_live_mujoco_figure8(lab_mod)


if __name__ == "__main__":
    main()
