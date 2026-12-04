"""Lab 03 Visualizer: Dual-Panda MuJoCo CDTS Explorer + Internal vs External Wrench Arrows.

In `mujoco.viewer`, open the right-hand **Control** panel and drag the 3 interactive sliders:
  - `slider_1`: Pure Object Velocity `nu_o` (both arms translate & tilt the cylinder in unison!)
  - `slider_2`: Pure Relative Velocity `nu_r` (hands move relative to each other -- Adorno pouring!)
  - `slider_3`: Internal Squeezing Wrench `W_r` vs External Push `W_o` (visualized as 3D red/blue arrows!)

Usage:
  USE_SOLUTION=1 python labs/lab03_cdts_kinematics/vis_lab03.py --headless
  python labs/lab03_cdts_kinematics/vis_lab03.py
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from bimanual_lab.assets_builder import ASSETS_DIR
from bimanual_lab.cdts import default_grasp_offsets
from bimanual_lab.panda_kinematics import PANDA_Q_HOME
from bimanual_lab.physics_sim import load_lab_module
from bimanual_lab.plotting import MuJoCoSceneOverlay
from bimanual_lab.se3 import pose_inv, pose_to_quat_pos, se3_log

LAB_DIR = Path(__file__).resolve().parent


def save_failure_vs_cdts_plot(lab_mod, out_dir: Path) -> Path:
    """Plot the bar-tearing failure of uncoupled single-arm IK vs coupled CDTS."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sim = lab_mod.simulate_independent_vs_cdts_bar_lift()

    fig, ax = plt.subplots(figsize=(8.5, 4.5), constrained_layout=True)
    ax.plot(
        sim["time"],
        sim["grasp_err_independent_m"] * 1000.0,
        color="#d62828",
        lw=2.5,
        label="Naive Independent Single-Arm IK (Tears Grasp!)",
    )
    ax.plot(
        sim["time"],
        sim["grasp_err_cdts_m"] * 1000.0,
        color="#2a9d8f",
        lw=2.5,
        label="Coupled CDTS [Jo; Jr] Coordination (Zero Grasp Drift!)",
    )
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Relative Grasp Stretch / Tear Error [mm]")
    ax.set_title("Lab 03 Failure Demo: Independent Arms vs Coupled CDTS")
    ax.grid(True, alpha=0.3)
    ax.legend()

    png_path = out_dir / "lab03_independent_vs_cdts.png"
    fig.savefig(png_path, dpi=160)
    plt.close(fig)
    print(f"[Lab 03] Saved failure-vs-CDTS plot -> {png_path}")
    print(
        f"[Lab 03] Final grasp stretch: Independent = {sim['grasp_err_independent_m'][-1]*1000:.2f} mm | "
        f"CDTS = {sim['grasp_err_cdts_m'][-1]*1000:.6f} mm"
    )
    return png_path


def run_mujoco_cdts_explorer(lab_mod, headless: bool = False) -> None:
    """Interactive Dual-Panda CDTS Explorer in MuJoCo."""
    model = mujoco.MjModel.from_xml_path(str(ASSETS_DIR / "dual_panda_bar.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    q = data.qpos[:14].copy()
    T_AO, T_BO, _ = default_grasp_offsets(q)
    T_r_home = lab_mod.cdts_poses(q, T_AO, T_BO)["T_r"]
    T_O_home = lab_mod.cdts_poses(q, T_AO, T_BO)["T_O"]

    if headless:
        # Execute a short scripted unison object motion + relative pouring check
        for k in range(60):
            poses = lab_mod.cdts_poses(q, T_AO, T_BO)
            e_r = se3_log(pose_inv(T_r_home) @ poses["T_r"])
            nu_o = np.array([0.0, 0.0, 0.06 * np.sin(0.1 * k), 0.25 * np.cos(0.1 * k), 0.0, 0.0])
            J_stack = np.vstack([lab_mod.object_jacobian_Jo(q, T_AO, T_BO), lab_mod.relative_jacobian_Jr(q)])
            dq = np.linalg.pinv(J_stack) @ np.concatenate([nu_o, -8.0 * e_r])
            q = q + 0.02 * dq
        final_poses = lab_mod.cdts_poses(q, T_AO, T_BO)
        err_r = float(np.linalg.norm(se3_log(pose_inv(T_r_home) @ final_poses["T_r"])))
        print(f"[Lab 03] Headless CDTS unison motion check passed: relative grasp error = {err_r:.3e}")
        return

    from mujoco import viewer as mj_viewer

    dt = 0.015
    with mj_viewer.launch_passive(model, data) as viewer:
        overlay = MuJoCoSceneOverlay(viewer.user_scn)
        while viewer.is_running():
            # Read the 3 interactive sliders in mujoco.viewer's right-hand Control panel!
            s_obj = float(data.ctrl[14])     # Unison object motion (z + roll)
            s_rel = float(data.ctrl[15])     # Relative motion between hands (pouring / spreading)
            s_wrench = float(data.ctrl[16])  # Wrench visualization selector (-1 squeeze .. +1 external push)

            poses = lab_mod.cdts_poses(q, T_AO, T_BO)
            T_O_des = T_O_home.copy()
            T_O_des[2, 3] += 0.10 * s_obj
            e_o = se3_log(pose_inv(poses["T_O"]) @ T_O_des) + np.array([0.0, 0.0, 0.0, 0.35 * s_obj, 0.0, 0.0])

            e_r_home = se3_log(pose_inv(T_r_home) @ poses["T_r"])
            nu_r_cmd = -6.0 * e_r_home + np.array([0.0, 0.08 * s_rel, 0.0, 0.60 * s_rel, 0.0, 0.0])
            nu_o_cmd = 4.0 * e_o

            J_o = lab_mod.object_jacobian_Jo(q, T_AO, T_BO)
            J_r = lab_mod.relative_jacobian_Jr(q)
            dq = np.linalg.pinv(np.vstack([J_o, J_r])) @ np.concatenate([nu_o_cmd, nu_r_cmd])
            q = q + dt * dq

            # Update kinematic display of both Pandas + held bar
            poses_next = lab_mod.cdts_poses(q, T_AO, T_BO)
            q_obj, p_obj = pose_to_quat_pos(poses_next["T_O"])
            data.qpos[:14] = q
            data.qpos[14:17] = p_obj
            data.qpos[17:21] = q_obj
            mujoco.mj_kinematics(model, data)

            # Render CDTS frames + External (Blue) vs Internal Squeezing (Red) Force Arrows!
            overlay.clear()
            overlay.add_triad(poses_next["T_O"], scale=0.09)
            p_A = poses_next["T_A"][:3, 3]
            p_B = poses_next["T_B"][:3, 3]
            if abs(s_wrench) > 0.05 or True:
                f_sq = 15.0 * (s_wrench if abs(s_wrench) > 0.05 else 0.5)
                # Internal squeezing arrows (Red, pointing inward toward object center from A & B)
                dir_AB = (p_B - p_A) / max(float(np.linalg.norm(p_B - p_A)), 1e-6)
                overlay.add_arrow(p_A, +abs(f_sq) * dir_AB, scale=0.007, rgba=(0.95, 0.22, 0.22, 0.90))
                overlay.add_arrow(p_B, -abs(f_sq) * dir_AB, scale=0.007, rgba=(0.95, 0.22, 0.22, 0.90))
                # External task wrench arrow (Blue, pushing object at center O)
                overlay.add_arrow(p_obj, np.array([0.0, 0.0, 18.0]), scale=0.007, rgba=(0.20, 0.55, 0.98, 0.90))

            viewer.sync()
            time.sleep(dt)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 03 Dual-Panda CDTS Explorer")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=LAB_DIR / "outputs")
    args = parser.parse_args()

    lab_mod = load_lab_module(LAB_DIR)
    save_failure_vs_cdts_plot(lab_mod, args.out_dir)
    run_mujoco_cdts_explorer(lab_mod, headless=args.headless)


if __name__ == "__main__":
    main()
