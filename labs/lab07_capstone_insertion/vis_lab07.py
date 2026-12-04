"""Lab 07 Visualizer: 48-Wedge Sub-Millimeter Peg-in-Hole Insertion & Calibration-Jam Diagnostics.

Runs and visualizes:
  1. Polygon sagitta error vs wedge count N (why N=48 is needed for 0.5 mm clearance)
  2. Spin-invariant hole error vs `SE(3) log` lateral error inflation (+57% at phi_z = pi!)
  3. Experiment 1 (0.0 mm offset, 0.5 mm clearance -> 100% smooth full-depth insertion!)
  4. Experiment 2 (2.8 mm offset, 1.5 deg tilt -> hits rim beside chamfer, jams at > 40 N,
     exposing the exact tactile wrench signal used by Residual PPO in `CTS_PPO_design_v2.md`!)

Usage:
  USE_SOLUTION=1 python labs/lab07_capstone_insertion/vis_lab07.py --headless
  python labs/lab07_capstone_insertion/vis_lab07.py --experiment miscalibrated
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from bimanual_lab.assets_builder import build_dual_panda_peg_hole_xml
from bimanual_lab.cdts import (
    cdts_poses_se3,
    default_grasp_offsets,
    prioritized_cdts_velocity,
    scale_joint_velocity_uniform,
)
from bimanual_lab.panda_kinematics import PANDA_KD, PANDA_KP, PANDA_Q_MID
from bimanual_lab.physics_sim import (
    estimate_external_contact_wrench_tared,
    load_lab_module,
    step_1khz_interpolated_ff_impedance,
)
from bimanual_lab.plotting import MuJoCoSceneOverlay
from bimanual_lab.se3 import pose_inv, rot_to_quat, se3_log, so3_exp

LAB_DIR = Path(__file__).resolve().parent


def save_capstone_diagnostic_dashboard(lab_mod, out_dir: Path) -> Path:
    """Run all Lab 07 benchmarks and save a 4-panel Capstone Bridge diagnostic plot."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sagitta curve
    n_list = np.array([6, 8, 12, 16, 24, 32, 48, 64])
    sag_mm = np.array([lab_mod.polygon_sagitta(0.0205, int(n)) * 1000.0 for n in n_list])

    # 2. Spin invariance curve
    spin_data = lab_mod.compare_spin_invariance_curve(lateral_offset_m=0.005)

    # 3. Experiment 1 (Perfect Calibration) vs Experiment 2 (Realistic 3.0 mm, 1.5 deg Calibration Error)
    exp1 = lab_mod.run_bimanual_insertion_episode(hole_offset_xy_m=(0.0, 0.0), hole_tilt_deg=0.0, radial_clearance_m=0.0005)
    exp2 = lab_mod.run_bimanual_insertion_episode(hole_offset_xy_m=(0.0030, 0.0), hole_tilt_deg=1.5, radial_clearance_m=0.0005)

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(n_list, sag_mm, "o-", color="#1d3557", lw=2.3, label="Chord Sagitta R(1 - cos(pi/N))")
    ax.axhline(0.50, color="#d62828", linestyle="--", lw=1.8, label="0.50 mm Radial Clearance")
    ax.axvline(48, color="#2a9d8f", linestyle=":", lw=2.0, label=f"N=48 (s={lab_mod.polygon_sagitta(0.0205, 48)*1000:.3f} mm)")
    ax.set_yscale("log")
    ax.set_title("(a) Sub-Millimeter Hole Modeling: Polygon Sagitta vs N", fontweight="bold")
    ax.set_xlabel("Number of Convex Box Wedges N")
    ax.set_ylabel("Sagitta Error [mm] (log)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[0, 1]
    ax.plot(np.degrees(spin_data["phi_rad"]), spin_data["se3_log_xy_mm"], color="#d62828", lw=2.4, label="Coupled SE(3) log (+57% inflation!)")
    ax.plot(np.degrees(spin_data["phi_rad"]), spin_data["spin_inv_xy_mm"], color="#2a9d8f", lw=2.6, label="Spin-Invariant SO(3)xR^3 Error (Flat!)")
    ax.set_title("(b) 5 mm Lateral Error Under Peg Spin phi_z in [-180, +180] deg", fontweight="bold")
    ax.set_xlabel("Peg Spin Angle phi_z [deg]")
    ax.set_ylabel("Reported Lateral Error [mm]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    ax.plot(exp1["time"], (exp1["z_tip_m"] - 0.350) * 1000.0, color="#2a9d8f", lw=2.6, label=f"Exp 1: Calibrated (depth={exp1['diagnostics']['insertion_depth_mm']:.1f} mm)")
    ax.plot(exp2["time"], (exp2["z_tip_m"] - 0.350) * 1000.0, color="#d62828", lw=2.6, label=f"Exp 2: 3.0mm/1.5deg Offset (STALLS at rim!)")
    ax.axhline(0.0, color="#555555", linestyle="--", label="Hole Top Rim (z = 350 mm)")
    ax.set_title("(c) Peg Tip Height Relative to Hole Rim (0.5 mm Clearance)", fontweight="bold")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("z_tip - z_rim [mm] (negative = inside bore)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    f1 = np.linalg.norm(exp1["tared_wrench"][:, :3], axis=1)
    f2 = np.linalg.norm(exp2["tared_wrench"][:, :3], axis=1)
    ax.plot(exp1["time"], f1, color="#2a9d8f", lw=2.3, label=f"Exp 1 Contact Force (peak={exp1['diagnostics']['peak_force_N']:.1f} N)")
    ax.plot(exp2["time"], f2, color="#d62828", lw=2.5, label=f"Exp 2 Jam Contact Force (peak={exp2['diagnostics']['peak_force_N']:.1f} N)")
    s_dir = exp2["diagnostics"]["search_dir_xy"]
    ax.set_title(
        f"(d) Tared Wrench ||F_ext|| (Search Hint: [{s_dir[0]:+.2f}, {s_dir[1]:+.2f}])",
        fontweight="bold",
        fontsize=10.5,
    )
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("||F_ext_hat|| [N]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    png_path = out_dir / "lab07_capstone_diagnostics.png"
    fig.savefig(png_path, dpi=160)
    plt.close(fig)

    print(f"[Lab 07] Saved Capstone Bridge 4-panel dashboard -> {png_path}")
    print(f"[Lab 07] Exp 1 (0.0 mm offset, 0.5 mm clearance): depth = {exp1['diagnostics']['insertion_depth_mm']:.1f} mm, jammed = {exp1['diagnostics']['jammed']}")
    print(
        f"[Lab 07] Exp 2 (3.0 mm offset, 1.5 deg tilt):     depth = {exp2['diagnostics']['insertion_depth_mm']:.2f} mm, "
        f"peak force = {exp2['diagnostics']['peak_force_N']:.1f} N, jammed = {exp2['diagnostics']['jammed']}, "
        f"tactile search_dir_xy = {np.round(s_dir, 3)}"
    )
    return png_path


def run_live_insertion_viewer(lab_mod, miscalibrated: bool = False) -> None:
    """Launch live MuJoCo viewer showing either smooth 0.5 mm insertion or rim jam + wrench arrow!"""
    from mujoco import viewer as mj_viewer

    xml_str = build_dual_panda_peg_hole_xml(radial_clearance=0.0005, n_wedges=48)
    model = mujoco.MjModel.from_xml_string(xml_str)
    hole_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hole_fixture")
    if miscalibrated:
        model.body_pos[hole_bid, 0] = 0.0030
        model.body_quat[hole_bid] = rot_to_quat(so3_exp(np.array([0.0, np.radians(1.5), 0.0])))

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    peg_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "peg_object")
    q_des = data.qpos[:14].copy()
    T_O_init = np.eye(4, dtype=np.float64)
    T_O_init[:3, :3] = data.xmat[peg_bid].reshape(3, 3)
    T_O_init[:3, 3] = data.xpos[peg_bid].copy()
    T_AO, T_BO, _ = default_grasp_offsets(q_des, T_WO_init=T_O_init)
    T_r0 = cdts_poses_se3(q_des, T_AO, T_BO)["T_r"]

    T_goal = T_O_init.copy()
    T_goal[2, 3] = 0.292
    q_mid14 = np.concatenate([PANDA_Q_MID, PANDA_Q_MID])
    decim = 20
    dt_ctrl = decim * float(model.opt.timestep)

    with mj_viewer.launch_passive(model, data) as viewer:
        overlay = MuJoCoSceneOverlay(viewer.user_scn)
        k = 0
        while viewer.is_running():
            t = (k * dt_ctrl) % 3.2
            if t < dt_ctrl and k > 0:
                mujoco.mj_resetDataKeyframe(model, data, 0)
                mujoco.mj_forward(model, data)
                q_des = data.qpos[:14].copy()

            T_ref, nu_ref_b = lab_mod.evaluate_min_jerk_screw(T_O_init, T_goal, t, 1.45)
            q_meas = data.qpos[:14].copy()
            q_des = np.clip(q_des, q_meas - 0.014, q_meas + 0.014)

            poses = cdts_poses_se3(q_meas, T_AO, T_BO)
            e_r = se3_log(pose_inv(T_r0) @ poses["T_r"])
            e_align = lab_mod.compute_spin_invariant_hole_error(T_ref, poses["T_O"])
            R_ref_O = pose_inv(poses["T_O"])[:3, :3] @ T_ref[:3, :3]
            e_body = np.concatenate([R_ref_O @ (-e_align[:3]), R_ref_O @ (-e_align[3:6])])

            q_dot_raw, _ = prioritized_cdts_velocity(
                q_meas, -14.0 * e_r, nu_ref_b + 6.5 * e_body, -0.3 * (q_meas - q_mid14), T_AO=T_AO, T_BO=T_BO
            )
            q_dot_cmd, _ = scale_joint_velocity_uniform(q_dot_raw)
            q_des = step_1khz_interpolated_ff_impedance(
                model, data, q_des, q_dot_cmd, decimation=decim, kp=np.concatenate([PANDA_KP, PANDA_KP]), kd=np.concatenate([PANDA_KD, PANDA_KD])
            )
            mujoco.mj_forward(model, data)

            F_ext = estimate_external_contact_wrench_tared(model, data, obj_body_name="peg_object")
            overlay.clear()
            overlay.add_triad(T_ref, scale=0.065)
            if np.linalg.norm(F_ext[:3]) > 2.0:
                overlay.add_arrow(data.xpos[peg_bid], F_ext[:3], scale=0.003, rgba=(1.0, 0.2, 0.2, 0.95))
            viewer.sync()
            time.sleep(dt_ctrl * 0.8)
            k += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 07 Tight-Clearance Bimanual Peg-in-Hole Capstone")
    parser.add_argument("--experiment", choices=["calibrated", "miscalibrated"], default="miscalibrated")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=LAB_DIR / "outputs")
    args = parser.parse_args()

    lab_mod = load_lab_module(LAB_DIR)
    save_capstone_diagnostic_dashboard(lab_mod, args.out_dir)
    if not args.headless:
        run_live_insertion_viewer(lab_mod, miscalibrated=(args.experiment == "miscalibrated"))


if __name__ == "__main__":
    main()
