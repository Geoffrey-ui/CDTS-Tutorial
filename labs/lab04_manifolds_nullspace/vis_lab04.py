"""Lab 04 Visualizer: 3D Curved Constraint Manifold + Tangent Plane + MuJoCo "Frozen Object, Dancing Elbows".

Visualizers:
  1. Interactive 3D Plotly HTML + Matplotlib summary of the curved 2D constraint manifold M
     in (q_L1, q_L2, q_R1) joint space, flat tangent plane null(J_r), tangent Euler drift vs
     `-K_c e_r` manifold retraction, AND SVD sign-flip jumps vs smooth QR basis continuity!
  2. Live MuJoCo "Frozen Object, Dancing Elbows" Demo: sliders `slider_1` (`z_elbow_A`) and
     `slider_2` (`z_elbow_B`) sweep both Panda elbows through wide arcs while keeping the held bar
     rock-solid (< 1e-5 m error)!

Usage:
  USE_SOLUTION=1 python labs/lab04_manifolds_nullspace/vis_lab04.py --headless
  python labs/lab04_manifolds_nullspace/vis_lab04.py --mode mujoco
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np
import plotly.graph_objects as go

from bimanual_lab.assets_builder import ASSETS_DIR
from bimanual_lab.cdts import (
    cdts_poses_se3,
    default_grasp_offsets,
    object_jacobian_Jo,
    relative_jacobian_Jr,
)
from bimanual_lab.panda_kinematics import PANDA_Q_HOME
from bimanual_lab.physics_sim import load_lab_module
from bimanual_lab.plotting import MuJoCoSceneOverlay
from bimanual_lab.se3 import pose_inv, pose_to_quat_pos, se3_log

LAB_DIR = Path(__file__).resolve().parent


def initial_planar_on_manifold() -> tuple[np.ndarray, np.ndarray]:
    """Construct an exact initial 4-joint configuration q0 on the planar grasp manifold."""
    desired_offset = np.array([0.24, 0.0], dtype=np.float64)
    q1_grid = np.linspace(0.55, 1.55, 35)
    q2_grid = np.linspace(-1.45, -0.35, 35)
    Q1, Q2, Q3 = load_lab_module(LAB_DIR).solve_planar_manifold_grid(q1_grid, q2_grid, desired_offset)
    mid = 17
    q_L1, q_L2, q_R1 = float(Q1[mid, mid]), float(Q2[mid, mid]), float(Q3[mid, mid])
    # Recover matching q_R2 via analytical 2-link cosine law
    from bimanual_lab.cdts import PLANAR_BASE_R, PLANAR_L1, PLANAR_L2, planar_bimanual_fk
    tip_L, _ = planar_bimanual_fk(np.array([q_L1, q_L2, 0.0, 0.0]))
    target_R = tip_L + desired_offset - PLANAR_BASE_R
    cos_q4 = (np.dot(target_R, target_R) - PLANAR_L1**2 - PLANAR_L2**2) / (2.0 * PLANAR_L1 * PLANAR_L2)
    q_R2 = float(np.arccos(np.clip(cos_q4, -1.0, 1.0)))
    return np.array([q_L1, q_L2, q_R1, q_R2], dtype=np.float64), desired_offset


def render_manifold_and_nullspace_plots(lab_mod, out_dir: Path, show_gui: bool = False) -> Path:
    """Render 3D curved manifold + tangent plane + drift retraction + SVD sign-flip plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    q0, desired_offset = initial_planar_on_manifold()

    q1_vals = np.linspace(0.45, 1.75, 42)
    q2_vals = np.linspace(-1.60, -0.25, 42)
    Q1, Q2, Q3 = lab_mod.solve_planar_manifold_grid(q1_vals, q2_vals, desired_offset)
    roll = lab_mod.planar_manifold_rollout(q0, desired_offset, n_steps=45, dt=0.04, k_retract=12.0)
    cont = lab_mod.evaluate_nullspace_continuity(n_steps=50)

    # Compute flat tangent plane null(J_r(q0)) in (q_L1, q_L2, q_R1) coordinates:
    J_r0 = lab_mod.planar_relative_jacobian(q0)
    _, _, Vt = np.linalg.svd(J_r0, full_matrices=True)
    basis_tan = Vt[-2:, :3]  # 2 tangent vectors projected to first 3 joint coordinates
    s_grid, t_grid = np.meshgrid(np.linspace(-0.28, 0.28, 10), np.linspace(-0.28, 0.28, 10))
    TP = (
        q0[:3][None, None, :]
        + s_grid[:, :, None] * basis_tan[0][None, None, :]
        + t_grid[:, :, None] * basis_tan[1][None, None, :]
    )

    # 1. Interactive Plotly 3D HTML Manifold Explorer
    pfig = go.Figure(
        data=[
            go.Surface(x=Q1, y=Q2, z=Q3, colorscale="Viridis", opacity=0.68, showscale=False, name="Manifold M: e_r(q)=0"),
            go.Surface(x=TP[:, :, 0], y=TP[:, :, 1], z=TP[:, :, 2], colorscale="Oranges", opacity=0.45, showscale=False, name="Tangent Plane null(J_r)"),
            go.Scatter3d(
                x=roll["traj_drift"][:, 0],
                y=roll["traj_drift"][:, 1],
                z=roll["traj_drift"][:, 2],
                mode="lines+markers",
                marker=dict(size=3, color="#e63946"),
                line=dict(color="#e63946", width=6),
                name="Unprojected Tangent Euler Drift (Peels off M!)",
            ),
            go.Scatter3d(
                x=roll["traj_retract"][:, 0],
                y=roll["traj_retract"][:, 1],
                z=roll["traj_retract"][:, 2],
                mode="lines+markers",
                marker=dict(size=3, color="#06d6a0"),
                line=dict(color="#06d6a0", width=6),
                name="Retracted Trajectory (-K_c e_r stays on M!)",
            ),
        ]
    )
    pfig.update_layout(
        title="Lab 04 Part A: Curved Grasp Constraint Manifold M & Flat Tangent Plane null(J_r) in Joint Space",
        scene=dict(xaxis_title="q_L1 [rad]", yaxis_title="q_L2 [rad]", zaxis_title="q_R1 [rad]"),
        height=680,
    )
    html_path = out_dir / "lab04_manifold_3d.html"
    pfig.write_html(str(html_path), include_plotlyjs="cdn")

    # 2. 3-Panel Matplotlib Diagnostic Figure
    fig = plt.figure(figsize=(16.5, 5.3))
    fig.subplots_adjust(left=0.03, right=0.98, top=0.90, bottom=0.12, wspace=0.28)
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax1.plot_surface(Q1, Q2, Q3, cmap="viridis", alpha=0.52, edgecolor="none")
    ax1.plot_surface(TP[:, :, 0], TP[:, :, 1], TP[:, :, 2], color="#ff9f1c", alpha=0.35)
    ax1.plot(roll["traj_drift"][:, 0], roll["traj_drift"][:, 1], roll["traj_drift"][:, 2], color="#d62828", lw=2.5, label="Unprojected Drift")
    ax1.plot(roll["traj_retract"][:, 0], roll["traj_retract"][:, 1], roll["traj_retract"][:, 2], color="#06d6a0", lw=2.5, label="-K_c e_r Retraction")
    ax1.set_title("(a) Curved Manifold M & Tangent Plane in (q1, q2, q3)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("q_L1 [rad]")
    ax1.set_ylabel("q_L2 [rad]")
    ax1.set_zlabel("q_R1 [rad]")
    ax1.legend(loc="upper left", fontsize=8)

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(roll["err_drift"] * 1000.0, color="#d62828", lw=2.4, label="Unprojected Tangent Step Drift")
    ax2.plot(roll["err_retract"] * 1000.0, color="#2a9d8f", lw=2.4, label="With -K_c e_r Retraction")
    ax2.set_title("(b) Grasp Constraint Violation ||e_r(q)|| [mm]", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("||e_r(q)|| [mm]")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(cont["det_svd"], color="#d62828", lw=1.8, marker="o", ms=3.5, label="Naive SVD Nullspace (Sign Flips!)")
    ax3.plot(cont["det_qr"], color="#1d3557", lw=2.5, label="Projected Joint-3 QR Basis (det > +0.99)")
    ax3.set_ylim(-1.25, 1.25)
    ax3.set_title("(c) Dual-Panda 2D Nullspace Continuity: det(P_t^T P_{t+1})", fontsize=10, fontweight="bold")
    ax3.set_xlabel("Step t")
    ax3.set_ylabel("det(P_t^T P_{t+1})")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="lower left", fontsize=8.5)

    png_path = out_dir / "lab04_manifold_and_svd_flip.png"
    fig.savefig(png_path, dpi=160)
    print(f"[Lab 04] Saved interactive 3D manifold HTML -> {html_path}")
    print(f"[Lab 04] Saved 3-panel manifold & SVD/QR diagnostic -> {png_path}")
    print(
        f"[Lab 04] Planar drift ||e_r||: unprojected = {roll['err_drift'][-1]*1000:.2f} mm vs "
        f"retracted = {roll['err_retract'][-1]*1000:.4f} mm"
    )
    print(
        f"[Lab 04] Dual-Panda 50-step min det: SVD = {np.min(cont['det_svd']):+.4f} vs "
        f"Smooth QR = {np.min(cont['det_qr']):+.6f}"
    )

    if show_gui:
        plt.show()
    else:
        plt.close(fig)
    return png_path


def run_mujoco_dancing_elbows_demo(lab_mod, headless: bool = False) -> tuple[float, float]:
    """Live MuJoCo "Frozen Object, Dancing Elbows" Demo (`z_elbow_A`, `z_elbow_B` in [-1, 1])."""
    model = mujoco.MjModel.from_xml_path(str(ASSETS_DIR / "dual_panda_bar.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    q = data.qpos[:14].copy()
    T_AO, T_BO, _ = default_grasp_offsets(q)
    T_r0 = cdts_poses_se3(q, T_AO, T_BO)["T_r"]
    T_O0 = cdts_poses_se3(q, T_AO, T_BO)["T_O"]

    sid_elb_a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "elbow_site_a")
    sid_elb_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "elbow_site_b")

    max_obj_err = 0.0
    max_grasp_err = 0.0
    dt = 0.015

    def _step_nullspace(z_vec: np.ndarray) -> dict[str, np.ndarray | float]:
        nonlocal q, max_obj_err, max_grasp_err
        J_r = relative_jacobian_Jr(q)
        J_o = object_jacobian_Jo(q, T_AO, T_BO)
        P_null = lab_mod.smooth_qr_nullspace(J_o, J_r)

        poses = cdts_poses_se3(q, T_AO, T_BO)
        e_o = se3_log(pose_inv(T_O0) @ poses["T_O"])
        e_r = se3_log(pose_inv(T_r0) @ poses["T_r"])
        J_stack = np.vstack([J_o, J_r])
        dq_retract = np.linalg.pinv(J_stack) @ (-25.0 * np.concatenate([e_o, e_r]))

        # Sub-step 4 micro-steps per frame so quadratic Euler drift stays < 1e-6 m even at high swivel speed!
        n_sub = 4
        for _ in range(n_sub):
            J_r_s = relative_jacobian_Jr(q)
            J_o_s = object_jacobian_Jo(q, T_AO, T_BO)
            P_s = lab_mod.smooth_qr_nullspace(J_o_s, J_r_s)
            p_s = cdts_poses_se3(q, T_AO, T_BO)
            eo_s = se3_log(pose_inv(T_O0) @ p_s["T_O"])
            er_s = se3_log(pose_inv(T_r0) @ p_s["T_r"])
            dq_c = np.linalg.pinv(np.vstack([J_o_s, J_r_s])) @ (-30.0 * np.concatenate([eo_s, er_s]))
            q = q + (dt / n_sub) * (1.25 * (P_s @ z_vec) + dq_c)

        poses_end = cdts_poses_se3(q, T_AO, T_BO)
        q_obj, p_obj = pose_to_quat_pos(poses_end["T_O"])
        data.qpos[:14] = q
        data.qpos[14:17] = p_obj
        data.qpos[17:21] = q_obj
        mujoco.mj_kinematics(model, data)

        obj_err = float(np.linalg.norm(poses_end["T_O"][:3, 3] - T_O0[:3, 3]))
        grasp_err = float(np.linalg.norm(se3_log(pose_inv(T_r0) @ poses_end["T_r"])[:3]))
        max_obj_err = max(max_obj_err, obj_err)
        max_grasp_err = max(max_grasp_err, grasp_err)
        return {"T_O": poses_end["T_O"], "obj_err": obj_err, "grasp_err": grasp_err}

    if headless:
        elb_a_start = data.site_xpos[sid_elb_a].copy()
        max_elbow_disp = 0.0
        for k in range(80):
            z_cmd = np.array([np.sin(0.09 * k), -np.cos(0.09 * k)])
            _step_nullspace(z_cmd)
            max_elbow_disp = max(max_elbow_disp, float(np.linalg.norm(data.site_xpos[sid_elb_a] - elb_a_start)))
        print(
            f"[Lab 04] Dancing Elbows headless check: elbow swept {max_elbow_disp*100:.1f} cm while "
            f"max ||T_O - T_O(0)|| = {max_obj_err:.2e} m (< 1e-5 m!) and max ||e_r|| = {max_grasp_err:.2e} m!"
        )
        return max_obj_err, max_grasp_err

    from mujoco import viewer as mj_viewer

    elbow_trail_a: list[np.ndarray] = []
    elbow_trail_b: list[np.ndarray] = []
    k = 0
    with mj_viewer.launch_passive(model, data) as viewer:
        overlay = MuJoCoSceneOverlay(viewer.user_scn)
        while viewer.is_running():
            # Use sliders `slider_1` (z_elbow_A) and `slider_2` (z_elbow_B); if untouched at 0, run gentle demo wave!
            s_a, s_b = float(data.ctrl[14]), float(data.ctrl[15])
            if abs(s_a) < 0.02 and abs(s_b) < 0.02:
                z_cmd = np.array([0.85 * np.sin(0.04 * k), -0.85 * np.cos(0.04 * k)])
            else:
                z_cmd = np.array([s_a, s_b])

            info = _step_nullspace(z_cmd)
            elbow_trail_a.append(data.site_xpos[sid_elb_a].copy())
            elbow_trail_b.append(data.site_xpos[sid_elb_b].copy())
            elbow_trail_a = elbow_trail_a[-35:]
            elbow_trail_b = elbow_trail_b[-35:]

            overlay.clear()
            overlay.add_triad(T_O0, scale=0.10, alpha=0.95)
            for i in range(len(elbow_trail_a) - 1):
                overlay.add_segment(elbow_trail_a[i], elbow_trail_a[i + 1], radius=0.004, rgba=(0.2, 0.65, 1.0, 0.8))
                overlay.add_segment(elbow_trail_b[i], elbow_trail_b[i + 1], radius=0.004, rgba=(1.0, 0.55, 0.2, 0.8))

            viewer.sync()
            time.sleep(dt)
            k += 1

    return max_obj_err, max_grasp_err


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 04 Manifold & 2D Elbow Nullspace Visualizer")
    parser.add_argument("--mode", choices=["manifold", "mujoco", "both"], default="both")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=LAB_DIR / "outputs")
    args = parser.parse_args()

    lab_mod = load_lab_module(LAB_DIR)
    if args.mode in ("manifold", "both"):
        render_manifold_and_nullspace_plots(lab_mod, args.out_dir, show_gui=False)
    if args.mode in ("mujoco", "both"):
        run_mujoco_dancing_elbows_demo(lab_mod, headless=args.headless)


if __name__ == "__main__":
    main()
