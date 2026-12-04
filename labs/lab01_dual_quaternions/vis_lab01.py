"""Lab 01 Visualizer: 3-Way Pose Interpolation (Matrix Collapse vs Euler vs ScLERP) & Single-Panda FK Overlay.

Usage:
  USE_SOLUTION=1 python labs/lab01_dual_quaternions/vis_lab01.py --headless
  python labs/lab01_dual_quaternions/vis_lab01.py --mode interp
  python labs/lab01_dual_quaternions/vis_lab01.py --mode mujoco
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from bimanual_lab.assets_builder import ASSETS_DIR
from bimanual_lab.dual_quat import dq_to_pose
from bimanual_lab.panda_kinematics import PANDA_Q_HOME
from bimanual_lab.physics_sim import load_lab_module
from bimanual_lab.plotting import (
    MuJoCoSceneOverlay,
    make_plotly_triad_traces,
    plot_deformable_box_mpl,
    plot_screw_axis_mpl,
    plot_triad_mpl,
     set_equal_3d_axes,
)
from bimanual_lab.se3 import extract_screw_axis, make_pose, zyx_euler_to_rot

LAB_DIR = Path(__file__).resolve().parent


def build_interpolation_demo_poses() -> tuple[np.ndarray, np.ndarray]:
    """Create two poses with a large ~165-deg rotation + near-90-deg pitch to expose shear & gimbal wobble."""
    T1 = make_pose(zyx_euler_to_rot(np.array([-0.2, +0.25, 0.0])), np.array([-0.25, -0.18, 0.10]))
    T2 = make_pose(zyx_euler_to_rot(np.array([+2.65, +1.48, -1.20])), np.array([+0.25, +0.20, 0.36]))
    return T1, T2


def render_interpolation_comparison(lab_mod, out_dir: Path, show_gui: bool = True) -> Path:
    """Render side-by-side 3D comparison of Naive 4x4 Blend, Euler+LERP, and Dual-Quaternion ScLERP."""
    out_dir.mkdir(parents=True, exist_ok=True)
    T1, T2 = build_interpolation_demo_poses()
    alphas = np.linspace(0.0, 1.0, 9)
    res = lab_mod.compare_interpolations(T1, T2, alphas)
    screw_info = extract_screw_axis(T1, T2)

    fig = plt.figure(figsize=(16, 5.8))
    fig.subplots_adjust(top=0.88, bottom=0.06, left=0.02, right=0.98, wspace=0.12)
    titles = [
        f"(a) Naive 4x4 Blend: min det(R) = {np.min(res['det_linear']):.3f} (SHEARS!)",
        "(b) Decoupled LERP + Euler Angles (Gimbal Wobble)",
        f"(c) Dual-Quat ScLERP + Screw Axis: det(R) = {np.min(res['det_sclerp']):.3f}",
    ]
    keys = ["linear", "euler", "sclerp"]

    for col, (key, title) in enumerate(zip(keys, titles)):
        ax = fig.add_subplot(1, 3, col + 1, projection="3d")
        poses = res[key]
        traj_pts = np.array([T[:3, 3] for T in poses])
        ax.plot(traj_pts[:, 0], traj_pts[:, 1], traj_pts[:, 2], color="#222222", lw=1.8, label="Origin Path")

        for idx, T_step in enumerate(poses):
            alpha_vis = 0.92 if idx in (0, len(poses) // 2, len(poses) - 1) else 0.32
            box_color = "#d62828" if (key == "linear" and idx == len(poses) // 2) else "#457b9d"
            plot_deformable_box_mpl(ax, T_step, dims=(0.11, 0.07, 0.045), color=box_color, alpha=alpha_vis)
            if idx in (0, len(poses) // 2, len(poses) - 1):
                plot_triad_mpl(ax, T_step, scale=0.065, alpha=0.95)

        if key == "sclerp":
            plot_screw_axis_mpl(ax, screw_info, half_len=0.42)
            ax.legend(loc="upper left", fontsize=8)

        set_equal_3d_axes(ax, center=np.array([0.0, 0.0, 0.22]), radius=0.38)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.set_zlabel("Z [m]")

    png_path = out_dir / "lab01_interpolation_comparison.png"
    fig.savefig(png_path, dpi=160)

    # Also save interactive 3-panel Plotly 3D HTML
    pfig = make_subplots(
        rows=1,
        cols=3,
        specs=[[{"type": "scene"}, {"type": "scene"}, {"type": "scene"}]],
        subplot_titles=titles,
    )
    for col_idx, key in enumerate(keys, start=1):
        poses = res[key]
        pts = np.array([T[:3, 3] for T in poses])
        pfig.add_trace(
            go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="lines+markers", name=key),
            row=1,
            col=col_idx,
        )
        for T_step in poses[::2]:
            for tr in make_plotly_triad_traces(T_step, scale=0.06):
                pfig.add_trace(tr, row=1, col=col_idx)
        if key == "sclerp":
            p0, sh = screw_info["p_axis"], screw_info["s_hat"]
            a_pt, b_pt = p0 - 0.42 * sh, p0 + 0.42 * sh
            pfig.add_trace(
                go.Scatter3d(
                    x=[a_pt[0], b_pt[0]],
                    y=[a_pt[1], b_pt[1]],
                    z=[a_pt[2], b_pt[2]],
                    mode="lines",
                    line=dict(color="orange", width=6, dash="dash"),
                    name="Mozzi-Chasles Screw Axis",
                ),
                row=1,
                col=col_idx,
            )

    html_path = out_dir / "lab01_sclerp_interactive.html"
    pfig.update_layout(title="Lab 01: 3-Way Rigid Pose Interpolation Comparison", height=620)
    pfig.write_html(str(html_path), include_plotlyjs="cdn")
    print(f"[Lab 01] Saved comparison figure -> {png_path}")
    print(f"[Lab 01] Saved interactive 3D HTML -> {html_path}")
    print(f"[Lab 01] Min det(R): Linear 4x4 = {np.min(res['det_linear']):.6f} | ScLERP = {np.min(res['det_sclerp']):.6f}")

    if show_gui:
        plt.show()
    else:
        plt.close(fig)
    return png_path


def run_mujoco_single_panda_fk_check(lab_mod, headless: bool = False) -> float:
    """Sweep 7-DOF Franka Panda joints in MuJoCo and overlay student Dual-Quaternion FK triad."""
    import mujoco
    xml_path = ASSETS_DIR / "single_panda.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site_a")

    max_err = 0.0
    n_steps = 120 if headless else 600

    def _step_sweep(k: int) -> tuple[np.ndarray, float]:
        t = 0.02 * k
        q = PANDA_Q_HOME + 0.35 * np.sin(t * np.array([0.8, 1.1, 1.3, 0.9, 1.5, 1.2, 1.7]))
        data.qpos[:7] = q
        mujoco.mj_kinematics(model, data)
        dq_fk = lab_mod.panda_fk_dq_student(q)
        T_fk = dq_to_pose(dq_fk)
        pos_err = float(np.linalg.norm(T_fk[:3, 3] - data.site_xpos[sid]))
        rot_err = float(np.max(np.abs(T_fk[:3, :3] - data.site_xmat[sid].reshape(3, 3))))
        return T_fk, max(pos_err, rot_err)

    if headless:
        for k in range(n_steps):
            _, err = _step_sweep(k)
            max_err = max(max_err, err)
        print(f"[Lab 01] Single-Panda MuJoCo vs Student DQ-FK max error over {n_steps} configs: {max_err:.3e} m")
        return max_err

    from mujoco import viewer as mj_viewer

    with mj_viewer.launch_passive(model, data) as viewer:
        overlay = MuJoCoSceneOverlay(viewer.user_scn)
        k = 0
        while viewer.is_running() and k < n_steps:
            T_fk, err = _step_sweep(k)
            max_err = max(max_err, err)
            overlay.clear()
            overlay.add_triad(T_fk, scale=0.11, radius=0.005, alpha=0.95)
            viewer.sync()
            time.sleep(0.016)
            k += 1
    print(f"[Lab 01] Viewer finished. Max DQ-FK vs MuJoCo error: {max_err:.3e} m")
    return max_err


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 01 Dual Quaternion Visualizer")
    parser.add_argument("--mode", choices=["interp", "mujoco", "both"], default="both")
    parser.add_argument("--headless", action="store_true", help="Save plots and run checks without opening GUI windows")
    parser.add_argument("--out-dir", type=Path, default=LAB_DIR / "outputs")
    args = parser.parse_args()

    lab_mod = load_lab_module(LAB_DIR)
    if args.mode in ("interp", "both"):
        render_interpolation_comparison(lab_mod, args.out_dir, show_gui=not args.headless)
    if args.mode in ("mujoco", "both"):
        run_mujoco_single_panda_fk_check(lab_mod, headless=args.headless)


if __name__ == "__main__":
    main()
