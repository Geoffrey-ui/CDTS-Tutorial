"""Lab 02 Visualizer: Interactive 3D CGA Shape Sandbox (Sliders + Plotly 3D HTML).

Live-renders spanned Point-Pair (P1^P2), Circle (P1^P2^P3), Line (P1^P2^einf), and Sphere (P1^P2^P3^P4)
under a 6-DOF CGA Motor twist M = exp(B), with real-time algebraic readouts of:
  - Inner product P1 . P2 = -1/2 ||x1 - x2||^2
  - Circle containment commutator ||C x (P1 ^ P2)||_2

Usage:
  USE_SOLUTION=1 python labs/lab02_cga_primitives/vis_lab02.py --headless
  python labs/lab02_cga_primitives/vis_lab02.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import numpy as np
import plotly.graph_objects as go

from bimanual_lab.cga32 import (
    extract_circle_params,
    extract_line_params,
    extract_point_pair_endpoints,
    extract_sphere_params,
    pose_from_motor,
)
from bimanual_lab.physics_sim import load_lab_module
from bimanual_lab.plotting import (
    make_plotly_triad_traces,
    plot_cga_circle_mpl,
    plot_cga_line_mpl,
    plot_cga_point_pair_mpl,
    plot_cga_sphere_mpl,
    plot_triad_mpl,
    sample_circle_3d,
    set_equal_3d_axes,
)

LAB_DIR = Path(__file__).resolve().parent


def default_points() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x1 = np.array([+0.16, 0.00, 0.05], dtype=np.float64)
    x2 = np.array([-0.08, +0.14, 0.05], dtype=np.float64)
    x3 = np.array([-0.08, -0.14, 0.05], dtype=np.float64)
    x4 = np.array([0.00, 0.00, +0.21], dtype=np.float64)
    return x1, x2, x3, x4


def export_plotly_cga_sandbox(lab_mod, out_dir: Path) -> Path:
    """Export an interactive 3D Plotly HTML figure with a slider sweeping Motor twist M = exp(s * nu)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    x1, x2, x3, x4 = default_points()
    prims = lab_mod.span_primitives_from_points(x1, x2, x3, x4)
    twist_full = np.array([0.24, 0.18, 0.16, 0.65, -0.55, 1.15], dtype=np.float64)

    dot_val = float(lab_mod.inner(prims["P1"], prims["P2"])[0])
    euclid_val = -0.5 * float(np.sum((x1 - x2) ** 2))
    containment_on = float(np.linalg.norm(lab_mod.commutator(prims["circle"], prims["point_pair"])))
    off_pp = lab_mod.wedge(prims["P1"], lab_mod.up_project_point(x4))
    containment_off = float(np.linalg.norm(lab_mod.commutator(prims["circle"], off_pp)))

    fig = go.Figure()
    s_vals = np.linspace(0.0, 1.0, 11)
    frames = []

    for idx, s in enumerate(s_vals):
        M = lab_mod.motor_exp(s * twist_full)
        C_m = lab_mod.apply_motor(M, prims["circle"])
        PP_m = lab_mod.apply_motor(M, prims["point_pair"])
        L_m = lab_mod.apply_motor(M, prims["line"])
        S_m = lab_mod.apply_motor(M, prims["sphere"])

        c_ctr, c_nrm, c_rad = extract_circle_params(C_m)
        c_pts = sample_circle_3d(c_ctr, c_nrm, c_rad, n_pts=72)
        p_a, p_b = extract_point_pair_endpoints(PP_m)
        l_p0, l_u = extract_line_params(L_m)
        l_a, l_b = l_p0 - 0.45 * l_u, l_p0 + 0.45 * l_u
        s_ctr, s_rad = extract_sphere_params(S_m)

        u_ang = np.linspace(0, 2 * np.pi, 20)
        v_ang = np.linspace(0, np.pi, 12)
        sx = s_ctr[0] + s_rad * np.outer(np.cos(u_ang), np.sin(v_ang))
        sy = s_ctr[1] + s_rad * np.outer(np.sin(u_ang), np.sin(v_ang))
        sz = s_ctr[2] + s_rad * np.outer(np.ones_like(u_ang), np.cos(v_ang))

        step_traces = [
            go.Scatter3d(x=c_pts[:, 0], y=c_pts[:, 1], z=c_pts[:, 2], mode="lines", line=dict(color="#e63946", width=6), name="Circle M(P1^P2^P3)~M"),
            go.Scatter3d(x=[p_a[0], p_b[0]], y=[p_a[1], p_b[1]], z=[p_a[2], p_b[2]], mode="lines+markers", marker=dict(size=6, color="#1d3557"), line=dict(color="#1d3557", width=4, dash="dot"), name="Point-Pair M(P1^P2)~M"),
            go.Scatter3d(x=[l_a[0], l_b[0]], y=[l_a[1], l_b[1]], z=[l_a[2], l_b[2]], mode="lines", line=dict(color="#2a9d8f", width=4, dash="dashdot"), name="Line M(P1^P2^einf)~M"),
            go.Surface(x=sx, y=sy, z=sz, opacity=0.22, showscale=False, colorscale="Blues", name="Sphere M(P1^P2^P3^P4)~M"),
            *make_plotly_triad_traces(pose_from_motor(M), scale=0.09, name_prefix="Motor "),
        ]
        if idx == 0:
            for tr in step_traces:
                fig.add_trace(tr)
        frames.append(go.Frame(data=step_traces, name=f"{s:.1f}"))

    fig.frames = frames
    fig.update_layout(
        title=(
            f"Lab 02 CGA Sandbox | P1.P2 = {dot_val:.4f} (-0.5||dx||^2 = {euclid_val:.4f}) | "
            f"||C x PP_on|| = {containment_on:.2e} vs ||C x PP_off|| = {containment_off:.3f}"
        ),
        scene=dict(
            xaxis=dict(range=[-0.45, 0.65]),
            yaxis=dict(range=[-0.45, 0.65]),
            zaxis=dict(range=[-0.35, 0.65]),
            aspectmode="cube",
        ),
        sliders=[
            dict(
                active=0,
                currentvalue={"prefix": "Motor Twist Scale s = "},
                steps=[
                    dict(method="animate", args=[[f"{s:.1f}"], dict(mode="immediate", frame=dict(duration=0, redraw=True))], label=f"{s:.1f}")
                    for s in s_vals
                ],
            )
        ],
        height=680,
    )
    html_path = out_dir / "lab02_cga_sandbox.html"
    fig.write_html(str(html_path), include_plotlyjs="cdn")
    print(f"[Lab 02] Saved interactive Plotly CGA sandbox -> {html_path}")
    print(f"[Lab 02] P1 . P2 = {dot_val:.6f} vs -0.5*||x1 - x2||^2 = {euclid_val:.6f}")
    print(f"[Lab 02] Containment residual: on-circle = {containment_on:.3e}, off-circle = {containment_off:.4f}")
    return html_path


def run_matplotlib_slider_sandbox(lab_mod, out_dir: Path, headless: bool = False) -> Path:
    """Render Matplotlib 3D CGA sandbox (with interactive Twist & Point sliders when GUI is active)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_axes([0.06, 0.25, 0.88, 0.68], projection="3d")

    def _draw(p1_z: float, vx: float, vy: float, wz: float, wy: float) -> None:
        ax.cla()
        x1, x2, x3, x4 = default_points()
        x1[2] = p1_z
        prims = lab_mod.span_primitives_from_points(x1, x2, x3, x4)

        # Original shapes (faint) + Motor-transformed shapes (bold) via exact same M X ~M formula!
        M = lab_mod.motor_exp(np.array([vx, vy, 0.12, 0.35, wy, wz]))
        C_m = lab_mod.apply_motor(M, prims["circle"])
        PP_m = lab_mod.apply_motor(M, prims["point_pair"])
        L_m = lab_mod.apply_motor(M, prims["line"])
        S_m = lab_mod.apply_motor(M, prims["sphere"])

        plot_cga_circle_mpl(ax, prims["circle"], color="#aaaaaa", label="Base Circle C")
        plot_cga_circle_mpl(ax, C_m, color="#e63946", label="Moved Circle M C ~M")
        plot_cga_point_pair_mpl(ax, PP_m, color="#1d3557", label="Moved Point-Pair M PP ~M")
        plot_cga_line_mpl(ax, L_m, half_len=0.45, color="#2a9d8f", label="Moved Line M L ~M")
        plot_cga_sphere_mpl(ax, S_m, color="#457b9d", alpha=0.18)
        plot_triad_mpl(ax, pose_from_motor(M), scale=0.09, label="Motor M")

        dot_p12 = float(lab_mod.inner(prims["P1"], prims["P2"])[0])
        comm_norm = float(np.linalg.norm(lab_mod.commutator(C_m, PP_m)))
        ax.set_title(
            f"CGA Shape Sandbox | P1.P2 = {dot_p12:.4f} (dist={np.sqrt(-2*dot_p12):.3f} m) | "
            f"||C_m x PP_m|| = {comm_norm:.2e}",
            fontsize=10.5,
            fontweight="bold",
        )
        set_equal_3d_axes(ax, center=np.array([0.08, 0.05, 0.12]), radius=0.45)
        ax.legend(loc="upper left", fontsize=8.5)

    _draw(p1_z=0.05, vx=0.18, vy=0.12, wz=0.85, wy=-0.45)
    png_path = out_dir / "lab02_cga_sandbox.png"
    fig.savefig(png_path, dpi=160)
    print(f"[Lab 02] Saved static CGA overview figure -> {png_path}")

    if headless:
        plt.close(fig)
        return png_path

    # Interactive sliders at the bottom of the window
    s_z1 = Slider(fig.add_axes([0.18, 0.16, 0.65, 0.025]), "Point 1 z [m]", -0.15, 0.25, valinit=0.05)
    s_vx = Slider(fig.add_axes([0.18, 0.12, 0.65, 0.025]), "Motor v_x [m]", -0.30, 0.30, valinit=0.18)
    s_vy = Slider(fig.add_axes([0.18, 0.08, 0.65, 0.025]), "Motor v_y [m]", -0.30, 0.30, valinit=0.12)
    s_wz = Slider(fig.add_axes([0.18, 0.04, 0.65, 0.025]), "Motor w_z [rad]", -2.50, 2.50, valinit=0.85)

    def _on_change(_val) -> None:
        _draw(s_z1.val, s_vx.val, s_vy.val, s_wz.val, -0.45)
        fig.canvas.draw_idle()

    for sl in (s_z1, s_vx, s_vy, s_wz):
        sl.on_changed(_on_change)

    plt.show()
    return png_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 02 Interactive 3D CGA Shape Sandbox")
    parser.add_argument("--headless", action="store_true", help="Save PNG and Plotly HTML without opening GUI")
    parser.add_argument("--out-dir", type=Path, default=LAB_DIR / "outputs")
    args = parser.parse_args()

    lab_mod = load_lab_module(LAB_DIR)
    export_plotly_cga_sandbox(lab_mod, args.out_dir)
    run_matplotlib_slider_sandbox(lab_mod, args.out_dir, headless=args.headless)


if __name__ == "__main__":
    main()
