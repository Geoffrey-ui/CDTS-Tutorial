"""Reusable 3D Geometric Plotting (Matplotlib + Plotly HTML + MuJoCo `user_scn` Overlays).

Centralizes all repeatable visualization routines:
- Coordinate triads, deformed/sheared 3D boxes, and Mozzi-Chasles screw axes (Lab 01)
- CGA 3D primitives: Circles, Spheres, Lines, Point-Pairs directly from R^32 multivectors (Lab 02, 06)
- Curved 2D constraint manifolds & tangent planes in 3D joint space (Lab 04)
- Live MuJoCo `viewer.user_scn` 3D overlays (`MuJoCoSceneOverlay`: ghost triads, force arrows, circles)
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import mujoco
import numpy as np
import plotly.graph_objects as go

from bimanual_lab.cga32 import (
    extract_circle_params,
    extract_line_params,
    extract_point_pair_endpoints,
    extract_sphere_params,
)


# ---------------------------------------------------------------------------
# 1. Matplotlib 3D Primitives (Triads, Boxes, Screw Axes, CGA Shapes)
# ---------------------------------------------------------------------------


def plot_triad_mpl(
    ax: Any,
    T: np.ndarray,
    scale: float = 0.06,
    alpha: float = 0.95,
    linewidth: float = 2.2,
    label: str | None = None,
) -> None:
    """Draw an RGB coordinate frame triad (X=red, Y=green, Z=blue) for a 4x4 transform T."""
    origin = T[:3, 3]
    colors = ("#e63946", "#2a9d8f", "#266dd3")
    for axis_idx, color in enumerate(colors):
        tip = origin + scale * T[:3, axis_idx]
        ax.plot(
            [origin[0], tip[0]],
            [origin[1], tip[1]],
            [origin[2], tip[2]],
            color=color,
            alpha=alpha,
            linewidth=linewidth,
        )
    if label is not None:
        ax.text(origin[0], origin[1], origin[2] + 0.35 * scale, label, fontsize=8)


def plot_deformable_box_mpl(
    ax: Any,
    T: np.ndarray,
    dims: tuple[float, float, float] = (0.09, 0.06, 0.04),
    color: str = "#3a86ff",
    alpha: float = 0.75,
    linewidth: float = 1.4,
) -> None:
    """Draw a 3D wireframe box transformed by arbitrary 4x4 matrix T (exposes shear/collapse!)."""
    lx, ly, lz = 0.5 * dims[0], 0.5 * dims[1], 0.5 * dims[2]
    corners_local = np.array(
        [
            [-lx, -ly, -lz, 1.0],
            [+lx, -ly, -lz, 1.0],
            [+lx, +ly, -lz, 1.0],
            [-lx, +ly, -lz, 1.0],
            [-lx, -ly, +lz, 1.0],
            [+lx, -ly, +lz, 1.0],
            [+lx, +ly, +lz, 1.0],
            [-lx, +ly, +lz, 1.0],
        ]
    )
    pts = (T @ corners_local.T).T[:, :3]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for i, j in edges:
        ax.plot(
            [pts[i, 0], pts[j, 0]],
            [pts[i, 1], pts[j, 1]],
            [pts[i, 2], pts[j, 2]],
            color=color,
            alpha=alpha,
            linewidth=linewidth,
        )


def plot_screw_axis_mpl(
    ax: Any,
    screw_info: dict[str, Any],
    half_len: float = 0.40,
    color: str = "#ff9f1c",
) -> None:
    """Plot the invariant 3D Mozzi-Chasles screw axis line in space."""
    p0 = np.asarray(screw_info["p_axis"], dtype=np.float64)
    s_hat = np.asarray(screw_info["s_hat"], dtype=np.float64)
    p_start = p0 - half_len * s_hat
    p_end = p0 + half_len * s_hat
    ax.plot(
        [p_start[0], p_end[0]],
        [p_start[1], p_end[1]],
        [p_start[2], p_end[2]],
        linestyle="--",
        linewidth=2.5,
        color=color,
        label="Mozzi-Chasles Screw Axis",
    )


def sample_circle_3d(center: np.ndarray, normal: np.ndarray, radius: float, n_pts: int = 80) -> np.ndarray:
    """Sample `n_pts` 3D points around a circle defined by (center, unit_normal, radius)."""
    n = normal / max(float(np.linalg.norm(normal)), 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    angles = np.linspace(0.0, 2.0 * np.pi, n_pts)
    return center[None, :] + radius * (np.cos(angles)[:, None] * u[None, :] + np.sin(angles)[:, None] * v[None, :])


def plot_cga_circle_mpl(ax: Any, C: np.ndarray, color: str = "#e63946", label: str = "CGA Circle") -> None:
    """Extract and plot a 3D circle directly from its 32D CGA multivector C."""
    center, normal, radius = extract_circle_params(C)
    pts = sample_circle_3d(center, normal, radius)
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, linewidth=2.6, label=label)


def plot_cga_point_pair_mpl(ax: Any, PP: np.ndarray, color: str = "#1d3557", label: str = "CGA Point-Pair") -> None:
    """Extract and plot a CGA Point-Pair (two discrete 3D points + dashed chord)."""
    p1, p2 = extract_point_pair_endpoints(PP)
    ax.scatter([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color=color, s=55, label=label)
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color=color, linestyle=":", linewidth=1.6)


def plot_cga_line_mpl(ax: Any, L: np.ndarray, half_len: float = 0.55, color: str = "#2a9d8f", label: str = "CGA Line") -> None:
    """Extract and plot a 3D line directly from its 32D CGA multivector L."""
    p0, u = extract_line_params(L)
    a, b = p0 - half_len * u, p0 + half_len * u
    ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color=color, linestyle="-.", linewidth=2.0, label=label)


def plot_cga_sphere_mpl(ax: Any, S: np.ndarray, color: str = "#457b9d", alpha: float = 0.20) -> None:
    """Extract and plot a translucent wireframe sphere directly from its 32D CGA multivector S."""
    center, radius = extract_sphere_params(S)
    u = np.linspace(0.0, 2.0 * np.pi, 24)
    v = np.linspace(0.0, np.pi, 14)
    X = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    Y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    Z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(X, Y, Z, color=color, alpha=alpha, edgecolor="none")


def set_equal_3d_axes(ax: Any, center: np.ndarray | None = None, radius: float = 0.45) -> None:
    """Enforce equal aspect ratio on a Matplotlib 3D axis so spheres/rotations never look squashed!"""
    c = np.zeros(3) if center is None else np.asarray(center, dtype=np.float64)
    ax.set_xlim(c[0] - radius, c[0] + radius)
    ax.set_ylim(c[1] - radius, c[1] + radius)
    ax.set_zlim(c[2] - radius, c[2] + radius)
    ax.set_box_aspect((1.0, 1.0, 1.0))


# ---------------------------------------------------------------------------
# 2. Plotly Interactive 3D Trace Builders (HTML Manifold & CGA Explorers)
# ---------------------------------------------------------------------------


def make_plotly_triad_traces(
    T: np.ndarray, scale: float = 0.07, name_prefix: str = "", opacity: float = 0.95
) -> list[go.Scatter3d]:
    """Create RGB 3D line traces for a coordinate triad in Plotly."""
    origin = T[:3, 3]
    specs = [("X", "#e63946", 0), ("Y", "#2a9d8f", 1), ("Z", "#266dd3", 2)]
    traces = []
    for ax_name, col, idx in specs:
        tip = origin + scale * T[:3, idx]
        traces.append(
            go.Scatter3d(
                x=[origin[0], tip[0]],
                y=[origin[1], tip[1]],
                z=[origin[2], tip[2]],
                mode="lines",
                line=dict(color=col, width=5),
                opacity=opacity,
                name=f"{name_prefix}{ax_name}".strip(),
                showlegend=False,
            )
        )
    return traces


# ---------------------------------------------------------------------------
# 3. Live MuJoCo `viewer.user_scn` 3D Geometry Overlay Helper
# ---------------------------------------------------------------------------


class MuJoCoSceneOverlay:
    """Clean modular wrapper for drawing custom 3D arrows, ghost triads, spheres, and circles
    directly inside `mujoco.viewer`'s `user_scn` without repeating C-struct boilerplate!
    """

    def __init__(self, scn: mujoco.MjvScene) -> None:
        self.scn = scn
        self.scn.ngeom = 0

    def clear(self) -> None:
        self.scn.ngeom = 0

    def add_sphere(self, pos: np.ndarray, radius: float = 0.015, rgba: tuple[float, ...] = (1, 0.2, 0.2, 0.85)) -> None:
        if self.scn.ngeom >= self.scn.maxgeom:
            return
        g = self.scn.geoms[self.scn.ngeom]
        mujoco.mjv_initGeom(
            g,
            int(mujoco.mjtGeom.mjGEOM_SPHERE),
            np.array([radius, 0.0, 0.0], dtype=np.float64),
            np.asarray(pos, dtype=np.float64),
            np.eye(3, dtype=np.float64).ravel(),
            np.asarray(rgba, dtype=np.float32),
        )
        self.scn.ngeom += 1

    def add_segment(
        self,
        p1: np.ndarray,
        p2: np.ndarray,
        radius: float = 0.004,
        rgba: tuple[float, ...] = (1.0, 0.8, 0.2, 0.9),
        geom_type: int | None = None,
    ) -> None:
        if self.scn.ngeom >= self.scn.maxgeom:
            return
        p1_f = np.asarray(p1, dtype=np.float64)
        p2_f = np.asarray(p2, dtype=np.float64)
        if np.linalg.norm(p2_f - p1_f) < 1e-6:
            return
        g = self.scn.geoms[self.scn.ngeom]
        gtype = int(mujoco.mjtGeom.mjGEOM_CAPSULE) if geom_type is None else geom_type
        mujoco.mjv_initGeom(
            g,
            gtype,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.eye(3, dtype=np.float64).ravel(),
            np.asarray(rgba, dtype=np.float32),
        )
        mujoco.mjv_connector(g, gtype, radius, p1_f, p2_f)
        self.scn.ngeom += 1

    def add_arrow(
        self,
        origin: np.ndarray,
        force_vec: np.ndarray,
        scale: float = 0.008,
        radius: float = 0.006,
        rgba: tuple[float, ...] = (0.95, 0.2, 0.2, 0.9),
    ) -> None:
        tip = np.asarray(origin, dtype=np.float64) + scale * np.asarray(force_vec, dtype=np.float64)
        self.add_segment(origin, tip, radius=radius, rgba=rgba, geom_type=int(mujoco.mjtGeom.mjGEOM_ARROW))

    def add_triad(self, T: np.ndarray, scale: float = 0.075, radius: float = 0.004, alpha: float = 0.90) -> None:
        origin = T[:3, 3]
        rgbas = [(0.95, 0.22, 0.22, alpha), (0.18, 0.85, 0.35, alpha), (0.22, 0.48, 0.98, alpha)]
        for idx, rgba in enumerate(rgbas):
            self.add_segment(origin, origin + scale * T[:3, idx], radius=radius, rgba=rgba)

    def add_circle(
        self,
        center: np.ndarray,
        normal: np.ndarray,
        radius: float,
        n_segments: int = 36,
        rgba: tuple[float, ...] = (0.95, 0.35, 0.2, 0.85),
    ) -> None:
        pts = sample_circle_3d(center, normal, radius, n_pts=n_segments + 1)
        for i in range(n_segments):
            self.add_segment(pts[i], pts[i + 1], radius=0.0035, rgba=rgba)
