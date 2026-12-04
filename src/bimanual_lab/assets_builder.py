"""Modular MJCF XML asset builders & 48-wedge cylindrical hole sagitta geometry.

Why keep MJCF generation modular AND save static XMLs in `assets/`?
1. Students can open `assets/*.xml` directly in MuJoCo Studio / `python -m mujoco.viewer`.
2. Lab 07 also lets students vary `radial_clearance` (1.0 mm vs 0.5 mm) and hole
   wedge count `N` to observe polygon chord sagitta physics firsthand!
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bimanual_lab.panda_kinematics import (
    DEFAULT_T_WA,
    DEFAULT_T_WB,
    PANDA_Q_HOME,
    PANDA_Q_MAX,
    PANDA_Q_MIN,
    panda_fk_se3,
)
from bimanual_lab.se3 import pose_inv, pose_to_quat_pos, rot_to_quat, so3_exp

ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"

C45 = 0.7071067811865476
Q_TCP = "0.9238795325112867 0 0 -0.3826834323650898"


def _fmt_vec(v: np.ndarray | list[float], prec: int = 8) -> str:
    return " ".join(f"{float(x):.{prec}f}".rstrip("0").rstrip(".") if abs(float(x)) > 1e-13 else "0" for x in v)


def polygon_sagitta(radius: float, n_wedges: int) -> float:
    """Compute chord sagitta s = R * (1 - cos(pi / N)) of an N-sided polygon approximating a circle.

    Crucial insight for Lab 07:
    To model a cylindrical hole of radius R with radial clearance c (e.g. 0.5 mm) using
    convex box wedges in MuJoCo, the polygon approximation error s MUST satisfy s << c!
    For R = 20.5 mm:
      - N = 8  -> s = 1.561 mm > 0.5 mm (peg jams even when perfectly centered!)
      - N = 48 -> s = 0.044 mm << 0.5 mm (sub-50-micron smoothness!)
    """
    return float(radius * (1.0 - np.cos(np.pi / n_wedges)))


def panda_arm_xml_snippet(prefix: str, base_pos: np.ndarray, base_quat: np.ndarray) -> str:
    """Return a clean, self-contained 7-DOF Franka Emika Panda MJCF body subtree.

    Uses exact Craig Modified DH offsets so analytical FK matches `ee_site_{prefix}` to < 1e-13 m!
    Collision group=1 with contype=0/conaffinity=0 on cosmetic link shells keeps self-contained
    1 kHz closed-chain simulation fast and free of internal link-capsule overlaps.
    """
    qmin = [f"{x:.4f}" for x in PANDA_Q_MIN]
    qmax = [f"{x:.4f}" for x in PANDA_Q_MAX]
    bpos = _fmt_vec(base_pos)
    bquat = _fmt_vec(base_quat, 12)
    tint = "0.93 0.94 0.96 1" if prefix == "a" else "0.90 0.93 0.97 1"
    accent = "0.18 0.48 0.82 1" if prefix == "a" else "0.85 0.42 0.18 1"

    return f"""    <!-- 7-DOF Franka Emika Panda ({prefix.upper()}) - Exact Craig Modified DH Chain -->
    <body name="panda_{prefix}_link0" pos="{bpos}" quat="{bquat}">
      <geom name="panda_{prefix}_base_pedestal" type="cylinder" fromto="0 0 0 0 0 0.14" size="0.075" rgba="0.22 0.24 0.27 1" contype="0" conaffinity="0"/>
      <geom name="panda_{prefix}_link0_col" type="capsule" fromto="0 0 0.12 0 0 0.333" size="0.062" rgba="{tint}" contype="0" conaffinity="0"/>
      <body name="panda_{prefix}_link1" pos="0 0 0.333" quat="1 0 0 0">
        <inertial pos="0 -0.03 -0.07" mass="4.0" diaginertia="0.03 0.03 0.01"/>
        <joint name="panda_{prefix}_joint1" type="hinge" axis="0 0 1" range="{qmin[0]} {qmax[0]}" damping="1.5" armature="0.1"/>
        <geom type="sphere" pos="0 0 0" size="0.064" rgba="0.25 0.27 0.30 1" contype="0" conaffinity="0"/>
        <geom type="capsule" fromto="0 0 -0.10 0 0 0" size="0.058" rgba="{tint}" contype="0" conaffinity="0"/>
        <body name="panda_{prefix}_link2" pos="0 0 0" quat="{C45:.16f} -{C45:.16f} 0 0">
          <inertial pos="0 -0.10 0" mass="3.5" diaginertia="0.025 0.01 0.025"/>
          <joint name="panda_{prefix}_joint2" type="hinge" axis="0 0 1" range="{qmin[1]} {qmax[1]}" damping="1.5" armature="0.1"/>
          <geom type="cylinder" fromto="0 0 -0.055 0 0 0.055" size="0.06" rgba="{accent}" contype="0" conaffinity="0"/>
          <geom type="capsule" fromto="0 0 0 0 -0.22 0" size="0.055" rgba="{tint}" contype="0" conaffinity="0"/>
          <body name="panda_{prefix}_link3" pos="0 -0.316 0" quat="{C45:.16f} {C45:.16f} 0 0">
            <inertial pos="0.04 0 -0.08" mass="3.2" diaginertia="0.02 0.02 0.008"/>
            <joint name="panda_{prefix}_joint3" type="hinge" axis="0 0 1" range="{qmin[2]} {qmax[2]}" damping="1.2" armature="0.08"/>
            <geom type="capsule" fromto="0 0 -0.12 0.0825 0 0" size="0.052" rgba="{tint}" contype="0" conaffinity="0"/>
            <site name="elbow_site_{prefix}" pos="0.04 0 0" size="0.015" rgba="{accent}"/>
            <body name="panda_{prefix}_link4" pos="0.0825 0 0" quat="{C45:.16f} {C45:.16f} 0 0">
              <inertial pos="-0.04 0.12 0" mass="3.0" diaginertia="0.02 0.008 0.02"/>
              <joint name="panda_{prefix}_joint4" type="hinge" axis="0 0 1" range="{qmin[3]} {qmax[3]}" damping="1.2" armature="0.08"/>
              <geom type="cylinder" fromto="0 0 -0.05 0 0 0.05" size="0.054" rgba="0.25 0.27 0.30 1" contype="0" conaffinity="0"/>
              <geom type="capsule" fromto="0 0 0 -0.0825 0.20 0" size="0.05" rgba="{tint}" contype="0" conaffinity="0"/>
              <body name="panda_{prefix}_link5" pos="-0.0825 0.384 0" quat="{C45:.16f} -{C45:.16f} 0 0">
                <inertial pos="0 0 -0.12" mass="2.2" diaginertia="0.015 0.015 0.005"/>
                <joint name="panda_{prefix}_joint5" type="hinge" axis="0 0 1" range="{qmin[4]} {qmax[4]}" damping="0.8" armature="0.05"/>
                <geom type="capsule" fromto="0 0 -0.18 0 0 0" size="0.045" rgba="{tint}" contype="0" conaffinity="0"/>
                <body name="panda_{prefix}_link6" pos="0 0 0" quat="{C45:.16f} {C45:.16f} 0 0">
                  <inertial pos="0.04 0 0" mass="1.5" diaginertia="0.005 0.005 0.004"/>
                  <joint name="panda_{prefix}_joint6" type="hinge" axis="0 0 1" range="{qmin[5]} {qmax[5]}" damping="0.6" armature="0.04"/>
                  <geom type="cylinder" fromto="0 0 -0.042 0 0 0.042" size="0.046" rgba="{accent}" contype="0" conaffinity="0"/>
                  <geom type="capsule" fromto="0 0 0 0.088 0 0" size="0.042" rgba="{tint}" contype="0" conaffinity="0"/>
                  <body name="panda_{prefix}_link7" pos="0.088 0 0" quat="{C45:.16f} {C45:.16f} 0 0">
                    <inertial pos="0 0 0.10" mass="1.2" diaginertia="0.004 0.004 0.003"/>
                    <joint name="panda_{prefix}_joint7" type="hinge" axis="0 0 1" range="{qmin[6]} {qmax[6]}" damping="0.5" armature="0.03"/>
                    <!-- Wrist flange & parallel-jaw Franka Hand -->
                    <geom type="cylinder" fromto="0 0 0 0 0 0.107" size="0.04" rgba="0.25 0.27 0.30 1" contype="0" conaffinity="0"/>
                    <body name="panda_{prefix}_hand" pos="0 0 0.107" quat="{Q_TCP}">
                      <geom type="box" pos="0 0 0.028" size="0.032 0.068 0.026" rgba="0.88 0.89 0.91 1" contype="0" conaffinity="0"/>
                      <geom type="box" pos="0 +0.022 0.080" size="0.010 0.007 0.026" rgba="0.20 0.22 0.25 1" contype="0" conaffinity="0"/>
                      <geom type="box" pos="0 -0.022 0.080" size="0.010 0.007 0.026" rgba="0.20 0.22 0.25 1" contype="0" conaffinity="0"/>
                    </body>
                    <!-- Exact analytical FK TCP site at z = 0.2104 m, yaw = -pi/4 -->
                    <site name="ee_site_{prefix}" pos="0 0 0.2104" quat="{Q_TCP}" size="0.012" rgba="0.1 0.9 0.3 1"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>"""


def panda_torque_actuators_xml(prefix: str) -> str:
    """Return 7 direct torque actuators for one Panda arm."""
    limits = [87, 87, 87, 87, 12, 12, 12]
    lines = [f"    <!-- Torque actuators for Panda {prefix.upper()} -->"]
    for i, lim in enumerate(limits, start=1):
        lines.append(
            f'    <motor name="tau_{prefix}_{i}" joint="panda_{prefix}_joint{i}" '
            f'ctrlrange="-{lim} {lim}" gear="1"/>'
        )
    return "\n".join(lines)


def build_single_panda_xml() -> str:
    """MJCF for Lab 01 single-arm Franka Panda FK overlay verification."""
    arm_xml = panda_arm_xml_snippet("a", np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
    act_xml = panda_torque_actuators_xml("a")
    q_home_str = _fmt_vec(PANDA_Q_HOME)
    return f"""<mujoco model="single_panda_lab01">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.38" specular="0.2 0.2 0.2"/>
    <rgba haze="0.12 0.14 0.18 1"/>
    <global azimuth="135" elevation="-22"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.16 0.20 0.26" rgb2="0.06 0.08 0.11" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.22 0.25 0.30" rgb2="0.17 0.20 0.24"/>
    <material name="grid_mat" texture="grid" texrepeat="6 6" reflectance="0.08"/>
  </asset>

  <worldbody>
    <light pos="0.6 -0.6 1.8" dir="-0.3 0.3 -1" directional="true" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="1.5 1.5 0.05" material="grid_mat" contype="0" conaffinity="0"/>
{arm_xml}
  </worldbody>

  <actuator>
{act_xml}
  </actuator>

  <keyframe>
    <key name="home" qpos="{q_home_str}"/>
  </keyframe>
</mujoco>
"""


def build_planar_bimanual_xml() -> str:
    """MJCF for Lab 04 Part A: 2D planar bimanual robot (two 2-DOF arms + rigid bar)."""
    return """<mujoco model="planar_bimanual_lab04">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 0"/>

  <visual>
    <headlight diffuse="0.8 0.8 0.8" ambient="0.4 0.4 0.4"/>
    <global azimuth="90" elevation="-85"/>
  </visual>

  <worldbody>
    <light pos="0 0 2.0" dir="0 0 -1" directional="true"/>
    <geom name="table" type="plane" size="1.2 1.2 0.05" rgba="0.18 0.20 0.24 1" contype="0" conaffinity="0"/>

    <!-- Left 2-DOF planar arm at x = -0.35 m, link lengths l1 = 0.35 m, l2 = 0.30 m -->
    <body name="left_base" pos="-0.35 0 0.05">
      <geom type="cylinder" size="0.035 0.02" rgba="0.25 0.27 0.30 1" contype="0" conaffinity="0"/>
      <body name="left_link1" pos="0 0 0">
        <joint name="q_L1" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="0.2"/>
        <geom type="capsule" fromto="0 0 0 0.35 0 0" size="0.018" rgba="0.20 0.55 0.90 1" contype="0" conaffinity="0"/>
        <body name="left_link2" pos="0.35 0 0">
          <joint name="q_L2" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="0.2"/>
          <geom type="capsule" fromto="0 0 0 0.30 0 0" size="0.015" rgba="0.35 0.70 0.95 1" contype="0" conaffinity="0"/>
          <site name="tip_L" pos="0.30 0 0" size="0.022" rgba="0.1 0.95 0.4 1"/>
        </body>
      </body>
    </body>

    <!-- Right 2-DOF planar arm at x = +0.35 m, link lengths l1 = 0.35 m, l2 = 0.30 m -->
    <body name="right_base" pos="+0.35 0 0.05">
      <geom type="cylinder" size="0.035 0.02" rgba="0.25 0.27 0.30 1" contype="0" conaffinity="0"/>
      <body name="right_link1" pos="0 0 0">
        <joint name="q_R1" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="0.2"/>
        <geom type="capsule" fromto="0 0 0 0.35 0 0" size="0.018" rgba="0.90 0.48 0.20 1" contype="0" conaffinity="0"/>
        <body name="right_link2" pos="0.35 0 0">
          <joint name="q_R2" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="0.2"/>
          <geom type="capsule" fromto="0 0 0 0.30 0 0" size="0.015" rgba="0.95 0.65 0.35 1" contype="0" conaffinity="0"/>
          <site name="tip_R" pos="0.30 0 0" size="0.022" rgba="0.1 0.95 0.4 1"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def build_dual_panda_bar_xml() -> str:
    """MJCF for Labs 03-06: Dual Franka Panda grasping a rigid bar / flat balancing tray.

    Includes:
    - Two 7-DOF Franka Pandas at y = +0.52 m (Arm A) and y = -0.52 m (Arm B).
    - Rigid bar/tray free body centered at the exact home grasp midpoint (0, 0, 0.50637165),
      so initial weld error at keyframe `home` is 0.000000000 m!
    - Switchable `<weld>` grasp constraints (`grasp_a`, `grasp_b`) that can be toggled off via
      `data.eq_active[:] = False` for open-chain reaching tasks (Lab 06A / 06B) and kept active
      for closed-chain force/impedance/plate-balancing tasks (Labs 03, 04, 05, 06C).
    """
    q_a, p_a = pose_to_quat_pos(DEFAULT_T_WA)
    q_b, p_b = pose_to_quat_pos(DEFAULT_T_WB)
    arm_a_xml = panda_arm_xml_snippet("a", p_a, q_a)
    arm_b_xml = panda_arm_xml_snippet("b", p_b, q_b)
    act_a_xml = panda_torque_actuators_xml("a")
    act_b_xml = panda_torque_actuators_xml("b")

    T_WA_home = panda_fk_se3(PANDA_Q_HOME, DEFAULT_T_WA)
    T_WB_home = panda_fk_se3(PANDA_Q_HOME, DEFAULT_T_WB)
    obj_pos = 0.5 * (T_WA_home[:3, 3] + T_WB_home[:3, 3])
    half_span_y = float(T_WA_home[1, 3] - obj_pos[1])  # ~0.14059067 m

    # Compute exact relpose of object relative to link7_a and link7_b so weld force at home == 0!
    T_7E = make_pose_from_tcp()
    T_W7a = T_WA_home @ pose_inv(T_7E)
    T_W7b = T_WB_home @ pose_inv(T_7E)
    T_WO = np.eye(4, dtype=np.float64)
    T_WO[:3, 3] = obj_pos

    T_7a_O = pose_inv(T_W7a) @ T_WO
    T_7b_O = pose_inv(T_W7b) @ T_WO
    qa_rel, pa_rel = pose_to_quat_pos(T_7a_O)
    qb_rel, pb_rel = pose_to_quat_pos(T_7b_O)

    relpose_a = f"{_fmt_vec(pa_rel, 10)} {_fmt_vec(qa_rel, 10)}"
    relpose_b = f"{_fmt_vec(pb_rel, 10)} {_fmt_vec(qb_rel, 10)}"
    obj_pos_str = _fmt_vec(obj_pos, 10)
    qpos_home = f"{_fmt_vec(PANDA_Q_HOME)} {_fmt_vec(PANDA_Q_HOME)} {obj_pos_str} 1 0 0 0"

    return f"""<mujoco model="dual_panda_bar">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <headlight diffuse="0.72 0.72 0.74" ambient="0.36 0.36 0.40" specular="0.2 0.2 0.2"/>
    <rgba haze="0.10 0.12 0.16 1"/>
    <global azimuth="140" elevation="-22"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.15 0.19 0.25" rgb2="0.06 0.08 0.11" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.22 0.25 0.30" rgb2="0.17 0.20 0.24"/>
    <material name="grid_mat" texture="grid" texrepeat="6 6" reflectance="0.08"/>
  </asset>

  <worldbody>
    <light pos="0.8 -0.6 2.0" dir="-0.3 0.2 -1" directional="true" diffuse="0.85 0.85 0.85"/>
    <geom name="floor" type="plane" size="1.8 1.8 0.05" material="grid_mat" contype="1" conaffinity="1"/>

{arm_a_xml}

{arm_b_xml}

    <!-- Shared Rigid Bar / Balancing Tray grasped at y = +-{half_span_y:.6f} m -->
    <body name="held_object" pos="{obj_pos_str}" quat="1 0 0 0">
      <freejoint name="object_freejoint"/>
      <inertial pos="0 0 0" mass="0.60" diaginertia="0.0045 0.0012 0.0052"/>
      <!-- Rigid cylindrical handle bar connecting both gripper tips -->
      <geom name="bar_geom" type="capsule" fromto="0 -{half_span_y:.8f} 0 0 {half_span_y:.8f} 0" size="0.014" rgba="0.92 0.74 0.22 1" contype="0" conaffinity="0"/>
      <!-- Flat translucent tray deck on top of the bar (used in Lab 06C plate balancing) -->
      <geom name="tray_deck" type="box" pos="0 0 0.018" size="0.11 {half_span_y - 0.01:.6f} 0.005" rgba="0.25 0.78 0.65 0.55" contype="0" conaffinity="0"/>
      <site name="object_site" pos="0 0 0" size="0.015" rgba="1 0.85 0.1 1"/>
      <site name="grasp_site_a" pos="0 {half_span_y:.8f} 0" size="0.010" rgba="0.2 0.6 1 1"/>
      <site name="grasp_site_b" pos="0 -{half_span_y:.8f} 0" size="0.010" rgba="1 0.5 0.2 1"/>
    </body>

    <!-- Movable visual target markers for interactive CGA reaching / circle grasping -->
    <body name="target_marker" mocap="true" pos="0.18 0.15 0.52">
      <geom name="target_sphere" type="sphere" size="0.024" rgba="0.95 0.22 0.25 0.85" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <equality>
    <weld name="grasp_a" body1="panda_a_link7" body2="held_object" relpose="{relpose_a}" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
    <weld name="grasp_b" body1="panda_b_link7" body2="held_object" relpose="{relpose_b}" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
  </equality>

  <actuator>
{act_a_xml}
{act_b_xml}
    <!-- Interactive GUI sliders in mujoco.viewer right-hand Control panel -->
    <general name="slider_1" site="object_site" ctrlrange="-1 1" gear="0 0 0 0 0 0"/>
    <general name="slider_2" site="object_site" ctrlrange="-1 1" gear="0 0 0 0 0 0"/>
    <general name="slider_3" site="object_site" ctrlrange="-1 1" gear="0 0 0 0 0 0"/>
  </actuator>

  <keyframe>
    <key name="home" qpos="{qpos_home}"/>
  </keyframe>
</mujoco>
"""


def make_pose_from_tcp() -> np.ndarray:
    from bimanual_lab.panda_kinematics import T_7E
    return T_7E.copy()


def build_dual_panda_peg_hole_xml(
    radial_clearance: float = 0.0005,
    n_wedges: int = 48,
    peg_radius: float = 0.020,
    peg_length: float = 0.110,
    hole_depth: float = 0.070,
    chamfer_width: float = 0.0015,
) -> str:
    """MJCF for Lab 07: Dual Franka Panda + Cylindrical Peg + 48-Wedge Chamfered Hole Fixture.

    Geometry details (matching `CTS_PPO_design_v2.md` Sec. 3 & `design.md` Lab 07):
    - At `home`, object frame O (placed at the peg's bottom tip!) is at z = 0.37637165 m,
      hovering 26.4 mm directly above the hole's top rim at z_hole_top = 0.350 m.
    - Hole inner radius R_hole = peg_radius + radial_clearance (default 20.5 mm for 0.5 mm clearance).
    - N = 48 vertical wall box wedges arranged around the hole axis with inner face tangent to R_hole,
      plus N = 48 45-degree chamfer wedges flaring from R_hole to R_hole + chamfer_width!
    """
    q_a, p_a = pose_to_quat_pos(DEFAULT_T_WA)
    q_b, p_b = pose_to_quat_pos(DEFAULT_T_WB)
    arm_a_xml = panda_arm_xml_snippet("a", p_a, q_a)
    arm_b_xml = panda_arm_xml_snippet("b", p_b, q_b)
    act_a_xml = panda_torque_actuators_xml("a")
    act_b_xml = panda_torque_actuators_xml("b")

    T_WA_home = panda_fk_se3(PANDA_Q_HOME, DEFAULT_T_WA)
    T_WB_home = panda_fk_se3(PANDA_Q_HOME, DEFAULT_T_WB)
    grasp_mid = 0.5 * (T_WA_home[:3, 3] + T_WB_home[:3, 3])  # [0, 0, 0.50637165]
    half_span_y = float(T_WA_home[1, 3] - grasp_mid[1])

    # Place Object frame O right at the BOTTOM TIP of the cylindrical peg!
    # Handle bar sits at +0.130 m above the peg tip => peg tip z0 = 0.50637165 - 0.130 = 0.37637165 m.
    handle_z_in_obj = 0.130
    peg_tip_pos = grasp_mid - np.array([0.0, 0.0, handle_z_in_obj])

    T_7E = make_pose_from_tcp()
    T_W7a = T_WA_home @ pose_inv(T_7E)
    T_W7b = T_WB_home @ pose_inv(T_7E)
    T_WO = np.eye(4, dtype=np.float64)
    T_WO[:3, 3] = peg_tip_pos

    qa_rel, pa_rel = pose_to_quat_pos(pose_inv(T_W7a) @ T_WO)
    qb_rel, pb_rel = pose_to_quat_pos(pose_inv(T_W7b) @ T_WO)
    relpose_a = f"{_fmt_vec(pa_rel, 10)} {_fmt_vec(qa_rel, 10)}"
    relpose_b = f"{_fmt_vec(pb_rel, 10)} {_fmt_vec(qb_rel, 10)}"

    # Build N-wedge cylindrical hole + 45-degree chamfer with top rim at z_hole = 0.350 m
    z_hole_top = 0.350
    r_hole = peg_radius + radial_clearance
    wall_thick = 0.018
    half_wall_t = 0.5 * wall_thick
    half_wall_z = 0.5 * hole_depth
    # Circumscribed tangential half-width so adjacent wedges overlap seamlessly with zero gaps:
    tan_half = (r_hole + wall_thick) * np.tan(np.pi / n_wedges)

    wedge_lines = []
    chamfer_diag_half = 0.5 * chamfer_width * np.sqrt(2.0)
    chamfer_thick = 0.006

    for k in range(n_wedges):
        phi = 2.0 * np.pi * k / n_wedges
        c_phi, s_phi = np.cos(phi), np.sin(phi)
        Rz = so3_exp(np.array([0.0, 0.0, phi]))
        q_w = rot_to_quat(Rz)

        # Vertical bore wedge: inner -x face lies at radial distance r_hole from hole center
        r_center = r_hole + half_wall_t
        wx, wy = r_center * c_phi, r_center * s_phi
        wz = -chamfer_width - half_wall_z
        wedge_lines.append(
            f'      <geom name="hole_wall_{k:02d}" type="box" '
            f'pos="{wx:.7f} {wy:.7f} {wz:.7f}" quat="{_fmt_vec(q_w, 10)}" '
            f'size="{half_wall_t:.6f} {tan_half:.6f} {half_wall_z:.6f}" '
            f'rgba="0.34 0.39 0.46 1" friction="0.12 0.002 0.0001" condim="3"/>'
        )

        # 45-degree entry chamfer wedge at top rim z in [-chamfer_width, 0]:
        # Tilted by +45 deg around local y so its -x/+z normal points inward & upward [(-1)/sqrt2, 0, (+1)/sqrt2]!
        Ry_45 = so3_exp(np.array([0.0, +np.pi / 4.0, 0.0]))
        q_ch = rot_to_quat(Rz @ Ry_45)
        # Midpoint of chamfer face is at radial r_hole + 0.5*chamfer_width, z = -0.5*chamfer_width;
        # offset outward along normal (-c_phi/sqrt2, -s_phi/sqrt2, +1/sqrt2) by -0.5*chamfer_thick:
        rc_face = r_hole + 0.5 * chamfer_width + (0.5 * chamfer_thick) / np.sqrt(2.0)
        zc_face = -0.5 * chamfer_width - (0.5 * chamfer_thick) / np.sqrt(2.0)
        cx, cy = rc_face * c_phi, rc_face * s_phi
        wedge_lines.append(
            f'      <geom name="hole_chamfer_{k:02d}" type="box" '
            f'pos="{cx:.7f} {cy:.7f} {zc_face:.7f}" quat="{_fmt_vec(q_ch, 10)}" '
            f'size="{0.5 * chamfer_thick:.6f} {tan_half:.6f} {chamfer_diag_half:.6f}" '
            f'rgba="0.46 0.53 0.62 1" friction="0.10 0.002 0.0001" condim="3"/>'
        )

        # Flat top rim beside the chamfer (r >= r_hole + chamfer_width, top face at z = 0):
        rim_half_r = 0.5 * (wall_thick - chamfer_width)
        r_rim = r_hole + chamfer_width + rim_half_r
        rx, ry = r_rim * c_phi, r_rim * s_phi
        wedge_lines.append(
            f'      <geom name="hole_rim_{k:02d}" type="box" '
            f'pos="{rx:.7f} {ry:.7f} {-0.5 * chamfer_width:.7f}" quat="{_fmt_vec(q_w, 10)}" '
            f'size="{rim_half_r:.6f} {tan_half:.6f} {0.5 * chamfer_width:.6f}" '
            f'rgba="0.30 0.35 0.42 1" friction="0.45 0.005 0.0002" condim="3"/>'
        )

    wedges_xml = "\n".join(wedge_lines)
    pedestal_top = z_hole_top - chamfer_width - hole_depth
    pedestal_h = 0.5 * pedestal_top
    peg_half_len = 0.5 * peg_length
    peg_tip_str = _fmt_vec(peg_tip_pos, 10)
    qpos_home = f"{_fmt_vec(PANDA_Q_HOME)} {_fmt_vec(PANDA_Q_HOME)} {peg_tip_str} 1 0 0 0"

    return f"""<mujoco model="dual_panda_peg_hole">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="5"/>

  <visual>
    <headlight diffuse="0.72 0.72 0.74" ambient="0.36 0.36 0.40" specular="0.2 0.2 0.2"/>
    <rgba haze="0.10 0.12 0.16 1"/>
    <global azimuth="140" elevation="-20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.15 0.19 0.25" rgb2="0.06 0.08 0.11" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.22 0.25 0.30" rgb2="0.17 0.20 0.24"/>
    <material name="grid_mat" texture="grid" texrepeat="6 6" reflectance="0.08"/>
  </asset>

  <worldbody>
    <light pos="0.8 -0.6 2.0" dir="-0.3 0.2 -1" directional="true" diffuse="0.85 0.85 0.85"/>
    <geom name="floor" type="plane" size="1.8 1.8 0.05" material="grid_mat" contype="1" conaffinity="1"/>

{arm_a_xml}

{arm_b_xml}

    <!-- Bimanual Peg-Carrier Yoke: Frame O is at the Peg Bottom Tip! -->
    <body name="peg_object" pos="{peg_tip_str}" quat="1 0 0 0">
      <freejoint name="peg_freejoint"/>
      <inertial pos="0 0 0.085" mass="0.65" diaginertia="0.0042 0.0015 0.0038"/>
      <!-- Precision machined cylindrical peg (radius = {peg_radius*1000:.1f} mm, length = {peg_length*1000:.1f} mm) -->
      <geom name="peg_shaft" type="cylinder" pos="0 0 {peg_half_len:.6f}" size="{peg_radius:.6f} {peg_half_len:.6f}"
            rgba="0.94 0.76 0.20 1" friction="0.12 0.002 0.0001" condim="3" contype="1" conaffinity="1"/>
      <!-- Crossbar yoke connecting the peg top to Arm A and Arm B grippers -->
      <geom name="peg_riser" type="cylinder" fromto="0 0 {peg_length:.6f} 0 0 {handle_z_in_obj:.6f}" size="0.015"
            rgba="0.82 0.66 0.22 1" contype="0" conaffinity="0"/>
      <geom name="peg_crossbar" type="capsule" fromto="0 -{half_span_y:.8f} {handle_z_in_obj:.6f} 0 {half_span_y:.8f} {handle_z_in_obj:.6f}"
            size="0.013" rgba="0.86 0.70 0.24 1" contype="0" conaffinity="0"/>
      <site name="object_site" pos="0 0 0" size="0.008" rgba="0.1 1 0.3 1"/>
      <site name="grasp_site_a" pos="0 {half_span_y:.8f} {handle_z_in_obj:.6f}" size="0.010" rgba="0.2 0.6 1 1"/>
      <site name="grasp_site_b" pos="0 -{half_span_y:.8f} {handle_z_in_obj:.6f}" size="0.010" rgba="1 0.5 0.2 1"/>
    </body>

    <!-- {n_wedges}-Wedge Cylindrical Hole Fixture (clearance = {radial_clearance*1000:.2f} mm, 45-deg chamfer) -->
    <body name="hole_fixture" pos="0 0 {z_hole_top:.6f}" quat="1 0 0 0">
      <site name="hole_site" pos="0 0 0" size="0.010" rgba="1 0.2 0.2 1"/>
      <geom name="hole_bottom" type="cylinder" pos="0 0 {-chamfer_width - hole_depth - 0.010:.6f}" size="{r_hole + wall_thick:.6f} 0.010"
            rgba="0.24 0.28 0.34 1" friction="0.15 0.002 0.0001"/>
      <geom name="hole_pedestal" type="box" pos="0 0 {-z_hole_top + pedestal_h:.6f}" size="0.085 0.085 {pedestal_h:.6f}"
            rgba="0.20 0.23 0.28 1" contype="0" conaffinity="0"/>
{wedges_xml}
    </body>
  </worldbody>

  <equality>
    <weld name="grasp_a" body1="panda_a_link7" body2="peg_object" relpose="{relpose_a}" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
    <weld name="grasp_b" body1="panda_b_link7" body2="peg_object" relpose="{relpose_b}" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
  </equality>

  <actuator>
{act_a_xml}
{act_b_xml}
  </actuator>

  <keyframe>
    <key name="home" qpos="{qpos_home}"/>
  </keyframe>
</mujoco>
"""


def write_all_static_assets(assets_dir: Path | None = None) -> dict[str, Path]:
    """Generate and write all static MJCF files into `assets/`."""
    out_dir = ASSETS_DIR if assets_dir is None else Path(assets_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "single_panda": out_dir / "single_panda.xml",
        "planar_bimanual": out_dir / "planar_bimanual.xml",
        "dual_panda_bar": out_dir / "dual_panda_bar.xml",
        "dual_panda_peg_hole": out_dir / "dual_panda_peg_hole.xml",
    }
    files["single_panda"].write_text(build_single_panda_xml(), encoding="utf-8")
    files["planar_bimanual"].write_text(build_planar_bimanual_xml(), encoding="utf-8")
    files["dual_panda_bar"].write_text(build_dual_panda_bar_xml(), encoding="utf-8")
    files["dual_panda_peg_hole"].write_text(
        build_dual_panda_peg_hole_xml(radial_clearance=0.0005, n_wedges=48), encoding="utf-8"
    )
    return files
