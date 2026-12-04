"""Modular Closed-Chain MuJoCo Physics, 1 kHz Impedance, Wrench Telemetry, & Lab 07 Helpers.

Summarizes repeatable simulation, control-loop, wrench-decomposition, and exercise/solution
loading patterns so each lab focuses purely on the new geometric/control concept!
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import ModuleType

import mujoco
import numpy as np

from bimanual_lab.panda_kinematics import PANDA_KD, PANDA_KP
from bimanual_lab.se3 import make_pose, pose_inv, se3_exp, se3_log, skew


# ---------------------------------------------------------------------------
# 1. Dynamic Student Exercise / Reference Solution Loader (`USE_SOLUTION=0|1`)
# ---------------------------------------------------------------------------


def load_lab_module(lab_dir: str | Path, use_solution: bool | None = None) -> ModuleType:
    """Load `exercise.py` (default) or `solution.py` (when `USE_SOLUTION=1`) from a lab folder."""
    lab_path = Path(lab_dir).resolve()
    if use_solution is None:
        use_solution = os.environ.get("USE_SOLUTION", "0").strip() in ("1", "true", "True", "yes")
    target = lab_path / ("solution.py" if use_solution else "exercise.py")
    mod_name = f"{lab_path.name}_{target.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, target)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load lab module from {target}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 2. Virtual-Linkage Internal vs External Grasp Wrench Decomposition in MuJoCo
# ---------------------------------------------------------------------------


def extract_weld_wrenches(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    obj_body_name: str = "held_object",
) -> dict[str, np.ndarray | float]:
    """Decompose MuJoCo `<weld>` constraint forces into Net External vs Pure Internal Stress!

    Uses Williams & Khatib's (1993) Virtual Linkage Grasp Matrix G:
      - Net external wrench on object COM (world force + world torque): W_net = G @ [W_A; W_B]
      - Pure internal squeezing/pulling/bending stress: W_int = (I - G^+ G) @ [W_A; W_B]
        which produces ZERO net acceleration of the rigid object, measuring only how hard
        the two arms are fighting each other through the closed kinematic chain!
    """
    if data.nefc == 0:
        z6 = np.zeros(6, dtype=np.float64)
        return {"W_net": z6, "W_internal": z6.copy(), "internal_force_norm": 0.0}

    eq_a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_a")
    eq_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_b")
    body_obj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj_body_name)
    dof_adr = int(model.body_dofadr[body_obj])  # 6 DOFs of freejoint: [vx_W, vy_W, vz_W, wx_B, wy_B, wz_B]

    efc_J = data.efc_J.reshape(data.nefc, model.nv)
    efc_type = data.efc_type[: data.nefc]
    efc_id = data.efc_id[: data.nefc]
    efc_force = data.efc_force[: data.nefc]

    mask_a = (efc_type == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)) & (efc_id == eq_a)
    mask_b = (efc_type == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)) & (efc_id == eq_b)

    if not np.any(mask_a) or not np.any(mask_b):
        z6 = np.zeros(6, dtype=np.float64)
        return {"W_net": z6, "W_internal": z6.copy(), "internal_force_norm": 0.0}

    # Generalized 6D wrenches acting on the freejoint [f_world (3), tau_body (3)] from each weld:
    gen_a = efc_J[mask_a, dof_adr : dof_adr + 6].T @ efc_force[mask_a]
    gen_b = efc_J[mask_b, dof_adr : dof_adr + 6].T @ efc_force[mask_b]

    R_WO = data.xmat[body_obj].reshape(3, 3)
    p_WO = data.xpos[body_obj].copy()

    # Convert both wrenches to world-oriented frames at the grasp sites A and B:
    sid_a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "grasp_site_a")
    sid_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "grasp_site_b")
    r_A = data.site_xpos[sid_a] - p_WO
    r_B = data.site_xpos[sid_b] - p_WO

    f_A, tau_O_from_A = gen_a[:3], R_WO @ gen_a[3:6]
    f_B, tau_O_from_B = gen_b[:3], R_WO @ gen_b[3:6]
    # Pure moments at grasp points A and B: tau_O = r_i x f_i + m_i => m_i = tau_O - r_i x f_i
    m_A = tau_O_from_A - np.cross(r_A, f_A)
    m_B = tau_O_from_B - np.cross(r_B, f_B)

    W_A = np.concatenate([f_A, m_A])
    W_B = np.concatenate([f_B, m_B])
    w_stacked = np.concatenate([W_A, W_B])  # (12,)

    I3 = np.eye(3)
    Z3 = np.zeros((3, 3))
    G = np.block(
        [
            [I3, Z3, I3, Z3],
            [skew(r_A), I3, skew(r_B), I3],
        ]
    )  # (6, 12)
    G_pinv = np.linalg.pinv(G)
    w_int_12 = (np.eye(12) - G_pinv @ G) @ w_stacked
    W_net = G @ w_stacked

    # Express internal squeezing force + moment as the antisymmetric stress across the two hands:
    f_int = 0.5 * (w_int_12[:3] - w_int_12[6:9])
    m_int = 0.5 * (w_int_12[3:6] - w_int_12[9:12])
    W_internal = np.concatenate([f_int, m_int])
    return {
        "W_net": W_net,
        "W_internal": W_internal,
        "f_A": f_A,
        "f_B": f_B,
        "internal_force_norm": float(np.linalg.norm(f_int)),
        "internal_wrench_norm": float(np.linalg.norm(W_internal)),
    }


def estimate_external_contact_wrench_tared(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    obj_body_name: str = "peg_object",
) -> np.ndarray:
    """Estimate tared 6D external contact wrench F_ext_hat = [f_x, f_y, f_z, m_x, m_y, m_z] in World frame!

    In MuJoCo, the held peg is acted upon by:
      1. Weld grasp wrenches W_net from the two arms
      2. Gravity (m * g)
      3. External environment contact (hole chamfer / rim / bore walls)!
    At quasi-static speeds, subtracting gravity from -W_net (or directly reading MuJoCo's
    contact wrench balance) yields the clean tared external contact wrench felt by the arms!
    """
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj_body_name)
    mass = float(model.body_mass[body_id])
    g_vec = model.opt.gravity.copy()
    w_info = extract_weld_wrenches(model, data, obj_body_name=obj_body_name)
    # Quasi-static balance on object: W_weld_on_obj + W_contact_on_obj + [m*g, 0] ~= m * a_obj
    # => W_contact_on_obj ~= -(W_weld_on_obj + [m*g, 0])
    W_gravity = np.array([*(mass * g_vec), 0.0, 0.0, 0.0], dtype=np.float64)
    return -(w_info["W_net"] + W_gravity)


# ---------------------------------------------------------------------------
# 3. 25 Hz ZOH PD (Failure Demo) vs 1 kHz Interpolated Feed-Forward Impedance (Lab 05)
# ---------------------------------------------------------------------------


def step_zoh_pd_decimated(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q_dot_cmd: np.ndarray,
    decimation: int = 40,
    kp: np.ndarray | None = None,
    kd: np.ndarray | None = None,
) -> None:
    """FAILURE DEMO (Lab 05): Naive 25 Hz Zero-Order Hold step target WITHOUT velocity feed-forward.

    Steps `q_target = q_meas + q_dot_cmd * dt_ctrl` instantaneously at t=0 of the 40 ms window
    and damps against zero velocity (`-Kd * dq`). The discrete jump yanks both arms unevenly
    at the start of every 40 ms window and drags at the end, leaking > 25 N of internal weld force!
    """
    kp14 = np.concatenate([PANDA_KP, PANDA_KP]) if kp is None else np.asarray(kp, dtype=np.float64)
    kd14 = np.concatenate([PANDA_KD, PANDA_KD]) if kd is None else np.asarray(kd, dtype=np.float64)
    dt_sub = float(model.opt.timestep)
    dt_ctrl = decimation * dt_sub

    q_target = data.qpos[:14].copy() + dt_ctrl * np.asarray(q_dot_cmd, dtype=np.float64)
    for _ in range(decimation):
        mujoco.mj_forward(model, data)
        tau = kp14 * (q_target - data.qpos[:14]) - kd14 * data.qvel[:14] + data.qfrc_bias[:14]
        data.ctrl[:14] = tau
        mujoco.mj_step(model, data)


def step_1khz_interpolated_ff_impedance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q_des_state: np.ndarray,
    q_dot_cmd: np.ndarray,
    decimation: int = 40,
    kp: np.ndarray | None = None,
    kd: np.ndarray | None = None,
) -> np.ndarray:
    """FIX (Lab 05 & `CTS_PPO_design_v2.md` Sec. 5.6): 1 kHz Sub-Stepped Ramp + Velocity Feed-Forward!

    Linearly interpolates `q_d(k) = q_des_start + (k / M) * dt_ctrl * q_dot_cmd` at 1 kHz AND
    includes velocity feed-forward `Kd * (q_dot_cmd - dq)` plus Coriolis/gravity compensation.
    Returns updated `q_des_end` so consecutive 25 Hz windows join with C^0 continuity!
    """
    kp14 = np.concatenate([PANDA_KP, PANDA_KP]) if kp is None else np.asarray(kp, dtype=np.float64)
    kd14 = np.concatenate([PANDA_KD, PANDA_KD]) if kd is None else np.asarray(kd, dtype=np.float64)
    q_dot_cmd = np.asarray(q_dot_cmd, dtype=np.float64)
    dt_sub = float(model.opt.timestep)

    q_des = np.asarray(q_des_state, dtype=np.float64).copy()
    for _ in range(decimation):
        q_des = q_des + dt_sub * q_dot_cmd
        mujoco.mj_forward(model, data)
        tau = kp14 * (q_des - data.qpos[:14]) + kd14 * (q_dot_cmd - data.qvel[:14]) + data.qfrc_bias[:14]
        data.ctrl[:14] = tau
        mujoco.mj_step(model, data)

    return q_des


# ---------------------------------------------------------------------------
# 4. Lab 07 Capstone Helpers: Spin-Invariant Hole Error & Min-Jerk Screw Reference
# ---------------------------------------------------------------------------


def spin_invariant_hole_error(T_WH: np.ndarray, T_WO: np.ndarray) -> np.ndarray:
    """Spin-invariant 6D alignment error e_align in Hole frame H (`CTS_PPO_design_v2.md` Sec. 5.5).

    For a round cylindrical peg, spinning around the peg's symmetry axis z_O by phi_z in [-pi, pi]
    is physically irrelevant! Using `se3_log(T_WH^{-1} T_WO)` couples phi_z into lateral xy via
    G^{-1}(omega), inflating a pure 5 mm lateral offset by +57% (pi/2) at phi_z = pi!

    Instead, in SO(3) x R^3 hole coordinates T_HO = T_WH^{-1} T_WO:
      - Position error:    e_pos = p_HO = [px, py, pz]
      - Axis-tilt error:   e_rot = z_H x z_HO = [0,0,1] x [R_02, R_12, R_22] = [-R_12, +R_02, 0]
        (Wait: to drive z_HO -> z_H, the restoring angular velocity in frame H is z_HO x z_H,
         while the error vector e_align = [p_HO; -R_12, +R_02, 0] has -K * e_align = restoring twist
         because z_H x z_HO = [-R_12, +R_02, 0] and -([-R_12, R_02, 0]) = [R_12, -R_02, 0] = z_HO x z_H!)
    Let's verify that sign!
      Suppose peg tilts by +delta around x_H: Rx(+delta) has column 2 = [0, -sin(delta), cos(delta)].
      Then R_02 = 0, R_12 = -sin(delta) => [-R_12, +R_02, 0] = [+sin(delta), 0, 0] = +delta * e_x!
      So -K * e_rot = -K * delta * e_x, which rotates around -x_H back to 0! EXACT!
    """
    T_HO = pose_inv(T_WH) @ T_WO
    R_HO = T_HO[:3, :3]
    p_HO = T_HO[:3, 3]
    e_tilt = np.array([-R_HO[1, 2], +R_HO[0, 2], 0.0], dtype=np.float64)
    return np.concatenate([p_HO, e_tilt])


def se3_log_hole_error(T_WH: np.ndarray, T_WO: np.ndarray) -> np.ndarray:
    """Naive coupled SE(3) logarithm error se3_log(T_WH^{-1} T_WO) (inflates xy under z-spin!)."""
    return se3_log(pose_inv(T_WH) @ T_WO)


class MinJerkScrewReference:
    """Minimum-jerk SE(3) geodesic reference trajectory T_ref(t) (`CTS_PPO_design_v2.md` Sec. 5.7).

    Smoothly interpolates from T_start to T_goal over duration T_total with zero endpoint
    velocity and acceleration:
        s(tau)     = 10 tau^3 - 15 tau^4 + 6 tau^5
        s_dot(tau) = (30 tau^2 - 60 tau^3 + 30 tau^4) / T_total
    """

    def __init__(self, T_start: np.ndarray, T_goal: np.ndarray, duration: float) -> None:
        self.T_start = T_start.copy()
        self.T_goal = T_goal.copy()
        self.duration = max(float(duration), 1e-6)
        self.twist_body_total = se3_log(pose_inv(self.T_start) @ self.T_goal)

    def evaluate(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (T_ref(t), nu_ref_body(t)) at time t >= 0."""
        tau = float(np.clip(t / self.duration, 0.0, 1.0))
        s = 10.0 * (tau**3) - 15.0 * (tau**4) + 6.0 * (tau**5)
        s_dot = (30.0 * (tau**2) - 60.0 * (tau**3) + 30.0 * (tau**4)) / self.duration
        T_ref = self.T_start @ se3_exp(s * self.twist_body_total)
        nu_ref_body = s_dot * self.twist_body_total
        return T_ref, nu_ref_body
