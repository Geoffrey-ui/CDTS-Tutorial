"""Lab 07 Reference Solution: 48-Wedge Sagitta, Spin-Invariant Hole Error, & Bimanual Insertion."""

from __future__ import annotations

import mujoco
import numpy as np

from bimanual_lab.assets_builder import build_dual_panda_peg_hole_xml, polygon_sagitta
from bimanual_lab.cdts import (
    cdts_poses_se3,
    default_grasp_offsets,
    prioritized_cdts_velocity,
    scale_joint_velocity_uniform,
)
from bimanual_lab.panda_kinematics import PANDA_KD, PANDA_KP, PANDA_Q_MID
from bimanual_lab.physics_sim import (
    MinJerkScrewReference,
    estimate_external_contact_wrench_tared,
    se3_log_hole_error,
    spin_invariant_hole_error,
    step_1khz_interpolated_ff_impedance,
)
from bimanual_lab.se3 import make_pose, pose_inv, se3_log, so3_exp


def compute_spin_invariant_hole_error(T_WH: np.ndarray, T_WO: np.ndarray) -> np.ndarray:
    """6D spin-invariant peg-in-hole alignment error e_align in Hole frame H."""
    return spin_invariant_hole_error(T_WH, T_WO)


def evaluate_min_jerk_screw(
    T_start: np.ndarray, T_goal: np.ndarray, t: float, duration: float
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate minimum-jerk geodesic SE(3) reference (T_ref(t), nu_ref_body(t)) at time t."""
    return MinJerkScrewReference(T_start, T_goal, duration).evaluate(t)


def analyze_jammed_wrench(
    tared_wrench_history: np.ndarray,
    z_tip_final: float,
    z_rim: float = 0.350,
    jam_force_thresh_N: float = 35.0,
) -> dict[str, float | bool | np.ndarray]:
    """Detect rim jam and extract tactile hole-search direction from tared contact wrench F_ext_hat!"""
    w = np.asarray(tared_wrench_history, dtype=np.float64)
    force_norms = np.linalg.norm(w[:, :3], axis=1)
    idx_peak = int(np.argmax(force_norms))
    peak_force_N = float(force_norms[idx_peak])
    insertion_depth_mm = max(0.0, float((z_rim - z_tip_final) * 1000.0))
    jammed = bool((peak_force_N > jam_force_thresh_N) and (insertion_depth_mm < 15.0))

    # Tipping moment m = r_contact x [0, 0, fz] = [y_c * fz, -x_c * fz, 0]:
    # Contacted rim edge is at r_c ~ [-m_y, +m_x], so true hole center lies in the OPPOSITE direction [+m_y, -m_x]?
    # Wait: let's check! If hole is shifted by (+dx, 0) (+x!), then peg at (0, 0) hits the hole's -x rim
    # at r_c = (-R_peg, 0)! Then r_c x [0, 0, +fz] = [0, -(-R_peg)*fz, 0] = [0, +R_peg*fz, 0] => m_y > 0!
    # And the true hole center is at (+dx, 0) (+x!), which IS [+m_y, -m_x]!!
    mx, my = float(w[idx_peak, 3]), float(w[idx_peak, 4])
    raw_dir = np.array([+my, -mx], dtype=np.float64)
    norm_d = float(np.linalg.norm(raw_dir))
    search_dir_xy = raw_dir / norm_d if norm_d > 1e-6 else np.zeros(2, dtype=np.float64)

    return {
        "peak_force_N": peak_force_N,
        "insertion_depth_mm": insertion_depth_mm,
        "jammed": jammed,
        "search_dir_xy": search_dir_xy,
    }


def compare_spin_invariance_curve(lateral_offset_m: float = 0.005) -> dict[str, np.ndarray]:
    """Sweep peg axial spin phi_z in [-pi, pi] at a fixed 5 mm lateral offset and compare errors."""
    phis = np.linspace(-np.pi, np.pi, 73)
    T_WH = np.eye(4, dtype=np.float64)
    err_se3_xy, err_spin_inv_xy = [], []

    for phi in phis:
        R_spin = so3_exp(np.array([0.0, 0.0, float(phi)]))
        T_WO = make_pose(R_spin, np.array([lateral_offset_m, 0.0, 0.02]))
        e_log = se3_log_hole_error(T_WH, T_WO)
        e_inv = compute_spin_invariant_hole_error(T_WH, T_WO)
        err_se3_xy.append(float(np.linalg.norm(e_log[:2])))
        err_spin_inv_xy.append(float(np.linalg.norm(e_inv[:2])))

    return {
        "phi_rad": phis,
        "se3_log_xy_mm": np.array(err_se3_xy) * 1000.0,
        "spin_inv_xy_mm": np.array(err_spin_inv_xy) * 1000.0,
    }


def run_bimanual_insertion_episode(
    hole_offset_xy_m: tuple[float, float] = (0.0, 0.0),
    hole_tilt_deg: float = 0.0,
    radial_clearance_m: float = 0.0005,
    duration_s: float = 2.0,
) -> dict[str, np.ndarray | dict]:
    """Run deterministic CDTS bimanual peg-in-hole insertion in MuJoCo (`dt = 1 ms`, 48 wedges)."""
    xml_str = build_dual_panda_peg_hole_xml(radial_clearance=radial_clearance_m, n_wedges=48)
    model = mujoco.MjModel.from_xml_string(xml_str)

    hole_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hole_fixture")
    model.body_pos[hole_bid, 0] = float(hole_offset_xy_m[0])
    model.body_pos[hole_bid, 1] = float(hole_offset_xy_m[1])
    if abs(hole_tilt_deg) > 1e-6:
        from bimanual_lab.se3 import rot_to_quat
        R_tilt = so3_exp(np.array([0.0, np.radians(hole_tilt_deg), 0.0]))
        model.body_quat[hole_bid] = rot_to_quat(R_tilt)

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    peg_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "peg_object")
    q_init = data.qpos[:14].copy()
    T_O_init = np.eye(4, dtype=np.float64)
    T_O_init[:3, :3] = data.xmat[peg_bid].reshape(3, 3)
    T_O_init[:3, 3] = data.xpos[peg_bid].copy()

    T_AO, T_BO, _ = default_grasp_offsets(q_init, T_WO_init=T_O_init)
    T_r0 = cdts_poses_se3(q_init, T_AO, T_BO)["T_r"]

    T_goal = T_O_init.copy()
    T_goal[2, 3] = 0.292

    decim = 20
    dt_ctrl = decim * float(model.opt.timestep)
    n_steps = int(round(duration_s / dt_ctrl))
    move_duration = 1.45

    q_des = q_init.copy()
    q_mid14 = np.concatenate([PANDA_Q_MID, PANDA_Q_MID])

    times, z_tip_hist, wrench_hist = [], [], []

    for k in range(n_steps):
        t = k * dt_ctrl
        T_ref, nu_ref_b = evaluate_min_jerk_screw(T_O_init, T_goal, t, move_duration)

        q_meas = data.qpos[:14].copy()
        q_des = np.clip(q_des, q_meas - 0.014, q_meas + 0.014)

        poses = cdts_poses_se3(q_meas, T_AO, T_BO)
        e_r = se3_log(pose_inv(T_r0) @ poses["T_r"])
        e_align = compute_spin_invariant_hole_error(T_ref, poses["T_O"])
        R_ref_O = pose_inv(poses["T_O"])[:3, :3] @ T_ref[:3, :3]
        e_body = np.concatenate([R_ref_O @ (-e_align[:3]), R_ref_O @ (-e_align[3:6])])

        nu_r = -14.0 * e_r
        nu_o = nu_ref_b + 6.5 * e_body
        q_dot_raw, _ = prioritized_cdts_velocity(
            q_meas, nu_r=nu_r, nu_o=nu_o, q_dot_posture=-0.3 * (q_meas - q_mid14), T_AO=T_AO, T_BO=T_BO
        )
        q_dot_cmd, _ = scale_joint_velocity_uniform(q_dot_raw)

        q_des = step_1khz_interpolated_ff_impedance(
            model,
            data,
            q_des,
            q_dot_cmd,
            decimation=decim,
            kp=np.concatenate([PANDA_KP, PANDA_KP]),
            kd=np.concatenate([PANDA_KD, PANDA_KD]),
        )
        mujoco.mj_forward(model, data)

        F_ext = estimate_external_contact_wrench_tared(model, data, obj_body_name="peg_object")
        times.append(t + dt_ctrl)
        z_tip_hist.append(float(data.xpos[peg_bid, 2]))
        wrench_hist.append(F_ext)

    wrench_arr = np.array(wrench_hist)
    z_arr = np.array(z_tip_hist)
    diag = analyze_jammed_wrench(wrench_arr, float(z_arr[-1]), z_rim=0.350)
    return {
        "time": np.array(times),
        "z_tip_m": z_arr,
        "tared_wrench": wrench_arr,
        "diagnostics": diag,
    }


__all__ = [
    "polygon_sagitta",
    "compute_spin_invariant_hole_error",
    "se3_log_hole_error",
    "evaluate_min_jerk_screw",
    "analyze_jammed_wrench",
    "compare_spin_invariance_curve",
    "run_bimanual_insertion_episode",
]
