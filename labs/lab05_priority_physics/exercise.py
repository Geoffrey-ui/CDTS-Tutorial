"""Lab 05 Student Exercise: 3-Tier Task-Priority DLS, Uniform Velocity Scaling, & 1 kHz Closed-Chain Physics.

Run `pytest tests/test_lab05.py` to verify grasp preservation under scaling and < 5 N internal weld force!
"""

from __future__ import annotations

import mujoco
import numpy as np

from bimanual_lab.assets_builder import ASSETS_DIR
from bimanual_lab.cdts import (
    cdts_poses_se3,
    clip_joint_velocity_elementwise,
    damped_pinv,
    default_grasp_offsets,
    object_jacobian_Jo,
    relative_jacobian_Jr,
)
from bimanual_lab.panda_kinematics import (
    DEFAULT_T_WA,
    DEFAULT_T_WB,
    PANDA_DQ_MAX,
    PANDA_KD,
    PANDA_KP,
    PANDA_Q_HOME,
    PANDA_Q_MID,
)
from bimanual_lab.physics_sim import extract_weld_wrenches
from bimanual_lab.se3 import pose_inv, se3_log


def prioritized_dls_solver(
    q14: np.ndarray,
    nu_r: np.ndarray,
    nu_o: np.ndarray,
    q_dot_null: np.ndarray | None = None,
    T_AO: np.ndarray | None = None,
    T_BO: np.ndarray | None = None,
    lambda_max: float = 0.06,
    sigma_thresh: float = 0.05,
) -> tuple[np.ndarray, dict[str, float]]:
    """Strict 3-Tier Hierarchical Task-Priority CDTS Velocity Solver.

    Tier 1 (Highest -- Grasp):   q_dot_1 = J_r^# nu_r,   N_r = I_14 - J_r^# J_r
    Tier 2 (Medium  -- Object):  q_dot_2 = q_dot_1 + N_r @ (J_o N_r)^# @ (nu_o - J_o @ q_dot_1)
    Tier 3 (Lowest  -- Posture): q_dot   = q_dot_2 + N_ro @ q_dot_null,  where N_ro = N_r (I - (J_o N_r)^# (J_o N_r))

    Hint: Use `damped_pinv(J, lambda_max, sigma_thresh)` from `bimanual_lab.cdts`!
    Returns `(q_dot, {"sigma_min": min(sigma_r, sigma_o)})`.
    """
    if T_AO is None or T_BO is None:
        T_AO, T_BO, _ = default_grasp_offsets(T_WA=DEFAULT_T_WA, T_WB=DEFAULT_T_WB)
    # TODO(student): Implement the 3-tier strict priority solver (~15 lines).
    raise NotImplementedError("TODO(student): Implement prioritized_dls_solver in Lab 05 exercise.py")


def scale_velocity_uniform(
    q_dot: np.ndarray, v_max: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    """Uniform directional velocity scaling s_vel * q_dot keeping q_dot inside null(J_r)!

    Hint: Compute `ratios = np.abs(q_dot) / v_max`. If `np.max(ratios) > 1.0`, set
    `s_vel = 1.0 / np.max(ratios)`, else `1.0`. Return `(s_vel * q_dot, s_vel)`.
    """
    q_dot = np.asarray(q_dot, dtype=np.float64)
    limit = np.concatenate([PANDA_DQ_MAX, PANDA_DQ_MAX]) if v_max is None else np.asarray(v_max, dtype=np.float64)
    # TODO(student): Implement uniform directional scaling (~5 lines).
    raise NotImplementedError("TODO(student): Implement scale_velocity_uniform in Lab 05 exercise.py")


def compute_1khz_ff_substep_torques(
    q_des: np.ndarray,
    q_meas: np.ndarray,
    dq_meas: np.ndarray,
    q_dot_cmd: np.ndarray,
    qfrc_bias: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
) -> np.ndarray:
    """Compute 1 kHz joint impedance torque with velocity feed-forward and bias compensation:

        tau = kp * (q_des - q_meas) + kd * (q_dot_cmd - dq_meas) + qfrc_bias
    """
    # TODO(student): Implement the 1 kHz feed-forward impedance torque law (1 line!).
    raise NotImplementedError("TODO(student): Implement compute_1khz_ff_substep_torques in Lab 05 exercise.py")


def run_closed_chain_figure8_comparison(
    n_outer_steps: int = 75, decimation: int = 40
) -> dict[str, np.ndarray]:
    """Compare 25 Hz Zero-Order Hold PD vs 1 kHz Interpolated Feed-Forward Impedance in MuJoCo!

    Executes a brisk bimanual 3D figure-8 object trajectory (`dt_ctrl = 0.04 s`, `dt_phys = 0.001 s`)
    and records internal weld squeezing force ||W_internal||, grasp error ||e_r||, sigma_min, and s_vel.
    """
    xml_path = str(ASSETS_DIR / "dual_panda_bar.xml")
    kp14 = np.concatenate([PANDA_KP, PANDA_KP])
    kd14 = np.concatenate([PANDA_KD, PANDA_KD])
    q_mid14 = np.concatenate([PANDA_Q_MID, PANDA_Q_MID])

    def _simulate(mode: str) -> dict[str, np.ndarray]:
        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)

        q_init = data.qpos[:14].copy()
        T_AO, T_BO, T_O0 = default_grasp_offsets(q_init)
        T_r0 = cdts_poses_se3(q_init, T_AO, T_BO)["T_r"]
        q_des = q_init.copy()

        dt_sub = float(model.opt.timestep)
        dt_ctrl = decimation * dt_sub

        times, f_int_hist, er_hist, smin_hist, svel_hist = [], [], [], [], []
        omega = 2.0 * np.pi * 0.40

        for step_idx in range(n_outer_steps):
            t = step_idx * dt_ctrl
            # Smooth C^1 start envelope so initial velocity at t=0 is 0 (zero impulse artifact!)
            s_env = min(1.0, t / 0.50)
            env = s_env * s_env * (3.0 - 2.0 * s_env)
            denv = (6.0 * s_env * (1.0 - s_env) / 0.50) if t < 0.50 else 0.0

            q_ref_kin = q_des if mode == "1khz_ff" else data.qpos[:14].copy()
            poses = cdts_poses_se3(q_ref_kin, T_AO, T_BO)

            # Smooth figure-8 in the (y, z) plane along the bar axis (one arm extends while partner flexes!)
            dy = 0.044 * np.sin(omega * t)
            dz = 0.028 * np.sin(2.0 * omega * t)
            vy = denv * dy + env * 0.044 * omega * np.cos(omega * t)
            vz = denv * dz + env * 0.028 * 2.0 * omega * np.cos(2.0 * omega * t)

            T_des = T_O0.copy()
            T_des[1, 3] += env * dy
            T_des[2, 3] += env * dz
            v_ff = np.array([0.0, vy, vz, 0.0, 0.0, 0.0])

            e_r = se3_log(pose_inv(T_r0) @ poses["T_r"])
            e_o = se3_log(pose_inv(poses["T_O"]) @ T_des)
            nu_r = -14.0 * e_r
            nu_o = v_ff + 6.0 * e_o
            q_dot_null = -0.2 * (q_ref_kin - q_mid14)

            q_dot_raw, info = prioritized_dls_solver(q_ref_kin, nu_r, nu_o, q_dot_null, T_AO, T_BO)
            q_dot_cmd, s_vel = scale_velocity_uniform(q_dot_raw)

            if mode == "zoh":
                # Naive 25 Hz Zero-Order Hold: discrete target jump q + dt_ctrl * q_dot, NO velocity feed-forward!
                q_step_target = q_des + dt_ctrl * q_dot_cmd
                q_des = q_step_target.copy()
                for _ in range(decimation):
                    mujoco.mj_forward(model, data)
                    data.ctrl[:14] = (
                        kp14 * (q_step_target - data.qpos[:14])
                        - kd14 * data.qvel[:14]
                        + data.qfrc_bias[:14]
                    )
                    mujoco.mj_step(model, data)
            else:
                for _ in range(decimation):
                    q_des = q_des + dt_sub * q_dot_cmd
                    mujoco.mj_forward(model, data)
                    data.ctrl[:14] = compute_1khz_ff_substep_torques(
                        q_des, data.qpos[:14], data.qvel[:14], q_dot_cmd, data.qfrc_bias[:14], kp14, kd14
                    )
                    mujoco.mj_step(model, data)

            mujoco.mj_forward(model, data)
            w_info = extract_weld_wrenches(model, data, obj_body_name="held_object")
            poses_meas = cdts_poses_se3(data.qpos[:14], T_AO, T_BO)
            er_meas = float(np.linalg.norm(se3_log(pose_inv(T_r0) @ poses_meas["T_r"])[:3]))

            times.append(t + dt_ctrl)
            f_int_hist.append(float(w_info["internal_force_norm"]))
            er_hist.append(er_meas)
            smin_hist.append(info["sigma_min"])
            svel_hist.append(s_vel)

        return {
            "time": np.array(times),
            "internal_force_N": np.array(f_int_hist),
            "grasp_err_m": np.array(er_hist),
            "sigma_min": np.array(smin_hist),
            "s_vel": np.array(svel_hist),
        }

    return {"zoh": _simulate("zoh"), "ff_1khz": _simulate("1khz_ff")}


__all__ = [
    "prioritized_dls_solver",
    "clip_joint_velocity_elementwise",
    "scale_velocity_uniform",
    "compute_1khz_ff_substep_torques",
    "run_closed_chain_figure8_comparison",
]
