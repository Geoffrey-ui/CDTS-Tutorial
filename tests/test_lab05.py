"""Autograder tests for Lab 05: 3-Tier Task-Priority DLS, Uniform Velocity Scaling, & 1 kHz Physics."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bimanual_lab.cdts import default_grasp_offsets, relative_jacobian_Jr
from bimanual_lab.panda_kinematics import PANDA_DQ_MAX, PANDA_Q_HOME
from bimanual_lab.physics_sim import load_lab_module

LAB05_DIR = Path(__file__).resolve().parents[1] / "labs" / "lab05_priority_physics"


def test_lab05_strict_priority_and_uniform_velocity_scaling() -> None:
    lab = load_lab_module(LAB05_DIR)
    q0 = np.concatenate([PANDA_Q_HOME, PANDA_Q_HOME])
    T_AO, T_BO, _ = default_grasp_offsets(q0)
    J_r = relative_jacobian_Jr(q0)

    # Aggressive object command + nullspace command with nu_r = 0 (strictly locked grasp!)
    nu_r = np.zeros(6)
    nu_o = np.array([2.2, -1.5, 1.8, 0.5, -0.4, 0.3])
    q_null = np.linspace(-2.0, 2.0, 14)

    q_dot_raw, info = lab.prioritized_dls_solver(q0, nu_r, nu_o, q_null, T_AO, T_BO)
    assert info["sigma_min"] > 0.05
    assert np.linalg.norm(J_r @ q_dot_raw - nu_r) < 1e-6

    # Elementwise clip breaks null(J_r), while uniform scalar scaling keeps J_r q_dot == 0 (< 1e-6)!
    q_clip = lab.clip_joint_velocity_elementwise(q_dot_raw)
    q_scaled, s_vel = lab.scale_velocity_uniform(q_dot_raw)

    assert s_vel < 1.0, "Aggressive twist should trigger velocity scaling s_vel < 1"
    v_lim = np.concatenate([PANDA_DQ_MAX, PANDA_DQ_MAX])
    assert np.all(np.abs(q_scaled) <= v_lim + 1e-9)
    assert np.linalg.norm(J_r @ q_clip - nu_r) > 1e-2
    assert np.linalg.norm(J_r @ q_scaled - nu_r) < 1e-6


def test_lab05_closed_chain_1khz_ff_vs_zoh_internal_force() -> None:
    lab = load_lab_module(LAB05_DIR)
    res = lab.run_closed_chain_figure8_comparison(n_outer_steps=75, decimation=40)
    peak_zoh = float(np.max(res["zoh"]["internal_force_N"]))
    peak_ff = float(np.max(res["ff_1khz"]["internal_force_N"]))

    assert peak_zoh > 25.0, f"Expected ZOH PD internal force leak > 25 N, got {peak_zoh:.2f} N"
    assert peak_ff < 5.0, f"Expected 1 kHz FF internal force < 5 N, got {peak_ff:.2f} N"
