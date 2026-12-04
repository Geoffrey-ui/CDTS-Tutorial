"""Autograder tests for Lab 06: CGA Gauss-Newton IK (Point & Circle) and 100 Hz MPC Plate Balancing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bimanual_lab.cdts import cdts_motors_cga
from bimanual_lab.panda_kinematics import PANDA_Q_HOME
from bimanual_lab.physics_sim import load_lab_module

LAB06_DIR = Path(__file__).resolve().parents[1] / "labs" / "lab06_optimal_control"


def test_lab06_emergent_closest_arm_point_reaching() -> None:
    lab = load_lab_module(LAB06_DIR)
    q0 = np.concatenate([PANDA_Q_HOME, PANDA_Q_HOME])

    # Target on +y side (closer to Arm A at y = +0.52 m)
    tgt_left = np.array([0.10, +0.26, 0.46])
    q_sol_A, _ = lab.solve_gauss_newton_ik(lambda q_: lab.point_reaching_residual(q_, tgt_left), q0)
    res_A = float(np.linalg.norm(lab.point_reaching_residual(q_sol_A, tgt_left)[0]))
    assert res_A < 1e-5
    assert np.linalg.norm(q_sol_A[:7] - q0[:7]) > 4.0 * np.linalg.norm(q_sol_A[7:] - q0[7:])

    # Target on -y side (closer to Arm B at y = -0.52 m)
    tgt_right = np.array([0.10, -0.26, 0.46])
    q_sol_B, _ = lab.solve_gauss_newton_ik(lambda q_: lab.point_reaching_residual(q_, tgt_right), q0)
    res_B = float(np.linalg.norm(lab.point_reaching_residual(q_sol_B, tgt_right)[0]))
    assert res_B < 1e-5
    assert np.linalg.norm(q_sol_B[7:] - q0[7:]) > 4.0 * np.linalg.norm(q_sol_B[:7] - q0[:7])


def test_lab06_cooperative_circle_rim_grasping() -> None:
    lab = load_lab_module(LAB06_DIR)
    q0 = np.concatenate([PANDA_Q_HOME, PANDA_Q_HOME])
    C_rim = lab.span_circle(
        np.array([0.14, 0.0, 0.48]),
        np.array([0.0, +0.14, 0.48]),
        np.array([-0.14, 0.0, 0.48]),
    )
    M_r0 = cdts_motors_cga(q0)["M_r"]
    q_sol, hist = lab.solve_constrained_gauss_newton_ik(
        lambda q_: lab.cga_relative_motor_residual(q_, M_r0),
        lambda q_: lab.circle_containment_residual(q_, C_rim),
        q0,
    )
    res_circ = float(np.linalg.norm(lab.circle_containment_residual(q_sol, C_rim)[0]))
    assert res_circ < 1e-5, f"Circle containment residual too large: {res_circ}"


def test_lab06_100hz_mpc_compliant_plate_balancing_under_15N_push() -> None:
    lab = load_lab_module(LAB06_DIR)
    mpc = lab.run_plate_balancing_push_experiment(push_force_N=15.0, duration_s=1.4)
    max_tilt = float(np.max(mpc["tilt_deg"]))
    max_shift_cm = float(np.max(np.abs(mpc["tray_x_m"])) * 100.0)
    assert max_tilt < 2.0, f"Tray tilted {max_tilt:.2f} deg >= 2.0 deg under 15 N push!"
    assert max_shift_cm > 0.5, "Tray should compliantly shift laterally when Arm A is pushed!"
