"""Autograder tests for Lab 03: Cooperative Dual Task-Space (CDTS) & Coupled Jacobians."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bimanual_lab.cdts import default_grasp_offsets
from bimanual_lab.cga32 import extract_point_pair_endpoints
from bimanual_lab.panda_kinematics import PANDA_Q_HOME, finite_diff_jacobian
from bimanual_lab.physics_sim import load_lab_module
from bimanual_lab.se3 import pose_inv, se3_log

LAB03_DIR = Path(__file__).resolve().parents[1] / "labs" / "lab03_cdts_kinematics"


def test_lab03_cdts_poses_and_coop_pointpair() -> None:
    lab = load_lab_module(LAB03_DIR)
    q0 = np.concatenate([PANDA_Q_HOME, PANDA_Q_HOME])
    T_AO, T_BO, T_O_expected = default_grasp_offsets(q0)

    poses = lab.cdts_poses(q0, T_AO, T_BO)
    np.testing.assert_allclose(poses["T_r"], pose_inv(poses["T_B"]) @ poses["T_A"], atol=1e-10)
    np.testing.assert_allclose(poses["T_O"], T_O_expected, atol=1e-10)

    PP = lab.coop_pointpair(q0)
    p1, p2 = extract_point_pair_endpoints(PP)
    pA, pB = poses["T_A"][:3, 3], poses["T_B"][:3, 3]
    err_direct = np.linalg.norm(p1 - pA) + np.linalg.norm(p2 - pB)
    err_swapped = np.linalg.norm(p1 - pB) + np.linalg.norm(p2 - pA)
    assert min(err_direct, err_swapped) < 1e-7


def test_lab03_coupled_jacobians_vs_finite_differences() -> None:
    lab = load_lab_module(LAB03_DIR)
    rng = np.random.default_rng(303)
    q0 = np.concatenate([PANDA_Q_HOME, PANDA_Q_HOME])
    T_AO, T_BO, _ = default_grasp_offsets(q0)

    T_r0 = lab.cdts_poses(q0, T_AO, T_BO)["T_r"]
    for _ in range(5):
        # Sample random joint configuration and project onto the grasp manifold M (T_r(q) == T_r0)
        # where T_A(q) @ T_AO == T_B(q) @ T_BO holds physically!
        q = q0 + rng.uniform(-0.25, 0.25, size=14)
        for _ in range(8):
            e_r = se3_log(pose_inv(T_r0) @ lab.cdts_poses(q)["T_r"])
            q = q - np.linalg.pinv(lab.relative_jacobian_Jr(q)) @ e_r
        poses_q = lab.cdts_poses(q, T_AO, T_BO)

        Jr_ana = lab.relative_jacobian_Jr(q)
        Jr_num = finite_diff_jacobian(
            lambda q_: se3_log(pose_inv(poses_q["T_r"]) @ lab.cdts_poses(q_)["T_r"]), q
        )
        np.testing.assert_allclose(Jr_ana, Jr_num, atol=1e-6)

        Jo_ana = lab.object_jacobian_Jo(q, T_AO, T_BO)
        Jo_num = finite_diff_jacobian(
            lambda q_: se3_log(pose_inv(poses_q["T_O"]) @ lab.cdts_poses(q_, T_AO, T_BO)["T_O"]), q
        )
        np.testing.assert_allclose(Jo_ana, Jo_num, atol=1e-6)

        JP_ana = lab.coop_pointpair_jacobian(q)
        JP_num = finite_diff_jacobian(lab.coop_pointpair, q)
        np.testing.assert_allclose(JP_ana, JP_num, atol=1e-6)


def test_lab03_wrench_duality_and_bar_lift_cooperation() -> None:
    lab = load_lab_module(LAB03_DIR)
    q = np.concatenate([PANDA_Q_HOME, PANDA_Q_HOME])
    T_AO, T_BO, _ = default_grasp_offsets(q)
    J_o = lab.object_jacobian_Jo(q, T_AO, T_BO)
    J_r = lab.relative_jacobian_Jr(q)

    W_o = np.array([5.0, -3.0, 12.0, 0.4, -0.2, 0.1])
    W_r = np.array([0.0, 18.0, 0.0, 0.0, 0.0, 0.0])
    dq = np.linspace(-0.3, 0.4, 14)
    tau = lab.cdts_wrench_torques(J_o, J_r, W_o, W_r)
    power_joints = float(tau @ dq)
    power_task = float(W_o @ (J_o @ dq) + W_r @ (J_r @ dq))
    assert abs(power_joints - power_task) < 1e-10

    sim = lab.simulate_independent_vs_cdts_bar_lift()
    assert sim["grasp_err_independent_m"][-1] > 0.02
    assert sim["grasp_err_cdts_m"][-1] < 1e-5
