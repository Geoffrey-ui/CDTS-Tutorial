"""Autograder tests for Lab 01: Unit Dual Quaternions, Hamilton Matrices, Screw Exp/Log, & Panda FK."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from bimanual_lab.assets_builder import ASSETS_DIR
from bimanual_lab.dual_quat import dq_from_pose, dq_to_pose
from bimanual_lab.panda_kinematics import PANDA_Q_MAX, PANDA_Q_MIN, finite_diff_jacobian
from bimanual_lab.physics_sim import load_lab_module
from bimanual_lab.se3 import se3_exp, se3_log

LAB01_DIR = Path(__file__).resolve().parents[1] / "labs" / "lab01_dual_quaternions"


def test_lab01_hamilton_and_manifold_constraints() -> None:
    lab = load_lab_module(LAB01_DIR)
    rng = np.random.default_rng(101)
    for _ in range(10):
        tw1 = rng.uniform(-1.5, 1.5, size=6)
        tw2 = rng.uniform(-1.5, 1.5, size=6)
        dq1 = lab.dq_exp(tw1)
        dq2 = lab.dq_exp(tw2)

        c1, c2 = lab.dq_manifold_constraints(dq1)
        assert abs(c1) < 1e-7, f"Unit norm constraint violated: c1={c1}"
        assert abs(c2) < 1e-7, f"Orthogonality constraint violated: c2={c2}"

        prod_plus = lab.hamilton_plus(dq1) @ dq2
        prod_minus = lab.hamilton_minus(dq2) @ dq1
        prod_mul = lab.dq_mul(dq1, dq2)
        np.testing.assert_allclose(prod_plus, prod_minus, atol=1e-10)
        np.testing.assert_allclose(prod_mul, prod_plus, atol=1e-10)


def test_lab01_exp_log_and_se3_consistency() -> None:
    lab = load_lab_module(LAB01_DIR)
    rng = np.random.default_rng(102)
    # Include pure translation (omega=0), general screws, and large rotations
    twists = [
        np.array([0.25, -0.15, 0.40, 0.0, 0.0, 0.0]),
        np.array([0.10, 0.20, -0.10, 0.0, 0.0, 2.95]),
        *[rng.uniform(-1.4, 1.4, size=6) for _ in range(8)],
    ]
    for tw in twists:
        dq = lab.dq_exp(tw)
        T_se3 = se3_exp(tw)
        np.testing.assert_allclose(dq_to_pose(dq), T_se3, atol=1e-7)
        tw_rec = lab.dq_log(dq)
        np.testing.assert_allclose(tw_rec, se3_log(T_se3), atol=1e-7)


def test_lab01_mujoco_fk_and_analytical_jacobian() -> None:
    lab = load_lab_module(LAB01_DIR)
    model = mujoco.MjModel.from_xml_path(str(ASSETS_DIR / "single_panda.xml"))
    data = mujoco.MjData(model)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site_a")

    rng = np.random.default_rng(103)
    for _ in range(8):
        q = rng.uniform(PANDA_Q_MIN, PANDA_Q_MAX)
        data.qpos[:7] = q
        mujoco.mj_kinematics(model, data)

        dq_fk = lab.panda_fk_dq_student(q)
        T_fk = dq_to_pose(dq_fk)
        pos_err = np.linalg.norm(T_fk[:3, 3] - data.site_xpos[sid])
        rot_err = np.max(np.abs(T_fk[:3, :3] - data.site_xmat[sid].reshape(3, 3)))
        assert pos_err < 1e-6, f"Position FK mismatch vs MuJoCo: {pos_err}"
        assert rot_err < 1e-6, f"Rotation FK mismatch vs MuJoCo: {rot_err}"

        dq_base = dq_from_pose(se3_exp(np.array([0.1, -0.2, 0.0, 0.0, 0.0, 0.4])))
        J_ana = lab.dq_jacobian(q, dq_base=dq_base)
        J_num = finite_diff_jacobian(lambda q_: lab.panda_fk_dq_student(q_, dq_base=dq_base), q)
        np.testing.assert_allclose(J_ana, J_num, atol=1e-6)
