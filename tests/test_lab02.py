"""Autograder tests for Lab 02: 32D Conformal Geometric Algebra (CGA) Primitives & Motors."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bimanual_lab.cga32 import (
    down_project_point,
    extract_circle_params,
    extract_sphere_params,
    gp,
)
from bimanual_lab.dual_quat import dq_exp, dq_mul, dq_to_pose
from bimanual_lab.physics_sim import load_lab_module

LAB02_DIR = Path(__file__).resolve().parents[1] / "labs" / "lab02_cga_primitives"


def test_lab02_inner_product_euclidean_distance() -> None:
    lab = load_lab_module(LAB02_DIR)
    rng = np.random.default_rng(201)
    for _ in range(15):
        x1 = rng.uniform(-1.5, 1.5, size=3)
        x2 = rng.uniform(-1.5, 1.5, size=3)
        P1 = lab.up_project_point(x1)
        P2 = lab.up_project_point(x2)
        dot_cga = float(lab.inner(P1, P2)[lab.SCALAR])
        expected = -0.5 * float(np.sum((x1 - x2) ** 2))
        assert abs(dot_cga - expected) < 1e-7


def test_lab02_motor_dual_quaternion_isomorphism() -> None:
    lab = load_lab_module(LAB02_DIR)
    rng = np.random.default_rng(202)
    for _ in range(10):
        tw1 = rng.uniform(-1.2, 1.2, size=6)
        tw2 = rng.uniform(-1.2, 1.2, size=6)
        dq1 = dq_exp(tw1)
        dq2 = dq_exp(tw2)
        M1 = lab.motor_exp(tw1)
        M2 = lab.motor_exp(tw2)

        np.testing.assert_allclose(M1, lab.motor_from_dq(dq1), atol=1e-7)
        np.testing.assert_allclose(gp(M1, M2), lab.motor_from_dq(dq_mul(dq1, dq2)), atol=1e-7)


def test_lab02_primitives_containment_and_universal_sandwich() -> None:
    lab = load_lab_module(LAB02_DIR)
    x1 = np.array([0.20, 0.00, 0.05])
    x2 = np.array([-0.10, +0.17, 0.05])
    x3 = np.array([-0.10, -0.17, 0.05])
    x4 = np.array([0.00, 0.00, 0.28])

    prims = lab.span_primitives_from_points(x1, x2, x3, x4)
    # Point-pair P1 ^ P2 lies on Circle P1 ^ P2 ^ P3 => commutator == 0!
    res_on = np.linalg.norm(lab.commutator(prims["circle"], prims["point_pair"]))
    assert res_on < 1e-7

    # Off-circle point-pair P1 ^ P4 does NOT lie on Circle => commutator != 0!
    off_pp = lab.wedge(prims["P1"], lab.up_project_point(x4))
    res_off = np.linalg.norm(lab.commutator(prims["circle"], off_pp))
    assert res_off > 1e-3

    # Universal sandwich M X ~M moves points, circles, and spheres rigidly with the SAME formula!
    twist = np.array([0.30, -0.25, 0.15, 0.5, -0.7, 1.1])
    M = lab.motor_exp(twist)
    T = dq_to_pose(dq_exp(twist))

    P1_m = lab.apply_motor(M, prims["P1"])
    np.testing.assert_allclose(down_project_point(P1_m), T[:3, :3] @ x1 + T[:3, 3], atol=1e-7)

    c_ctr0, _, c_rad0 = extract_circle_params(prims["circle"])
    c_ctr_m, _, c_rad_m = extract_circle_params(lab.apply_motor(M, prims["circle"]))
    np.testing.assert_allclose(c_ctr_m, T[:3, :3] @ c_ctr0 + T[:3, 3], atol=1e-7)
    assert abs(c_rad_m - c_rad0) < 1e-7

    s_ctr0, s_rad0 = extract_sphere_params(prims["sphere"])
    s_ctr_m, s_rad_m = extract_sphere_params(lab.apply_motor(M, prims["sphere"]))
    np.testing.assert_allclose(s_ctr_m, T[:3, :3] @ s_ctr0 + T[:3, 3], atol=1e-7)
    assert abs(s_rad_m - s_rad0) < 1e-7
