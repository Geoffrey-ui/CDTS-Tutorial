"""Autograder tests for Lab 04: Planar Constraint Manifold Retraction & Smooth QR Posture Nullspace."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bimanual_lab.cdts import default_grasp_offsets, object_jacobian_Jo, relative_jacobian_Jr
from bimanual_lab.panda_kinematics import PANDA_Q_HOME
from bimanual_lab.physics_sim import load_lab_module

LAB04_DIR = Path(__file__).resolve().parents[1] / "labs" / "lab04_manifolds_nullspace"
VIS04_PATH = LAB04_DIR / "vis_lab04.py"


def test_lab04_planar_manifold_retraction() -> None:
    lab = load_lab_module(LAB04_DIR)
    vis = load_lab_module(LAB04_DIR)  # check rollout directly with fine step
    from labs.lab04_manifolds_nullspace.vis_lab04 import initial_planar_on_manifold

    q0, desired_offset = initial_planar_on_manifold()
    assert np.linalg.norm(lab.planar_relative_error(q0, desired_offset)) < 1e-10

    roll = lab.planar_manifold_rollout(q0, desired_offset, n_steps=85, dt=0.012, k_retract=55.0)
    # Unprojected tangent step drifts off curved manifold M, whereas retracted stays < 1e-5!
    assert roll["err_drift"][-1] > 20.0 * roll["err_retract"][-1]
    assert np.max(roll["err_retract"]) < 1e-5


def test_lab04_svd_sign_flip_vs_smooth_qr_nullspace() -> None:
    lab = load_lab_module(LAB04_DIR)
    q0 = np.concatenate([PANDA_Q_HOME, PANDA_Q_HOME])
    T_AO, T_BO, _ = default_grasp_offsets(q0)
    J_r = relative_jacobian_Jr(q0)
    J_o = object_jacobian_Jo(q0, T_AO, T_BO)

    P_qr = lab.smooth_qr_nullspace(J_o, J_r)
    assert P_qr.shape == (14, 2)
    np.testing.assert_allclose(P_qr.T @ P_qr, np.eye(2), atol=1e-7)
    np.testing.assert_allclose(np.vstack([J_o, J_r]) @ P_qr, np.zeros((12, 2)), atol=1e-6)

    cont = lab.evaluate_nullspace_continuity(n_steps=50)
    assert np.min(cont["det_qr"]) > 0.99, f"QR basis jumped! min det = {np.min(cont['det_qr'])}"
    assert np.max(cont["obj_pos_err_m"]) < 1e-5
    assert np.max(cont["grasp_pos_err_m"]) < 1e-5
