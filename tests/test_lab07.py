"""Autograder tests for Lab 07: Spin-Invariant Hole Error, 0.5 mm Peg Insertion, & Jam Diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bimanual_lab.physics_sim import load_lab_module

LAB07_DIR = Path(__file__).resolve().parents[1] / "labs" / "lab07_capstone_insertion"


def test_lab07_sagitta_and_spin_invariance() -> None:
    lab = load_lab_module(LAB07_DIR)
    # N=48 wedges gives < 0.05 mm sagitta (well below 0.5 mm radial clearance), whereas N=8 > 1.5 mm!
    assert lab.polygon_sagitta(0.0205, 48) < 0.00005
    assert lab.polygon_sagitta(0.0205, 8) > 0.0015

    curve = lab.compare_spin_invariance_curve(lateral_offset_m=0.005)
    # Spin-invariant lateral error stays flat at 5.0 mm across all phi_z in [-pi, pi] (< 1e-7 variation!)
    spin_inv_variation = float(np.max(curve["spin_inv_xy_mm"]) - np.min(curve["spin_inv_xy_mm"]))
    assert spin_inv_variation < 1e-7

    # Naive SE(3) log inflates 5.0 mm lateral error by > +55% at phi_z = +-pi!
    inflation_ratio = float(np.max(curve["se3_log_xy_mm"]) / 5.0)
    assert inflation_ratio > 1.55


def test_lab07_calibrated_insertion_vs_3mm_calibration_jam() -> None:
    lab = load_lab_module(LAB07_DIR)

    # Experiment 1: 0.0 mm noise at 0.5 mm radial clearance -> 100% smooth full insertion!
    exp_ok = lab.run_bimanual_insertion_episode(
        hole_offset_xy_m=(0.0, 0.0), hole_tilt_deg=0.0, radial_clearance_m=0.0005, duration_s=1.8
    )
    diag_ok = exp_ok["diagnostics"]
    assert not diag_ok["jammed"], f"Calibrated insertion unexpectedly jammed: {diag_ok}"
    assert diag_ok["insertion_depth_mm"] > 50.0, f"Expected > 50 mm insertion depth, got {diag_ok['insertion_depth_mm']:.1f} mm"

    # Experiment 2: 3.0 mm hole offset (outside 1.5 mm chamfer + 0.5 mm clearance) -> rim jam!
    exp_jam = lab.run_bimanual_insertion_episode(
        hole_offset_xy_m=(0.0030, 0.0), hole_tilt_deg=1.5, radial_clearance_m=0.0005, duration_s=1.8
    )
    diag_jam = exp_jam["diagnostics"]
    assert diag_jam["jammed"], f"Expected rim jam at 3.0 mm offset, got {diag_jam}"
    assert diag_jam["peak_force_N"] > 35.0
    assert diag_jam["insertion_depth_mm"] < 10.0
    # Tactile search hint points along +x toward the shifted hole!
    assert diag_jam["search_dir_xy"][0] > 0.70
