"""Lab 02 Student Exercise: Conformal Geometric Algebra (CGA) in 32D NumPy.

Run `pytest tests/test_lab02.py` to verify your 5 geometric operations!
"""

from __future__ import annotations

import numpy as np

from bimanual_lab.cga32 import (
    CAYLEY,
    E0,
    E1,
    E2,
    E3,
    EINF,
    INNER_TENSOR,
    SCALAR,
    WEDGE_TENSOR,
    basis_blade,
    dq_from_motor,
    gp,
    motor_exp,
    motor_from_dq,
    reverse,
)


def up_project_point(x: np.ndarray) -> np.ndarray:
    """Embed a 3D Euclidean point x = [x1, x2, x3] into a 32D conformal point P(x):

        P(x) = e0 + x1*e1 + x2*e2 + x3*e3 + 0.5 * ||x||^2 * einf
    Hint: Start with `P = np.zeros(32, dtype=np.float64)` and populate indices `E0, E1, E2, E3, EINF`.
    """
    x = np.asarray(x, dtype=np.float64)
    # TODO(student): Implement conformal point up-projection (~6 lines).
    raise NotImplementedError("TODO(student): Implement up_project_point in Lab 02 exercise.py")


def inner(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Compute the CGA inner product X . Y using `INNER_TENSOR` and `np.einsum`."""
    # TODO(student): Contract `INNER_TENSOR` with `X` and `Y` via `np.einsum('ijk,...i,...j->...k', ...)`.
    raise NotImplementedError("TODO(student): Implement inner in Lab 02 exercise.py")


def wedge(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Compute the CGA outer (wedge / spanning) product X ^ Y using `WEDGE_TENSOR` and `np.einsum`."""
    # TODO(student): Contract `WEDGE_TENSOR` with `X` and `Y` via `np.einsum('ijk,...i,...j->...k', ...)`.
    raise NotImplementedError("TODO(student): Implement wedge in Lab 02 exercise.py")


def commutator(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Compute the commutator product X x Y = 0.5 * (X Y - Y X) using `gp(X, Y)`."""
    # TODO(student): Implement the bilinear commutator product (1 line!).
    raise NotImplementedError("TODO(student): Implement commutator in Lab 02 exercise.py")


def apply_motor(M: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Rigidly transform ANY CGA primitive X via the universal sandwich product Y = M X ~M."""
    # TODO(student): Combine `gp` and `reverse(M)` to compute M * X * ~M (1 line!).
    raise NotImplementedError("TODO(student): Implement apply_motor in Lab 02 exercise.py")


def span_primitives_from_points(
    x1: np.ndarray, x2: np.ndarray, x3: np.ndarray, x4: np.ndarray
) -> dict[str, np.ndarray]:
    """Span Point-Pair, Circle, Line, Sphere, and Plane using your `up_project_point` and `wedge`!"""
    P1, P2, P3, P4 = (up_project_point(x) for x in (x1, x2, x3, x4))
    e_inf = basis_blade(EINF)
    point_pair = wedge(P1, P2)
    circle = wedge(point_pair, P3)
    line = wedge(point_pair, e_inf)
    sphere = wedge(circle, P4)
    plane = wedge(circle, e_inf)
    return {
        "P1": P1,
        "P2": P2,
        "point_pair": point_pair,
        "circle": circle,
        "line": line,
        "sphere": sphere,
        "plane": plane,
    }


__all__ = [
    "CAYLEY",
    "SCALAR",
    "up_project_point",
    "inner",
    "wedge",
    "commutator",
    "apply_motor",
    "span_primitives_from_points",
    "motor_exp",
    "motor_from_dq",
    "dq_from_motor",
]
