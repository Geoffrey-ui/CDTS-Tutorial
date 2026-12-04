"""Lab 02 Reference Solution: Conformal Geometric Algebra (CGA) in 32D NumPy."""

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
    """Embed 3D Euclidean point x = [x1, x2, x3] into P(x) = e0 + x + 0.5*||x||^2*einf."""
    x = np.asarray(x, dtype=np.float64)
    P = np.zeros(32, dtype=np.float64)
    P[E0] = 1.0
    P[E1] = x[0]
    P[E2] = x[1]
    P[E3] = x[2]
    P[EINF] = 0.5 * float(np.dot(x, x))
    return P


def inner(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Hestenes inner product X . Y in R^32."""
    return np.einsum("ijk,...i,...j->...k", INNER_TENSOR, X, Y)


def wedge(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Outer (wedge / spanning) product X ^ Y in R^32."""
    return np.einsum("ijk,...i,...j->...k", WEDGE_TENSOR, X, Y)


def commutator(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Commutator product X x Y = 0.5 * (X Y - Y X)."""
    return 0.5 * (gp(X, Y) - gp(Y, X))


def apply_motor(M: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Universal CGA Motor sandwich product Y = M X ~M."""
    return gp(gp(M, X), reverse(M))


def span_primitives_from_points(
    x1: np.ndarray, x2: np.ndarray, x3: np.ndarray, x4: np.ndarray
) -> dict[str, np.ndarray]:
    """Span Point-Pair, Circle, Line, Sphere, and Plane using `up_project_point` and `wedge`."""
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
