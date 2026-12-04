"""8D Unit Dual Quaternion Algebra (DQA) via explicit vector-space & Hamilton matrices.

Mathematical summary for students:
- A Dual Quaternion is an 8D vector dq = [q_r, q_d] = [w, x, y, z, w', x', y', z'] in R^8,
  written algebraically as dq = q + eps * q', where eps != 0 and eps^2 = 0
  (think of eps as an automatic first-order Taylor tag that drops eps^2 terms).
- A rigid pose (rotation q, translation t) is encoded as:
      dq = q + eps * (1/2) * t_pure * q,    where t_pure = [0, tx, ty, tz].
- Valid rigid poses form a 6D smooth constraint manifold M subset R^8 defined by 2 equations:
      c1(dq) = ||q||^2 - 1 = 0        (unit rotation norm)
      c2(dq) = q^T q'      = 0        (Plucker / translation orthogonality)
"""

from __future__ import annotations

import numpy as np

from bimanual_lab.se3 import (
    make_pose,
    quat_conj,
    quat_hemisphere,
    quat_mul,
    quat_normalize,
    quat_to_rot,
    rot_to_quat,
)

# Diagonal matrix mapping a dual quaternion derivative d(dq)/dq_joint to d(dq*)/dq_joint
# Matches Adorno et al. (IROS 2010), Eq. (15).
DQ_CONJ_DIAG = np.diag([1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0])


# ---------------------------------------------------------------------------
# 1. Hamilton Matrix Operators (Turning Algebra Multiplication into A @ x)
# ---------------------------------------------------------------------------


def quat_hamilton_plus(q: np.ndarray) -> np.ndarray:
    """4x4 left-multiplication matrix H+(q) such that quat_mul(q, p) == H+(q) @ p."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [w, -x, -y, -z],
            [x, w, -z, y],
            [y, z, w, -x],
            [z, -y, x, w],
        ],
        dtype=np.float64,
    )


def quat_hamilton_minus(q: np.ndarray) -> np.ndarray:
    """4x4 right-multiplication matrix H-(q) such that quat_mul(p, q) == H-(q) @ p."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [w, -x, -y, -z],
            [x, w, z, -y],
            [y, -z, w, x],
            [z, y, -x, w],
        ],
        dtype=np.float64,
    )


def dq_hamilton_plus(dq: np.ndarray) -> np.ndarray:
    """8x8 left Hamilton operator H+(dq1) such that dq1 * dq2 == H+(dq1) @ dq2."""
    dq = np.asarray(dq, dtype=np.float64)
    Hp_r = quat_hamilton_plus(dq[:4])
    Hp_d = quat_hamilton_plus(dq[4:8])
    H = np.zeros((8, 8), dtype=np.float64)
    H[:4, :4] = Hp_r
    H[4:8, :4] = Hp_d
    H[4:8, 4:8] = Hp_r
    return H


def dq_hamilton_minus(dq: np.ndarray) -> np.ndarray:
    """8x8 right Hamilton operator H-(dq2) such that dq1 * dq2 == H-(dq2) @ dq1."""
    dq = np.asarray(dq, dtype=np.float64)
    Hm_r = quat_hamilton_minus(dq[:4])
    Hm_d = quat_hamilton_minus(dq[4:8])
    H = np.zeros((8, 8), dtype=np.float64)
    H[:4, :4] = Hm_r
    H[4:8, :4] = Hm_d
    H[4:8, 4:8] = Hm_r
    return H


# ---------------------------------------------------------------------------
# 2. Core Dual Quaternion Operations & Manifold Constraints
# ---------------------------------------------------------------------------


def dq_identity() -> np.ndarray:
    """Identity unit dual quaternion [1, 0, 0, 0, 0, 0, 0, 0]."""
    dq = np.zeros(8, dtype=np.float64)
    dq[0] = 1.0
    return dq


def dq_mul(dq1: np.ndarray, dq2: np.ndarray) -> np.ndarray:
    """Dual quaternion product dq1 * dq2 = q1*q2 + eps*(q1*q2' + q1'*q2)."""
    return dq_hamilton_plus(dq1) @ np.asarray(dq2, dtype=np.float64)


def dq_conj(dq: np.ndarray) -> np.ndarray:
    """Dual quaternion conjugate dq* = [q*, (q')*], representing the inverse rigid pose."""
    dq = np.asarray(dq, dtype=np.float64)
    return DQ_CONJ_DIAG @ dq


def dq_manifold_constraints(dq: np.ndarray) -> tuple[float, float]:
    """Evaluate the two manifold equations (c1, c2) defining SE(3) inside R^8.

    c1 = ||q||^2 - 1 = 0
    c2 = q^T q'      = 0
    """
    dq = np.asarray(dq, dtype=np.float64)
    q_r = dq[:4]
    q_d = dq[4:8]
    c1 = float(np.dot(q_r, q_r) - 1.0)
    c2 = float(np.dot(q_r, q_d))
    return c1, c2


def dq_normalize(dq: np.ndarray) -> np.ndarray:
    """Project an arbitrary 8D vector onto the 6D unit dual quaternion manifold."""
    dq = np.asarray(dq, dtype=np.float64)
    q_r = dq[:4]
    q_d = dq[4:8]
    norm_r = float(np.linalg.norm(q_r))
    if norm_r < 1e-12:
        return dq_identity()
    q_r_unit = q_r / norm_r
    q_d_scaled = q_d / norm_r
    # Remove any component of q_d parallel to q_r_unit so q_r^T q_d == 0
    q_d_ortho = q_d_scaled - np.dot(q_r_unit, q_d_scaled) * q_r_unit
    return np.concatenate([q_r_unit, q_d_ortho])


def dq_hemisphere(dq: np.ndarray) -> np.ndarray:
    """Enforce w >= 0 double-cover hemisphere by negating ALL 8 components if w < 0.

    Note: dq and -dq encode the exact same rotation AND translation!
    """
    dq = np.asarray(dq, dtype=np.float64)
    if dq[0] < -1e-12 or (abs(dq[0]) <= 1e-12 and dq[1] < 0.0):
        return -dq
    return dq.copy()


# ---------------------------------------------------------------------------
# 3. Conversions Between Dual Quaternions, (q, t), and 4x4 SE(3) Matrices
# ---------------------------------------------------------------------------


def dq_from_quat_pos(q: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Construct unit dual quaternion dq = q + eps * (1/2) * t_pure * q."""
    q_u = quat_normalize(q)
    t_pure = np.array([0.0, float(t[0]), float(t[1]), float(t[2])], dtype=np.float64)
    q_d = 0.5 * quat_mul(t_pure, q_u)
    return np.concatenate([q_u, q_d])


def dq_to_quat_pos(dq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract unit quaternion q = [w, x, y, z] and translation t = [tx, ty, tz] via t = 2 q' q*."""
    dq_u = dq_normalize(dq)
    q_r = dq_u[:4]
    q_d = dq_u[4:8]
    t_pure = 2.0 * quat_mul(q_d, quat_conj(q_r))
    return quat_hemisphere(q_r), t_pure[1:4].copy()


def dq_from_pose(T: np.ndarray) -> np.ndarray:
    """Convert a 4x4 SE(3) pose matrix T into a unit dual quaternion (w >= 0)."""
    q = rot_to_quat(T[:3, :3])
    return dq_hemisphere(dq_from_quat_pos(q, T[:3, 3]))


def dq_to_pose(dq: np.ndarray) -> np.ndarray:
    """Convert a unit dual quaternion into a 4x4 SE(3) pose matrix T."""
    q, t = dq_to_quat_pos(dq)
    return make_pose(quat_to_rot(q), t)


def dq_transform_point(dq: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Transform a 3D Euclidean point p_out = R p + t using a unit dual quaternion."""
    q, t = dq_to_quat_pos(dq)
    return quat_to_rot(q) @ np.asarray(point, dtype=np.float64) + t


# ---------------------------------------------------------------------------
# 4. Lie Exponential, Logarithm, and ScLERP via Mozzi-Chasles Dual Angles
# ---------------------------------------------------------------------------


def dq_exp(twist: np.ndarray) -> np.ndarray:
    """Closed-form Dual Quaternion exponential mapping twist = [v, omega] in R^6 to dq in R^8.

    Uses the Mozzi-Chasles dual half-angle (theta/2 + eps * d/2) around screw axis (u + eps * m):
        dq = exp( 1/2 * (omega + eps * v) ) = cos(theta_hat / 2) + l_hat * sin(theta_hat / 2)
    """
    twist = np.asarray(twist, dtype=np.float64)
    v = twist[:3]
    omega = twist[3:6]
    theta = float(np.linalg.norm(omega))

    if theta < 1e-7:
        # Smooth Taylor expansion near pure translation (theta -> 0)
        half = 0.5 * theta
        sinc_half = 0.5 * (1.0 - half * half / 6.0)
        q_r = quat_normalize(np.array([np.cos(half), *(sinc_half * omega)]))
        t = v + 0.5 * np.cross(omega, v) + (1.0 / 6.0) * np.cross(omega, np.cross(omega, v))
        return dq_from_quat_pos(q_r, t)

    u = omega / theta
    d = float(np.dot(u, v))
    m = (v - d * u) / theta

    half = 0.5 * theta
    c = np.cos(half)
    s = np.sin(half)

    q_r = np.array([c, *(s * u)], dtype=np.float64)
    w_d = -0.5 * d * s
    vec_d = 0.5 * d * c * u + s * m
    q_d = np.array([w_d, *vec_d], dtype=np.float64)
    return dq_normalize(np.concatenate([q_r, q_d]))


def dq_log(dq: np.ndarray) -> np.ndarray:
    """Closed-form Dual Quaternion logarithm mapping dq in R^8 to twist = [v, omega] in R^6.

    Enforces the w >= 0 hemisphere first so theta in [0, pi] and sin(theta/2) in [0, 1]
    never vanishes near theta = pi!
    """
    dq_u = dq_hemisphere(dq_normalize(dq))
    q_r = dq_u[:4]
    q_d = dq_u[4:8]

    w = float(np.clip(q_r[0], -1.0, 1.0))
    vec_r = q_r[1:4]
    sin_half = float(np.linalg.norm(vec_r))

    if sin_half < 1e-7:
        # Pure translation / tiny rotation regime
        t_pure = 2.0 * quat_mul(q_d, quat_conj(q_r))
        omega = 2.0 * vec_r
        t = t_pure[1:4]
        v = t - 0.5 * np.cross(omega, t)
        return np.concatenate([v, omega])

    half = float(np.arctan2(sin_half, w))
    theta = 2.0 * half
    u = vec_r / sin_half
    omega = theta * u

    # From w_d = -0.5 * d * sin(theta/2) and vec_d = 0.5 * d * cos(theta/2) * u + sin(theta/2) * m:
    d = -2.0 * float(q_d[0]) / sin_half
    m = (q_d[1:4] - 0.5 * d * w * u) / sin_half
    v = d * u + theta * m
    return np.concatenate([v, omega])


def dq_sclerp(dq1: np.ndarray, dq2: np.ndarray, alpha: float) -> np.ndarray:
    """Screw Linear Interpolation (ScLERP) between two unit dual quaternions.

    Traces the exact constant-screw Mozzi-Chasles geodesic:
        dq(alpha) = dq1 * exp( alpha * log(dq1* * dq2) )
    """
    dq_rel = dq_hemisphere(dq_mul(dq_conj(dq1), dq2))
    twist_rel = dq_log(dq_rel)
    return dq_normalize(dq_mul(dq1, dq_exp(alpha * twist_rel)))
