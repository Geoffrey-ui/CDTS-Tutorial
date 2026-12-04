"""SE(3) and SO(3) rigid-body geometry via pure Linear Algebra and Calculus.

Conventions (shared across all 7 labs and `dualarm_insert`):
- Quaternions: q = [w, x, y, z] in R^4 (scalar w first; w >= 0 hemisphere enforced for log).
- Twists / Screws: nu = [v_x, v_y, v_z, omega_x, omega_y, omega_z] in R^6
  (linear velocity v FIRST, angular velocity omega SECOND).
- Pose matrices: 4x4 homogeneous transforms T_XY mapping coordinates from frame Y to X.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-10


# ---------------------------------------------------------------------------
# 1. Cross-product matrix & SO(3) exponential / logarithm
# ---------------------------------------------------------------------------


def skew(v: np.ndarray) -> np.ndarray:
    """Map a 3D vector v = [vx, vy, vz] to its 3x3 skew-symmetric matrix [v]_x.

    Satisfies [v]_x @ u == np.cross(v, u) for any u in R^3.
    """
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=np.float64,
    )


def unskew(S: np.ndarray) -> np.ndarray:
    """Extract 3D vector v from a 3x3 skew-symmetric matrix S = [v]_x."""
    return np.array(
        [S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1]],
        dtype=np.float64,
    ) * 0.5


def so3_exp(omega: np.ndarray) -> np.ndarray:
    """Rodrigues' formula: map angular axis-angle vector omega in R^3 to R in SO(3)."""
    omega = np.asarray(omega, dtype=np.float64)
    theta = float(np.linalg.norm(omega))
    W = skew(omega)
    if theta < 1e-7:
        # Taylor series: I + W + 1/2 W^2 (avoids 0/0 near theta = 0)
        return np.eye(3) + W + 0.5 * (W @ W)
    c1 = np.sin(theta) / theta
    c2 = (1.0 - np.cos(theta)) / (theta * theta)
    return np.eye(3) + c1 * W + c2 * (W @ W)


def so3_log(R: np.ndarray) -> np.ndarray:
    """Inverse of Rodrigues' formula: map R in SO(3) to omega in R^3."""
    R = np.asarray(R, dtype=np.float64)
    cos_theta = float(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    if theta < 1e-7:
        return unskew(R - R.T) * (0.5 * (1.0 + theta * theta / 6.0))
    if np.pi - theta < 1e-5:
        # Near pi rotation: extract unit axis from symmetric part (R + I)/2 = u u^T
        M = 0.5 * (R + np.eye(3))
        diag = np.maximum(np.diag(M), 0.0)
        idx = int(np.argmax(diag))
        axis = M[:, idx] / np.sqrt(max(diag[idx], 1e-12))
        # Disambiguate sign from skew part if nonzero
        skew_vec = unskew(R - R.T)
        if np.dot(axis, skew_vec) < 0.0:
            axis = -axis
        return theta * axis
    return (theta / (2.0 * np.sin(theta))) * unskew(R - R.T)


def so3_left_jacobian(omega: np.ndarray) -> np.ndarray:
    """Left Jacobian G(omega) of SO(3) mapping screw linear velocity v to translation p = G v."""
    omega = np.asarray(omega, dtype=np.float64)
    theta = float(np.linalg.norm(omega))
    W = skew(omega)
    if theta < 1e-7:
        return np.eye(3) + 0.5 * W + (1.0 / 6.0) * (W @ W)
    theta2 = theta * theta
    theta3 = theta2 * theta
    c1 = (1.0 - np.cos(theta)) / theta2
    c2 = (theta - np.sin(theta)) / theta3
    return np.eye(3) + c1 * W + c2 * (W @ W)


def so3_left_jacobian_inv(omega: np.ndarray) -> np.ndarray:
    """Inverse of the SO(3) left Jacobian G^{-1}(omega)."""
    omega = np.asarray(omega, dtype=np.float64)
    theta = float(np.linalg.norm(omega))
    W = skew(omega)
    if theta < 1e-7:
        return np.eye(3) - 0.5 * W + (1.0 / 12.0) * (W @ W)
    half = 0.5 * theta
    cot_half = np.cos(half) / np.sin(half)
    coeff = (1.0 - half * cot_half) / (theta * theta)
    return np.eye(3) - 0.5 * W + coeff * (W @ W)


# ---------------------------------------------------------------------------
# 2. Unit Quaternions q = [w, x, y, z]
# ---------------------------------------------------------------------------


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Normalize a 4D quaternion [w, x, y, z] to unit length."""
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < EPS:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def quat_hemisphere(q: np.ndarray) -> np.ndarray:
    """Enforce w >= 0 double-cover hemisphere so nearby orientations stay continuous."""
    q = np.asarray(q, dtype=np.float64)
    if q[0] < -1e-12 or (abs(q[0]) <= 1e-12 and q[1] < 0.0):
        return -q
    return q.copy()


def quat_conj(q: np.ndarray) -> np.ndarray:
    """Quaternion conjugate q* = [w, -x, -y, -z]."""
    q = np.asarray(q, dtype=np.float64)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two quaternions q1, q2 in [w, x, y, z] format."""
    w1, x1, y1, z1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    w2, x2, y2, z2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to a 3x3 rotation matrix R in SO(3)."""
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """Shepperd's numerically stable method converting R in SO(3) to [w, x, y, z] with w >= 0."""
    R = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return quat_hemisphere(quat_normalize(q))


def quat_exp(omega: np.ndarray) -> np.ndarray:
    """Exponential map from rotation vector omega in R^3 to unit quaternion [w, x, y, z]."""
    omega = np.asarray(omega, dtype=np.float64)
    theta = float(np.linalg.norm(omega))
    half = 0.5 * theta
    if theta < 1e-7:
        sinc_half = 0.5 * (1.0 - half * half / 6.0)
        q = np.array([np.cos(half), *(sinc_half * omega)], dtype=np.float64)
        return quat_normalize(q)
    s = np.sin(half) / theta
    return np.array([np.cos(half), *(s * omega)], dtype=np.float64)


def quat_log(q: np.ndarray) -> np.ndarray:
    """Logarithmic map from unit quaternion [w, x, y, z] (hemisphere enforced) to omega in R^3."""
    q = quat_hemisphere(quat_normalize(q))
    w = float(np.clip(q[0], -1.0, 1.0))
    vec = q[1:4]
    norm_v = float(np.linalg.norm(vec))
    if norm_v < 1e-8:
        return 2.0 * vec
    half_theta = float(np.arctan2(norm_v, w))
    return (2.0 * half_theta / norm_v) * vec


# ---------------------------------------------------------------------------
# 3. 4x4 SE(3) Homogeneous Transforms, Exp/Log, and Adjoint
# ---------------------------------------------------------------------------


def make_pose(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Assemble a 4x4 homogeneous pose matrix from 3x3 rotation R and 3D translation p."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(p, dtype=np.float64)
    return T


def pose_inv(T: np.ndarray) -> np.ndarray:
    """Closed-form inverse T^{-1} of a 4x4 rigid transformation matrix (no np.linalg.inv needed)."""
    R = T[:3, :3]
    p = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -(R.T @ p)
    return T_inv


def pose_to_quat_pos(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract (quat_wxyz, pos_xyz) from a 4x4 homogeneous transform T."""
    return rot_to_quat(T[:3, :3]), T[:3, 3].copy()


def quat_pos_to_pose(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Build a 4x4 homogeneous transform T from quaternion [w, x, y, z] and translation p."""
    return make_pose(quat_to_rot(q), p)


def se3_exp(twist: np.ndarray) -> np.ndarray:
    """SE(3) matrix exponential mapping twist = [v, omega] in R^6 to 4x4 pose T."""
    twist = np.asarray(twist, dtype=np.float64)
    v = twist[:3]
    omega = twist[3:6]
    R = so3_exp(omega)
    p = so3_left_jacobian(omega) @ v
    return make_pose(R, p)


def se3_log(T: np.ndarray) -> np.ndarray:
    """SE(3) matrix logarithm mapping 4x4 pose T to twist = [v, omega] in R^6."""
    R = T[:3, :3]
    p = T[:3, 3]
    omega = so3_log(R)
    v = so3_left_jacobian_inv(omega) @ p
    return np.concatenate([v, omega])


def se3_adjoint(T: np.ndarray) -> np.ndarray:
    """6x6 Adjoint matrix Ad_T for twist convention nu = [v, omega] (linear first, angular second).

    Maps body twists in frame Y to frame X when T = T_XY:
        nu_X = Ad_{T_XY} @ nu_Y
        Ad_T = [[R, [p]_x R],
                [0,    R   ]]
    """
    R = T[:3, :3]
    p = T[:3, 3]
    Ad = np.zeros((6, 6), dtype=np.float64)
    Ad[:3, :3] = R
    Ad[:3, 3:6] = skew(p) @ R
    Ad[3:6, 3:6] = R
    return Ad


# ---------------------------------------------------------------------------
# 4. Pose Interpolation Helpers & Mozzi-Chasles Screw Axis Extraction (Lab 01)
# ---------------------------------------------------------------------------


def se3_interp_linear_matrix(T1: np.ndarray, T2: np.ndarray, alpha: float) -> np.ndarray:
    """FAILURE DEMO (Lab 01): Naive elementwise matrix blend (1-a)*T1 + a*T2.

    Leaves SO(3) (det(R) < 1), shrinking and shearing rigid objects mid-flight!
    """
    return (1.0 - alpha) * T1 + alpha * T2


def rot_to_zyx_euler(R: np.ndarray) -> np.ndarray:
    """Extract ZYX (yaw-pitch-roll) Euler angles [yaw, pitch, roll] from R."""
    sin_pitch = float(np.clip(-R[2, 0], -1.0, 1.0))
    pitch = float(np.arcsin(sin_pitch))
    if abs(np.cos(pitch)) < 1e-6:
        # Gimbal lock at pitch = +-90 deg: roll and yaw collapse onto the same axis
        yaw = float(np.arctan2(-R[0, 1], R[1, 1]))
        roll = 0.0
    else:
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
    return np.array([yaw, pitch, roll], dtype=np.float64)


def zyx_euler_to_rot(euler: np.ndarray) -> np.ndarray:
    """Construct R = Rz(yaw) @ Ry(pitch) @ Rx(roll) from ZYX Euler angles."""
    yaw, pitch, roll = float(euler[0]), float(euler[1]), float(euler[2])
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return Rz @ Ry @ Rx


def se3_interp_euler_lerp(T1: np.ndarray, T2: np.ndarray, alpha: float) -> np.ndarray:
    """FAILURE DEMO (Lab 01): Decoupled translation LERP + ZYX Euler-angle LERP.

    Preserves det(R) = 1, but depends on arbitrary axis choices and wobbles / gimbal-locks
    near +-90 deg pitch.
    """
    e1 = rot_to_zyx_euler(T1[:3, :3])
    e2 = rot_to_zyx_euler(T2[:3, :3])
    # Shortest-angle wrap per Euler component
    diff = (e2 - e1 + np.pi) % (2.0 * np.pi) - np.pi
    e_interp = e1 + alpha * diff
    p_interp = (1.0 - alpha) * T1[:3, 3] + alpha * T2[:3, 3]
    return make_pose(zyx_euler_to_rot(e_interp), p_interp)


def se3_interp_geodesic(T1: np.ndarray, T2: np.ndarray, alpha: float) -> np.ndarray:
    """Geodesic SE(3) screw interpolation: T(a) = T1 @ exp(a * log(T1^{-1} T2))."""
    twist_rel = se3_log(pose_inv(T1) @ T2)
    return T1 @ se3_exp(alpha * twist_rel)


def extract_screw_axis(T1: np.ndarray, T2: np.ndarray) -> dict[str, np.ndarray | float]:
    """Compute the invariant 3D Mozzi-Chasles screw axis in world frame from T1 to T2.

    Every rigid displacement T_world = T2 @ T1^{-1} is a rotation by theta around a fixed
    3D line (point p_axis, unit direction s_hat) combined with a slide d = h * theta along s_hat.
    """
    # Spatial displacement T_s maps T1 -> T2 via T2 = T_s @ T1? Careful:
    # Geodesic T(a) = T1 @ exp(a * xi_b) = exp(a * Ad_{T1} xi_b) @ T1!
    xi_body = se3_log(pose_inv(T1) @ T2)
    xi_world = se3_adjoint(T1) @ xi_body
    v_w, omega_w = xi_world[:3], xi_world[3:6]
    theta = float(np.linalg.norm(omega_w))
    if theta < 1e-7:
        v_norm = float(np.linalg.norm(v_w))
        s_hat = v_w / max(v_norm, 1e-12)
        return {
            "s_hat": s_hat,
            "p_axis": 0.5 * (T1[:3, 3] + T2[:3, 3]),
            "theta": 0.0,
            "slide": v_norm,
            "pitch": np.inf,
        }
    s_hat = omega_w / theta
    v_unit = v_w / theta
    pitch = float(np.dot(s_hat, v_unit))
    # Closest point on the screw line to the world origin: p_axis = s_hat x v_unit
    p_axis = np.cross(s_hat, v_unit)
    return {
        "s_hat": s_hat,
        "p_axis": p_axis,
        "theta": theta,
        "slide": pitch * theta,
        "pitch": pitch,
    }
