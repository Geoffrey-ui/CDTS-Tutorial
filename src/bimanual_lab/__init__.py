"""bimanual_lab: Modular geometry, kinematics, manifolds, and optimal control for dual-arm robotics.

Module Roadmap:
- `bimanual_lab.se3`              : 4x4 SE(3), Rodrigues exp/log, Adjoint, Mozzi-Chasles screw axes
- `bimanual_lab.dual_quat`        : 8D Unit Dual Quaternions, 8x8 Hamilton matrices, ScLERP
- `bimanual_lab.cga32`            : 32D Conformal Geometric Algebra G_{4,1} via Cayley tensor
- `bimanual_lab.panda_kinematics` : 7-DOF Franka Panda FK & analytical Jacobians (SE3, DQA, CGA)
- `bimanual_lab.cdts`             : Cooperative Dual Task-Space, Jr/Jo, QR nullspace, DLS priority
- `bimanual_lab.optim_control`    : Damped Gauss-Newton IK & 100 Hz receding-horizon iLQR / MPC
- `bimanual_lab.physics_sim`      : Closed-chain MuJoCo 1 kHz impedance, weld wrenches, Lab 07 helpers
- `bimanual_lab.plotting`         : Reusable Matplotlib, Plotly HTML, and MuJoCo `user_scn` overlays
- `bimanual_lab.assets_builder`   : Self-contained MJCF robot & 48-wedge chamfered hole builders
"""

__version__ = "1.0.0"

__all__ = [
    "se3",
    "dual_quat",
    "cga32",
    "panda_kinematics",
    "cdts",
    "optim_control",
    "physics_sim",
    "plotting",
    "assets_builder",
]
