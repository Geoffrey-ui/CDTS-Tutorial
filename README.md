# `bimanual-geometry-lab`

**An Undergraduate Codebase Journey into Dual Quaternions, Conformal Geometric Algebra (CGA), Cooperative Dual Task-Space (CDTS), Constraint Manifolds, and Optimal Control.**

> **Zero abstract-algebra or group-theory prerequisites.** If you know Linear Algebra ($Ax = b$, SVD, QR, $e^{At}$), Calculus I--III (chain rule, gradients, Jacobians, Taylor series), and basic single-arm robotics (Modified DH forward kinematics, $6 \times n$ Jacobians, and $\tau = J^T F$), you are 100% ready. Every new geometric object in this repository is built as a concrete NumPy array equipped with explicit matrix/tensor multiplication rules.

---

## 1. Setup & Quickstart (CPU-Only, Laptop-Friendly)

No GPU, CUDA, or PyTorch is required. Everything runs cleanly on CPU in pure Python (`numpy`, `scipy`, `matplotlib`, `plotly`, `mujoco`, `pytest`).

```bash
# Option A: Using uv (recommended, fastest)
uv sync --python 3.12
source .venv/bin/activate

# Option B: Standard venv + pip
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Student Workflow: "Preview It -> Code It -> Test It -> Interact With It"
Every lab separates student work (`exercise.py`, containing neat 15--40 line `# TODO(student):` blocks) from a complete reference implementation (`solution.py`), controlled by `USE_SOLUTION=0|1`:

```bash
# 1. Preview any lab's interactive visualizers BEFORE writing code:
USE_SOLUTION=1 python labs/lab01_dual_quaternions/vis_lab01.py

# 2. Verify all 7 reference solutions & physics benchmarks end-to-end:
USE_SOLUTION=1 pytest

# 3. Implement your `# TODO(student):` blocks in `exercise.py` and grade your own code:
pytest tests/test_lab01.py
python labs/lab01_dual_quaternions/vis_lab01.py
```

*(Running on a remote SSH server without an X11/Wayland display? Pass `--headless` to any `vis_labXX.py` script to render high-DPI `.png` dashboards and interactive 3D `.html` Plotly explorers into `labs/labXX_.../outputs/`!)*

---

## 2. Progressive 7-Lab Curriculum

| Lab | Directory | "See It, Break It, Fix It" Focus | Key Visual Payoff |
| :--- | :--- | :--- | :--- |
| **Lab 01** | [`labs/lab01_dual_quaternions/`](labs/lab01_dual_quaternions/README.md) | $4 \times 4$ matrix shear & Euler gimbal wobble $\to$ 8D Unit Dual Quaternions, $8 \times 8$ Hamilton matrices, ScLERP | 3D ScLERP + Mozzi-Chasles screw-axis animator & MuJoCo Panda FK overlay |
| **Lab 02** | [`labs/lab02_cga_primitives/`](labs/lab02_cga_primitives/README.md) | 32D Conformal Geometric Algebra ($\mathbb{G}_{4,1}$) in ~45 lines of NumPy (`CAYLEY` tensor, $\cdot, \wedge, \times$, Motors) | Interactive 3D CGA Circle / Sphere / Line / Point-Pair slider sandbox |
| **Lab 03** | [`labs/lab03_cdts_kinematics/`](labs/lab03_cdts_kinematics/README.md) | Uncoupled single-arm IK tearing a bar $\to$ Coupled CDTS poses ($T_r, T_O$), $P_{\text{cdts}}$, $J_r, J_o$, wrench duality | Live Dual-Panda MuJoCo slider GUI + 3D red/blue internal vs. external force arrows |
| **Lab 04** | [`labs/lab04_manifolds_nullspace/`](labs/lab04_manifolds_nullspace/README.md) | Tangent Euler drift & SVD null-space sign flips $\to$ `-Kc e_r` retraction & smooth Joint-3 QR basis $P_{\text{null}}$ | 3D curved manifold surface HTML + MuJoCo "Frozen Object, Dancing Elbows" |
| **Lab 05** | [`labs/lab05_priority_physics/`](labs/lab05_priority_physics/README.md) | `np.clip` grasp tearing & 25 Hz ZOH $> 25\text{ N}$ weld force leaks $\to$ 3-tier DLS, uniform scaling $s_{\text{vel}}$, 1 kHz FF | Closed-chain MuJoCo figure-8 tracking + 4-panel telemetry dashboard |
| **Lab 06** | [`labs/lab06_optimal_control/`](labs/lab06_optimal_control/README.md) | Hardcoded arm-selection `if/else` $\to$ CGA Gauss-Newton IK (point & circle rim) + 100 Hz iLQR / MPC | Mouse-interactive (`Ctrl+RightClick`) 100 Hz compliant tray balancer |
| **Lab 07** | [`labs/lab07_capstone_insertion/`](labs/lab07_capstone_insertion/README.md) | `SE(3) log` $+57\%$ spin inflation & $2.8\text{ mm}$ calibration rim jam $\to$ Spin-invariant error & why RL enters next | 48-wedge $0.5\text{ mm}$ clearance MuJoCo peg insertion + tactile jam diagnostics |

---

## 3. Modular Library Architecture (`src/bimanual_lab/`)

Learning **how to structure clean, reusable robotics software** is just as important as learning the math. Repeatable building blocks are factored into [`src/bimanual_lab/`](src/bimanual_lab/) so each lab builds on clean abstractions rather than copy-pasting code:

```text
bimanual-geometry-lab/
  pyproject.toml
  README.md
  docs/
    CDTS_CGA_Tutorial_Design.md  # Full pedagogical & mathematical design specification
    cheatsheet_dqa_cga_se3.md    # Side-by-side SE(3) <-> Dual Quaternion <-> CGA formula & code table
    bridge_to_rl_repo.md         # File-by-file mapping to the `dualarm_insert` research repo
  assets/
    single_panda.xml             # Self-contained 7-DOF Franka Panda MJCF (exact Craig MDH chain)
    planar_bimanual.xml          # 2D 4-DOF planar bimanual robot for 3D manifold visualization
    dual_panda_bar.xml           # Dual Franka Panda + rigid bar / balancing tray + switchable welds
    dual_panda_peg_hole.xml      # Dual Franka Panda + cylindrical peg + 48-wedge chamfered hole
  src/bimanual_lab/
    se3.py                       # SO(3)/SE(3), Rodrigues exp/log, 6x6 Adjoint, Mozzi-Chasles screw axis
    dual_quat.py                 # 8D Unit Dual Quaternions, 8x8 Hamilton matrices, dual-angle ScLERP
    cga32.py                     # 32D CGA (Cayley tensor, inner/wedge/commutator, Motors, shape extractors)
    panda_kinematics.py          # Single/dual Panda FK & analytical Jacobians (SE3, DQA, CGA) + finite diff
    cdts.py                      # CDTS poses/motors, Jr/Jo, smooth QR nullspace, 3-tier DLS priority
    optim_control.py             # Damped Gauss-Newton, Augmented Lagrangian IK, 100 Hz RTI-iLQR / MPC
    physics_sim.py               # Virtual-linkage weld wrench decomposition, 1 kHz FF impedance, Lab 07 utils
    plotting.py                  # Reusable Matplotlib 3D, Plotly HTML, and MuJoCo `user_scn` overlays
    assets_builder.py            # Programmatic MJCF builders & polygon chord sagitta geometry
  labs/
    lab01_dual_quaternions/ ... lab07_capstone_insertion/
  tests/
    test_lab01.py ... test_lab07.py
```

---

## 4. Shared Mathematical & Code Conventions

These conventions match `dualarm_insert` (`CTS_PPO_design_v2.md`) identically so zero mental translation is required when transitioning to GPU Reinforcement Learning:

| Quantity | Convention in Math | Convention in Python (`numpy`) |
| :--- | :--- | :--- |
| **Quaternion** | $\mathbf{q} = (w, x, y, z) \in \mathbb{R}^4$, $w \ge 0$ hemisphere | `q = np.array([w, x, y, z])` (matches MuJoCo `xquat`) |
| **Twist / Screw** | $\boldsymbol{\nu} = (\mathbf{v}, \boldsymbol{\omega}) \in \mathbb{R}^6$ (**linear first, angular second**) | `twist[:3]` = linear `[vx, vy, vz]`, `twist[3:6]` = angular `[wx, wy, wz]` |
| **Transform $T_{XY}$** | Maps coordinates from frame $Y$ to frame $X$ | `p_X = T_XY[:3, :3] @ p_Y + T_XY[:3, 3]` |
| **Relative Pose** | $T_r = T_B^{-1} T_A$, $\underline{\mathbf{q}}_r = \underline{\mathbf{q}}_B^* \underline{\mathbf{q}}_A$, $M_r = \widetilde{M}_B M_A$ | `pose_inv(T_B) @ T_A` / `dq_mul(dq_conj(dq_B), dq_A)` |
| **Frames** | $W$ (world), $B_A, B_B$ (bases), $E_A, E_B$ (grippers), $O$ (object), $H$ (hole) | `DEFAULT_T_WA`, `DEFAULT_T_WB`, `ee_site_a`, `ee_site_b`, `object_site`, `hole_site` |

See [`docs/cheatsheet_dqa_cga_se3.md`](docs/cheatsheet_dqa_cga_se3.md) for the complete side-by-side formula translation table and [`docs/bridge_to_rl_repo.md`](docs/bridge_to_rl_repo.md) for how Residual PPO picks up right where Lab 07 ends.
