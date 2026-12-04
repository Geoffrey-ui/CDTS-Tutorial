# Bridge Guide: From `bimanual-geometry-lab` to `dualarm_insert` (`CTS_PPO_design_v2.md`)

Completing Labs 01--07 prepares you to read and modify **every single non-RL module** in the GPU research codebase `dualarm_insert`. This guide maps every file and equation in `bimanual-geometry-lab` directly to its batched PyTorch / MuJoCo-Warp counterpart.

---

## 1. File-by-File Codebase Mapping

| `bimanual-geometry-lab` (CPU NumPy, 1 Robot Pair) | `dualarm_insert` (Batched GPU PyTorch, $E = 4096$ Envs) | What Changes at Research Scale? |
| :--- | :--- | :--- |
| [`src/bimanual_lab/se3.py`](../src/bimanual_lab/se3.py) | `src/dualarm_insert/lie/se3.py` | Shapes gain a leading batch axis: `(4, 4)` $\to$ `(E, 4, 4)`, `(6,)` $\to$ `(E, 6)`, `A @ B` $\to$ `torch.bmm` / `@`. Same `(w, x, y, z)` and `(v, omega)` conventions! |
| [`src/bimanual_lab/panda_kinematics.py`](../src/bimanual_lab/panda_kinematics.py) | `src/dualarm_insert/kinematics/panda_fk.py` | Identical Craig Modified DH table `PANDA_MDH_TABLE`, `T_7E` TCP offset, and body Jacobian math evaluated in parallel across $4096$ environments. |
| [`src/bimanual_lab/cdts.py`](../src/bimanual_lab/cdts.py) (`relative_jacobian_Jr`, `object_jacobian_Jo`) | `src/dualarm_insert/cdts/jacobians.py` | Identical $6 \times 14$ coupled Jacobians `(E, 6, 14)`. |
| [`src/bimanual_lab/cdts.py`](../src/bimanual_lab/cdts.py) (`smooth_qr_posture_nullspace`) | `src/dualarm_insert/cdts/qr_nullspace.py` | Identical Joint-3 anchored projection $N_{ro}[\mathbf{e}_{3,A}, \mathbf{e}_{3,B}]$ + positive-diagonal QR (`torch.linalg.qr` with `sign(diag(R))` fix) so PPO's 2D elbow actions never flip sign! |
| [`src/bimanual_lab/cdts.py`](../src/bimanual_lab/cdts.py) (`prioritized_cdts_velocity`, `scale_joint_velocity_uniform`) | `src/dualarm_insert/cdts/priority_solver.py` | Identical 3-tier strict task-priority DLS via batched $6 \times 6$ `torch.linalg.cholesky_ex` + uniform scalar velocity scaling $s_{\text{vel}}$. |
| [`src/bimanual_lab/physics_sim.py`](../src/bimanual_lab/physics_sim.py) (`step_1khz_interpolated_ff_impedance`) | `src/dualarm_insert/env/actions.py` (`step_1khz_impedance_decimated`) | Identical $25\text{ Hz} \to 1\text{ kHz}$ ($M = 40$ substeps) linear ramp + velocity feed-forward impedance loop running inside `mujoco_warp`. |
| [`labs/lab07_capstone_insertion/`](../labs/lab07_capstone_insertion/README.md) (`compute_spin_invariant_hole_error`, `evaluate_min_jerk_screw`) | `src/dualarm_insert/cdts/hole_error.py` & `reference/min_jerk_screw.py` | Identical spin-invariant hole-frame alignment error $\mathbf{e}_{\text{align}}$ and minimum-jerk screw reference generator! |

---

## 2. How Residual PPO Solves the Lab 07 Calibration Jam

In **Lab 07 Experiment 2**, you watched the deterministic baseline stall on the flat steel rim beside the $45^\circ$ chamfer under a realistic $2.8\text{ mm}$ hole-position calibration error. Why?
1. A purely kinematic reference $T_{\text{ref}}(t)$ drives straight toward the *believed* (miscalibrated) hole frame $\hat{T}_{WH}$.
2. Meanwhile, the tared external contact wrench $\hat{\mathbf{F}}_{\text{ext}} = [f_x, f_y, f_z, m_x, m_y, m_z]^T$ contains rich tactile information (specifically, the tipping moment $[m_x, m_y]$ reveals which side of the peg overhanging the rim made contact!).

### Why NOT train raw 14-DOF joint-torque RL from scratch?
If a neural network outputs 14 raw Panda torques $\tau \in \mathbb{R}^{14}$ during random exploration, almost every random action violates $\mathbf{e}_r(q) = \mathbf{0}$, **crushing or ripping the held peg apart** with $> 100\text{ N}$ internal forces before learning anything!

### The Manifold-Constrained Solution (`CTS_PPO_design_v2.md`)
Instead of 14D unconstrained actions, the PPO policy $\pi_\theta(\text{obs})$ outputs an **8D residual action strictly tangent to the 8D CDTS grasp manifold $\mathcal{M}$**:
$$a_t = \big(\underbrace{\boldsymbol{\nu}_{o,\text{hole}}^\pi}_{\in \mathbb{R}^6 \text{ object twist residual}}, \; \underbrace{\mathbf{z}^\pi}_{\in \mathbb{R}^2 \text{ elbow null-space swivel}}\big) \in \mathbb{R}^8$$
Then the exact deterministic math you built in **Labs 03--05** maps $a_t \in \mathbb{R}^8 \to \dot{q}_{\text{cmd}} \in \mathbb{R}^{14} \to \tau_{1\text{kHz}} \in \mathbb{R}^{14}$:
1. **Priority 1 ($J_r$):** $\boldsymbol{\nu}_r = -K_c \mathbf{e}_r(q)$ keeps the bimanual grasp locked on $\mathcal{M}$ automatically at every single RL exploration step!
2. **Priority 2 ($J_o N_r$):** Combines Lab 07's `MinJerkScrewReference` $\boldsymbol{\nu}_{\text{ref}}$ with PPO's tactile search twist $\boldsymbol{\nu}_{o,\text{hole}}^\pi(\hat{\mathbf{F}}_{\text{ext}})$.
3. **Priority 3 ($P_{\text{null}}$):** Uses Lab 04's smooth QR basis $P_{\text{null}}(q)\mathbf{z}^\pi$ to adjust dual-arm manipulability without disturbing the peg or grasp!
4. **1 kHz Impedance:** Uses Lab 05's interpolated velocity feed-forward law so internal weld stress stays $< 2\text{ N}$!
