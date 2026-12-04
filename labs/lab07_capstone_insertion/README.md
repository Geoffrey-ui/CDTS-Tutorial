# Lab 07: Capstone Bridge -- Tight-Clearance Bimanual Insertion (Why We Need RL Next!)

**Reference reading:** `CTS_PPO_design_v2.md`, Sections 3, 5.5, 5.7, and 7.1.

---

## 1. Conceptual Story: Where Classical Optimal Control Hits Contact Reality

Congratulations on reaching the final capstone lab! You now possess every single geometric and control-theoretic building block used in modern dual-arm manipulation research:
- **Algebras & Manifolds** (Labs 01--02): $SE(3)$, Unit Dual Quaternions, and CGA
- **Cooperative Dual Task-Space** (Labs 03--04): $J_r, J_o$, 8D grasp manifold $\mathcal{M}$, and smooth 2D QR posture basis $P_{\text{null}}$
- **1 kHz Closed-Chain Physics & Optimal Control** (Labs 05--06): 3-tier priority DLS, uniform velocity scaling, 1 kHz feed-forward impedance, and receding-horizon MPC

Now let's put everything together on a classic industrial precision benchmark: **bimanual insertion of a $40\text{ mm}$ steel peg into a chamfered cylindrical hole with $0.5\text{ mm}$ radial clearance** (`assets/dual_panda_peg_hole.xml`).

### 1. Sub-Millimeter Collision Geometry: Polygon Chord Sagitta
MuJoCo collides convex primitives, so a cylindrical hole of radius $R$ is built as a ring of $N$ box wedges. A regular $N$-gon has chord sagitta error:
$$s(N) = R\left(1 - \cos\frac{\pi}{N}\right)$$
At $R = 20.5\text{ mm}$, $N = 8$ gives $s = 1.56\text{ mm} > 0.5\text{ mm}$ (blocking insertion even at zero error!), whereas **$N = 48$ gives $s = 0.044\text{ mm} \ll 0.5\text{ mm}$**!

### 2. Break It / Fix It: Spin-Invariant Hole Error vs. Coupled $SE(3)$ `log`
Because our peg is **round**, spinning it by $\phi_z \in [-\pi, \pi]$ around its symmetry axis $z_O$ does not affect alignment at all!
- **Break It (`se3_log(T_HO)`):** The $SE(3)$ inverse left Jacobian $G^{-1}(\boldsymbol{\omega})$ couples axial spin $\phi_z$ into lateral $(x, y)$ translation! At $\phi_z = \pi$, a pure $5\text{ mm}$ lateral offset gets inflated by **$\frac{\pi}{2} - 1 \approx +57\%$** and rotated $90^\circ$!
- **Fix It (`spin_invariant_hole_error`):** In $SO(3) \times \mathbb{R}^3$ hole coordinates $T_{HO} = T_{WH}^{-1} T_{WO}$, use position $\mathbf{p}_{HO}$ and line-tilt $\hat{\mathbf{z}}_H \times \mathbf{z}_{HO} = [-R_{HO,12}, +R_{HO,02}, 0]^T$ -- **100% invariant to $\phi_z$**!

### 3. Two Capstone Experiments (And Why RL Enters Next!)
1. **Experiment 1 -- Perfect Calibration ($\Delta p_H = 0\text{ mm}$):**
   Your deterministic `MinJerkScrewReference` + 3-tier CDTS + 1 kHz feed-forward impedance achieves **100% smooth full-depth insertion** at $0.5\text{ mm}$ radial clearance!
2. **Experiment 2 -- Realistic Vision/Calibration Noise ($\Delta p_H = 2.8\text{ mm}$, $\Delta \theta_H = 1.5^\circ$):**
   Because $2.8\text{ mm}$ exceeds the $1.5\text{ mm}$ chamfer capture zone, the peg bottom lands on the flat steel rim beside the chamfer, **jams at $> 40\text{ N}$ contact force, and stalls**!
3. **The Bridge to `CTS_PPO_design_v2.md`:**
   Look at the tared external contact wrench $\hat{\mathbf{F}}_{\text{ext}}$ during Experiment 2: its lateral torque/force spikes **in the exact direction of the hole misalignment**! A deterministic trajectory is blind to contact forces, whereas a **Residual PPO policy on the 8D CDTS Manifold** reads $\hat{\mathbf{F}}_{\text{ext}}$ and outputs small corrective twists $(\boldsymbol{\nu}_{o,\text{hole}}^\pi, \mathbf{z}^\pi)$ to Spiral/Tilt-Search into the hole without ever violating the grasp constraint!

---

## 2. Your Tasks (`exercise.py`)

Implement:
1. `compute_spin_invariant_hole_error(T_WH, T_WO)`
2. `evaluate_min_jerk_screw(T_start, T_goal, t, duration)`
3. `analyze_jammed_wrench(tared_wrench_history, z_tip_final, z_rim)`

### Workflow Commands
```bash
# 1. Preview both insertion experiments & wrench diagnostics:
USE_SOLUTION=1 python labs/lab07_capstone_insertion/vis_lab07.py --headless

# 2. Run pytest verification gates:
pytest tests/test_lab07.py

# 3. Watch Perfect Insertion vs Calibration Jam live in MuJoCo:
python labs/lab07_capstone_insertion/vis_lab07.py --experiment calibrated
python labs/lab07_capstone_insertion/vis_lab07.py --experiment miscalibrated
```
