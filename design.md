# Design Specification: `bimanual-geometry-lab` -- An Undergraduate Codebase Journey into Dual Quaternions, CGA, CDTS, Manifolds, and Optimal Control

Status: v1.0 specification for implementation by a coding agent or teaching lead.
Target learner: Undergraduate robotics/engineering student.
Scope: Pure kinematics, geometry, physics intuition, manifold visualization, and optimal control (**Reinforcement Learning is intentionally out of scope**; Lab 07 concludes at the exact boundary where RL in `CTS_PPO_design_v2.md` takes over).

---

## 0. Pedagogical philosophy & rules for the coding agent

1. **Zero group-theory or abstract-algebra prerequisites.** The student knows Linear Algebra ($\mathbb{R}^n$, matrix multiplication, SVD, QR, matrix exponential $e^{At}$), Calculus I--III (chain rule, gradients, Jacobians, Taylor series), and single-arm robotics (DH parameters, $4 \times 4$ FK, $6 \times n$ Jacobian, basic IK, and $J^T F$ force control). Every new mathematical object **must** be introduced as a concrete vector in $\mathbb{R}^k$ equipped with explicit matrix/tensor multiplication rules.
2. **CPU-only, laptop-friendly Python.** Use standard single-instance `numpy`, `scipy`, `matplotlib`, `plotly`, and standard `mujoco` (`mujoco.viewer` with interactive GUI sliders). Do **not** require `mujoco_warp`, CUDA, or PyTorch so the student can run and step-debug every line on any Windows, macOS, or Linux laptop.
3. **"See It, Break It, Fix It" pedagogy.** Every lab includes:
   * A **failure demo** showing what goes wrong with naive single-arm or unconstrained math (e.g., matrix interpolation shearing a cube, independent IK tearing a held bar, SVD null-space sign flips, ZOH PD internal force leaks).
   * A **guided `# TODO(student):` implementation** (15--40 lines of clean `numpy` per lab) paired with instant `pytest` numerical checks.
   * An **interactive visualizer** (3D Plotly manifold/primitive plots or live MuJoCo viewer with mouse perturbations and sliders).
4. **Direct bridge to the research repo (`dualarm_insert`).** Use the exact same frame, quaternion $(w, x, y, z)$, and twist $(\mathbf{v}, \boldsymbol{\omega})$ conventions as `CTS_PPO_design_v2.md` (Sec. 4) so completing this tutorial prepares the student to contribute directly to the research codebase.

---

## 1. Prerequisites vs. learning outcomes

| Student's Starting Toolkit | New Concept Mastered in This Repo | How We Bridge It Intuitively |
| :--- | :--- | :--- |
| Vector space $\mathbb{R}^n$ & cross product | **Algebras** (Dual Quaternions & CGA) | A vector space plus a bilinear multiplication table (implemented as an explicit matrix/tensor product) |
| Implicit surfaces $g(x, y, z) = 0$ in Calc III | **Constraint Manifolds ($\mathcal{M}$)** | The smooth curved surface of joint angles $q$ satisfying grasp constraints $\mathbf{e}_r(q) = \mathbf{0}$, with tangent plane $\operatorname{null}(J_r)$ |
| Matrix exponential $e^{At}$ in ODEs | **Lie Exponential & Logarithmic Maps ($\exp / \log$)** | Mapping flat 6D velocity twists ("screw axes") onto curved 6D rigid-body poses and back |
| Single-arm $J(q)\dot{q} = \boldsymbol{\nu}$ and $\tau = J^T F$ | **CDTS ($J_r, J_o$) & Internal Squeezing Wrenches** | Coordinate change from individual hands $(T_A, T_B)$ to shared grasp $(T_r)$ + object motion $(T_O)$ |
| Null space of a rectangular matrix $Ax = 0$ | **Hierarchical Task-Priority & Posture Swivel** | Moving two 7-DOF elbows freely inside $\operatorname{null}([J_o; J_r])$ while keeping the held object motionless |
| Calc III Taylor series & least squares | **Gauss-Newton IK & iLQR / MPC on Manifolds** | Iterative linearized least-squares and receding-horizon LQR using geometric residual multivectors |

---

## 2. Progressive 7-lab curriculum overview

```
Lab 01: Rigid Motions as a 6D Manifold (SE(3) Twists & Unit Dual Quaternions)
   |
Lab 02: Conformal Geometric Algebra (CGA) From Scratch in 50 Lines of NumPy
   |
Lab 03: Two Arms, One Object -- Cooperative Dual Task-Space (CDTS) & Coupled Jacobians
   |
Lab 04: Seeing the Invisible -- Visualizing Constraint Manifolds & 2D Elbow Null Spaces
   |
Lab 05: Hierarchical Task-Priority Control & Closed-Chain Physics in MuJoCo
   |
Lab 06: Geometric Optimal Control -- CGA Primitives, Gauss-Newton IK, and 100 Hz MPC
   |
Lab 07: Capstone Bridge -- Tight-Clearance Bimanual Peg-in-Hole (Why We Need RL Next!)
```

---

## 3. Shared mathematical & code conventions

To guarantee zero friction when the student moves to `dualarm_insert`, enforce these conventions across all 7 labs:

* **Quaternions:** $\mathbf{q} = (w, x, y, z) \in \mathbb{R}^4$ (scalar $w$ first, matching MuJoCo). Enforce $w \ge 0$ hemisphere before taking logarithms.
* **Twists & Screws:** $\boldsymbol{\nu} = (\mathbf{v}, \boldsymbol{\omega}) \in \mathbb{R}^6$ (**linear velocity first, angular velocity second**).
* **Frames:** $W$ (world), $B_A, B_B$ (arm bases), $E_A, E_B$ (left/right gripper sites), $O$ (held object frame), $H$ (fixture hole frame).
* **Transform notation:** $T_{XY}$ maps coordinates from frame $Y$ to frame $X$. Relative pose is $T_r = T_B^{-1} T_A$ (equivalently $\underline{\mathbf{q}}_r = \underline{\mathbf{q}}_B^* \underline{\mathbf{q}}_A$ in DQA and $M_r = \widetilde{M}_B M_A$ in CGA).

---

## 4. Detailed module & lab specifications

### Lab 01: From $4 \times 4$ Matrices to the Pose Manifold ($SE(3)$ & Unit Dual Quaternions)
**Directory:** `labs/lab01_dual_quaternions/`
**Reference reading:** Adorno et al. (IROS 2010), Sections I--II.

* **Conceptual story:**
  1. Show why $4 \times 4$ homogeneous matrices ($16$ numbers for $6$ DOF) are redundant--linearly interpolating $0.5 T_1 + 0.5 T_2$ shrinks and shears a rigid box--and why Euler angles suffer from gimbal lock singularities.
  2. Introduce the **Unit Dual Quaternion** $\underline{\mathbf{q}} = \mathbf{q} + \epsilon \frac{1}{2}\mathbf{t}\mathbf{q} \in \mathbb{R}^8$ with $\epsilon \neq 0, \epsilon^2 = 0$ (explained as an automatic first-order Taylor tag that drops second-order terms on multiplication).
  3. **Manifold connection:** Show that valid rigid poses in $\mathbb{R}^8$ satisfy two scalar constraint equations:
     $$c_1(\underline{\mathbf{q}}) = \|\mathbf{q}\|^2 - 1 = 0, \qquad c_2(\underline{\mathbf{q}}) = \mathbf{q}^T \mathbf{q}' = 0$$
     Thus, 3D poses form a **6-dimensional constraint manifold** ($\dim = 8 - 2 = 6$) embedded in $\mathbb{R}^8$.
  4. **Linear algebra trick (Hamilton operators):** Implement $8 \times 8$ matrices $\overset{+}{\mathbf{H}}(\underline{\mathbf{q}}_1)$ and $\overset{-}{\mathbf{H}}(\underline{\mathbf{q}}_2)$ so non-commutative pose composition becomes ordinary matrix-vector multiplication:
     $$\underline{\vec{q}}_1 \otimes \underline{\vec{q}}_2 = \overset{+}{\mathbf{H}}(\underline{\mathbf{q}}_1)\underline{\vec{q}}_2 = \overset{-}{\mathbf{H}}(\underline{\mathbf{q}}_2)\underline{\vec{q}}_1$$
  5. Implement $\exp$ and $\log$ for both $SE(3)$ and Unit Dual Quaternions, plus single-arm 7-DOF Franka Panda FK and analytical Jacobian $\dot{\underline{\vec{q}}} = \mathbf{J}_{\underline{\mathbf{q}}}(q)\dot{q}$ using chain rule + Hamilton matrices.
* **Visualizers (`vis_lab01.py`):**
  * **3-Way Interpolation Viewer (Matplotlib/Plotly 3D):** Side-by-side animation of a 3D coordinate triad moving between two poses via (a) naive $4 \times 4$ linear interpolation (collapses!), (b) decoupled Lerp + Euler angles (curves unnaturally / gimbal-locks near $\pm 90^\circ$ pitch), and (c) Dual Quaternion Screw Linear Interpolation (ScLERP), plotting the invariant 3D Mozzi-Chasles screw axis in space.
  * **MuJoCo Single-Panda Check:** Load one Franka Panda in MuJoCo, sweep joints, and overlay a ghost triad from the student's Dual Quaternion FK onto MuJoCo's `site_xpos` / `site_xmat` (error $< 10^{-6}\text{ m}$).

---

### Lab 02: Conformal Geometric Algebra (CGA) Demystified via Linear Algebra
**Directory:** `labs/lab02_cga_primitives/`
**Reference reading:** Loew & Calinon (2023), Section II-B.

* **Conceptual story:**
  1. Why go beyond Dual Quaternions? DQA represents *poses* cleanly, but cannot directly span or intersect *circles, spheres, or point-pairs* inside the same multiplication rule.
  2. **Building CGA ($\mathbb{G}_{4,1}$) with pure Linear Algebra:** Embed a 3D Euclidean point $\mathbf{x} \in \mathbb{R}^3$ into a 5D vector space with basis $\{e_1, e_2, e_3, e_0, e_\infty\}$:
     $$P(\mathbf{x}) = e_0 + \mathbf{x} + \frac{1}{2}\|\mathbf{x}\|^2 e_\infty$$
     All combinations (grades $0$ to $5$) form a **$2^5 = 32$-dimensional vector space** (`multivector = np.zeros(32)`). We provide a tiny, readable 45-line `build_cayley_table()` function that precomputes the $32 \times 32 \times 32$ multiplication tensor `CAYLEY`, turning geometric algebra into `np.einsum('ijk,i,j->k', CAYLEY, X, Y)`!
  3. **Student implements the 4 geometric operations:**
     * **Inner product ($X \cdot Y$):** Show numerically that $P(\mathbf{x}_1) \cdot P(\mathbf{x}_2) = -\frac{1}{2}\|\mathbf{x}_1 - \mathbf{x}_2\|^2$ (Euclidean distance becomes a linear dot product!).
     * **Outer / Wedge product ($X \wedge Y$):** Span geometric primitives directly from points:
       * $P_1 \wedge P_2 \to$ **Point-Pair** (2 discrete points)
       * $P_1 \wedge P_2 \wedge P_3 \to$ **Circle** through 3 points
       * $P_1 \wedge P_2 \wedge e_\infty \to$ **Line** through 2 points
       * $P_1 \wedge P_2 \wedge P_3 \wedge P_4 \to$ **Sphere**; $P_1 \wedge P_2 \wedge P_3 \wedge e_\infty \to$ **Plane**
     * **Motors ($M = \exp(B)$) & Sandwich Product ($Y = M X \widetilde{M}$):** Prove via a unit test that the 8 nonzero components of a CGA Motor map 1-to-1 onto Lab 01's Unit Dual Quaternion, while $M X \widetilde{M}$ rigidly moves *any* circle, line, sphere, or point-pair with the exact same formula!
     * **Commutator product ($X \times Y = \frac{1}{2}(XY - YX)$):** Test containment and collinearity residuals (e.g., checking whether a point-pair lies on a circle).
* **Visualizer (`vis_lab02.py`):**
  * **Interactive 3D CGA Shape Sandbox (Plotly / Matplotlib Slider GUI):** Interactive 3D canvas where adjusting point coordinates and a 6-DOF Motor twist slider live-renders the spanned Point-Pair, Circle, Line, and Sphere alongside real-time readouts of $P_1 \cdot P_2$ (distance) and $C \times (P_1 \wedge P_2)$ (circle containment residual).

---

### Lab 03: Cooperative Dual Task-Space (CDTS) & Coupled Bimanual Jacobians
**Directory:** `labs/lab03_cdts_kinematics/`
**Reference reading:** Adorno et al. (2010) Sec. III--IV; Loew & Calinon (2023) Sec. III-A & III-B.

* **Conceptual story:**
  1. **Why two single-arm controllers do not equal cooperation:** Contrast stacking two independent poses $[T_A(q_A); T_B(q_B)]$ (block-diagonal Jacobian, zero cross-awareness) against transforming into **CDTS coordinates**:
     * **Relative Pose / Motor ($T_r = T_B^{-1} T_A$ / $\underline{\mathbf{q}}_r$ / $M_r$):** Locks the grasp geometry between the two hands.
     * **Absolute / Object Pose ($T_a = T_B \exp(\frac{1}{2}\log T_r)$ or $T_O = T_A T_{AO}$):** Moves the shared object in the world.
     * **CGA Cooperative Point-Pair ($P_{\text{cdts}} = P_A(q_A) \wedge P_B(q_B)$):** Encodes both gripper tips in one coupled multivector.
  2. **Deriving & testing coupled Jacobians ($6 \times 14$):**
     * Relative body Jacobian:
       $$J_r(q) = \begin{bmatrix} J_A^b(q_A) & -\operatorname{Ad}_{T_r^{-1}} J_B^b(q_B) \end{bmatrix} \in \mathbb{R}^{6 \times 14}$$
     * Symmetric object body Jacobian:
       $$J_o(q) = \frac{1}{2}\begin{bmatrix} \operatorname{Ad}_{T_{AO}^{-1}} J_A^b(q_A) & \operatorname{Ad}_{T_{BO}^{-1}} J_B^b(q_B) \end{bmatrix} \in \mathbb{R}^{6 \times 14}$$
     * Verify both against central finite differences to $< 10^{-6}$!
  3. **Force-Velocity Duality (connecting to the student's single-arm force-control background!):**
     Show that stacking $\begin{bmatrix} J_o \\ J_r \end{bmatrix}^T \begin{bmatrix} W_o \\ W_r \end{bmatrix} = \tau$ splits joint torques cleanly into **external task wrenches** ($W_o$ accelerating/pushing the object) and **internal grasp wrenches** ($W_r$ squeezing, bending, or pulling the held object apart!).
* **Visualizer (`vis_lab03.py`):**
  * **MuJoCo Dual-Panda CDTS Explorer:** Load two Franka Pandas facing each other holding a rigid cylinder. GUI sliders let the student command pure $\boldsymbol{\nu}_o$ (both arms move the cylinder in unison!) vs. pure $\boldsymbol{\nu}_r$ (hands move relative to each other, e.g., pouring water as in Adorno Fig. 4, or visualizing red/blue 3D force arrows for internal squeezing vs. external pushing).

---

### Lab 04: Seeing the Invisible -- Visualizing Constraint Manifolds & Null Spaces
**Directory:** `labs/lab04_manifolds_and_nullspace/`
**Reference reading:** `CTS_PPO_design_v2.md`, Sections 5.1--5.4.

* **Conceptual story (Two-stage dimensional progression):**
  * **Part A -- A Manifold You Can Literally See in 3D (Planar Bimanual Robot):**
    Build a 2D planar robot with two 2-DOF arms ($4$ joints total) whose tips grasp the two ends of a rigid bar of length $L$, or a 3-joint slice $(q_1, q_2, q_3)$ with tip constraint $\mathbf{e}_r(q) = 0$.
    * Plot the exact **curved 2D constraint manifold $\mathcal{M}$** as a translucent 3D surface inside $(q_1, q_2, q_3)$ joint space!
    * At a point $q \in \mathcal{M}$, plot the flat **tangent plane $\operatorname{null}(J_r(q))$** touching the curved surface.
    * Show visually why taking a large straight Euler step $q + \dot{q}\Delta t$ along the tangent plane drifts slightly *off* the curved surface ($\mathbf{e}_r \neq 0$), and how the drift-correction term $\boldsymbol{\nu}_r = -K_c \mathbf{e}_r$ pulls the trajectory right back onto $\mathcal{M}$!
  * **Part B -- The 2D Posture Null Space of Dual 7-DOF Pandas ($\dim \mathcal{M} = 8$, $\dim \mathcal{N}_{ro} = 2$):**
    For two 7-DOF Pandas ($14$ joints): locking $T_r$ removes $6$ DOF ($\implies 8\text{D}$ manifold $\mathcal{M}$); also locking the object pose $T_O$ removes $6$ more DOF, leaving a **2D posture null-space** ($14 - 12 = 2$, one elbow swivel per arm).
  * **"Break It, Then Fix It" (SVD Sign-Flip Discovery):**
    1. First, have the student compute $P_{\text{null}} \in \mathbb{R}^{14 \times 2}$ using `np.linalg.svd(np.vstack([Jo, Jr]))` and plot $\det(P_{\text{null}}(t)^T P_{\text{null}}(t+1))$ over a 50-step motion. They will watch it violently jump between $+1$ and $-1$ (random rotations and sign flips because $\sigma_{13} = \sigma_{14} = 0$)!
    2. Next, have the student implement the **projected Joint-3 Gram-Schmidt basis** ($N_{ro} [\mathbf{e}_{3,A}, \mathbf{e}_{3,B}]$) from `CTS_PPO_design_v2.md` Sec. 5.4 and verify $\det > +0.99$ everywhere.
* **Visualizers (`vis_lab04.py`):**
  * **3D Curved Manifold & Tangent-Plane Plotter (Plotly HTML + Matplotlib):** Interactive 3D plot of $\mathcal{M}$, $\operatorname{null}(J_r)$, unprojected tangent drift vs. $-K_c \mathbf{e}_r$ manifold retraction.
  * **MuJoCo "Frozen Object, Dancing Elbows" Demo:** Live MuJoCo viewer with two sliders `z_elbow_A` and `z_elbow_B` in $[-1, 1]$. Moving the sliders sweeps both Panda elbows through wide arcs while a live HUD plot confirms object pose error $\|T_O - T_O(0)\| < 10^{-5}\text{ m}$ and relative grasp error $\|\mathbf{e}_r\| < 10^{-5}\text{ m}$!

---

### Lab 05: Hierarchical Task-Priority Control & Closed-Chain Physics in MuJoCo
**Directory:** `labs/lab05_priority_and_physics/`
**Reference reading:** Adorno et al. (2010) Sec. IV; `CTS_PPO_design_v2.md` Sec. 5.4 & 5.6.

* **Conceptual story:**
  1. **Task-Priority Inversion & Singularities:** Implement Damped Least Squares (DLS) with adaptive damping near $\sigma_{\min} \to 0$, and build the 3-tier strict priority hierarchy:
     * Priority 1 (Highest -- Never drop/crush the object): $J_r \dot{q} = \boldsymbol{\nu}_r$
     * Priority 2 (Medium -- Track desired object motion): $(J_o N_r) \dot{q} = \boldsymbol{\nu}_o - J_o J_r^+ \boldsymbol{\nu}_r$
     * Priority 3 (Lowest -- Center joints away from limits): $N_{ro} \dot{q}_{\text{null}}$
  2. **Velocity Clipping Trap:** Show numerically and visually in MuJoCo that elementwise `np.clip(q_dot, -v_max, v_max)` rotates $\dot{q}$ out of $\operatorname{null}(J_r)$ and yanks the grippers apart, whereas **uniform scalar directional scaling** $s_{\text{vel}} \dot{q}$ keeps the grasp constraint intact.
  3. **Kinematics vs. Real Closed-Chain Physics (`mj_step`):** Turn on MuJoCo physics (`dt = 1 ms`) with soft `weld` grasp constraints and realistic Panda joint impedance gains ($K_p = [300..50]\text{ Nm/rad}$).
     * **Experiment:** Compare naive 25 Hz Zero-Order Hold (`q_target = q + q_dot * 0.04`) against the **1 kHz interpolated ramp + velocity feed-forward** (`tau = Kp(q_d - q) + Kd(q_dot_cmd - dq)`). Plot the dramatic drop in internal weld squeezing force $\|W_{\text{internal}}\|$ (from $>25\text{ N}$ leak down to $<2\text{ N}$)!
* **Visualizer (`vis_lab05.py`):**
  * **Real-Time MuJoCo + Live Matplotlib Telemetry Dashboard:** Shows dual Pandas executing Adorno's subtasks (relative distance squeeze + full dual-pose figure-8 trajectory) while plotting $\sigma_{\min}$, $s_{\text{vel}}$, $\|\mathbf{e}_r\|$, and internal squeezing force comparing ZOH vs. 1 kHz feed-forward.

---

### Lab 06: Geometric Optimal Control -- Gauss-Newton IK & 100 Hz MPC with CGA-CDTS
**Directory:** `labs/lab06_optimal_control/`
**Reference reading:** Loew & Calinon (2023), Sections III-C & IV (Experiments A--D).

* **Conceptual story (Teaching Optimal Control from Calc III + Linear Algebra):**
  1. **Nonlinear IK as Iterative Linearized Least Squares (Gauss-Newton / Levenberg-Marquardt):**
     Given any geometric task residual $E(q) \in \mathbb{R}^m$ with Jacobian $\mathcal{J}_E(q) = \frac{\partial E}{\partial q}$, first-order Taylor expansion $E(q + \Delta q) \approx E(q) + \mathcal{J}_E \Delta q = \mathbf{0}$ yields the damped Gauss-Newton update:
     $$\Delta q = -\big(\mathcal{J}_E^T \mathcal{J}_E + \lambda^2 I + W_q\big)^{-1} \mathcal{J}_E^T E(q)$$
  2. **Implementing Loew & Calinon's CGA Cooperative Primitives:**
     * *Task 6A -- Emergent Cooperative Point Reaching (Eq. 22):* Minimize $\|P_{\text{target}} \wedge P_{\text{cdts}}(q)\|_2^2$. Demonstrate that moving the red target sphere from left to right causes the closer arm to reach automatically while the farther arm rests--with **zero `if/else` statements**!
     * *Task 6B -- Cooperatively Grasping a Bucket Rim / Circle (Eq. 23):* Minimize $\|\log(\widetilde{M}_r(q_0) M_r(q))\|_2^2$ subject to circle containment $C \times P_{\text{cdts}}(q) = 0$ (via augmented Lagrangian / null-space Gauss-Newton).
  3. **From Single-Step IK to Receding-Horizon Optimal Control (iLQR / MPC, Eq. 26):**
     Introduce discrete-time state $x_k = [q_k^T, \dot{q}_k^T]^T$, control $u_k = \ddot{q}_k$ (mapped to torques via MuJoCo inverse dynamics `mj_rne`), horizon $N = 10$ ($\Delta t = 0.01\text{ s}$), and derive the Riccati backward pass + rollout forward pass of iLQR.
     * *Task 6C -- Real-Time Compliant Plate Balancing (Loew & Calinon Sec. IV-D):* Keep relative grasp fixed ($L_1, L_2$ aligned) and the carried plate's $z$-axis vertical ($T_a L_z \widetilde{T}_a \times M_a L_z \widetilde{M}_a = 0$).
* **Visualizer (`vis_lab06.py`):**
  * **Interactive MuJoCo Compliant Plate-Balancing Demo:** The two Pandas lift and balance a flat tray at 100 Hz MPC. The student uses MuJoCo's native mouse force-perturbation (`Ctrl + Right-Click drag`) to push/pull Arm A by hand--and watches Arm B immediately flex and tilt in real time to keep the tray horizontal without dropping or stressing it!

---

### Lab 07: Capstone Bridge -- Tight-Clearance Bimanual Insertion (Where Optimal Control Meets RL)
**Directory:** `labs/lab07_capstone_insertion/`
**Reference reading:** `CTS_PPO_design_v2.md`, Sections 3, 5.5, 5.7, and 7.1.

* **Conceptual story:**
  1. Build the 48-wedge cylindrical hole fixture (`radial_clearance = 1.0 mm` and `0.5 mm`, $45^\circ$ chamfer) in MuJoCo. Explain polygon chord sagitta geometry ($R(1 - \cos(\pi/N))$) so the student understands sub-millimeter collision modeling.
  2. **Spin-Invariant Line-Alignment Error vs. $SE(3)$ `log` Error:** Have the student plot both error metrics while spinning the round peg by $\phi_z \in [-\pi, \pi]$ at a fixed $5\text{ mm}$ lateral offset--seeing firsthand why `SE(3) log` inflates lateral error by $+55\%$ while the $SO(3) \times \mathbb{R}^3$ hole-frame error ($p_{HO,xy}$ and $-R_{HO,12}, R_{HO,02}$) stays perfectly flat.
  3. **Run the Deterministic Baseline (`ReferenceGenerator` + CDTS Action Map + 1 kHz Impedance):**
     * **Experiment 1 (Perfect Calibration, $\Delta p_H = 0\text{ mm}$):** Achieves **100% smooth insertion** at $0.5\text{ mm}$ radial clearance! (Matches Milestone M3 of `CTS_PPO_design_v2.md`).
     * **Experiment 2 (Realistic Calibration Error, $\Delta p_H = 2.5\text{ mm}$, $\Delta \theta_H = 1.5^\circ$):** Watch the deterministic trajectory hit the rim beside the chamfer, jam at $> 40\text{ N}$ contact force, and stall!
  4. **Closing Reflection (The Motivation for `CTS_PPO_design_v2.md`):** Show live plots of the tared external wrench `F_ext_hat` spiking in the exact direction of the hole rim misalignment during Experiment 2--giving the student crystal-clear physical intuition for why **Residual PPO on the 8D CDTS Manifold** uses wrench feedback to learn active tactile hole-search!

---

## 5. Repository layout & architecture

```
bimanual-geometry-lab/
  pyproject.toml                 # numpy, scipy, matplotlib, plotly, mujoco, pytest
  README.md                      # Roadmap, setup instructions, math-to-code glossary
  docs/
    CDTS_CGA_Tutorial_Design.md  # This specification
    cheatsheet_dqa_cga_se3.md    # 2-page side-by-side formula translation table
    bridge_to_rl_repo.md         # Exact file-by-file mapping to `dualarm_insert`
  assets/
    planar_bimanual.xml          # 2D toy bimanual MJCF for 3D manifold visualization (Lab 04)
    dual_panda_bar.xml           # Dual Franka Panda + rigid cylinder / tray MJCF (Labs 03-06)
    dual_panda_peg_hole.xml      # Dual Franka Panda + 48-wedge chamfered hole MJCF (Lab 07)
  src/bimanual_lab/
    se3.py                       # 4x4 SE(3), exp/log, Adjoint (same conventions as research repo)
    dual_quat.py                 # 8D Unit Dual Quaternions, 8x8 Hamilton matrices, ScLERP
    cga32.py                     # Self-contained 32D CGA (Cayley tensor, ., ^, x, Motors)
    panda_kinematics.py          # Single-arm & dual-arm FK + body Jacobians (SE3, DQA, CGA)
    cdts.py                      # Relative/Object poses, Jr, Jo, QR posture basis, DLS solver
    optim_control.py             # Damped Gauss-Newton IK & finite-horizon iLQR / MPC
    plotting.py                  # Reusable 3D triad, screw-axis, CGA circle/sphere, manifold plots
  labs/
    lab01_dual_quaternions/      # {README.md, exercise.py, solution.py, vis_lab01.py}
    lab02_cga_primitives/        # {README.md, exercise.py, solution.py, vis_lab02.py}
    lab03_cdts_kinematics/       # {README.md, exercise.py, solution.py, vis_lab03.py}
    lab04_manifolds_nullspace/   # {README.md, exercise.py, solution.py, vis_lab04.py}
    lab05_priority_physics/      # {README.md, exercise.py, solution.py, vis_lab05.py}
    lab06_optimal_control/       # {README.md, exercise.py, solution.py, vis_lab06.py}
    lab07_capstone_insertion/    # {README.md, exercise.py, solution.py, vis_lab07.py}
  tests/
    test_lab01.py ... test_lab07.py   # Autograder unit tests verifying student exercises
```

---

## 6. Student workflow & verification gates (`pytest`)

Each lab separates student work (`exercise.py` containing clearly documented `# TODO(student):` blocks with input/output shapes and hints) from reference implementations (`solution.py`), controlled by an environment variable `USE_SOLUTION=0|1` so visualizers can always be previewed before coding.

| Lab | Student Implementation (`# TODO` Scope) | Automated `pytest` Gate | Interactive Visual Payoff |
| :--- | :--- | :--- | :--- |
| **Lab 01** | `dq_mul`, `hamilton_plus/minus`, `dq_exp`, `dq_log`, single-arm `dq_jacobian` | Norm/orthogonality manifold check $< 10^{-7}$; matches MuJoCo FK & finite-diff Jacobian | 3D ScLERP screw-axis animator + single-Panda MuJoCo overlay |
| **Lab 02** | `up_project_point`, `wedge`, `inner`, `commutator`, `apply_motor` | $P_1 \cdot P_2 = -\frac{1}{2}\|x_1 - x_2\|^2$; Motor isomorphism to Lab 01 DQ $< 10^{-7}$ | 3D interactive CGA circle/sphere/line/point-pair explorer |
| **Lab 03** | `cdts_poses`, `coop_pointpair`, `relative_jacobian_Jr`, `object_jacobian_Jo` | Central finite-difference check on $J_r, J_o, \mathcal{J}_{P_{\text{cdts}}} < 10^{-6}$ | Dual-Panda MuJoCo slider GUI + 3D internal vs. external wrench arrows |
| **Lab 04** | Planar manifold grid + drift retraction; `svd_nullspace` vs. `smooth_qr_nullspace` | Planar trajectory stays on $\mathcal{M}$ ($< 10^{-5}$); QR basis $\det(P_t^T P_{t+1}) > +0.99$ | 3D curved manifold surface plot + MuJoCo "Frozen Peg, Dancing Elbows" |
| **Lab 05** | 3-tier prioritized DLS solver, uniform scalar velocity scaling, 1 kHz FF torque law | $\|J_r \dot{q}_{\text{cmd}} - \boldsymbol{\nu}_r\| < 10^{-6}$ under scaling; internal weld force $< 5\text{ N}$ | Live MuJoCo bimanual tracking + telemetry dashboard (ZOH vs. 1 kHz FF) |
| **Lab 06** | Gauss-Newton step on CGA residuals (`point`, `circle`) + 10-step iLQR backward/forward pass | Point-reaching & circle-rim residual $< 10^{-5}$; tray tilt $< 2^\circ$ under $15\text{ N}$ push | Automatic closest-arm point reacher + mouse-interactive MPC tray balancer |
| **Lab 07** | Spin-invariant hole error `e_align`, min-jerk screw reference, jammed wrench analysis | Spin invariance $< 10^{-7}$; $100\%$ insert at $0\text{ mm}$ noise; jam detection at $3\text{ mm}$ noise | Full 48-wedge MuJoCo peg insertion + calibration-jam diagnostic plots |

---

## 7. Direct mapping to the main research repository (`CTS_PPO_design_v2.md`)

Once the undergraduate student finishes Lab 07, they will already understand every non-RL line of your IROS/ICRA repository:

| Tutorial File (`bimanual-geometry-lab`) | Research Repo Equivalent (`dualarm_insert`) | What Changes in the Research Repo |
| :--- | :--- | :--- |
| `src/bimanual_lab/se3.py` (NumPy, 1 env) | `src/dualarm_insert/lie/se3.py` | Vectorized from `(4, 4)` NumPy to `(E, 4, 4)` batched PyTorch GPU tensors |
| `src/bimanual_lab/panda_kinematics.py` | `src/dualarm_insert/kinematics/panda_fk.py` | Identical Craig Modified DH table & body Jacobian math, batched across $4096$ envs |
| `src/bimanual_lab/cdts.py` (Labs 03--05) | `src/dualarm_insert/cdts/{jacobians, qr_nullspace, priority_solver}.py` | Identical $J_r$, $J_o$, Joint-3 QR basis $P_{\text{null}}$, uniform scaling $s_{\text{vel}}$, and Cholesky DLS |
| `labs/lab05/...` 1 kHz FF loop | `src/dualarm_insert/env/actions.py` (`step_1khz_impedance_decimated`) | Identical 1 kHz sub-stepped feed-forward impedance law |
| `labs/lab07/...` hole error & reference | `src/dualarm_insert/cdts/hole_error.py` & `reference/min_jerk_screw.py` | PPO policy `pi_theta(obs)` adds residual $(\boldsymbol{\nu}_{o,\text{hole}}^\pi, \mathbf{z})$ to resolve the Lab 07 calibration jam! |