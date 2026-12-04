# Lab 03: Two Arms, One Object -- Cooperative Dual Task-Space (CDTS) & Coupled Jacobians

**Reference reading:**
- Adorno, Fraisse, & Druon (IROS 2010), Sections III--IV.
- Löw & Calinon (2023), Sections III-A & III-B.

---

## 1. Conceptual Story: Why Two Single-Arm Controllers $\neq$ Cooperation

### Break It: The Block-Diagonal Trap
Suppose two 7-DOF Franka Pandas hold opposite ends of a rigid bar, and you command them independently by stacking their single-arm Jacobians:
$$\begin{bmatrix} \boldsymbol{\nu}_A \\ \boldsymbol{\nu}_B \end{bmatrix} = \begin{bmatrix} J_A(q_A) & \mathbf{0} \\ \mathbf{0} & J_B(q_B) \end{bmatrix} \begin{bmatrix} \dot{q}_A \\ \dot{q}_B \end{bmatrix}$$
Notice those **off-diagonal zeros**! Arm A has *zero mathematical awareness* of Arm B. If Arm A hits a joint velocity limit, encounters slightly higher friction, or uses a slightly different gain, Arm A slows down while Arm B keeps marching forward -- **ripping or bending the held object**!

### Fix It: Change Coordinates to Cooperative Dual Task-Space (CDTS)
Instead of individual hand poses $(T_A, T_B)$, CDTS transforms into physically meaningful **coupled** coordinates:
1. **Relative Pose / Motor** ($T_r = T_B^{-1} T_A$, $\underline{\mathbf{q}}_r = \underline{\mathbf{q}}_B^* \underline{\mathbf{q}}_A$, $M_r = \widetilde{M}_B M_A$):
   Locks the rigid grasp geometry between the two hands.
2. **Absolute / Object Pose** ($T_a = T_B \exp(\frac{1}{2}\log T_r)$ or $T_O = T_A T_{AO}$):
   Moves the shared object through the world.
3. **CGA Cooperative Point-Pair** ($P_{\text{cdts}} = P_A(q_A) \wedge P_B(q_B) \in \mathbb{R}^{32}$):
   Encodes *both* gripper tips simultaneously inside one coupled grade-2 multivector!

### Coupled $6 \times 14$ Bimanual Body Jacobians
Differentiating $T_r$ and $T_O$ using the $6 \times 6$ Adjoint $\operatorname{Ad}_T$ produces dense $6 \times 14$ matrices where **both arms appear in every row**:
$$J_r(q) = \begin{bmatrix} J_A^b(q_A) & -\operatorname{Ad}_{T_r^{-1}} J_B^b(q_B) \end{bmatrix} \in \mathbb{R}^{6 \times 14}$$
$$J_o(q) = \frac{1}{2}\begin{bmatrix} \operatorname{Ad}_{T_{AO}^{-1}} J_A^b(q_A) & \operatorname{Ad}_{T_{BO}^{-1}} J_B^b(q_B) \end{bmatrix} \in \mathbb{R}^{6 \times 14}$$

### Force-Velocity Duality (Connecting to Single-Arm $\tau = J^T F$)
By virtual work $\tau^T \dot{q} = W_o^T \boldsymbol{\nu}_o + W_r^T \boldsymbol{\nu}_r$, taking the transpose cleanly separates joint torques into:
$$\tau = \begin{bmatrix} J_o \\ J_r \end{bmatrix}^T \begin{bmatrix} W_o \\ W_r \end{bmatrix} = \underbrace{J_o^T W_o}_{\text{External Task Push}} + \underbrace{J_r^T W_r}_{\text{Internal Grasp Squeeze}}$$

---

## 2. Your Tasks (`exercise.py`)

Using modular helpers from [`se3.py`](../../src/bimanual_lab/se3.py), [`cga32.py`](../../src/bimanual_lab/cga32.py), and [`panda_kinematics.py`](../../src/bimanual_lab/panda_kinematics.py), implement:
1. `cdts_poses(q14, T_AO, T_BO)`
2. `coop_pointpair(q14)`
3. `relative_jacobian_Jr(q14)`
4. `object_jacobian_Jo(q14, T_AO, T_BO)`

### Workflow Commands
```bash
# 1. Preview the failure comparison plot & Dual-Panda explorer:
USE_SOLUTION=1 python labs/lab03_cdts_kinematics/vis_lab03.py --headless

# 2. Verify your analytical Jacobians against central finite differences (< 1e-6):
pytest tests/test_lab03.py

# 3. Launch live MuJoCo Dual-Panda CDTS Explorer with interactive GUI sliders:
python labs/lab03_cdts_kinematics/vis_lab03.py
```
