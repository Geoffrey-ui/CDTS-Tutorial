# Lab 04: Seeing the Invisible -- Visualizing Constraint Manifolds & 2D Elbow Null Spaces

**Reference reading:** `CTS_PPO_design_v2.md`, Sections 5.1--5.4.

---

## 1. Conceptual Story: Two-Stage Dimensional Progression

### Part A -- A Constraint Manifold You Can Literally See in 3D!
In Calc III, an implicit equation $g(x, y, z) = 0$ defines a smooth curved 2D surface inside $\mathbb{R}^3$, and its gradient $\nabla g$ is normal to the flat tangent plane at every point.

When two robotic arms grasp opposite ends of a rigid bar, the relative grasp error $\mathbf{e}_r(q) = \mathbf{0}$ does the **exact same thing** in joint space!
- For our 2D planar bimanual robot (`assets/planar_bimanual.xml`, 4 joints $[q_{L1}, q_{L2}, q_{R1}, q_{R2}]$ with 2D tip offset constraint $\mathbf{e}_r(q) \in \mathbb{R}^2$), $\mathbf{e}_r(q) = \mathbf{0}$ carves out a **2D curved constraint manifold $\mathcal{M}$** that you can literally rotate and inspect in 3D inside $(q_{L1}, q_{L2}, q_{R1})$!
- At any point $q \in \mathcal{M}$, the null space $\operatorname{null}(J_r(q))$ is the **flat tangent plane** touching $\mathcal{M}$.
- **Why Tangent Steps Drift:** Taking a finite straight Euler step $q + \dot{q}\Delta t$ along the flat tangent plane peels slightly *off* the curved surface ($\mathbf{e}_r \neq 0$). Adding manifold drift retraction $\boldsymbol{\nu}_r = -K_c \mathbf{e}_r(q)$ pulls the trajectory right back onto $\mathcal{M}$!

### Part B -- The 2D Posture Null Space of Dual 7-DOF Pandas ($\dim \mathcal{M} = 8$, $\dim \mathcal{N}_{ro} = 2$)
Now scale up from 4 joints to two 7-DOF Franka Pandas ($14$ joints):
1. Locking the 6D grasp pose $T_r$ removes $6$ DOF $\implies$ **8D grasp manifold $\mathcal{M} \subset \mathbb{R}^{14}$**.
2. Also locking the 6D object pose $T_O$ removes $6$ more DOF $\implies$ **2D posture null space** ($14 - 12 = 2$, physically corresponding to one **elbow swivel** per Panda!).

### "Break It, Then Fix It" (SVD Sign-Flip Discovery!)
Suppose a controller (or an RL policy!) commands a 2D elbow velocity $\mathbf{z} = [z_A, z_B]^T \in [-1, 1]^2$ via $\dot{q}_{\text{null}} = P_{\text{null}}(q)\mathbf{z}$, where $P_{\text{null}}(q) \in \mathbb{R}^{14 \times 2}$ has orthonormal columns spanning $\operatorname{null}([J_o; J_r])$:
1. **Break It (`svd_nullspace`):** Compute $P_{\text{null}}$ from the last 2 right singular vectors of `np.linalg.svd(np.vstack([J_o, J_r]))`. Because $\sigma_{13} = \sigma_{14} = 0$ is a repeated zero singular value, any $2 \times 2$ orthogonal rotation or sign flip of those two vectors is equally valid to LAPACK! Plotting $\det(P_t^T P_{t+1})$ over 50 steps shows violent jumps between $+1$ and $-1$!
2. **Fix It (`smooth_qr_nullspace`):** Project the canonical Joint-3 unit vectors $[\mathbf{e}_{3,A}, \mathbf{e}_{3,B}]$ into $\mathcal{N}_{ro} = I_{14} - J^+ J$ and orthonormalize via deterministic positive-diagonal Gram-Schmidt / QR. Now $\det(P_t^T P_{t+1}) > +0.99$ everywhere!

---

## 2. Your Tasks (`exercise.py`)

Implement:
1. `planar_manifold_rollout(...)` (comparing unprojected tangent Euler drift vs $-K_c \mathbf{e}_r$ manifold retraction)
2. `svd_nullspace(J_o, J_r)` (the naive SVD basis that sign-flips)
3. `smooth_qr_nullspace(J_o, J_r)` (the smooth Joint-3 projected Gram-Schmidt basis)

### Workflow Commands
```bash
# 1. Preview the 3D Manifold Plotter + SVD jump plot + MuJoCo Dancing Elbows:
USE_SOLUTION=1 python labs/lab04_manifolds_nullspace/vis_lab04.py --headless

# 2. Run pytest verification gates:
pytest tests/test_lab04.py

# 3. Launch live 3D Manifold HTML & MuJoCo "Frozen Object, Dancing Elbows" viewer:
python labs/lab04_manifolds_nullspace/vis_lab04.py --mode mujoco
```
