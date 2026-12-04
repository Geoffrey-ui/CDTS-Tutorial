# Lab 06: Geometric Optimal Control -- CGA Primitives, Gauss-Newton IK, and 100 Hz MPC

**Reference reading:** Löw & Calinon (2023), *Extending the Cooperative Dual-Task Space in Conformal Geometric Algebra*, Sections III-C & IV (Experiments A--D).

---

## 1. Conceptual Story: Teaching Optimal Control from Calc III + Linear Algebra

### 1. Nonlinear IK = Calc III First-Order Taylor Expansion + Least Squares
Suppose ANY geometric task is written as a residual vector $E(q) \in \mathbb{R}^m$ that we want to drive to $\mathbf{0}$, with analytical Jacobian $\mathcal{J}_E(q) = \frac{\partial E}{\partial q} \in \mathbb{R}^{m \times 14}$.
Expanding $E(q + \Delta q) \approx E(q) + \mathcal{J}_E(q)\Delta q = \mathbf{0}$ and adding Levenberg-Marquardt regularization $\lambda^2 \|\Delta q\|^2 + \Delta q^T W_q \Delta q$ gives a linear system you already know from Calc III + Linear Algebra:
$$\Delta q = -\big(\mathcal{J}_E^T \mathcal{J}_E + \lambda^2 I + W_q\big)^{-1} \mathcal{J}_E^T E(q)$$

### 2. Emergent Cooperative Behavior via CGA-CDTS Primitives (Zero `if/else`!)
Now plug Lab 02's CGA products and Lab 03's Cooperative Point-Pair $P_{\text{cdts}}(q) = P_A(q_A) \wedge P_B(q_B)$ into $E(q)$:
- **Task 6A -- Emergent Closest-Arm Point Reaching (Eq. 22):**
  $$E_{\text{point}}(q) = P_{\text{target}} \wedge P_{\text{cdts}}(q)$$
  Because $\|P_{\text{target}} \wedge P_A \wedge P_B\|_2$ measures the area of triangle $(x_{\text{target}}, x_A, x_B)$, sliding the target sphere from left (`+y`) to right (`-y`) causes **whichever arm is closer to reach automatically while the farther arm stays relaxed** -- with **zero `if/else` statements**!
- **Task 6B -- Cooperatively Grasping a Circular Rim / Bucket (Eq. 23):**
  $$\min_q \big\|\log(\widetilde{M}_r(q_0) M_r(q))\big\|_2^2 \quad \text{subject to} \quad C_{\text{rim}} \times P_{\text{cdts}}(q) = \mathbf{0}$$
  Both hands land cleanly on the 3D circle $C_{\text{rim}}$ while preserving comfortable grasp spacing!

### 3. From Single-Step IK to 100 Hz Receding-Horizon iLQR / MPC (Eq. 26)
To react smoothly to external forces in real time, optimize a $N = 10$ step lookahead trajectory ($\Delta t = 0.01\text{ s}$) over double-integrator dynamics $x_{k+1} = A x_k + B u_k$ ($x_k = [q_k; \dot{q}_k]$, $u_k = \ddot{q}_k$):
$$\min_{u_{0:N-1}} \|E_N(q_N)\|_2^2 + \sum_{k=0}^{N-1}\Big(\|E_k(q_k)\|_2^2 + w_v \|\dot{q}_k\|^2 + r \|u_k\|_2^2\Big)$$
Using backward Riccati recursion + MuJoCo inverse dynamics (`mj_rne`), we achieve **Task 6C: Compliant Plate Balancing** (Eq. 24--25): keeping $M_r$ fixed and the tray's $z$-axis vertical ($T_a L_z \widetilde{T}_a \times M_a L_z \widetilde{M}_a = 0$) while leaving $(x, y, \text{yaw})$ completely free! Push Arm A by hand (`Ctrl + Right-Click drag` in MuJoCo) and watch Arm B immediately flex in real time so the tray never tilts!

---

## 2. Your Tasks (`exercise.py`)

Implement:
1. `gauss_newton_step(E, J_E, damping, W_q)`
2. `point_reaching_residual(q14, x_target)` and `circle_containment_residual(q14, C_target)`
3. `ilqr_mpc_step(x0, residual_fn, horizon=10, dt=0.01, r_ctrl=0.015, w_vel=0.20)`

### Workflow Commands
```bash
# 1. Preview Tasks 6A, 6B, and 6C (15 N push compliance test):
USE_SOLUTION=1 python labs/lab06_optimal_control/vis_lab06.py --headless

# 2. Run pytest verification gates:
pytest tests/test_lab06.py

# 3. Launch live interactive 100 Hz MPC Plate Balancer in MuJoCo (push Arm A with Ctrl+RightClick!):
python labs/lab06_optimal_control/vis_lab06.py
```
