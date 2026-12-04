# Lab 05: Hierarchical Task-Priority Control & Closed-Chain Physics in MuJoCo

**Reference reading:**
- Adorno et al. (IROS 2010), Section IV.
- `CTS_PPO_design_v2.md`, Sections 5.4 & 5.6.

---

## 1. Conceptual Story: From Pure Kinematics to 1 kHz Closed-Chain Physics

Up to Lab 04, we updated joint angles kinematically (`q = q + dt * q_dot`). Real robots have **mass, inertia, velocity limits, kinematic singularities, and closed-chain contact forces**! Three subtle traps destroy naive bimanual controllers when physics is turned on:

### 1. Strict 3-Tier Task Priority & Adaptive Singularity Damping
When an object trajectory approaches the edge of workspace, both arms cannot simultaneously track every command. **Never sacrifice grasp integrity to chase an aggressive trajectory!** We enforce a strict 3-tier hierarchy using Damped Least Squares ($J^\# = J^T (J J^T + \lambda^2 I)^{-1}$):
- **Priority 1 (Highest -- Never drop/crush the object):** $\dot{q}_1 = J_r^\# \boldsymbol{\nu}_r$, with null projector $N_r = I_{14} - J_r^\# J_r$.
- **Priority 2 (Medium -- Track object trajectory inside $\operatorname{null}(J_r)$):**
  $$\dot{q}_2 = \dot{q}_1 + N_r (J_o N_r)^\# (\boldsymbol{\nu}_o - J_o \dot{q}_1)$$
- **Priority 3 (Lowest -- Center joints away from limits):** $\dot{q} = \dot{q}_2 + N_{ro} \dot{q}_{\text{null}}$.

### 2. Break It / Fix It #1: The Elementwise Velocity-Clipping Trap
Suppose joint 4 of Arm A requests $3.0\text{ rad/s}$, exceeding its limit $v_{\max,4} = 2.175\text{ rad/s}$:
- **Break It (`np.clip`):** Clipping *only* joint 4 changes the direction of $\dot{q} \in \mathbb{R}^{14}$, rotating $\dot{q}$ **out of $\operatorname{null}(J_r)$** and yanking the grippers apart!
- **Fix It (Uniform Scalar Scaling):** Compute $s_{\text{vel}} = \min\big(1, \min_i \frac{v_{\max,i}}{|\dot{q}_i|}\big)$ and scale **all 14 joints uniformly** via $s_{\text{vel}} \dot{q}$. Because $\operatorname{null}(J_r)$ is a vector subspace, $J_r (s_{\text{vel}} \dot{q}) = s_{\text{vel}} (J_r \dot{q}) = \mathbf{0}$ stays **exact**!

### 3. Break It / Fix It #2: 25 Hz Zero-Order Hold vs. 1 kHz Feed-Forward Impedance
Turn on MuJoCo physics (`dt = 1 ms`) with closed-chain `<weld>` grasps and realistic Panda joint impedance gains ($K_p = [300..50]\text{ Nm/rad}$):
- **Break It (25 Hz ZOH PD):** Updating `q_target = q + 0.04 * q_dot` in discrete jumps every $40\text{ ms}$ with `tau = Kp(q_target - q) - Kd dq` causes step-kick transients and velocity lag that fight across the rigid bar, leaking **$> 25\text{ N}$** of internal weld squeezing force!
- **Fix It (1 kHz Ramp + Velocity Feed-Forward):** Linearly ramping `q_d(k)` at $1\text{ kHz}$ with velocity feed-forward `tau = Kp(q_d - q) + Kd(q_dot_cmd - dq) + qfrc_bias` drops internal weld stress below **$2\text{ N}$**!

---

## 2. Your Tasks (`exercise.py`)

Implement:
1. `prioritized_dls_solver(q14, nu_r, nu_o, q_dot_null, T_AO, T_BO)`
2. `scale_velocity_uniform(q_dot, v_max)`
3. `compute_1khz_ff_substep_torques(q_des, q_meas, dq_meas, q_dot_cmd, qfrc_bias, kp, kd)`

### Workflow Commands
```bash
# 1. Preview the closed-chain physics comparison & telemetry dashboard:
USE_SOLUTION=1 python labs/lab05_priority_physics/vis_lab05.py --headless

# 2. Run pytest verification gates:
pytest tests/test_lab05.py

# 3. Watch dual Pandas track the figure-8 trajectory live in MuJoCo:
python labs/lab05_priority_physics/vis_lab05.py
```
