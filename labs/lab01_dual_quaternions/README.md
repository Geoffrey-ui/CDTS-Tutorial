# Lab 01: From $4 \times 4$ Matrices to the Pose Manifold ($SE(3)$ & Unit Dual Quaternions)

**Reference reading:** Adorno, Fraisse, & Druon (IROS 2010), *Dual Position Control Strategies Using the Cooperative Dual Task-Space Framework*, Sections I--II.

---

## 1. Conceptual Story: See It, Break It, Fix It

### Why not just stick with $4 \times 4$ matrices or Euler angles?
In single-arm robotics, you learned to represent a rigid pose with a $4 \times 4$ homogeneous matrix:
$$T = \begin{bmatrix} R & \mathbf{t} \\ \mathbf{0}^T & 1 \end{bmatrix} \in \mathbb{R}^{4 \times 4}$$
That uses **16 numbers** to describe **6 physical degrees of freedom** ($3$ position + $3$ orientation)! What happens if you try to blend halfway between two poses via linear algebra $T(0.5) = 0.5 T_1 + 0.5 T_2$?
- **Break It #1 (Matrix Shear/Collapse):** The sum of two rotation matrices is **not** a rotation matrix ($\det(0.5 R_1 + 0.5 R_2) < 1$). As you will see in `vis_lab01.py`, a rigid box literally **shrinks and flattens** mid-air!
- **Break It #2 (Euler Gimbal Lock):** Separating position LERP from ZYX Euler angles keeps the box rigid, but near $\pm 90^\circ$ pitch two rotation axes align (gimbal lock) and the trajectory curves unnaturally depending on arbitrary coordinate axes.

### Fix It: Unit Dual Quaternions as a 6D Manifold in $\mathbb{R}^8$
A **Dual Quaternion** packs rotation $\mathbf{q} = (w, x, y, z) \in \mathbb{R}^4$ and translation $\mathbf{t} = (t_x, t_y, t_z) \in \mathbb{R}^3$ into a single **8D vector**:
$$\underline{\mathbf{q}} = \mathbf{q} + \epsilon \mathbf{q}' \in \mathbb{R}^8, \qquad \mathbf{q}' = \frac{1}{2}(0, \mathbf{t}) \otimes \mathbf{q}$$
where $\epsilon \neq 0$ and $\epsilon^2 = 0$ acts just like a first-order Calc I Taylor tag: whenever two $\epsilon$ terms multiply, $\epsilon^2 \to 0$ drops automatically!

Not every vector in $\mathbb{R}^8$ is a rigid motion. Valid poses satisfy **two smooth scalar equations**:
$$c_1(\underline{\mathbf{q}}) = \|\mathbf{q}\|^2 - 1 = 0, \qquad c_2(\underline{\mathbf{q}}) = \mathbf{q}^T \mathbf{q}' = 0$$
Just like $x^2 + y^2 + z^2 - 1 = 0$ carves a 2D sphere out of $\mathbb{R}^3$, $(c_1, c_2) = (0, 0)$ carves a **6-dimensional curved constraint manifold** ($\dim = 8 - 2 = 6$) inside $\mathbb{R}^8$!

### Linear Algebra Trick: $8 \times 8$ Hamilton Matrices
Although pose composition $\underline{\mathbf{q}}_1 \otimes \underline{\mathbf{q}}_2$ is non-commutative, it is **bilinear**, so we can write it as ordinary $8 \times 8$ matrix-vector multiplication:
$$\underline{\mathbf{q}}_1 \otimes \underline{\mathbf{q}}_2 = \overset{+}{\mathbf{H}}(\underline{\mathbf{q}}_1)\underline{\mathbf{q}}_2 = \overset{-}{\mathbf{H}}(\underline{\mathbf{q}}_2)\underline{\mathbf{q}}_1$$
This lets us differentiate any multi-joint robot chain using nothing more than the Calc III chain rule and matrix multiplication!

---

## 2. How Modular Code Is Organized

Before coding `exercise.py`, inspect the shared building blocks in [`src/bimanual_lab/`](../../src/bimanual_lab/):
- [`se3.py`](../../src/bimanual_lab/se3.py): Quaternion product `quat_mul`, $4 \times 4$ `se3_exp` / `se3_log`, and `extract_screw_axis`.
- [`dual_quat.py`](../../src/bimanual_lab/dual_quat.py): $4 \times 4$ quaternion Hamilton blocks `quat_hamilton_plus`, `quat_hamilton_minus`, `dq_from_quat_pos`, `dq_normalize`, `dq_hemisphere`.
- [`panda_kinematics.py`](../../src/bimanual_lab/panda_kinematics.py): Franka Emika Panda Craig Modified DH table `PANDA_MDH_TABLE`, `mdh_transform_se3`, and `finite_diff_jacobian`.

---

## 3. Your Tasks (`exercise.py`)

Implement the 6 functions marked `# TODO(student):` in [`exercise.py`](exercise.py):
1. `hamilton_plus(dq)` and `hamilton_minus(dq)` ($8 \times 8$ matrices built from $4 \times 4$ blocks)
2. `dq_mul(dq1, dq2)` (1-line matrix-vector product!)
3. `dq_exp(twist)` and `dq_log(dq)` (Mozzi-Chasles dual-angle screw map between $\mathbb{R}^6$ twists and $\mathbb{R}^8$ poses)
4. `dq_jacobian(q, dq_base)` ($8 \times 7$ analytical Franka Panda Jacobian via Hamilton chain rule)

### Workflow Commands
```bash
# 1. Preview the visualizers first using the reference solution:
USE_SOLUTION=1 python labs/lab01_dual_quaternions/vis_lab01.py --headless

# 2. Implement the TODOs in exercise.py, then run the autograder:
pytest tests/test_lab01.py

# 3. Launch live 3D ScLERP + MuJoCo single-Panda FK overlay with YOUR code:
python labs/lab01_dual_quaternions/vis_lab01.py --mode interp
python labs/lab01_dual_quaternions/vis_lab01.py --mode mujoco
```
