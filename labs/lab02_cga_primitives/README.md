# Lab 02: Conformal Geometric Algebra (CGA) Demystified via Linear Algebra

**Reference reading:** Löw & Calinon (2023), *Extending the Cooperative Dual-Task Space in Conformal Geometric Algebra*, Section II-B.

---

## 1. Conceptual Story: One Multiplication Rule for Points, Circles, Spheres, and Poses!

### Why go beyond Dual Quaternions?
In Lab 01, Unit Dual Quaternions gave us a clean, singularity-free 8D manifold for **rigid poses**. However, manipulation tasks involve rich **geometric shapes**:
- Reaching a **point** with whichever hand is closer
- Grasping opposite sides of a circular **bucket rim**
- Aligning two gripper **lines/axes** or keeping a tray perpendicular to gravity

In standard robotics, every shape requires a totally separate custom formula and `if/else` case. **Conformal Geometric Algebra ($\mathbb{G}_{4,1}$)** unifies *shapes* and *rigid motions* inside a **single 32-dimensional vector space** (`multivector = np.zeros(32)`) equipped with a precomputed $32 \times 32 \times 32$ multiplication table `CAYLEY`:
```python
gp(X, Y) = np.einsum("ijk,i,j->k", CAYLEY, X, Y)
```

### Embedding 3D Points into 5D Conformal Space
We embed $\mathbf{x} = (x_1, x_2, x_3) \in \mathbb{R}^3$ into a 5D basis $\{e_1, e_2, e_3, e_0, e_\infty\}$ (where $e_0$ represents the origin, $e_\infty$ represents infinity, $e_0^2 = e_\infty^2 = 0$, and $e_0 \cdot e_\infty = -1$):
$$P(\mathbf{x}) = e_0 + x_1 e_1 + x_2 e_2 + x_3 e_3 + \frac{1}{2}\|\mathbf{x}\|^2 e_\infty$$

Watch the four miracles that immediately fall out of linear algebra:
1. **Inner Product ($X \cdot Y$) turns Euclidean distance into a linear dot product:**
   $$P(\mathbf{x}_1) \cdot P(\mathbf{x}_2) = -\frac{1}{2}\|\mathbf{x}_1 - \mathbf{x}_2\|^2$$
2. **Outer / Wedge Product ($X \wedge Y$) spans geometric shapes directly from points:**
   - $P_1 \wedge P_2 \to$ **Point-Pair** (two discrete points!)
   - $P_1 \wedge P_2 \wedge P_3 \to$ **Circle** passing through 3 points!
   - $P_1 \wedge P_2 \wedge e_\infty \to$ **Line** passing through 2 points!
   - $P_1 \wedge P_2 \wedge P_3 \wedge P_4 \to$ **Sphere** passing through 4 points!
3. **Motors ($M = \exp(B)$) & Universal Sandwich Product ($Y = M X \widetilde{M}$):**
   The 8 nonzero components of a CGA Motor map **1-to-1** onto Lab 01's Unit Dual Quaternion, AND $M X \widetilde{M}$ rigidly moves *any* point, point-pair, circle, line, or sphere with the exact same formula!
4. **Commutator Product ($X \times Y = \frac{1}{2}(XY - YX)$) measures containment & alignment:**
   For example, $C \times (P_1 \wedge P_2) = 0$ when both points lie on circle $C$!

---

## 2. How Modular Code Is Organized

Inspect [`src/bimanual_lab/cga32.py`](../../src/bimanual_lab/cga32.py) to see how `build_cayley_table()` constructs `CAYLEY`, `WEDGE_TENSOR`, and `INNER_TENSOR` in ~45 lines of pure NumPy, plus shape extractors (`extract_circle_params`, `extract_sphere_params`, `extract_point_pair_endpoints`) used by [`plotting.py`](../../src/bimanual_lab/plotting.py).

---

## 3. Your Tasks (`exercise.py`)

Implement the 5 core geometric operations in [`exercise.py`](exercise.py):
1. `up_project_point(x)`
2. `inner(X, Y)`
3. `wedge(X, Y)`
4. `commutator(X, Y)`
5. `apply_motor(M, X)`

### Workflow Commands
```bash
# 1. Preview the 3D CGA Shape Sandbox with the reference solution:
USE_SOLUTION=1 python labs/lab02_cga_primitives/vis_lab02.py --headless

# 2. Implement the TODOs in exercise.py and run pytest:
pytest tests/test_lab02.py

# 3. Launch the interactive 3D CGA Shape Sandbox with sliders:
python labs/lab02_cga_primitives/vis_lab02.py
```
