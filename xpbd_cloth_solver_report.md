# XPBD Parachute Canopy Solver — Technical Report

## 1. Core Concepts

`xpbd.py` implements **Extended Position Based Dynamics (XPBD)** with small-step symplectic Euler integration (Macklin et al., 2019) and analytical dihedral bending (Muller et al., 2007).

In traditional force-based cloth simulation, stiff fabrics produce huge internal forces that easily destabilize explicit time integrators. XPBD avoids this by expressing elastic potential energy as geometric constraints $C(\mathbf{x}) = 0$ with physical **compliance** $\alpha = 1/k$ (inverse stiffness):

$$U(\mathbf{x}) = \frac{1}{2} C(\mathbf{x})^T \alpha^{-1} C(\mathbf{x})$$

Instead of integrating stiff internal forces directly, the solver predicts vertex positions from external loads (gravity and wind drag) and then iteratively projects vertices onto the constraint manifolds using:

$$\Delta \lambda = \frac{-C(\mathbf{x}) - \tilde{\alpha}\lambda}{\sum_i w_i \|\nabla_{\mathbf{x}_i} C\|^2 + \tilde{\alpha}}, \qquad \tilde{\alpha} = \frac{\alpha}{h^2}$$

where $w_i = 1/m_i$ is inverse mass, $h = \Delta t / N_{\text{sub}}$ is the substep size, and $\lambda$ is the Lagrange multiplier reset at the start of every substep. After constraint projection, velocities are recovered directly from the position change:

$$\mathbf{v} = \frac{\mathbf{x} - \mathbf{x}_{\text{prev}}}{h}$$

---

## 2. How Cloth Material Properties & Energies Are Modeled

A common question is whether the solver uses continuum finite-element (FEM) stress-strain tensors (such as St. Venant-Kirchhoff or Neo-Hookean energies) or separate shear/area constraints. **`xpbd.py` does not use a continuum FEM stress-strain tensor.** Instead, it models the cloth's elastic energy through two discrete geometric energies that map directly to physical fabric parameters:

* **In-Plane Stretch & Shear Energy (Edge Distance Constraints):** Every structural triangle edge enforces $C = L - L_0$ with compliance calibrated to the fabric's in-plane membrane stiffness $EA = 1.0 \times 10^5\text{ N/m}$ (Young's modulus times fabric thickness) via $\alpha = \frac{3\sqrt{3}}{4 EA}$. Because a triangle cannot shear or change area without changing its edge lengths, constraining all three edges of every triangle implicitly captures both **in-plane stretching and shearing resistance** as well as near-constant surface area.
* **Out-of-Plane Bending Energy (Dihedral Hinge Constraints):** Every pair of adjacent triangles sharing an interior edge enforces $C = \arccos(\mathbf{u}_1 \cdot \mathbf{u}_2) - \phi_0$ against the rest dihedral angle $\phi_0$. This resists folding and preserves sculpted canopy geometry (such as the 24 ribbed gores on the Spheroid mesh) while allowing smooth billowing.
* **Unilateral Cable Energy (Tension-Only Suspension Lines):** Optional suspension lines and risers (`extra_edges`) act as unilateral distance constraints—they resist stretching when $L > L_0$ (with high stiffness, $\alpha = 1.0 \times 10^{-5}\text{ m/N}$) and exert zero force when slack ($L \le L_0$).
* **What Is Not Explicitly Modeled:** Orthotropic warp/weft anisotropy, explicit triangle-area or continuum FEM strain-tensor energies, fabric porosity, and cloth-to-cloth self-collision (handled as a separate module).

---

## 3. How the Methods Work (Plain-English Guide)

For a first-time reader looking at `xpbd.py`, here is what each major component does conceptually:

* **Small-Step Integration (`substeps` vs. `iterations`):** Each simulation step $\Delta t$ is chopped into smaller time slices (`substeps`) where wind and gravity are re-evaluated. Inside each slice, the solver runs a few quick cleanup passes (`iterations`) to pull stretched edges and bent hinges back into shape. Using more small substeps makes the fabric behave crisply and prevents explosive snapping.
* **Graph Coloring (`greedy_colour` / `colour_order`):** On a GPU, thousands of edges are processed at the same time. If two edges sharing a vertex update it simultaneously, they overwrite each other (a race condition). Graph coloring sorts edges into non-overlapping groups ("colors") so no two edges in the same color touch—allowing the GPU to solve each color in parallel with zero conflicts.
* **Hybrid Projection (`_k_constraints_hybrid`):** Combines two parallel strategies in one kernel:
  * **Colored Gauss-Seidel** for stretch edges and cables (updates vertices color-by-color so tension travels quickly across the cloth).
  * **Jacobi Relaxation** for dihedral bending (every hinge computes its preferred correction independently, and each vertex takes a damped average of all corrections touching it, weighted by $\omega = 0.8$).
* **Fused Substep Kernel (`_k_substep_fused`):** Packs velocity recovery, aerodynamic wind drag, gravity, position prediction, and multiplier resets into a single GPU kernel call to minimize Windows/GPU launch overhead.
* **Auto-Calibrated GPU Loads (`_calibrate_loads`):** At startup, `xpbd.py` queries the project's reference NumPy force function on a few random poses and runs a least-squares fit to extract the exact drag constant ($k = 0.6125$) and gravity vector. It then computes those identical forces directly on the GPU, falling back to NumPy automatically if parity ever fails.
* **Zero-Sync GPU Stepping (`sync_cpu=False`):** During interactive viewing, vertex positions stay in GPU memory between frames so the 3D renderer draws them directly without copying arrays back and forth to the CPU.

---

## 4. Key Parameters in `xpbd.py`

| Parameter | Default (`xpbd.py`) | Viewer (`run_all_meshes.py`) | Purpose |
| :--- | :--- | :--- | :--- |
| `dt` | $1/240\text{ s}$ | $1/240\text{ s}$ (4 steps/frame) | Base simulation timestep |
| `substeps` | `8` | `6` (Flat/Geoid), `16` (Spheroid) | Time subdivisions per step |
| `iterations` | `2` | `4` | Constraint passes per substep |
| `fabric_EA` | $1.0 \times 10^5\text{ N/m}$ | $1.0 \times 10^5\text{ N/m}$ | Membrane stiffness (sets stretch $\alpha$) |
| `bending_mode` | `"dihedral"` | `"dihedral"` | Analytical hinge bending (or `"distance"`) |
| `bending_compliance` | $1.0 \times 10^{-2}$ | $1.0 \times 10^{-2}$ ($5.0 \times 10^{-3}$ Spheroid) | Bending softness |
| `extra_edge_compliance` | $1.0 \times 10^{-5}\text{ m/N}$ | $1.0 \times 10^{-5}\text{ m/N}$ | Tension-only cable stiffness |
| `projection` | `"hybrid"` | `"hybrid"` | Colored GS stretch + Jacobi bend |
| `jacobi_omega` | `0.8` | `0.8` | Jacobi relaxation weight for bending |
| `damping` | `0.3` | `0.3` | Exponential velocity damping |
| `max_velocity` | $60.0\text{ m/s}$ | $60.0\text{ m/s}$ | Stability velocity clamp |

---

## 5. Verification Tests & Benchmark Performance

### Automated Unit Tests (`22 / 22 PASS`)
Running `python -m unittest discover -s tests -v` executes three test suites:

* **`tests/test_harness.py` (5 tests):** Checks the shared `Canopy` interface contract, gravity, winding-invariant aerodynamic drag, degenerate-triangle safety, and pin/reproducibility invariants.
* **`tests/test_mesh.py` (7 tests):** Verifies OBJ/NPZ mesh loading, axis conversion, rejection of non-triangular or disconnected meshes, custom initial states, and CLI CSV/JSON recording.
* **`tests/test_xpbd.py` (10 tests):** Tests `xpbd.py` specifically:
  * Analytical dihedral gradients vs. finite differences ($< 10^{-6}$ error) and Taichi-vs-NumPy kernel parity.
  * Conflict-free, contiguous graph coloring.
  * Auto-calibrated GPU load parity against the reference base forces ($< 10^{-4}$).
  * Exact pin locking and finite state stability over 200 steps.
  * Bit-exact determinism (`colored` mode), serial-vs-colored discretization agreement, bending shape response, and NumPy fallback execution.

### Headless Stability & Error Analysis Across All 3 Parachute Shapes
Evaluated via `run_all_meshes.py --headless --seconds 2.0 --backend vulkan` (480 steps at $\Delta t = 1/240\text{ s}$, `8 substeps x 2 iter`, Wind: $5\text{ m/s}$ updraft, $2\text{ m/s}$ gust at $0.35\text{ Hz}$):

| Shape | Verts / Tris (+Lines) | Mean Strain | Max Strain | Area Drift | Mean / Max Bend Err | Max Cable Stretch | Pin Error | Load Parity | Compute Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Flat (`SqSheet`)** | 441 / 800 | 0.26% | 2.41% | +0.17% | $1.81^\circ$ / $7.8^\circ$ | N/A | $0.0\text{ m}$ | $4.4 \times 10^{-7}$ | 7.47 s |
| **Spheroid (24-Gore)** | 2,724 / 4,800 (+224) | 0.68% | 41.99% | +0.42% | $1.16^\circ$ / $15.7^\circ$ | 0.31% | $0.0\text{ m}$ | $7.2 \times 10^{-7}$ | 8.29 s |
| **Geoid** | 684 / 900 (+224) | 0.04% | 1.56% | +0.02% | $0.13^\circ$ / $1.6^\circ$ | 0.18% | $0.0\text{ m}$ | $6.2 \times 10^{-7}$ | 7.99 s |

### Summary of Results
* **High Geometric Fidelity:** Surface area drift remains under **0.42%** on all shapes, suspension lines stretch less than **0.31%**, and mean dihedral bending error stays within **$0.13^\circ$ to $1.81^\circ$**—preserving the 24 sculpted gores on the Spheroid dome.
* **Exact Boundary Conditions & Load Parity:** Pinned vertices exhibit identically **$0.0\text{ m}$** drift, and GPU external loads match the reference NumPy forces to $\sim 10^{-7}$ (the `float32` precision floor).
* **Localized Spheroid Peak Strain:** The 41.99% max strain on the Spheroid is confined to a few single-vertex rim attachment points where aerodynamic load funnels into the suspension lines (mean strain across all 7,320 cloth edges is only **0.68%**).
* **Interactive Performance:** All three shapes complete 2.0 s of headless simulation in **7.5 to 8.3 s** on Vulkan, and run smoothly in the interactive 3D viewer at **30 to 35 FPS** (Flat and Geoid) and **18 to 20 FPS** (24-gore Spheroid).