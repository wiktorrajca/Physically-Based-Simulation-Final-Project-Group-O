# Santa's Parachute Presents

Physically Based Simulation final project, Group O.

## Python environment

Use Python 3.12. From the project directory, create and activate a virtual
environment, then install the pinned dependencies:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell instead.

If `.venv` already exists, activate it with `source .venv/bin/activate`.
Select `.venv/bin/python` as the interpreter in your editor.
Run `deactivate` to leave the environment.

## Shared canopy experiments

Start the interactive 3D viewer from this directory:

```sh
python run_test.py --scene open
python run_test.py --scene bundled --upwind 5 --gust 2 --gust-hz 0.35
```

The window has independent sliders for upward wind speed, side gust amplitude,
and gust frequency. Pause/resume, single-step, reset, scene switching, and
wireframe controls are provided. Orange points mark the four fixed corners.
The green arrow shows the instantaneous wind direction, scaled for display.
Hold the right mouse button to look around and use WASD/QE to move. Space pauses,
R resets, and Esc exits. Wind changes take effect immediately; reset preserves
the current wind settings. Each rendered frame advances four steps of 1/240 s
by default. If computation is slow, playback slows rather than skipping steps.

The default NumPy reference implementation makes the harness runnable. It uses
distance projections and has **no bending or self-collision model**. It is a
demonstration, not a calibrated candidate for the final canopy.

### Importing different meshes

Use `--mesh` to replace the generated square with your own rest mesh. No solver
changes are needed if the implementation works with arbitrary triangle topology.
A sample circular cloth is included:

```sh
python run_test.py --mesh meshes/disk.obj --scene open
python run_test.py --mesh meshes/disk.obj --scene bundled --upwind 6 --gust 1
python run_test.py --mesh meshes/disk.obj --headless --seconds 5 --csv results/disk.csv
```

Supported files:

- **OBJ:** vertex positions and triangulated faces. Export only the cloth from
  Blender, triangulate its faces, and choose the export axes deliberately.
  Texture coordinates, normals, materials, and object/group names are ignored.
  Face entries such as `1/2/3`, `1//3`, and negative relative indices are accepted.
  Quads and other polygons are rejected with an instruction to triangulate;
  the importer does not choose a triangulation for you.
- **NPZ:** arrays named `vertices` (N × 3 coordinates) and `triangles` (T × 3
  zero-based integer indices). Save with
  `np.savez("cloth.npz", vertices=vertices, triangles=triangles)`.

File units are treated as metres by default. Use `--mesh-scale 0.01` for a file
whose coordinate values are in centimetres. Simulation uses Y up. If the exported
file is Z up, use `--up-axis z`; X up is also supported. These flags apply to
both the rest and optional initial mesh. The importer preserves vertex order,
does not weld seams, and does not normalize the rest shape. `--size` and
`--resolution` affect only generated squares, not imported meshes.

```sh
python run_test.py --mesh meshes/my_canopy.obj --up-axis z --mesh-scale 0.01
```

By default, four distinct boundary vertices nearest the X/Z bounding-box corners
are selected as pins. This is a deterministic convenience for disks and sheets;
inspect or override the selection for irregular shapes:

```sh
python run_test.py --mesh meshes/disk.obj --inspect-mesh
python run_test.py --mesh meshes/disk.obj --pins 49,53,57,61
```

Inspection prints mesh size, rest bounds, total mass, selected pins, their initial
coordinates, and boundary vertex IDs/coordinates without opening a window.
`--pins` always uses **zero-based imported vertex indices**: OBJ vertex 1 is
simulation vertex 0. Exactly four distinct indices are required. Manual pins
may be interior vertices. Meshes without an open boundary require explicit pins.

For an imported mesh, `open` and `bundled` retain its rest geometry but construct
initial positions by centering the X/Z footprint, scaling that footprint by 0.9
or 0.25, lifting its lowest Y to 1.5 m, and adding the scene's bulge/corrugations.
Existing rest curvature is retained in Y. This requires nonzero X and Z extents.
The procedural placement is a convenience, not a fold-preserving transformation.

For full control, export a second mesh with your desired initial geometry:

```sh
python run_test.py --mesh meshes/rest.obj --initial-mesh meshes/folded.obj --pins 0,20,420,440
```

The second mesh must preserve vertex identity/order and triangle connectivity.
Face ordering and winding may differ. Move existing vertices to fold the mesh;
do not add/remove/reorder vertices or change triangulation. The importer can
check counts/connectivity but cannot prove semantic vertex identity when a
reordering happens to preserve connectivity. Initial coordinates are used
exactly after the explicit axis/unit conversion: there is no automatic centering,
lifting, or scene deformation. Pin positions come from that initial mesh. This
overrides the procedural scene geometry, so scene-switch buttons are hidden;
reset still works. Supply a rest mesh that represents your material's actual
undeformed geometry, not a folded export reused as the rest state.

The importer rejects non-finite coordinates, unused vertices, duplicate or
degenerate triangles, non-manifold edges, and disconnected components with no
pin. Fix/weld export seams as needed. It does not detect self-intersections.
CSV configuration sidecars record source paths, source-file SHA-256 hashes,
transforms, and the resolved pin indices for imported experiments.

### Scene definitions

All coordinates use metres, seconds, kilograms, and newtons, with **Y up**.
Without `--mesh`, both scenes share a 2 m square, flat material rest mesh with 21 × 21 vertices,
800 triangles, and a surface density of 0.15 kg/m² (total mass 0.6 kg).
Mass is distributed to triangle vertices from rest areas. Four corner vertices
are fixed directly in space, with zero inverse mass and zero velocity.
There are no ropes or payload in these tests. The ground grid is a visual
reference only, without collision response.

- `open`: 1.8 m square footprint with a small initial central bulge. Corner
  height is 1.5 m. The fabric has a little slack relative to its rest dimensions.
- `bundled`: 0.5 m square footprint with vertical corrugations, corners still
  at 1.5 m. The cloth is compressed and folded initially; its material rest mesh
  remains the same flat 2 m square. Closely fixed corners limit how far the
  footprint can open, so expect billowing between pins rather than a fully
  spread parachute. Anchors do not move outward during the test.

This bundled setup avoids coincident vertices but does not enforce isometric
folds or prevent later self-intersection. It tests robustness and unfolding,
not physically validated parachute inflation. Comparing the two scenes directly
also changes the boundary conditions; compare implementations within each scene.

The shared external load model includes constant gravity `(0, -9.81, 0)` and
two-sided quadratic normal drag evaluated on current triangle areas. Air velocity
is measured relative to cloth velocity. Each triangle's load is divided equally
among its vertices. There is no lift, tangential skin friction, shielding,
self-collision, or simulated fluid. Wind is spatially uniform:

```text
wind(t) = (gust * sin(2π f t), upwind, 0.5 * gust * sin(4π f t))
```

Zero gust means steady updraft. Zero updraft and gust means gravity only.
The damping convention is `velocity *= exp(-damping * dt)`, with damping 0.3/s.
Material-model stiffness parameters belong to each implementation and must be
documented/calibrated by its author; equal parameter values across different
formulations are not assumed to describe the same fabric.

### Implement your canopy

Copy [canopy/template.py](canopy/template.py) into a new module, inherit from
`canopy.Canopy`, and implement `_step(dt)`. For example:

```sh
python run_test.py --implementation canopy.fem:FEMCanopy --scene open
```

The module/class in this command is an example to create, not a bundled solver.
The public contract is defined in [canopy/base.py](canopy/base.py):

- Constructor receives a `Scene` containing rest geometry, initial geometry,
  topology, pins, wind, gravity, and shared material/load settings.
- `positions` and `velocities` are NumPy arrays of shape `(N, 3)`. These arrays
  are the interface to the viewer and diagnostics; a solver may internally use
  Taichi fields, but must synchronize the arrays when `_step` returns.
- `_step(dt)` owns cloth forces/energies/constraints and integration. Call
  `self.external_forces()` for shared loads. Intermediate positions, velocities,
  and times can be supplied when evaluating loads inside your own solver.
- Respect pins throughout your solve using `inverse_masses == 0` or elimination
  of fixed degrees of freedom. The base wrapper also restores exact pins after
  each step, rejects non-finite output, and advances `time` automatically.
- Internal substeps and iterations are allowed. Reevaluate external forces as
  needed and report your solver settings when comparing timings. Do not mutate
  the shared rest geometry or interpret the bundled state as a new rest shape.
- Reset constructs a fresh implementation instance. The runner initializes
  Taichi before constructing your custom solver, including in headless mode.
  Allocate your fields in the constructor, and do not call `ti.init()` again.
  The reference solver's headless runs skip Taichi initialization entirely.

The interface intentionally does not impose a common internal energy or solver.
See [canopy/reference.py](canopy/reference.py) for a working, minimal example.

### Discrete shells baseline

[ShellCanopy](canopy/shell.py) sums the lecture's edge-length, triangle-area,
and signed dihedral-angle energies. It measures rest lengths, areas, and angles
on the undeformed mesh. Only interior edges contribute bending energy.

```sh
python run_test.py --implementation canopy.shell:ShellCanopy --scene open
python run_test.py --implementation canopy.shell:ShellCanopy --scene bundled --headless --csv results/shell-bundled.csv
```

The solver uses analytic forces and semi-implicit Euler integration with a
maximum internal substep of 1/2880 s (12 substeps per default runner step).
The constructor defaults for `k_length`, `k_area`, and `k_bend` are 150 N/m,
100 N/m, and 0.005 J, respectively. They are provisional settings for the
benchmark. Stiffer cloth or finer meshes can require smaller substeps. To test a
smaller substep from the command line, set `--dt` below the default substep cap.
The bundled scene can develop self-intersections because the solver currently
has no self-contact.

To test a folded start with the same 0.5 m by 0.5 m pin layout as the
original bundle, use these matching rest and initial meshes:

```sh
python run_test.py --implementation canopy.shell:ShellCanopy --scene bundled \
    --mesh meshes/SqSheet-fold-rest.obj --initial-mesh meshes/SqSheet-folded.obj
```

Four triangular corner panels fold 120° inward along the edges of a central
diamond, with the canopy above the four pins at Y = 1.5 m.
The matching rest mesh uses the same flat square and vertex IDs as
`SqSheet.obj`, with 20 cell diagonals flipped to place creases on triangle
edges. Each panel rotates rigidly, preserving edge lengths and triangle
areas to file precision. The pose starts with bending energy and effectively
zero length or area energy. The folds bring the pins closer in both axes.
Use the standard `bundled` command above for the original compression stress test.

For a tighter starting pack, use the separate Miura pleat meshes:

```sh
python run_test.py --implementation canopy.shell:ShellCanopy --scene bundled \
    --mesh meshes/compact-pleat-rest.obj --initial-mesh meshes/compact-pleat-start.obj
```

The fold packs roughly 4 m² of fabric above four pins at Y = 1.5 m. The pins
form an 8 cm by 8 cm square. The folded mesh spans about 33 cm by 8 cm
horizontally and rises 25 cm above the pins. The rest mesh has slightly
staggered rows to allow folding in both directions while preserving edge
lengths and triangle areas. With the pins fixed, the loose fabric can
billow outward. Self-contact and suspension lines would be needed to assess
realistic deployment from this tightly packed pose.

### Discrete shells with self-contact

Install the optional [IPC Toolkit](https://github.com/ipc-sim/ipc-toolkit)
dependency, then select the contact-enabled shell implementation:

```sh
python -m pip install -r requirements-contact.txt
python run_test.py --implementation canopy.shell_contact:ContactShellCanopy --scene bundled \
    --mesh meshes/compact-pleat-rest.obj --initial-mesh meshes/compact-pleat-start.obj
```

Use `--headless --seconds 5 --csv results/compact-contact.csv` for a recorded
run. `canopy.shell:ShellCanopy` selects the baseline for comparison on the
same inputs.

After the elastic and aerodynamic velocity update, the contact solver projects
approaching cloth layers apart using frictionless normal impulses. It then uses
swept vertex–face and edge–edge checks to limit the proposed displacement,
with a static intersection and separation check before accepting the pose.
When all primitive pairs start farther apart than they can travel during the
substep, the solver takes the full step directly. For nearby layers it reuses
the initial broad-phase candidates when they cover the corrected motion.
Fixed pins retain zero inverse mass throughout. The default contact clearance
parameter is 0.05 mm, with the velocity solve aiming for a 0.2 mm gap and a
smaller safety distance for continuous checks. Start from a separated mesh.
The fallback can cut motion for the whole mesh in a substep, which introduces
damping. Contact also adds substantial compute time in dense folds. The solver
models contact without friction.

### Discrete shells with XPBD contact

Use the same compact pleat to compare with the velocity-based contact solver:

```sh
python -m pip install -r requirements-contact.txt
python run_test.py --implementation canopy.position_contact:PositionContactShellCanopy \
    --scene bundled --mesh meshes/compact-pleat-rest.obj --initial-mesh meshes/compact-pleat-start.obj
```

The discrete shell forces predict a new pose. The [XPBD](https://mmacklin.com/xpbd.pdf) solver corrects that
pose by enforcing unilateral signed gap constraints. It linearizes the gap
from the incoming side, so even a prediction that jumps to the far side
pushes back toward the original side. The default constraints are rigid
(zero compliance). Corrections are weighted by inverse mass, and velocities
are reconstructed from the accepted displacement. Swept CCD checks accepted
segments and the solver can refresh contact geometry when a segment is cut
short. This reference implementation uses the detailed mesh and the shell's
original substep cap. It is intended for correctness comparisons, with
headless runs for timing.

The full mesh takes longer than real time to simulate, especially during
deployment. To see the exact simulated frames at simulation speed, record
the trajectory once and open it in the viewer:

```sh
python run_test.py --implementation canopy.position_contact:PositionContactShellCanopy \
    --scene bundled --mesh meshes/compact-pleat-rest.obj --initial-mesh meshes/compact-pleat-start.obj \
    --headless --seconds 5 --record-trajectory results/compact-xpbd.npz
python run_test.py --replay results/compact-xpbd.npz
```

The recording includes the topology, pins, wind settings, and original poses
(60 samples per second with default settings). The viewer follows elapsed
wall time and displays saved frames without interpolation. Space pauses or
resumes, R rewinds, and the next-frame button advances one saved pose.
Camera and wireframe controls work during playback. To change wind, record
another run with new settings.

### XPBD cloth with self-contact

`PositionContactXPBDCanopy` couples Taichi XPBD cloth constraints with CPU contact
constraints inside every internal substep. It starts with the configured cloth
iterations, then alternates contact with further cloth sweeps, for at most eight
contact passes. Each pass refreshes nearby pairs and distance gradients at the
latest accepted pose. Contact multipliers persist through these passes and reset
at the next substep, following the accumulated multiplier update in
[XPBD](https://matthias-research.github.io/pages/publications/XPBD.pdf).

The contact block uses a sparse, mass-weighted solve with nonnegative total
multipliers. Clarabel solves for the smallest mass-weighted vertex displacement
that satisfies the active contact planes. The SciPy multiplier solver serves as
a fallback if Clarabel is unavailable or cannot solve a block. Point-point and
interior point-edge gaps and normals are assembled in NumPy batches on dense meshes.
The solver adds constraints when correcting one pair would violate another.
Continuous collision detection checks every accepted segment. If a segment is
shortened, both material and contact multiplier increments are shortened too.
The actual rounded float32 endpoints are checked before being written to Taichi.
Several accepted segments can form a curved path within one substep. Velocities
are reconstructed from the final accepted displacement.

Constructor options include `coupling_iterations=8`, `contact_iterations=2000`
(per contact active-set solve), and `contact_tolerance=1e-6` metres. The solver's
`contact_statistics` reports passes, limited passes, unconverged contact blocks,
and the most recent linearized gap error. Swept checks remain active when a
contact block reaches its iteration limit.

```sh
.venv/bin/python run_test.py \
    --implementation canopy.xpbd_contact:PositionContactXPBDCanopy \
    --scene bundled --mesh meshes/compact-pleat-rest.obj \
    --initial-mesh meshes/compact-pleat-start.obj --steps-per-frame 1

.venv/bin/python run_test.py \
    --implementation canopy.xpbd_contact:ContactXPBDCanopy \
    --scene bundled --mesh meshes/compact-pleat-rest.obj \
    --initial-mesh meshes/compact-pleat-start.obj --steps-per-frame 1
```

Install `requirements-contact.txt` in the project environment. These adapters
transfer data between Taichi and CPU contact code, adding substantial computation.
`ContactXPBDCanopy` preserves the original velocity-based correction after each
substep for comparison. The previous sequential position-contact adapter is also
available as `canopy.xpbd_contact:SequentialPositionContactXPBDCanopy`.

On the development Mac, the first compact-pleat timestep (1/240 s, eight
substeps) took 74.4 s with the earlier coupled solver and 39.4 s with Clarabel
and batched contact geometry. All 64 published segments in each run passed
independent swept and static checks. On the same saved first cloth prediction
from the bundled 24Spheroid, one contact pass took 23.3 s before and 6.9 s after.
Both met the 1 µm linearized contact tolerance. These are startup measurements.

In the earlier SciPy-only 0.02 s compact-pleat comparison, the coupled version reached summed projected
area 1.37 m² versus 0.0185 m² for sequential position contact. All 320 published
coupled segments passed independent swept and intersection checks, with zero pin
drift. The runs took approximately 133 s and 95 s respectively on the development
Mac. Mean absolute edge strain was 3.6%, with maximum 26% at the end of the coupled
run. This comparison establishes improved motion, while material convergence and
deployment quality need further evaluation. Both runs used the same material
compliances, pins, wind, starting mesh, and timestep. The coupled version adds
alternating constraint passes as described above.

A longer coupled run reached 0.1 simulated seconds in about 143 s, with projected
area 2.23 m². All 1,536 published segments passed independent swept and static
checks, with zero pin drift. Final mean absolute edge strain was 2.0%, with maximum
21%. Early motion reached the cloth solver's existing 60 m/s velocity cap.

The shell-based comparison classes remain available under `canopy.shell_contact`
and `canopy.position_contact`.

### Swept contact search for XPBD

Run the compact pleat with the same coupled XPBD solver and a local contact search:

```sh
.venv/bin/python run_test.py \
  --implementation canopy.xpbd_contact:SweptContactXPBDCanopy \
  --scene bundled --mesh meshes/compact-pleat-rest.obj \
  --initial-mesh meshes/compact-pleat-start.obj --steps-per-frame 1
```

For each proposed movement, IPC forms a box around the start and end of each
primitive and pads it by half the target separation. Overlapping boxes supply
pairs for the contact solve. Corrections can bring a different pair together,
so the solver performs a fresh swept check along the corrected path and checks
the float32 positions it publishes. The next pass rebuilds the search from
the accepted geometry.

### Original 24Spheroid accordion experiment

The archived starting mesh gathers the rim into 20 pleats. Successive rings alternate
inward and outward around an open central channel, stacking the fabric into a
32.5 × 32.5 × 45.8 cm bundle. The four original skirt pins form a 15.1 cm
square. The matching rest OBJ contains the original 4,800 faces and their
2,520 cloth vertices. The original OBJ also contains 28 line segments and eight
additional vertices used by those lines. The cloth-only rest OBJ omits that line
geometry, and this experiment uses the four fixed skirt pins.
The initial mean absolute edge strain is 4.6% (41.95% for procedural bundling).
IPC measures about 1.44 mm minimum initial separation between nonincident
features. Both rest lengths and bending targets come from the rest OBJ.

```sh
.venv/bin/python run_test.py \
  --implementation canopy.xpbd_contact:SweptContactXPBDCanopy \
  --scene bundled --mesh meshes/24Spheroid-rest.obj \
  --initial-mesh meshes/archive/24Spheroid-accordion-start.obj \
  --dt 0.00020833333333333335 --steps-per-frame 1 --start-paused
```

Press Space to run or use **Single simulation step** to inspect the release.
The small timestep above gives earlier visual feedback during dense initial
contact. In a CPU startup test, the horizontal spans grew from 32.5 cm to
about 37 cm in the first 0.005 simulated seconds. All 1,536 published segments
passed independent swept and endpoint collision checks with zero pin drift.
This verifies early widening. Full inflation remains unverified.

### Measure 24Spheroid deployment

Use the same accordion command above with
`--implementation canopy.xpbd_contact:DeploymentCanopy` to let the four skirt
vertices move. Four massless lines connect them to one fixed ground anchor.
Each line limits the maximum distance and allows slack. The straight segments
in the viewer show the endpoints. The cloth uses the swept-contact XPBD solver.

To try one contact correction per substep, use
`--implementation canopy.xpbd_contact:SinglePassDeploymentCanopy` with the
same command. Both versions use eight XPBD substeps by default. The single-pass
version checks the movement after each correction and defers any further cloth
adjustment to the next substep. Use
`--implementation canopy.xpbd_contact:SingleStepDeploymentCanopy` for the
one-substep experiment, which makes one contact call per full timestep.

The opening time is the first simulation step at which the top-view silhouette
covers at least 90% of the rest dome’s projected area. Overlapping folds count
once and the vent contributes no area. The viewer pauses at that step.
For a headless measurement, replace `--start-paused` with
`--headless --seconds 60`. The run stops at the threshold or at 60 simulated
seconds and prints the footprint fraction. A null opening time means the
threshold was never observed during the run.

### Run the lecture shell on the bundled 24Spheroid

The shell can use the same four suspension lines and accordion mesh as the
deployment experiment. It integrates the lecture’s edge, area, and dihedral
energies with a linearly implicit step. The sparse solve accounts for how the
elastic forces change during the step. Both contact variants find candidate
pairs along the predicted motion and check the accepted movement with swept CCD.

```sh
.venv/bin/python run_test.py \
  --implementation canopy.implicit_shell:DeploymentPositionShell \
  --scene bundled --mesh meshes/24Spheroid-rest.obj \
  --initial-mesh meshes/archive/24Spheroid-accordion-start.obj \
  --dt 0.00020833333333333335 --steps-per-frame 1 --start-paused
```

For a lighter preview, use `meshes/archive/24Spheroid-preview-rest.obj` and
`meshes/archive/24Spheroid-preview-accordion-start.obj` together in the same command.
These meshes retain all 21 radial rings and both extremes of each of the
20 accordion pleats. They sample every third vertex around each ring,
reducing the shell from 4,800 to 1,600 triangles. The automatic skirt
attachments select the same four physical points. Changes in triangulation
affect cloth stiffness and the opening motion. For a faster preview, use
`--dt 0.00034722222222222224` (1/2880 s). For rough motion studies, use
`--dt 0.0010416666666666667 --shell-max-substep 0.0010416666666666667`
(1/960 s). Both flags are needed for that larger internal step.

For faster position contact on a packed canopy, build the optional native
helper once on each Mac, then use the same run command:

```sh
c++ -O3 -std=c++17 -shared -fPIC canopy/contact_sweeps.cpp -o canopy/_contact_sweeps.so
```

Rebuild the helper and restart the viewer after updating it. The position-contact
shell remembers the previous step’s loaded contacts by their vertex IDs. When
a contact matches, the helper starts from its previous force and uses up to
four prediction sweeps. A cold start uses up to twelve. The solver
checks all candidate contacts after solving for those forces and still checks
the final movement for crossings. Without the library, the shell uses the
original contact solve.

Use `canopy.implicit_shell:DeploymentVelocityShell` in the same command to
project velocities using contact impulses. The position variant uses swept
XPBD constraints. For the four-fixed-pin experiment, use `ImplicitPositionShell`
or `ImplicitVelocityShell` from the same module.

### Inflate the bundled 24Spheroid in straight upwind

`InflatingDeploymentShell` uses the same shell and swept self-contact solver
with four suspension lines. Edge stiffness is 300, area stiffness is 100, and
bending stiffness is 0.005. The updraft supplies a prescribed pressure
difference across the fabric. It ramps from zero to half the air density
times the squared updraft speed over the first 0.2 simulated seconds.
At 5 m/s this is 15.3 Pa. Face winding on the upright rest canopy defines
the outward side throughout the fold. This approximation assumes a consistently
wound, vented dome and omits air leakage and flow between folds.

```sh
.venv/bin/python run_test.py \
  --implementation canopy.implicit_shell:InflatingDeploymentShell \
  --scene bundled --mesh meshes/24Spheroid-rest.obj \
  --initial-mesh meshes/24Spheroid-packed-pleats.obj \
  --upwind 5 --gust 0 --dt 0.00020833333333333335 \
  --steps-per-frame 1 --continue-after-opening
```

For the open comparison, use `--scene open` and omit `--initial-mesh`.
Both runs then use the same material and aerodynamic settings. The packed OBJ
stores the circumference in radial pleats and folds the height twice. Both OBJ
files use the same 2,520 vertices and 4,800 triangles. The packed starting
footprint is 0.0347 m², compared with 0.0695 m² for the original accordion.
Mean absolute edge-length error at release falls from 4.6% to 1.3%.

To distribute the suspension around the rim, replace the implementation in
the same command with `canopy.implicit_shell:DistributedSuspensionShell`.
This version retains the four original lines and adds three lines between each
pair around the outer skirt. Spacing is measured along the rest mesh boundary.
All sixteen tension-only lines meet at the same anchor. Recorded trajectories
include the attachment vertices so the live and replay viewers draw the same rig.

To reinforce the crown, use `canopy.implicit_shell:ReinforcedCrownShell`
with the same bundled mesh and wind settings. It keeps the sixteen-line rig and
adds a shape-matching force over the upper half of the dome. The force aims
at the panel’s rest curvature in its current position and orientation. Its
weight increases smoothly toward the vent. It engages as the skirt spreads
from 60% to 80% of its rest span and the vent-to-skirt distance grows from
85% to 110% of its rest value. This is a prescribed shape-assist model.

### Experimental local step limiting

Use `canopy.xpbd_contact:LocalContactXPBDCanopy` in the same command to try
local limiting. When the swept solver shortens a proposal, this variant looks
for individual vertex–face and edge–edge pairs that limit continuous motion.
It also marks vertices in pairs that violate endpoint clearance. It shortens
the proposed displacement on those vertices and tests the entire resulting
motion again, since nearby triangles can now travel along different paths.
It chooses this alternative when the swept-checked step retains more of the
proposed mass-weighted displacement. The solver then verifies the actual
float32 endpoint and path before publication. Material and contact multiplier
increments use the smallest accepted scale among the stencil's moving vertices.

`local_attempts` and `local_accepts` count blocked proposals and successful
local alternatives. Dividing `global_motion_sum` and `retained_motion_sum` by
`local_attempts` gives the average proposed motion fraction retained on those
same proposals, before the final float32 check.

### Experimental CCFR-style contact

`canopy.ccfr:CCFRXPBDCanopy` is a CPU contact prototype based on
[Convex Collision-Free Regions](https://arxiv.org/html/2607.26901v1). It constructs
mass-shared supporting-plane regions from vertex–face and edge–edge pairs,
including every primitive endpoint. Each vertex is projected independently after
each XPBD cloth sweep. A finite movement bound protects interactions beyond the
current search neighborhood.

The implementation uses a small feasible active-set solver for local Euclidean
projection. The paper describes Plesnik ERO projection. Physical response uses
pairwise XPBD normal repulsion with accumulated substep multipliers. The paper's
visibility-weighted response and friction are outside this prototype's scope.
These differences matter when interpreting the comparison with the paper.

Default settings are a 5 mm search/movement radius per pass, 0.05 mm contact
offset, 0.5 mm repulsion range, and repulsion compliance 0.001 m/N. Material
substeps and iteration counts come from the existing XPBD solver. The movement
radius can restrict attainable velocities. Float32 publication searches for a
representable endpoint satisfying the same local region, preserving sliding
motion when a rounding error would otherwise require a large backoff.

```sh
.venv/bin/python run_test.py \
    --implementation canopy.ccfr:CCFRXPBDCanopy \
    --scene bundled --mesh meshes/compact-pleat-rest.obj \
    --initial-mesh meshes/compact-pleat-start.obj --steps-per-frame 1
```

Independent audits are enabled by default. Each published segment is checked
with IPC Toolkit Additive CCD and a static intersection test. When conservative
CCD reports a shorter bound, a separate swept-candidate search must certify a
plane separating the complete swept convex hulls of every candidate pair. An
uncertified movement raises an error. Audit results and time spent on region
construction, projection, repulsion, and checking are in `contact.statistics`.

This is an additional experimental implementation. The compact-fold trial still
shows restricted opening, so it is useful for comparing local contact behavior
and its costs before adopting it for the canopy.

In the 0.1 s compact-fold trial, this variant took about 120 s and reached summed
projected area 0.27 m². All 384 published segments were certified with zero pin
drift. Final mean absolute edge strain was 2.0%, with maximum 36%. Region
construction accounted for about 99 s of the run. The coupled XPBD comparison
reached 2.23 m² in about 143 s. The CCFR-style prototype therefore remains a
restricted-opening experiment on this scene. Its numerical projection and
repulsion choices differ from the paper, so this does not establish the
performance of the authors' implementation.

### Newton VBD comparison

The benchmark uses Newton's self-contact solver on the same 512-triangle
compact pleat, with the same wind, gravity, and pin positions. Newton uses
its own membrane and bending model, so this compares two complete solvers.
The faster tested settings produced limited opening of the compact pleat.
Evaluate opening extent alongside collision counts and computation time.
Install Newton in a separate environment:

```sh
python3.12 -m venv .venv/newton-benchmark
.venv/newton-benchmark/bin/python -m pip install newton==1.8.0 warp-lang==1.19.0 numpy==2.5.4 ipctk==1.6.1

.venv/newton-benchmark/bin/python -m benchmarks.newton_pleat --hz 60
.venv/newton-benchmark/bin/python -m benchmarks.newton_pleat --hz 240
.venv/newton-benchmark/bin/python -m benchmarks.newton_pleat --solver xpbd --hz 240
```

On macOS the Newton run uses CPU. With a compatible NVIDIA GPU, pass
`--device cuda:0` for the Newton run. Timings exclude Newton's JIT warm-up,
rendering, and the independent IPC Toolkit intersection audit. The audit
examines every output pose. Compare opening extent and pin error alongside
the timings, since a nearly stationary pose can pass the intersection check.

To run Newton live with the original procedural bundled scene and interactive
wind controls, install the viewer dependency in the Newton environment:

```sh
.venv/newton-benchmark/bin/python -m pip install taichi==1.7.4
.venv/newton-benchmark/bin/python run_test.py \
    --implementation canopy.newton_vbd:NewtonVBDCanopy \
    --scene bundled --dt 0.016666666666666666 --steps-per-frame 1
```

To watch a Newton run in the project's viewer, save its poses and replay
them using the regular project environment:

```sh
.venv/newton-benchmark/bin/python -m benchmarks.newton_pleat --hz 60 --seconds 3 \
    --record-trajectory results/newton-pleat.npz
.venv/bin/python run_test.py --replay results/newton-pleat.npz
```

### Experimental native shell contact preview

Use the 32-triangle preview pleat for live interaction. It packs a 2 m sheet
above the same 8 cm pin square as the 512-triangle compact pleat. Its coarse
mesh resolves fewer wrinkles, so use the compact pleat for detailed comparisons.
Contact corrections can heavily damp motion and prevent the pleat from opening.
Build the preview library with a C++17 compiler on macOS or Linux:

```sh
python -m pip install -r requirements-contact.txt
c++ -O3 -std=c++17 -shared -fPIC canopy/preview_contact.cpp -o canopy/_preview_contact.so
python run_test.py --implementation canopy.preview_contact:PreviewContactShellCanopy \
    --scene bundled --mesh meshes/preview-pleat-rest.obj --initial-mesh meshes/preview-pleat-start.obj
```

The preview computes normal impulses in C++ and uses three internal substeps
per default runner step. It accepts the proposed motion when swept collision
detection clears it. Otherwise it bounds vertex motion with local separating
planes, then checks the resulting pose for intersections before accepting it.
The local limits can damp the cloth in tight contact. The preview uses a
different mesh and timestep from the detailed run.

### Repeatable runs and measurements

```sh
python run_test.py --headless --scene open --seconds 5 --csv results/open.csv
python run_test.py --headless --scene bundled --seconds 5 --csv results/bundled.csv
python run_test.py --scene open --csv results/interactive.csv
python -m unittest discover -s tests -v
```

Headless runs do not create a window. CSV output includes simulation time, mean
height, maximum speed, mean/maximum absolute edge strain, surface area, summed
horizontal projected area, pin error, wind settings, and cumulative solver time.
The projected area counts overlapping triangles repeatedly; it is not the union
of the canopy's silhouette. Timing excludes setup, rendering, and measurement,
but includes per-step shared loads and base-class checks. Use headless runs for
comparisons. Internal iteration counts and material settings must be reported
separately by each implementation author.

A JSON sidecar records the CLI configuration. Samples are recorded initially,
every 24 simulation steps, and at the end of headless runs. Interactive recordings
also record wind settings per sample; use fixed CLI settings in headless mode for
repeatable comparisons. Reset and scene switching are disabled while recording,
so a CSV represents one continuous experiment. Outputs in `results/` are ignored
by Git. Use distinct CSV paths to avoid overwriting a previous run.

Useful options: `--resolution 31`, `--dt 0.002`, `--steps-per-frame 8`,
`--sample-every 12`. For a bounded viewer run or screenshot:

```sh
python run_test.py --scene bundled --frames 60 --screenshot results/bundled.png
```

The viewer uses Taichi GGUI. The default compute backend is CPU; `--backend metal`
is available on supported Macs. Other implementations may have additional backend
requirements. No additional packages beyond `requirements.txt` are required.
