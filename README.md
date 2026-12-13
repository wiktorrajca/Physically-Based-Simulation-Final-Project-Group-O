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

## Full XPBD descent experiment

Run the headless drop with Apoorv's standalone solver. Each run releases two
sizes of the deployed 24-gore canopy from rest, each carrying the same 0.25 kg
point payload. Straight, massless tethers run from the original skirt
attachment points to the payload and transmit tension. The drop uses a
stiffer bending setting than the deployment viewer to help hold the deployed
shape. Air density is constant and still air is the default. The solver
calculates drag from the air velocity relative to each fabric triangle.

```sh
python "XPBD R/run_descent.py"
python "XPBD R/run_descent.py" --wind-x 3
python "XPBD R/run_descent.py" --wind-x 3 --gust 1 --gust-hz 0.5
```

The report gives each payload's mean downward speed over the final quarter of
the run, the speed change between the two halves of that interval, and its
horizontal displacement along the wind axis. A small late speed change in still
air indicates the descent is settling. Use `--seconds` and `--height` together
for longer drops. Pass `--help` for canopy scale, payload mass, and air settings.

## Wind scene with three deploying parachutes

```sh
python "XPBD R/run_scene.py"
python "XPBD R/run_scene.py" --headless --seconds 8 --record fleet.npz
```

The viewer follows one parachute at a time. Press `0` to see the 200 m scene
and its sampled wind arrows, `1` through `3` to follow a payload, `Space` to
pause, or `R` to restart. The headless command records world-space mesh and
payload poses. Use `--wind-strength 0` for still air.

| Payload | Dimensions | Mass | Canopy scale |
| --- | --- | --- | --- |
| Cube | 0.32 m per side | 0.18 kg | 0.75× |
| Rectangular box | 0.58 × 0.25 × 0.37 m | 0.38 kg | 1.00× |
| Sphere | 0.42 m diameter | 0.34 kg | 1.25× |

The payloads spawn 193 m above the ground, moving sideways with the local air
and starting at zero vertical speed. A pilot-chute drag model pulls on each
packed canopy. The canopies open at staggered times as the fabric
constraints transition to the deployed shape. The shell branch's internal
pressure approximation pushes outward as air enters the mouth. Its tapered
crown reinforcement then helps the upper panels recover their sewn shape
in the canopy's own frame. A planar skirt can tilt with the suspension and
keeps the deformable dome above the lines. A common swivel keeps the lines
clear of payload rotation. The viewer and headless report show the measured
mouth area as a fraction of the fully open rest mesh area.
The wind combines height-dependent shear and traveling gusts. Canopy triangles
and payloads sample it at their own world positions on every substep, then
use their relative air velocity to compute drag.

The scene bounds serve as a visual reference and allow free drift. Each
canopy handles its own self-contact, and each assembly collides with the
ground. Separate assemblies can pass through each other.

## Interactive present drops

```sh
python run_present_scene.py
python run_present_scene.py --headless --presents 4 --seconds 2
```

Press **N** to spawn another parachute and present. The **Wind X/Y/Z** and
**Gust** sliders affect every active canopy immediately. Toggle **Inflation
pressure** during flight to compare its effect. Crown reinforcement applies
automatically as the canopy opens.
**Space** pauses or resumes. **Step once** or **Right Arrow** pauses the
scene and calculates exactly one physics step. **R** clears the scene,
and **Esc** closes the window. Use **Remove oldest**
to free a slot, or set a different limit with `--capacity` (default 4).
The camera follows the newest active present and keeps the canopy and box in
frame. Stationary white dots show movement through the air. The default release
height is 133 m, about 20 seconds of simulated fall time in still air. Use
`--height` to change it. The viewer displays signed vertical payload speed.

Each present couples Khadzhimurad's rigid-body box to the Geoid canopy using
moving suspension anchors. The canopy runs the original `XPBD R/xpbd.py`
solver with swept vertex–triangle contact, edge–edge contact, and untangling. Each canopy starts with accordion pleats on top of the box. Pilot-chute
drag pulls the bundle away while the solver blends its folded edge lengths and
bend angles toward the open canopy. Incoming air through the rim produces
outward pressure, and a tapered crown panel helps the dome
hold its shape as the cloth moves. These effects adapt the original wind
scene's model to the Geoid. The boxes and fabric collide with the ground,
and each assembly simulates independently. **Simulation rate (%)** sets a
target from 10% to 100%. At 50%, the viewer targets 30 physics steps per
real second instead of 60. Each step still advances 1/60 of a simulated
second. The viewer reports the measured physics step rate.
The headless benchmark reports physics throughput after kernel warm-up.

## Christmas Collection present drops

```sh
python run_christmas_scene.py --height 60 --seconds 10
python run_christmas_scene.py --present Toucan --height 30 --seconds 5
```

Each OBJ in `Christmas Collection/Sim/Presents` is simulated independently as a
rigid-body payload beneath `Parachute_Canopy_01.obj`. Present start heights
vary reproducibly by 5-10% around `--height`. The script saves one compressed
`.npz` file per simulated present in `christmas_simulation_data/` by default;
each file contains sampled canopy positions, payload states, and a relative
reference to the source present OBJ. The mesh remains in its original OBJ, so
Blender can load its UVs, MTL materials, and PNG textures instead of using the
collision mesh saved in the archive.

Import the files and create Blender animation keyframes (60 fps by default):

```sh
blender --python blender_import_christmas_animation.py -- \
  --input christmas_simulation_data --clear-scene
```

The importer places each archive's textured OBJ payload, deforming canopy, and
visual suspension lines in its own collection, and assigns each canopy a
random color. Each collection's top-level objects are parented to a
`*_Reposition` Empty; move that Empty to reposition the whole assembly.
Re-export simulations with the current `run_christmas_scene.py`
to include the line attachment data required by the importer; older archives
still import without suspension lines.
If the project directory has moved, pass `--asset-root /path/to/project`; a
single `.npz` can be imported with `--input path/to/Toucan.npz`. Use `--fps`
to change the Blender frame rate. Use `--start-frame` to delay the first
present and `--step` to stagger subsequent archives in processing order; the
reposition Empty keeps each present at zero scale until its start frame. For
example, `--start-frame 20 --step 30` starts archives at frames 20, 50, 80, etc.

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

### Rigid-body colliders

Every `RigidBody` uses a triangle mesh collider. Pass local-space vertices and
zero-based triangle indices as the first two arguments:

```python
body = RigidBody(vertices, triangles, position=[0, 1, 0])
```

Collision geometry is transformed by the body's position and orientation.
Sphere and box collider parameters are not used; approximate those geometries
with triangle meshes instead.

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
