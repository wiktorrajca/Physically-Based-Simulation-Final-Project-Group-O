"""Run a shared canopy experiment with any Canopy subclass."""
import argparse
import csv
import importlib
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from canopy import Canopy, Wind, make_scene
from canopy.metrics import measure


def _sphere_mesh(radius):
    vertices = radius * np.array([
        [1., 0., 0.], [-1., 0., 0.], [0., 1., 0.],
        [0., -1., 0.], [0., 0., 1.], [0., 0., -1.],
    ])
    triangles = np.array([
        [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
        [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
    ], dtype=np.int64)
    return vertices, triangles


def scene_from_args(args, name=None, wind=None):
    return make_scene(
        args.scene if name is None else name, args.resolution, args.size,
        Wind(args.upwind, args.gust, args.gust_hz) if wind is None else wind,
        mesh_path=args.mesh, pins=args.pins, mesh_scale=args.mesh_scale,
        up_axis=args.up_axis, initial_mesh=args.initial_mesh)


def load_implementation(spec):
    if spec == "reference":
        spec = "canopy.reference:ReferenceCanopy"
    try:
        module, name = spec.split(":")
    except ValueError as exc:
        raise ValueError("Use 'reference' or a module:ClassName implementation") from exc
    cls = getattr(importlib.import_module(module), name)
    if not isinstance(cls, type) or not issubclass(cls, Canopy):
        raise TypeError(f"{spec} must inherit from canopy.Canopy")
    return cls


class Recorder:
    def __init__(self, path, args):
        self.file = None
        self.writer = None
        if path:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.file = path.open("w", newline="")
            path.with_suffix(".json").write_text(json.dumps(vars(args), indent=2)+"\n")

    def record(self, canopy, compute_seconds):
        row = measure(canopy)
        row.update(upwind_m_s=canopy.scene.wind.up,
                   gust_m_s=canopy.scene.wind.gust,
                   gust_hz=canopy.scene.wind.frequency,
                   compute_seconds=compute_seconds)
        if self.file:
            if self.writer is None:
                self.writer = csv.DictWriter(self.file, fieldnames=row)
                self.writer.writeheader()
            self.writer.writerow(row)
        return row

    def close(self):
        if self.file:
            self.file.close()


def run_headless(canopy, args, recorder):
    from canopy.rigidbody import RigidBody, RigidBodyWorld

    rigid_world = RigidBodyWorld(canopy.scene.gravity) if args.rigid_bodies else None
    if rigid_world:
        vertices, triangles = _sphere_mesh(0.12)
        rigid_world.add(RigidBody(vertices, triangles, position=[-0.25, 3.2, 0.],
                                  velocity=[0.0, -0.2, 0.0], restitution=0.45))
        vertices, triangles = _sphere_mesh(0.10)
        rigid_world.add(RigidBody(vertices, triangles, position=[0.30, 3.8, 0.15],
                                  velocity=[-0.15, -0.35, 0.05], restitution=0.45))
    elapsed = 0.
    row = recorder.record(canopy, elapsed)
    steps = 0
    while canopy.time < args.seconds-1e-12:
        start = perf_counter()
        dt = min(args.dt, args.seconds-canopy.time)
        canopy.step(dt)
        if rigid_world:
            rigid_world.step(dt)
            for body in rigid_world.bodies:
                body.resolve_mesh(canopy.positions, canopy.scene.triangles,
                                  canopy.velocities)
                if body.minimum_height() < 0:
                    body.position[1] -= body.minimum_height()
                    if body.velocity[1] < 0:
                        body.velocity[1] *= -body.restitution
        elapsed += perf_counter()-start
        steps += 1
        if steps % args.sample_every == 0 or canopy.time >= args.seconds-1e-12:
            row = recorder.record(canopy, elapsed)
    print(json.dumps(row, indent=2))


def run_viewer(canopy, cls, args, recorder):
    # Keep headless runs independent of graphics and Taichi initialization.
    import taichi as ti
    from canopy.rigidbody import RigidBody, RigidBodyWorld

    window = ti.ui.Window("Canopy comparison", (1280, 800), vsync=True)
    canvas = window.get_canvas()
    render_scene = window.get_scene()
    camera = ti.ui.Camera()
    center = (canopy.positions.min(axis=0)+canopy.positions.max(axis=0))/2
    span = max(float(np.ptp(canopy.positions, axis=0).max()), 1.)
    camera.position(*(center + span*np.array([1.7, 0.75, 2.])))
    camera.lookat(*center)
    camera.up(0, 1, 0)
    vertices = ti.Vector.field(3, ti.f32, shape=len(canopy.positions))
    indices = ti.field(ti.i32, shape=canopy.scene.triangles.size)
    indices.from_numpy(canopy.scene.triangles.ravel())
    pins = ti.Vector.field(3, ti.f32, shape=4)
    wind_lines = ti.Vector.field(3, ti.f32, shape=6)
    grid = ti.Vector.field(3, ti.f32, shape=44)
    grid_points = []
    for x in np.linspace(-2.5, 2.5, 11):
        grid_points.extend([[x, 0, -2.5], [x, 0, 2.5], [-2.5, 0, x], [2.5, 0, x]])
    grid.from_numpy(np.array(grid_points, dtype=np.float32))
    rigid_positions = ti.Vector.field(3, ti.f32, shape=2)

    def make_rigid_world():
        world = RigidBodyWorld(canopy.scene.gravity)
        vertices, triangles = _sphere_mesh(0.12)
        world.add(RigidBody(vertices, triangles, position=[-0.25, 3.2, 0.],
                            velocity=[0.0, -0.2, 0.0], restitution=0.45))
        vertices, triangles = _sphere_mesh(0.10)
        world.add(RigidBody(vertices, triangles, position=[0.30, 3.8, 0.15],
                            velocity=[-0.15, -0.35, 0.05], restitution=0.45))
        return world

    rigid_world = make_rigid_world() if args.rigid_bodies else None
    if rigid_world:
        rigid_positions.from_numpy(np.asarray(
            [body.position for body in rigid_world.bodies], dtype=np.float32))
    paused, wireframe = False, False
    elapsed, steps, frame = 0., 0, 0
    row = recorder.record(canopy, elapsed)
    try:
        while window.running:
            one_step = False
            reset_scene = None
            for event in window.get_events(ti.ui.PRESS):
                if event.key == ti.ui.ESCAPE:
                    window.running = False
                elif event.key == ti.ui.SPACE:
                    paused = not paused
                elif event.key == "r":
                    reset_scene = canopy.scene.name
            with window.GUI.sub_window("Experiment", 0.015, 0.02, 0.28, 0.64) as gui:
                gui.text(f"Implementation: {args.implementation}")
                gui.text(f"Scene: {canopy.scene.name} | t = {canopy.time:.3f} s")
                gui.text(f"Mesh: {len(canopy.positions)} vertices, {len(canopy.scene.triangles)} triangles")
                gui.text(f"dt = {args.dt:g} s")
                gui.text("Pins: " + ", ".join(map(str, canopy.scene.pinned_indices)))
                canopy.scene.wind.up = gui.slider_float("Up (m/s)", canopy.scene.wind.up, 0., 12.)
                canopy.scene.wind.gust = gui.slider_float("Gust (m/s)", canopy.scene.wind.gust, 0., 8.)
                canopy.scene.wind.frequency = gui.slider_float("Freq (Hz)", canopy.scene.wind.frequency, 0., 2.)
                if gui.button("Resume" if paused else "Pause"):
                    paused = not paused
                one_step = gui.button("Single simulation step")
                if gui.button("Reset current scene"):
                    reset_scene = canopy.scene.name
                if not args.initial_mesh and gui.button("Scene 1: open"):
                    reset_scene = "open"
                if not args.initial_mesh and gui.button("Scene 2: bundled"):
                    reset_scene = "bundled"
                wireframe = gui.checkbox("Wireframe", wireframe)
                gui.text(f"Mean height: {row['mean_height_m']:.3f} m")
                gui.text(f"Max |edge strain|: {100*row['max_abs_edge_strain']:.1f}%")
                gui.text(f"Solver compute: {elapsed:.3f} s")
                gui.text("Orange dots: fixed corners")
                if args.rigid_bodies:
                    gui.text("Rigid bodies: 2 falling triangle meshes")
                gui.text("Arrow: wind (length scaled for display)")
                gui.text("Space: pause | R: reset | Esc: exit")
                gui.text("Hold right mouse + WASD/QE: move camera")
                if recorder.file:
                    gui.text("CSV recording: resets disabled")
            # A recording corresponds to one continuous scene and timeline.
            if reset_scene and not recorder.file:
                canopy = cls(scene_from_args(args, reset_scene, canopy.scene.wind))
                rigid_world = make_rigid_world() if args.rigid_bodies else None
                elapsed, steps = 0., 0
                row = measure(canopy)
            if not paused or one_step:
                for _ in range(1 if one_step else args.steps_per_frame):
                    start = perf_counter()
                    canopy.step(args.dt)
                    if rigid_world:
                        rigid_world.step(args.dt)
                        for body in rigid_world.bodies:
                            body.resolve_mesh(canopy.positions, canopy.scene.triangles,
                                              canopy.velocities)
                            if body.minimum_height() < 0:
                                body.position[1] -= body.minimum_height()
                                if body.velocity[1] < 0:
                                    body.velocity[1] *= -body.restitution
                    elapsed += perf_counter()-start
                    steps += 1
                    if steps % args.sample_every == 0:
                        recorder.record(canopy, elapsed)
                row = measure(canopy)
            vertices.from_numpy(canopy.positions.astype(np.float32))
            pins.from_numpy(canopy.scene.pin_positions.astype(np.float32))
            if rigid_world:
                rigid_positions.from_numpy(np.asarray(
                    [body.position for body in rigid_world.bodies], dtype=np.float32))
            origin = np.array([-1.4, 0.4, 0.])
            tip = origin + 0.10*canopy.scene.wind.velocity(origin[None], canopy.time)[0]
            direction = tip-origin
            length = np.linalg.norm(direction)
            if length > 1e-8:
                unit = direction/length
                side = np.cross(unit, [0., 0., 1.])
                side /= max(np.linalg.norm(side), 1e-8)
                wing = min(0.12, length*0.25)
            else:
                unit = side = np.zeros(3)
                wing = 0.
            wind_lines.from_numpy(np.array([origin, tip, tip, tip-wing*unit+wing*side,
                                           tip, tip-wing*unit-wing*side], dtype=np.float32))
            camera.track_user_inputs(window, movement_speed=0.035, hold_key=ti.ui.RMB)
            render_scene.set_camera(camera)
            render_scene.ambient_light((0.55, 0.55, 0.55))
            render_scene.point_light(pos=(2, 5, 3), color=(1, 1, 1))
            render_scene.mesh(vertices, indices=indices, color=(0.3, 0.65, 0.9),
                              two_sided=True, show_wireframe=wireframe)
            render_scene.particles(pins, radius=0.035, color=(1, 0.45, 0.1))
            if rigid_world:
                render_scene.particles(rigid_positions, radius=0.10, color=(1.0, 0.25, 0.25))
            render_scene.lines(grid, width=1, color=(0.3, 0.34, 0.39))
            render_scene.lines(wind_lines, width=4, color=(0.4, 1, 0.65))
            canvas.set_background_color((0.07, 0.09, 0.13))
            canvas.scene(render_scene)
            if args.screenshot and frame == args.frames-1:
                path = Path(args.screenshot)
                path.parent.mkdir(parents=True, exist_ok=True)
                window.save_image(str(path))
            window.show()
            frame += 1
            if args.frames and frame >= args.frames:
                break
    finally:
        window.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implementation", default="reference", help="reference or module:ClassName")
    parser.add_argument("--scene", choices=["open", "bundled"], default="open")
    parser.add_argument("--resolution", type=int, default=21, help="vertices along each edge")
    parser.add_argument("--size", type=float, default=2., help="rest side length in metres")
    parser.add_argument("--mesh", help="import rest geometry from a triangulated OBJ or NPZ")
    parser.add_argument("--initial-mesh", help="optional starting geometry with matching vertex IDs/topology")
    parser.add_argument("--mesh-scale", type=float, default=1., help="convert imported file units to metres")
    parser.add_argument("--up-axis", choices=["x", "y", "z"], default="y", help="imported file's up axis")
    parser.add_argument("--pins", help="four comma-separated, zero-based vertex IDs; default: automatic boundary pins")
    parser.add_argument("--inspect-mesh", action="store_true", help="print mesh and boundary vertex information, then exit")
    parser.add_argument("--upwind", type=float, default=5., help="updraft speed in m/s")
    parser.add_argument("--gust", type=float, default=2., help="peak side gust speed in m/s")
    parser.add_argument("--gust-hz", type=float, default=0.35)
    parser.add_argument("--dt", type=float, default=1/240)
    parser.add_argument("--steps-per-frame", type=int, default=4)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seconds", type=float, default=5., help="headless simulated duration")
    parser.add_argument("--csv", help="optional measurement CSV; also writes configuration JSON")
    parser.add_argument("--sample-every", type=int, default=24, help="simulation steps per CSV sample")
    parser.add_argument("--backend", choices=["cpu", "metal", "vulkan", "cuda"], default="cpu")
    parser.add_argument("--frames", type=int, default=0, help="close viewer after N frames (0: unlimited)")
    parser.add_argument("--screenshot", help="save last viewer frame; requires --frames")
    parser.add_argument("--rigid-bodies", action="store_true",
                        help="add two falling mesh bodies and test canopy collisions")
    args = parser.parse_args()
    import math
    for name in ("dt", "seconds", "size", "mesh_scale"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if args.resolution < 3 or args.steps_per_frame < 1 or args.sample_every < 1 or args.frames < 0:
        parser.error("resolution >= 3; steps-per-frame and sample-every >= 1; frames >= 0")
    for name in ("upwind", "gust", "gust_hz"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if args.screenshot and (args.frames == 0 or args.headless):
        parser.error("--screenshot requires a viewer run with --frames > 0")
    if args.initial_mesh and not args.mesh:
        parser.error("--initial-mesh requires --mesh")
    try:
        if args.pins is not None:
            args.pins = [int(value) for value in args.pins.split(",")]
        scene = scene_from_args(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.inspect_mesh:
        from canopy.mesh import edge_counts
        import numpy as np
        edges, counts = edge_counts(scene.triangles)
        boundary = np.unique(edges[counts == 1])
        print(json.dumps({
            "vertices": len(scene.rest_positions), "triangles": len(scene.triangles),
            "total_mass_kg": float(scene.masses.sum()),
            "pins": scene.pinned_indices.tolist(),
            "pin_positions": scene.pin_positions.tolist(),
            "rest_bounds": [scene.rest_positions.min(axis=0).tolist(), scene.rest_positions.max(axis=0).tolist()],
            "boundary_vertices": [{"id": int(i), "rest_position": scene.rest_positions[i].tolist()} for i in boundary],
        }, indent=2))
        return
    for option in ("mesh", "initial_mesh"):
        path = getattr(args, option)
        if path:
            setattr(args, option, str(Path(path).resolve()))
            setattr(args, option+"_sha256", hashlib.sha256(Path(path).read_bytes()).hexdigest())
    args.resolved_pins = scene.pinned_indices.tolist()
    cls = load_implementation(args.implementation)
    # Initialize before constructing custom solvers so they can allocate fields.
    # The pure NumPy reference needs no Taichi runtime in headless mode.
    if not args.headless or args.implementation != "reference":
        import taichi as ti
        ti.init(arch=getattr(ti, args.backend))
    canopy = cls(scene)
    recorder = Recorder(args.csv, args)
    try:
        if args.headless:
            run_headless(canopy, args, recorder)
        else:
            run_viewer(canopy, cls, args, recorder)
    finally:
        recorder.close()


if __name__ == "__main__":
    main()
