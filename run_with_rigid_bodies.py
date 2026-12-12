"""Run all parachute meshes coupled to a falling rigid-body box."""

import argparse
import math
import time

import numpy as np

from canopy.rigidbody import RigidBody, rotation_matrix
from canopy.xpbd import XPBDCanopy
from run_all_meshes import (
    MESH_CONFIGS,
    build_scene_with_optional_strings,
    compute_detailed_errors,
)

BOX_FACES = np.asarray([
    [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
    [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
    [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
], dtype=np.int32)


def _box_mesh(half_extents):
    hx, hy, hz = half_extents
    vertices = np.asarray([
        [-hx, -hy, -hz], [hx, -hy, -hz],
        [hx, -hy, hz], [-hx, -hy, hz],
        [-hx, hy, -hz], [hx, hy, -hz],
        [hx, hy, hz], [-hx, hy, hz],
    ], dtype=np.float64)
    return vertices, BOX_FACES.copy()


class ParachuteBoxSim:
    """One canopy mesh, its suspension lines, and the attached falling box."""

    def __init__(self, config, ti, dt, *, wind=None, canopy_class=XPBDCanopy):
        self.name = config["name"]
        self.path = config["file"]
        self.ti = ti
        self.dt = dt
        self.color = ((0.25, 0.65, 0.95) if "Flat" in self.name else
                      (0.85, 0.18, 0.18) if "Spheroid" in self.name else
                      (0.45, 0.85, 0.45))
        self.scene, self.lines_np = build_scene_with_optional_strings(
            self.path, wind if wind is not None else self._default_wind())
        self.attachment_ids = np.asarray(self.scene.pinned_indices, dtype=np.int64)
        if len(self.attachment_ids) != 4:
            raise ValueError(f"{self.name} needs exactly four box attachment points")
        initial_pins = self.scene.pin_positions.copy()
        box_half_height = 0.15
        initial_box_bottom = float(initial_pins[:, 1].mean() - 2 * box_half_height)
        lift = max(0., 1.5 - initial_box_bottom)
        self.scene.initial_positions[:, 1] += lift
        self.scene.pin_positions[:, 1] += lift

        is_fine = "Spheroid" in self.name
        self.canopy = canopy_class(
            self.scene,
            substeps=16 if is_fine else 6,
            iterations=4,
            bending_mode="dihedral",
            bending_compliance=5.0e-3 if is_fine else 1.0e-2,
            projection="hybrid",
            extra_edges=self.lines_np,
            extra_edge_compliance=1.0e-5,
            extra_edges_tension_only=True,
        )
        self.canopy.sync_cpu = True
        self.initial_attachment_positions = self.scene.pin_positions.copy()
        self._create_box()

        self.indices_ti = ti.field(ti.i32, shape=self.scene.triangles.size)
        self.indices_ti.from_numpy(self.scene.triangles.ravel().astype(np.int32))
        self.pins_ti = ti.Vector.field(3, ti.f32, shape=len(self.attachment_ids))
        self.pins_ti.from_numpy(self.scene.pin_positions.astype(np.float32))
        self.box_indices_ti = ti.field(ti.i32, shape=self.box_triangles.size)
        self.box_indices_ti.from_numpy(self.box_triangles.ravel())
        self.box_vertices_ti = ti.Vector.field(3, ti.f32, shape=len(self.box_local_vertices))
        self._update_box_field()

        if self.lines_np is not None and len(self.lines_np):
            self.num_lines = len(self.lines_np)
            self.line_edges_ti = ti.Vector.field(2, ti.i32, shape=self.num_lines)
            self.line_edges_ti.from_numpy(self.lines_np.astype(np.int32))
            self.line_verts_ti = ti.Vector.field(3, ti.f32, shape=2 * self.num_lines)
        else:
            self.num_lines = 0
            self.line_edges_ti = None
            self.line_verts_ti = None

        self.reset()

        @ti.kernel
        def update_line_vertices(pos: ti.template(), edges: ti.template(),
                                 out_vertices: ti.template(), n_lines: ti.i32):
            for edge in range(n_lines):
                out_vertices[2 * edge] = pos[edges[edge][0]]
                out_vertices[2 * edge + 1] = pos[edges[edge][1]]

        self.update_line_vertices = update_line_vertices

    @staticmethod
    def _default_wind():
        from canopy import Wind
        return Wind(5.0, 2.0, 0.35)

    def _create_box(self):
        pin_positions = self.initial_attachment_positions
        center = pin_positions.mean(axis=0)
        hx = max(float(np.ptp(pin_positions[:, 0]) / 2), 0.05)
        hz = max(float(np.ptp(pin_positions[:, 2]) / 2), 0.05)
        hy = 0.15
        self.half_extents = np.array([hx, hy, hz])
        self.box_local_vertices, self.box_triangles = _box_mesh(self.half_extents)
        self.anchor_local = np.column_stack([
            pin_positions[:, 0] - center[0],
            np.full(len(pin_positions), hy),
            pin_positions[:, 2] - center[2],
        ])
        self.initial_box_position = np.array([center[0], center[1] - hy, center[2]])
        self.box = RigidBody(
            self.box_local_vertices, self.box_triangles,
            position=self.initial_box_position.copy(),
            mass=11.0, restitution=0.15,
        )
        self._attachment_edges = []
        edges = self.canopy.edges.to_numpy()
        for pin in self.attachment_ids:
            edge_ids, endpoints = np.nonzero(edges == pin)
            self._attachment_edges.append((edge_ids, edges[edge_ids, 1 - endpoints]))

    def _anchors(self):
        offsets = self.anchor_local @ rotation_matrix(self.box.orientation).T
        positions = self.box.position + offsets
        velocities = self.box.velocity + np.cross(self.box.angular_velocity, offsets)
        return positions, velocities

    def _update_box_field(self):
        self.box_vertices_ti.from_numpy(self.box.world_vertices().astype(np.float32))

    def _update_attachments(self, *, interpolate=False):
        positions, velocities = self._anchors()
        self.canopy.set_kinematic_pins(
            self.attachment_ids, positions, velocities, interpolate=interpolate,
        )

    def _apply_canopy_reactions(self):
        lambdas = self.canopy.edge_lambda.to_numpy()
        h = self.dt / self.canopy.substeps
        positions = self.canopy.positions
        for pin, (edge_ids, neighbors) in zip(self.attachment_ids, self._attachment_edges):
            anchor = positions[pin]
            directions = anchor - positions[neighbors]
            lengths = np.linalg.norm(directions, axis=1)
            valid = lengths > 1e-10
            force_scales = lambdas[edge_ids[valid]] / (h * h * lengths[valid])
            force = (force_scales[:, None] * directions[valid]).sum(axis=0)
            self.box.apply_force(force, point=anchor)

    def step(self):
        self.box.step(self.dt)
        ground_penetration = self.box.minimum_height()
        if ground_penetration < 0:
            self.box.position[1] -= ground_penetration
            if self.box.velocity[1] < 0.:
                impact_speed = -self.box.velocity[1]
                self.box.velocity[1] = self.box.restitution * impact_speed if impact_speed > 1. else 0.
            self.box.velocity[::2] *= math.exp(-8. * self.dt)
            self.box.angular_velocity *= math.exp(-12. * self.dt)

        self._update_attachments(interpolate=True)
        self.canopy.step(self.dt)
        self._apply_canopy_reactions()

    def reset(self, offset=(0., 0., 0.), *, scene_time=0., initial_positions=None):
        if initial_positions is None:
            initial_positions = self.scene.initial_positions
        initial = initial_positions + offset
        self.box.position[:] = self.initial_box_position + offset
        self.box.velocity[:] = 0
        self.box.orientation[:] = [1., 0., 0., 0.]
        self.box.angular_velocity[:] = 0
        self.box.clear_forces()
        self.box.gravity = np.asarray(self.scene.gravity, dtype=np.float64).copy()

        self.scene.pin_positions[:] = self.initial_attachment_positions + offset
        self.canopy.positions[:] = initial
        self.canopy.velocities[:] = 0
        self.canopy.time = scene_time
        self.canopy._fixed_positions[:] = initial
        initial = initial.astype(np.float32)
        self.canopy.pos_ti.from_numpy(initial)
        self.canopy.prev_ti.from_numpy(initial)
        self.canopy.vel_ti.from_numpy(np.zeros_like(initial))
        self.canopy.edge_lambda.fill(0)
        self.canopy.hinge_lambda.fill(0)
        self.canopy._gpu_dirty = False
        self._update_attachments()
        self._update_box_field()
        self.cached_metrics = compute_detailed_errors(self.canopy, self.lines_np)


def run_headless_tests(backend, duration=2.0, dt=1 / 240):
    import taichi as ti

    ti.init(arch=getattr(ti, backend))
    steps = int(round(duration / dt))
    print(f"Rigid-body parachute tests: {duration:.2f}s ({steps} steps), {backend.upper()}")
    for config in MESH_CONFIGS:
        sim = ParachuteBoxSim(config, ti, dt)
        start = time.perf_counter()
        for _ in range(steps):
            sim.step()
        elapsed = time.perf_counter() - start
        errors = compute_detailed_errors(sim.canopy, sim.lines_np)
        print(
            f"{sim.name}: mean strain={errors['mean_strain_pct']:.2f}%, "
            f"max strain={errors['max_strain_pct']:.2f}%, "
            f"pin error={errors['pin_err_m']:.2e}m, "
            f"box height={sim.box.position[1]:.3f}m, "
            f"box speed={np.linalg.norm(sim.box.velocity):.3f}m/s, "
            f"time={elapsed:.2f}s"
        )


def run_interactive(backend, dt=1 / 240):
    import taichi as ti

    ti.init(arch=getattr(ti, backend))
    print("Loading all parachute meshes with falling rigid-body boxes...")
    sims = {config["name"]: ParachuteBoxSim(config, ti, dt) for config in MESH_CONFIGS}
    active_name = MESH_CONFIGS[0]["name"]
    cur_sim = sims[active_name]

    window = ti.ui.Window("Parachutes with Rigid-Body Payloads", (1280, 800), vsync=False)
    canvas = window.get_canvas()
    render_scene = window.get_scene()
    camera = ti.ui.Camera()
    grid = ti.Vector.field(3, ti.f32, shape=44)
    grid_points = []
    for x in np.linspace(-3.0, 3.0, 11):
        grid_points.extend([[x, 0, -3.0], [x, 0, 3.0], [-3.0, 0, x], [3.0, 0, x]])
    grid.from_numpy(np.asarray(grid_points, dtype=np.float32))
    paused = False
    wireframe = False
    frame = 0

    def reset_camera(sim):
        points = np.vstack([sim.canopy.positions, sim.box.world_vertices()])
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        span = max(float(np.ptp(points, axis=0).max()), 1.)
        camera.position(*(center + span * np.array([1.6, 0.8, 2.])))
        camera.lookat(*center)
        camera.up(0, 1, 0)

    reset_camera(cur_sim)
    try:
        while window.running:
            for event in window.get_events(ti.ui.PRESS):
                if event.key == ti.ui.ESCAPE:
                    window.running = False
                elif event.key == ti.ui.SPACE:
                    paused = not paused
                elif event.key == "r":
                    cur_sim.reset()
                elif event.key in ("1", "2", "3"):
                    active_name = MESH_CONFIGS[int(event.key) - 1]["name"]
                    cur_sim = sims[active_name]
                    reset_camera(cur_sim)

            if not paused:
                for _ in range(4):
                    cur_sim.step()
                cur_sim._update_box_field()
            if frame % 15 == 0:
                cur_sim.cached_metrics = compute_detailed_errors(
                    cur_sim.canopy, cur_sim.lines_np)

            with window.GUI.sub_window("Parachute and Payload", 0.02, 0.02, 0.34, 0.76) as gui:
                gui.text("=== CANOPY SELECTOR ===")
                for index, config in enumerate(MESH_CONFIGS, 1):
                    if gui.button(f"[{index}] {config['name']}"):
                        active_name = config["name"]
                        cur_sim = sims[active_name]
                        reset_camera(cur_sim)
                metrics = cur_sim.cached_metrics
                gui.text(f"Active mesh: {cur_sim.name}")
                gui.text(f"Canopy time: {cur_sim.canopy.time:.2f}s")
                gui.text(f"Payload height: {cur_sim.box.position[1]:.2f}m")
                gui.text(f"Payload speed: {np.linalg.norm(cur_sim.box.velocity):.2f}m/s")
                gui.text(f"Max strain: {metrics['max_strain_pct']:.1f}%")
                gui.text(f"Pins: {metrics['pin_err_m']:.2e}m")
                gui.text(f"Suspension lines: {cur_sim.num_lines}")
                cur_sim.scene.wind.up = gui.slider_float(
                    "Updraft (m/s)", cur_sim.scene.wind.up, 0., 12.)
                cur_sim.scene.wind.gust = gui.slider_float(
                    "Gust (m/s)", cur_sim.scene.wind.gust, 0., 8.)
                cur_sim.scene.wind.frequency = gui.slider_float(
                    "Gust Freq (Hz)", cur_sim.scene.wind.frequency, 0., 2.)
                if gui.button("Resume" if paused else "Pause (Space)"):
                    paused = not paused
                if gui.button("Reset (R)"):
                    cur_sim.reset()
                wireframe = gui.checkbox("Wireframe", wireframe)

            cur_sim.pins_ti.from_numpy(cur_sim.scene.pin_positions.astype(np.float32))
            render_scene.set_camera(camera)
            render_scene.ambient_light((0.55, 0.55, 0.55))
            render_scene.point_light(pos=(2., 5., 3.), color=(1., 1., 1.))
            render_scene.mesh(
                cur_sim.canopy.pos_ti, indices=cur_sim.indices_ti,
                color=cur_sim.color, two_sided=True, show_wireframe=wireframe,
            )
            render_scene.mesh(
                cur_sim.box_vertices_ti, indices=cur_sim.box_indices_ti,
                color=(0.8, 0.55, 0.2), two_sided=True,
            )
            if cur_sim.num_lines:
                cur_sim.update_line_vertices(
                    cur_sim.canopy.pos_ti, cur_sim.line_edges_ti,
                    cur_sim.line_verts_ti, cur_sim.num_lines,
                )
                render_scene.lines(cur_sim.line_verts_ti, width=1.5, color=(0.9, 0.9, 0.95))
            render_scene.particles(cur_sim.pins_ti, radius=0.035, color=(1., 0.2, 0.1))
            render_scene.lines(grid, width=1, color=(0.3, 0.35, 0.4))
            canvas.set_background_color((0.08, 0.1, 0.14))
            canvas.scene(render_scene)
            window.show()
            frame += 1
    finally:
        window.destroy()


def main():
    parser = argparse.ArgumentParser(
        description="Run all parachute meshes attached to falling rigid-body boxes.")
    parser.add_argument("--headless", action="store_true", help="Run all mesh tests without a viewer.")
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--backend", choices=("cpu", "cuda", "vulkan"), default="vulkan")
    parser.add_argument("--dt", type=float, default=1 / 240)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    if not np.isfinite(args.dt) or args.dt <= 0:
        parser.error("--dt must be finite and positive")
    if args.headless:
        run_headless_tests(args.backend, args.seconds, args.dt)
    else:
        run_interactive(args.backend, args.dt)


if __name__ == "__main__":
    main()
