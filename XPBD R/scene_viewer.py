"""Live view of world-space wind and the three falling assemblies."""

import numpy as np
import taichi as ti

from atmosphere import sample_air
from run_all import make_cube_mesh


def vector_field(values):
    field = ti.Vector.field(3, ti.f32, shape=len(values))
    field.from_numpy(np.asarray(values, dtype=np.float32))
    return field


def mesh_indices(triangles):
    indices = ti.field(ti.i32, shape=triangles.size)
    indices.from_numpy(triangles.ravel().astype(np.int32))
    return indices


class AssemblyView:
    def __init__(self, drop):
        self.drop = drop
        self.surface = ti.Vector.field(3, ti.f32, shape=drop.num_verts)
        self.indices = mesh_indices(drop.triangles)
        self.lines = ti.Vector.field(3, ti.f32, shape=2 * len(drop.tethers))
        self.marker = ti.Vector.field(3, ti.f32, shape=1)
        if not drop.is_sphere:
            self.corners, triangles = make_cube_mesh(center=(0, 0, 0), half_extent=1)
            self.corners *= drop.half_size
            self.payload = ti.Vector.field(3, ti.f32, shape=len(self.corners))
            self.payload_indices = mesh_indices(triangles)

    def render(self, scene, positions, center, rotation, overview):
        spec = self.drop.spec
        self.surface.from_numpy(positions.astype(np.float32))
        lines = self.drop.visible_tethers(positions, center, rotation)
        self.lines.from_numpy(lines.reshape(-1, 3).astype(np.float32))
        scene.mesh(self.surface, indices=self.indices, color=spec.color, two_sided=True)
        scene.lines(self.lines, width=1.25, color=(0.83, 0.87, 0.92))
        if self.drop.is_sphere or overview:
            self.marker.from_numpy(center[None, :].astype(np.float32))
            radius = 0.8 if overview else self.drop.half_size[0]
            scene.particles(self.marker, radius=radius, color=spec.color)
        else:
            corners = self.corners @ rotation.T + center
            self.payload.from_numpy(corners.astype(np.float32))
            scene.mesh(self.payload, indices=self.payload_indices, color=(0.95, 0.91, 0.84))


def wind_arrows(samples, layer, elapsed, strength):
    lines = []
    for x, z in samples:
        base = np.array([x, layer, z])
        wind = sample_air(tuple(base), elapsed, strength).to_numpy()
        end = base + 2.2 * wind
        wing = np.array([-wind[2], 0., wind[0]]) * 0.20
        shoulder = end - 0.42 * wind
        lines.extend((base, end, end, shoulder + wing, end, shoulder - wing))
    return np.array(lines, dtype=np.float32)


def view_scene(drop_scene, size):
    window = ti.ui.Window("Parachute wind scene", (1360, 860), vsync=True)
    canvas = window.get_canvas()
    scene = window.get_scene()
    camera = ti.ui.Camera()
    camera.up(0, 1, 0)
    camera.z_far(size * 4)
    views = [AssemblyView(drop) for drop in drop_scene.drops]

    half = size / 2
    extent, _ = make_cube_mesh(center=(0, half, 0), half_extent=half)
    # Each pair is one edge of the scene bounds.
    edges = [point for i in range(8) for j in range(i + 1, 8)
             if np.count_nonzero(extent[i] != extent[j]) == 1 for point in (extent[i], extent[j])]
    bounds = vector_field(edges)
    grid_coords = np.linspace(-half, half, 11)
    grid = vector_field([vertex for q in grid_coords for vertex in
                         ((q, 0, -half), (q, 0, half), (-half, 0, q), (half, 0, q))])
    samples = [(float(x), float(z)) for x in grid_coords[1:-1:2] for z in grid_coords[1:-1:2]]
    arrow_field = ti.Vector.field(3, ti.f32, shape=6 * len(samples))
    paused, focus = False, 1
    arrows_frame = -1

    while window.running:
        for event in window.get_events(ti.ui.PRESS):
            if event.key == ti.ui.ESCAPE:
                window.running = False
            elif event.key == ti.ui.SPACE:
                paused = not paused
            elif event.key == "r":
                drop_scene.restart()
                arrows_frame = -1
            elif event.key in ("0", "1", "2", "3"):
                focus = int(event.key) - 1

        snapshot = drop_scene.snapshot()
        overview = focus == -1
        if overview:
            camera.position(size * 0.92, size * 1.14, size * 1.28)
            camera.lookat(0, size * 0.55, 0)
            scene.lines(bounds, width=1.0, color=(0.30, 0.43, 0.59))
            if arrows_frame < 0 or drop_scene.frame - arrows_frame >= 12:
                altitude = max(3.0, float(np.mean([parts[1][1] for parts in snapshot])))
                arrow_field.from_numpy(wind_arrows(samples, altitude, drop_scene.time, drop_scene.wind_strength))
                arrows_frame = drop_scene.frame
            scene.lines(arrow_field, width=1.7, color=(0.44, 0.76, 0.89))
        else:
            positions = snapshot[focus][0]
            center = (positions.min(axis=0) + positions.max(axis=0)) * 0.5
            scale = drop_scene.drops[focus].spec.canopy_scale
            camera.position(*(center + np.array([5.7, 1.45, 9.0]) * scale))
            camera.lookat(*center)

        scene.set_camera(camera)
        scene.ambient_light((0.65, 0.65, 0.72))
        scene.point_light(pos=(-42, size * 1.25, 70), color=(0.65, 0.63, 0.58))
        scene.lines(grid, width=1.0, color=(0.24, 0.33, 0.44))
        for view, (positions, center, rotation) in zip(views, snapshot):
            view.render(scene, positions, center, rotation, overview)
        canvas.set_background_color((0.05, 0.08, 0.13))
        canvas.scene(scene)
        with window.GUI.sub_window("Parachute drop", 0.02, 0.025, 0.25, 0.28) as gui:
            gui.text(f"{drop_scene.time:.2f} s  |  {size:g} m scene")
            for i, (drop, (vertices, center, _)) in enumerate(zip(drop_scene.drops, snapshot), start=1):
                mouth, _ = drop.skirt_opening(vertices, center)
                gui.text(f"{i} {drop.spec.shape}  {center[1]:.1f} m  mouth {mouth:.0%}")
            gui.text("0 overview   1-3 follow")
            gui.text("Space pause   R restart")
            if not overview:
                wind = sample_air(tuple(snapshot[focus][1]), drop_scene.time, drop_scene.wind_strength)
                gui.text(f"Air x/y/z  {wind[0]:+.1f}  {wind[1]:+.1f}  {wind[2]:+.1f} m/s")
        window.show()
        if not paused and window.running:
            drop_scene.step()
    window.destroy()
