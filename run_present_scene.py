"""Drop presents with rigid-body payloads and adjust the wind during flight."""

import argparse
import math
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from canopy import Wind
from canopy.inflated import InflatedCanopy, InflationEffects
from run_with_rigid_bodies import ParachuteBoxSim

DT = 1 / 60
DEFAULT_HEIGHT = 133.
MAX_STEPS_PER_FRAME = 4
MAX_PLAYBACK_BACKLOG = 0.25
CAMERA_FOV = 45.
CAMERA_DIRECTION = np.array([0.55, 0.18, 1.])
CAMERA_DIRECTION /= np.linalg.norm(CAMERA_DIRECTION)
CANOPY_MESH = Path(__file__).resolve().parent / "meshes" / "Geoid.obj"


@dataclass
class SceneWind(Wind):
    x: float = 0.
    z: float = 0.

    def velocity(self, positions, time):
        return super().velocity(positions, time) + (self.x, 0., self.z)


class PresentScene:
    def __init__(self, ti, capacity, height):
        self.ti = ti
        self.wind = SceneWind(up=0., gust=0.)
        self.effects = InflationEffects()
        self.config = {"name": "Geoid", "file": str(CANOPY_MESH), "substeps": 4}
        self.height = height
        self.pool = [None] * capacity
        self.active = {}
        self.steps = 0

    def spawn(self):
        slot = next((i for i in range(len(self.pool)) if i not in self.active), None)
        if slot is None:
            return False
        if self.pool[slot] is None:
            self.pool[slot] = ParachuteBoxSim(
                self.config, self.ti, DT, wind=self.wind,
                canopy_class=partial(InflatedCanopy, effects=self.effects),
                track_metrics=False,
            )
        sim = self.pool[slot]
        lane = ((slot + 1) // 2) * (1 if slot % 2 else -1)
        box_target = np.array([3.5 * lane, self.height, 0.])
        scene_time = self.steps * DT
        packed = sim.canopy.restart_deployment(scene_time)
        sim.reset(box_target - sim.initial_box_position, scene_time=scene_time, initial_positions=packed)
        self.active[slot] = sim
        return True

    def remove_oldest(self):
        if self.active:
            del self.active[next(iter(self.active))]

    def clear(self):
        self.active.clear()

    def step(self):
        for present in self.active.values():
            present.step()
        self.steps += 1


def make_grid(ti):
    points = []
    for x in range(-12, 13, 2):
        points.extend([[x, 0, -12], [x, 0, 12], [-12, 0, x], [12, 0, x]])
    grid = ti.Vector.field(3, ti.f32, shape=len(points))
    grid.from_numpy(np.asarray(points, dtype=np.float32))
    return grid


class DescentDots:
    """Render a repeating field of stationary points around the camera."""

    def __init__(self, ti):
        self.tile_size = 30.
        self.origins = np.random.default_rng(7).uniform(0., self.tile_size, (4800, 3))
        self.buffer = np.zeros_like(self.origins, dtype=np.float32)
        self.points = ti.Vector.field(3, ti.f32, shape=len(self.origins))

    def draw(self, render_scene, eye):
        # Recycle the points outside the view as the camera moves through the tile.
        half_tile = self.tile_size / 2
        offsets = (self.origins - eye + half_tile) % self.tile_size - half_tile
        depth = offsets @ -CAMERA_DIRECTION
        visible = (depth > 1.8) & (depth < 12.) & (eye[1] + offsets[:, 1] > 0.)
        count = int(visible.sum())
        if count:
            self.buffer[:count] = eye + offsets[visible]
            self.points.from_numpy(self.buffer)
            render_scene.particles(self.points, radius=0.013, color=(1., 1., 1.), index_count=count)


def draw_present(render_scene, present, color):
    render_scene.mesh(
        present.canopy.pos_ti, indices=present.indices_ti,
        color=(0.89, 0.92, 1.), two_sided=True,
    )
    present._update_box_field()
    render_scene.mesh(
        present.box_vertices_ti, indices=present.box_indices_ti, color=color, two_sided=True,
    )
    if present.num_lines:
        present.update_line_vertices(
            present.canopy.pos_ti, present.line_edges_ti, present.line_verts_ti,
            present.num_lines,
        )
        render_scene.lines(present.line_verts_ti, width=1.5, color=(0.74, 0.78, 0.86))


def follow_camera_pose(present):
    points = np.vstack((present.canopy.positions, present.box.world_vertices()))
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    radius = float(np.linalg.norm(points - center, axis=1).max())
    # Fit the full assembly inside the narrower (vertical) field of view.
    min_distance = 1.6 + 2.9 * present.canopy.opening
    distance = max(min_distance, 1.2 * radius / math.sin(math.radians(CAMERA_FOV / 2)))
    return center + distance * CAMERA_DIRECTION, center


def run_viewer(ti, scene, frames):
    window = ti.ui.Window("Parachute Present Drops", (1280, 800), vsync=False, fps_limit=60)
    canvas = window.get_canvas()
    render_scene = window.get_scene()
    grid = make_grid(ti)
    dots = DescentDots(ti)
    camera = ti.ui.Camera()
    camera.fov(CAMERA_FOV)
    camera.z_far(max(1000., 2 * scene.height))
    camera.up(0, 1, 0)
    camera_eye = np.array([3., scene.height + 2., 5.])
    camera_target = np.array([0., scene.height, 0.])
    colors = ((0.87, 0.18, 0.27), (0.16, 0.65, 0.42), (0.95, 0.65, 0.22))
    paused = False
    simulation_percent = 100
    frame = 0
    pending = 0.
    speed = 0.
    last_frame = time.perf_counter()
    try:
        while window.running and (frames is None or frame < frames):
            started = time.perf_counter()
            elapsed = started - last_frame
            last_frame = started
            single_step = False
            for event in window.get_events(ti.ui.PRESS):
                if event.key == ti.ui.ESCAPE:
                    return
                if event.key == ti.ui.SPACE:
                    paused = not paused
                elif event.key == ti.ui.RIGHT:
                    single_step = True
                elif event.key == "n":
                    scene.spawn()
                elif event.key == "r":
                    scene.clear()

            with window.GUI.sub_window("Present drops", 0.02, 0.02, 0.29, 0.65) as gui:
                gui.text(f"Presents: {len(scene.active)} / {len(scene.pool)}")
                simulation_percent = gui.slider_int("Simulation rate (%)", simulation_percent, 10, 100)
                gui.text(f"Physics: {speed / DT:.0f} steps/s" if not paused else "Paused")
                if gui.button("Spawn present (N)"):
                    scene.spawn()
                if gui.button("Remove oldest"):
                    scene.remove_oldest()
                if gui.button("Clear presents (R)"):
                    scene.clear()
                if gui.button("Resume (Space)" if paused else "Pause (Space)"):
                    paused = not paused
                if gui.button("Step once (Right arrow)"):
                    single_step = True
                wind = scene.wind
                wind.x = gui.slider_float("Wind X (m/s)", wind.x, -15., 15.)
                wind.up = gui.slider_float("Wind Y (m/s)", wind.up, -15., 15.)
                wind.z = gui.slider_float("Wind Z (m/s)", wind.z, -15., 15.)
                wind.gust = gui.slider_float("Gust (m/s)", wind.gust, 0., 8.)
                effects = scene.effects
                effects.pressure = gui.checkbox("Inflation pressure", effects.pressure)
                if scene.active:
                    followed = scene.active[next(reversed(scene.active))]
                    drop_time = followed.canopy.time - followed.canopy.release_time
                    gui.text(f"Drop time: {drop_time:.3f} s")
                    gui.text(f"Payload height: {followed.box.position[1]:.1f} m")
                    gui.text(f"Vertical speed: {followed.box.velocity[1]:+.1f} m/s")

            if single_step:
                paused = True
                scene.step()
            sim_elapsed = elapsed * (simulation_percent / 100)
            pending = 0. if paused else min(pending + sim_elapsed, MAX_PLAYBACK_BACKLOG)
            advanced = 0.
            deadline = time.perf_counter() + 1 / 60
            for _ in range(MAX_STEPS_PER_FRAME):
                if pending < DT:
                    break
                scene.step()
                pending -= DT
                advanced += DT
                if time.perf_counter() >= deadline:
                    break
            if elapsed > 0:
                speed += min(1., elapsed * 3) * (advanced / elapsed - speed)

            if scene.active:
                followed = scene.active[next(reversed(scene.active))]
                camera_eye, camera_target = follow_camera_pose(followed)
            camera.position(*camera_eye)
            camera.lookat(*camera_target)
            render_scene.set_camera(camera)
            render_scene.ambient_light((0.6, 0.6, 0.6))
            render_scene.point_light(pos=tuple(camera_eye + (0., 3., 0.)), color=(1., 1., 1.))
            dots.draw(render_scene, camera_eye)
            for slot, present in scene.active.items():
                draw_present(render_scene, present, colors[slot % len(colors)])
            render_scene.lines(grid, width=1, color=(0.28, 0.34, 0.42))
            canvas.set_background_color((0.08, 0.10, 0.15))
            canvas.scene(render_scene)
            window.show()
            frame += 1
    finally:
        window.destroy()


def run_headless(scene, count, seconds):
    for _ in range(count):
        scene.spawn()
    # Compile and warm the same solver kernels used by the viewer.
    scene.step()
    steps = max(1, round(seconds / DT))
    start = time.perf_counter()
    for _ in range(steps):
        scene.step()
    elapsed = time.perf_counter() - start
    simulated = steps * DT
    print(f"{count} present(s): {simulated:.3f}s simulated in {elapsed:.3f}s "
          f"after warm-up ({simulated / elapsed:.2f}x real time, physics only)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda", "metal", "vulkan"), default="cpu")
    parser.add_argument("--capacity", type=int, default=4)
    parser.add_argument("--presents", type=int, default=1)
    parser.add_argument(
        "--height", type=float, default=DEFAULT_HEIGHT,
        help="Payload release height in metres (default: %(default)g, about 20 s in still air).",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seconds", type=float, default=1.)
    parser.add_argument("--frames", type=int, help="Close the viewer after this many frames.")
    args = parser.parse_args()
    if args.capacity < 1 or not 1 <= args.presents <= args.capacity:
        parser.error("--presents must be between 1 and --capacity")
    if not math.isfinite(args.height) or args.height <= 0.2:
        parser.error("--height must be finite and greater than 0.2 m")
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")

    import taichi as ti

    ti.init(arch=getattr(ti, args.backend), cpu_max_num_threads=1)
    scene = PresentScene(ti, args.capacity, args.height)
    if args.headless:
        run_headless(scene, args.presents, args.seconds)
    else:
        for _ in range(args.presents):
            scene.spawn()
        run_viewer(ti, scene, args.frames)


if __name__ == "__main__":
    main()
