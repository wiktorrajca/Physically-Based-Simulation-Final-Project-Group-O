"""Simulate each Christmas Collection present beneath its own parachute."""

import argparse
import math
from functools import partial
from pathlib import Path

import numpy as np

from canopy import Wind
from canopy.inflated import InflatedCanopy, InflationEffects
from canopy.rigidbody import RigidBody
from run_all_meshes import _parse_obj_with_lines
from run_with_rigid_bodies import ParachuteBoxSim

ROOT = Path(__file__).resolve().parent
PRESENTS_DIR = ROOT / "Christmas Collection" / "Sim" / "Presents"
CANOPY_MESH = ROOT / "Christmas Collection" / "Sim" / "Parachute" / "Parachute_Canopy_01.obj"
DT = 1 / 60
DEFAULT_HEIGHT = 30.
DEFAULT_SECONDS = 5.
DEFAULT_OUTPUT = ROOT / "christmas_simulation_data"


class PresentParachuteSim(ParachuteBoxSim):
    """Couple the canopy's four suspension points to a present mesh."""

    def __init__(self, config, ti, dt, body_vertices, body_triangles):
        self.body_vertices = np.asarray(body_vertices, dtype=np.float64)
        self.body_triangles = np.asarray(body_triangles, dtype=np.int32)
        super().__init__(
            config,
            ti,
            dt,
            wind=Wind(up=0., gust=0.),
            canopy_class=partial(InflatedCanopy, effects=InflationEffects()),
            track_metrics=False,
        )

    def _create_box(self):
        center = (self.body_vertices.min(axis=0) + self.body_vertices.max(axis=0)) / 2
        self.body_center = center
        self.box_local_vertices = self.body_vertices - center
        self.box_triangles = self.body_triangles
        self.half_extents = np.ptp(self.box_local_vertices, axis=0) / 2

        pin_positions = self.initial_attachment_positions
        anchor_y = float(self.box_local_vertices[:, 1].max())
        self.anchor_local = np.column_stack((
            pin_positions[:, 0] - pin_positions[:, 0].mean(),
            np.full(len(pin_positions), anchor_y),
            pin_positions[:, 2] - pin_positions[:, 2].mean(),
        ))
        self.initial_box_position = np.array([
            pin_positions[:, 0].mean(),
            pin_positions[:, 1].mean() - anchor_y,
            pin_positions[:, 2].mean(),
        ])
        self.box = RigidBody(
            self.box_local_vertices,
            self.box_triangles,
            position=self.initial_box_position.copy(),
            mass=1.0,
            restitution=0.15,
        )
        self._attachment_edges = []
        edges = self.canopy.edges.to_numpy()
        for pin in self.attachment_ids:
            edge_ids, endpoints = np.nonzero(edges == pin)
            self._attachment_edges.append((edge_ids, edges[edge_ids, 1 - endpoints]))


def _present_mesh(path):
    vertices, triangles, _ = _parse_obj_with_lines(str(path))
    if len(vertices) < 3 or len(triangles) < 1:
        raise ValueError(f"{path} does not contain a usable triangle mesh")
    return vertices, triangles


def _save_simulation(path, sim, times, body_positions, body_velocities,
                     body_orientations, canopy_positions, start_height,
                     present_path):
    np.savez_compressed(
        path,
        present_name=np.asarray(sim.name),
        present_obj_path=np.asarray(present_path.relative_to(ROOT).as_posix()),
        project_root=np.asarray(str(ROOT)),
        start_height=np.float64(start_height),
        dt=np.float64(sim.dt),
        time=np.asarray(times, dtype=np.float64),
        body_positions=np.asarray(body_positions, dtype=np.float32),
        body_velocities=np.asarray(body_velocities, dtype=np.float32),
        body_orientations=np.asarray(body_orientations, dtype=np.float32),
        body_center=sim.body_center.astype(np.float32),
        body_vertices=sim.box_local_vertices.astype(np.float32),
        body_triangles=sim.box_triangles.astype(np.int32),
        canopy_positions=np.asarray(canopy_positions, dtype=np.float32),
        canopy_triangles=sim.scene.triangles.astype(np.int32),
        canopy_attachment_ids=sim.attachment_ids.astype(np.int32),
        suspension_edges=(
            sim.lines_np.astype(np.int32)
            if sim.lines_np is not None
            else np.empty((0, 2), dtype=np.int32)
        ),
    )


def simulate_present(path, ti, height, seconds, save_interval, output, height_offset):
    vertices, triangles = _present_mesh(path)
    config = {
        "name": path.stem,
        "file": str(CANOPY_MESH),
        "substeps": 4,
    }
    sim = PresentParachuteSim(config, ti, DT, vertices, triangles)
    start_height = height * (1. + height_offset)
    packed_positions = sim.canopy.restart_deployment(scene_time=0.)
    sim.reset(
        offset=(0., start_height - sim.initial_box_position[1], 0.),
        scene_time=0.,
        initial_positions=packed_positions,
    )

    stride = max(1, round(save_interval / DT))
    steps = max(1, round(seconds / DT))
    times, body_positions, body_velocities = [], [], []
    body_orientations, canopy_positions = [], []

    def record():
        times.append(sim.canopy.time)
        body_positions.append(sim.box.position.copy())
        body_velocities.append(sim.box.velocity.copy())
        body_orientations.append(sim.box.orientation.copy())
        canopy_positions.append(sim.canopy.positions.copy())

    record()
    for step in range(1, steps + 1):
        sim.step()
        if step % stride == 0 or step == steps:
            record()

    output_path = output / f"{path.stem}.npz"
    _save_simulation(
        output_path,
        sim,
        times,
        body_positions,
        body_velocities,
        body_orientations,
        canopy_positions,
        start_height,
        path,
    )
    print(
        f"{path.stem}: start height={start_height:.2f} m, "
        f"saved {len(times)} samples to {output_path}"
    )


def main():
    present_paths = sorted(PRESENTS_DIR.glob("*.obj"))
    if not present_paths:
        raise FileNotFoundError(f"No present OBJ files found in {PRESENTS_DIR}")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--height", type=float, default=DEFAULT_HEIGHT,
                        help="Nominal present start height in metres.")
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS,
                        help="Simulation duration for each present.")
    parser.add_argument("--save-interval", type=float, default=0.1,
                        help="Seconds between saved simulation samples.")
    parser.add_argument("--backend", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Directory for one compressed NPZ file per present.")
    parser.add_argument("--present", choices=[path.stem for path in present_paths],
                        help="Simulate only this present (default: all presents).")
    args = parser.parse_args()
    if not math.isfinite(args.height) or args.height <= 0.2:
        parser.error("--height must be finite and greater than 0.2 m")
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    if not math.isfinite(args.save_interval) or args.save_interval <= 0:
        parser.error("--save-interval must be finite and positive")
    if not CANOPY_MESH.is_file():
        parser.error(f"canopy mesh not found: {CANOPY_MESH}")

    selected = [path for path in present_paths if args.present is None or path.stem == args.present]

    import taichi as ti

    ti.init(arch=getattr(ti, args.backend), cpu_max_num_threads=1)
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261225)
    for path in selected:
        # Give every present a distinct, reproducible 5-10% height variation.
        height_offset = float(rng.choice((-1., 1.)) * rng.uniform(0.05, 0.10))
        simulate_present(
            path,
            ti,
            args.height,
            args.seconds,
            args.save_interval,
            args.output,
            height_offset,
        )


if __name__ == "__main__":
    main()
