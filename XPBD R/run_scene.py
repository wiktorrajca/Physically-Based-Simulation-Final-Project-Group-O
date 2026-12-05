"""Run three parachute deployments in a 200-metre wind scene."""

import argparse
import math
from pathlib import Path

import numpy as np
import taichi as ti

from atmosphere import sample_air
from falling_payload import DropSpec, FallingPayload
from run_all import parse_obj_with_lines


SCENE_SIZE = 200.0
DT = 1 / 60
MESH = Path(__file__).resolve().parent / "Meshes" / "24Spheroid.obj"
DROP_SPECS = (
    DropSpec("cube", (0.32, 0.32, 0.32), 0.18, 0.75, (-42, 193, -26), 0.75, 1.35, (0.25, 0.70, 1.0)),
    DropSpec("box", (0.58, 0.25, 0.37), 0.38, 1.00, (1, 193, 8), 1.0, 1.45, (1.0, 0.67, 0.31)),
    DropSpec("sphere", (0.42, 0.42, 0.42), 0.34, 1.25, (44, 193, 35), 1.25, 1.55, (0.45, 0.90, 0.64)),
)


class DropScene:
    def __init__(self, wind_strength):
        self.wind_strength = wind_strength
        self.frame = 0
        mesh = parse_obj_with_lines(MESH)
        self.drops = [FallingPayload(spec, mesh, wind_strength) for spec in DROP_SPECS]

    @property
    def time(self):
        return self.frame * DT

    def step(self):
        for drop in self.drops:
            drop.step(DT)
        self.frame += 1
        if self.frame % 30 == 0:
            for drop in self.drops:
                drop.rebase()

    def restart(self):
        for drop in self.drops:
            drop.restart()
        self.frame = 0

    def snapshot(self):
        return [drop.snapshot() for drop in self.drops]


def run_headless(scene, seconds, record):
    n_frames = round(seconds / DT)
    times, positions, centers, rotations, tether_segments = [], [], [], [], []
    print(f"{SCENE_SIZE:g} m scene | wind strength {scene.wind_strength:g}")
    for frame in range(n_frames + 1):
        if frame % 60 == 0 or frame == n_frames or (record and frame % 4 == 0):
            state = scene.snapshot()
            if not all(np.isfinite(array).all() for drop in state for array in drop):
                raise FloatingPointError(f"Non-finite scene state at {scene.time:.2f} s")
            if record:
                times.append(scene.time)
                positions.append([parts[0] for parts in state])
                centers.append([parts[1] for parts in state])
                rotations.append([parts[2] for parts in state])
                tether_segments.append([drop.visible_tethers(*pose) for drop, pose in zip(scene.drops, state)])
            if frame % 60 == 0 or frame == n_frames:
                print(f"t = {scene.time:5.2f} s", flush=True)
                for drop, (vertices, center, _) in zip(scene.drops, state):
                    wind = sample_air(tuple(center), scene.time, scene.wind_strength)
                    canopy = vertices[:drop.body_start]
                    width = max(np.ptp(canopy[:, 0]), np.ptp(canopy[:, 2]))
                    print(f"  {drop.spec.shape:6} y={center[1]:6.1f} m  "
                          f"opening={drop.opening[None]:.0%}  width={width:.2f} m  "
                          f"wind=({wind[0]:+.1f}, {wind[1]:+.1f}, {wind[2]:+.1f}) m/s", flush=True)
        if frame < n_frames:
            scene.step()

    if record:
        # Keep topology and payload dimensions alongside every world-space sample.
        with record.open("wb") as output:
            np.savez_compressed(
                output, time=times, vertices=positions, centers=centers, rotations=rotations,
                triangles=scene.drops[0].triangles,
                tethers=[drop.tethers for drop in scene.drops],
                tether_segments=tether_segments,
                shapes=[drop.spec.shape for drop in scene.drops],
                dimensions=[drop.spec.dimensions for drop in scene.drops],
                masses=[drop.spec.mass for drop in scene.drops],
                scales=[drop.spec.canopy_scale for drop in scene.drops],
                wind_strength=scene.wind_strength,
            )
        print(f"Recorded {len(times)} frames to {record}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="run without a viewer")
    parser.add_argument("--seconds", type=float, default=12.0, help="duration of a headless run")
    parser.add_argument("--record", type=Path, help="optional headless recording (.npz)")
    parser.add_argument("--wind-strength", type=float, default=1.0, help="multiplier for the wind field")
    parser.add_argument("--backend", choices=("cpu", "metal", "vulkan", "cuda"), default="cpu")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds < DT:
        parser.error("--seconds must cover at least one simulation frame")
    if not math.isfinite(args.wind_strength) or args.wind_strength < 0:
        parser.error("--wind-strength must be finite and nonnegative")
    if args.record and not args.headless:
        parser.error("--record requires --headless")

    ti.init(arch=getattr(ti, args.backend))
    scene = DropScene(args.wind_strength)
    if args.headless:
        run_headless(scene, args.seconds, args.record)
    else:
        from scene_viewer import view_scene

        view_scene(scene, SCENE_SIZE)


if __name__ == "__main__":
    main()
