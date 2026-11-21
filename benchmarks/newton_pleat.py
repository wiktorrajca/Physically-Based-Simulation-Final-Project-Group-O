"""Compare Newton VBD and our XPBD shell on the same compact pleat."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import ipctk
import numpy as np

from canopy import make_scene
from canopy.metrics import measure
from canopy.newton_vbd import NewtonCloth
from canopy.playback import TrajectoryCapture


def benchmark(args):
    root = Path(__file__).resolve().parents[1]
    scene = make_scene(
        "bundled", mesh_path=root / "meshes/compact-pleat-rest.obj",
        initial_mesh=root / "meshes/compact-pleat-start.obj",
    )
    dt = 1 / args.hz
    if args.solver == "newton":
        cloth = NewtonCloth(scene, device=args.device, iterations=args.iterations,
                            margin=args.margin, gap=args.gap, warmup_dt=dt)
        version = cloth.version
    else:
        from canopy.position_contact import PositionContactShellCanopy

        cloth = PositionContactShellCanopy(scene)
        version = "Project XPBD shell"

    audit = ipctk.CollisionMesh(scene.rest_positions, scene.edges, scene.triangles)
    initial = measure(cloth)
    if ipctk.has_intersections(audit, cloth.positions):
        raise ValueError("Starting pleat intersects")
    capture = TrajectoryCapture() if args.record_trajectory else None
    if capture:
        capture.sample(cloth)
    pin_error = initial["pin_error_m"]
    elapsed = 0.
    checked = 0
    intersections = []
    while cloth.time < args.seconds - 1e-10:
        start = perf_counter()
        cloth.step(min(dt, args.seconds - cloth.time))
        elapsed += perf_counter() - start
        if not (np.isfinite(cloth.positions).all() and np.isfinite(cloth.velocities).all()):
            raise FloatingPointError(f"Non-finite cloth state at {cloth.time:g} s")
        checked += 1
        if ipctk.has_intersections(audit, cloth.positions):
            intersections.append(cloth.time)
        pin_error = max(pin_error, float(np.linalg.norm(
            cloth.positions[scene.pinned_indices] - scene.pin_positions, axis=1,
        ).max()))
        if capture:
            capture.sample(cloth)
    if capture:
        capture.save(args.record_trajectory, scene, version)
    return {
        "solver": version, "device": args.device, "triangles": len(scene.triangles),
        "hz": args.hz, "iterations": args.iterations if args.solver == "newton" else None,
        "margin_m": args.margin if args.solver == "newton" else None,
        "gap_m": args.gap if args.solver == "newton" else None,
        "simulated_seconds": cloth.time, "compute_seconds": elapsed,
        "wall_seconds_per_simulated_second": elapsed / cloth.time,
        "checked_steps": checked, "steps_with_intersections": len(intersections),
        "first_intersection_s": intersections[0] if intersections else None,
        "max_pin_error_m": pin_error, "pin_height_m": float(scene.pin_positions[0, 1]),
        "initial_summed_projected_area_m2": initial["summed_projected_area_m2"],
        "recording": args.record_trajectory,
        "final": measure(cloth),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=["newton", "xpbd"], default="newton")
    parser.add_argument("--device", default="cpu", help="Newton Warp device, e.g. cpu or cuda:0")
    parser.add_argument("--hz", type=int, default=60)
    parser.add_argument("--seconds", type=float, default=0.5)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--margin", type=float, default=0.0001)
    parser.add_argument("--gap", type=float, default=0.004)
    parser.add_argument("--record-trajectory", help="save the checked poses for the project viewer")
    args = parser.parse_args()
    if args.hz < 1 or args.iterations < 1 or not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("Hz, iterations and duration must be positive")
    if args.margin <= 0 or args.gap < 0 or not math.isfinite(args.margin + args.gap):
        parser.error("Contact margin must be positive and gap must be nonnegative")
    if args.solver == "xpbd" and args.device != "cpu":
        parser.error("The project XPBD solver runs on CPU")
    print(json.dumps(benchmark(args), indent=2))


if __name__ == "__main__":
    main()
