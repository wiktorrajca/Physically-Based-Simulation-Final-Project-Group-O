"""Compare two sizes of the same deployed canopy carrying an equal payload."""

import argparse
import math
from pathlib import Path

import numpy as np
import taichi as ti

from run_all import compute_vertex_masses, parse_obj_with_lines
from xpbd import XPBDCloth


MESH = Path(__file__).resolve().parent / "Meshes" / "24Spheroid.obj"
FRAME_DT = 1 / 60
SUBSTEPS = 4
CANOPY_THICKNESS = 0.008


def make_drop(scale, payload_mass, release_height, drag_k):
    vertices, triangles, lines = parse_obj_with_lines(MESH)
    vertices *= scale
    # Keep the skirt attachment sites and replace the segmented suspension with
    # massless straight tethers for the controlled descent experiment.
    canopy_nodes, remapped = np.unique(triangles, return_inverse=True)
    skirt_nodes = np.intersect1d(lines, canopy_nodes)
    string_nodes = np.setdiff1d(lines, triangles)
    anchors = string_nodes[np.argsort(vertices[string_nodes, 1])[:4]]
    payload = vertices[anchors].mean(axis=0)
    payload[1] = vertices[anchors, 1].min() - 0.20 * scale
    vertices = vertices[canopy_nodes]
    triangles = remapped.reshape(triangles.shape)
    vertices[:, 1] += release_height - payload[1]
    payload[1] = release_height

    payload_index = len(vertices)
    skirt = np.searchsorted(canopy_nodes, skirt_nodes)
    payload_links = np.column_stack((skirt, np.full(len(skirt), payload_index)))
    masses = np.append(compute_vertex_masses(vertices, triangles), payload_mass)
    vertices = np.vstack((vertices, payload))
    return XPBDCloth(
        rest_positions=vertices,
        initial_positions=vertices,
        triangles=triangles,
        masses=masses,
        pinned_indices=np.empty(0, dtype=np.int64),
        extra_edges=payload_links,
        seam_vertices=np.arange(21)[:, None] * 120 + np.arange(24) * 5,
        seam_stiffness_mult=4.0,
        substeps=SUBSTEPS,
        iterations=4,
        bending_compliance=1e-5,
        extra_edge_compliance=1e-7,
        damping=0.0,
        drag_k=drag_k,
        backface_drag_ratio=1.0,
        max_velocity=100.0,
        thickness=CANOPY_THICKNESS,
    ), payload_index


def run_drop(scale, args):
    solver, payload_index = make_drop(
        scale, args.payload_kg, args.height, 0.5 * args.air_density * args.drag_coefficient
    )
    initial_payload = solver.initial_positions[payload_index]
    heights = [float(initial_payload[1])]
    for frame in range(args.frames):
        t = frame * FRAME_DT
        air_x = args.wind_x + args.gust * math.sin(math.tau * args.gust_hz * t)
        solver.step(FRAME_DT, (air_x, 0.0, 0.0))
        positions = solver.pos_ti.to_numpy()
        if not np.isfinite(positions).all():
            raise RuntimeError(f"Scale {scale:g} produced non-finite positions at {solver.time:.2f} s")
        if positions[:, 1].min() <= solver.thickness + 1e-5:
            raise RuntimeError(f"Scale {scale:g} reached the ground. Increase --height or shorten --seconds.")
        heights.append(float(positions[payload_index, 1]))

    # Use displacement over both halves of the final quarter to report speed and its change.
    half_window = max(1, args.frames // 8)
    early = heights[-1 - 2 * half_window]
    middle = heights[-1 - half_window]
    final = heights[-1]
    window_seconds = half_window * FRAME_DT
    speed_early = (early - middle) / window_seconds
    speed_late = (middle - final) / window_seconds
    return {
        "mass": float(solver.masses.sum()),
        "speed": (speed_early + speed_late) * 0.5,
        "speed_change": speed_late - speed_early,
        "drift": float(positions[payload_index, 0] - initial_payload[0]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scales", nargs=2, type=float, default=(0.75, 1.25), metavar=("SMALL", "LARGE"))
    parser.add_argument("--payload-kg", type=float, default=0.25)
    parser.add_argument("--height", type=float, default=60.0, help="payload release height in metres")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--air-density", type=float, default=1.225, help="constant air density in kg/m³")
    parser.add_argument("--drag-coefficient", type=float, default=1.0, help="effective normal drag coefficient")
    parser.add_argument("--wind-x", type=float, default=0.0, help="steady horizontal air velocity in m/s")
    parser.add_argument("--gust", type=float, default=0.0, help="horizontal sinusoidal gust amplitude in m/s")
    parser.add_argument("--gust-hz", type=float, default=0.5)
    parser.add_argument("--backend", choices=("cpu", "metal", "vulkan", "cuda"), default="cpu")
    args = parser.parse_args()
    numeric_args = (*args.scales, args.payload_kg, args.height, args.seconds, args.air_density,
                    args.drag_coefficient, args.wind_x, args.gust, args.gust_hz)
    if not all(map(math.isfinite, numeric_args)):
        parser.error("numeric arguments must be finite")
    if not 0 < args.scales[0] < args.scales[1]:
        parser.error("--scales requires two positive scales in increasing order")
    if min(args.payload_kg, args.height) <= 0:
        parser.error("payload mass and release height must be positive")
    if min(args.air_density, args.drag_coefficient, args.gust, args.gust_hz) < 0:
        parser.error("air density, drag coefficient, gust amplitude and frequency must be nonnegative")
    args.frames = round(args.seconds / FRAME_DT)
    if args.frames < 8:
        parser.error("--seconds must cover at least eight simulation frames")

    ti.init(arch=getattr(ti, args.backend))
    print(f"Payload {args.payload_kg:g} kg, air density {args.air_density:g} kg/m³, "
          f"crosswind {args.wind_x:g} m/s, gust {args.gust:g} m/s at {args.gust_hz:g} Hz")
    print(f"Descent speeds over the final quarter of a {args.frames * FRAME_DT:g} s drop")
    results = []
    for scale in args.scales:
        result = run_drop(scale, args)
        results.append(result)
        print(f"{scale:g}× canopy | total mass {result['mass']:.3f} kg | "
              f"downward speed {result['speed']:.3f} m/s | "
              f"late speed change {result['speed_change']:+.3f} m/s | "
              f"x drift {result['drift']:+.3f} m", flush=True)
    print(f"Small minus large descent speed: {results[0]['speed'] - results[1]['speed']:+.3f} m/s")


if __name__ == "__main__":
    main()
