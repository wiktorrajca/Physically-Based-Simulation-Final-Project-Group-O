"""Geometric diagnostics shared across material formulations."""
import numpy as np


def measure(canopy):
    scene = canopy.scene
    edges = scene.edges
    rest_lengths = np.linalg.norm(scene.rest_positions[edges[:, 1]]-scene.rest_positions[edges[:, 0]], axis=1)
    lengths = np.linalg.norm(canopy.positions[edges[:, 1]]-canopy.positions[edges[:, 0]], axis=1)
    strain = lengths/rest_lengths - 1
    p = canopy.positions[scene.triangles]
    cross = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
    row = {
        "time_s": canopy.time,
        "mean_height_m": float(canopy.positions[:, 1].mean()),
        "max_speed_m_s": float(np.linalg.norm(canopy.velocities, axis=1).max()),
        "mean_abs_edge_strain": float(np.abs(strain).mean()),
        "max_abs_edge_strain": float(np.abs(strain).max()),
        "surface_area_m2": float(0.5*np.linalg.norm(cross, axis=1).sum()),
        # Sum of triangle projections; overlapping folds are counted repeatedly.
        "summed_projected_area_m2": float(0.5*np.abs(cross[:, 1]).sum()),
        "pin_error_m": float(np.linalg.norm(
            canopy.positions[scene.pinned_indices]-scene.pin_positions, axis=1).max()),
    }

    if hasattr(canopy, "suspension_anchor"):
        del row["pin_error_m"]
        if hasattr(canopy, "line_lengths"):
            distances = np.linalg.norm(canopy.positions[scene.pinned_indices] - canopy.suspension_anchor, axis=1)
            row["max_line_overrun_m"] = float(np.maximum(distances - canopy.line_lengths, 0.).max())
            row["opening_time_s"] = canopy.opened_at
    return row
