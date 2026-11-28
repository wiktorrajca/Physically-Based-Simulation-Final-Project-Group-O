"""Suspension lines and deployment measurements shared by cloth solvers."""
from dataclasses import replace

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from shapely import polygons, union_all


def footprint(positions, triangles):
    """Area of the union of projected triangles, including gaps and the vent."""
    points = positions[:, [0, 2]][triangles]
    ab = points[:, 1] - points[:, 0]
    ac = points[:, 2] - points[:, 0]
    nonzero = ab[:, 0] * ac[:, 1] != ab[:, 1] * ac[:, 0]
    return float(union_all(polygons(points[nonzero])).area)


class SuspensionLines:
    def __init__(self, scene, **options):
        # Construct both material and contact mass matrices with dynamic skirt vertices.
        free_scene = replace(scene, pinned_indices=np.empty(0, dtype=int),
                             pin_positions=np.empty((0, 3)))
        super().__init__(free_scene, **options)
        self.scene = scene
        self.attachments = scene.pinned_indices
        skirt = scene.initial_positions[self.attachments]
        self.suspension_anchor = skirt.mean(axis=0)
        self.suspension_anchor[1] = 0.
        # Align the rest skirt centroid with its packed centroid. Each line
        # can just reach that skirt point when the reference dome is open.
        rest = scene.rest_positions[self.attachments]
        open_skirt = rest - rest.mean(axis=0) + skirt.mean(axis=0)
        self.line_lengths = np.maximum(np.linalg.norm(open_skirt - self.suspension_anchor, axis=1),
                                       np.linalg.norm(skirt - self.suspension_anchor, axis=1))
        self.open_area = footprint(scene.rest_positions, scene.triangles)
        if self.open_area <= 0:
            raise ValueError("Opening test requires a rest canopy with a positive footprint")
        self.opened_at = None
        self._check_opening()

    def enforce_pins(self):
        # These vertices are attached only through the unilateral line constraints.
        pass

    def _limit_lines(self, corrected):
        offsets = corrected[self.attachments] - self.suspension_anchor
        distances = np.linalg.norm(offsets, axis=1)
        taut = distances > self.line_lengths
        if taut.any():
            corrected = corrected.copy()
            corrected[self.attachments[taut]] = (self.suspension_anchor +
                offsets[taut] * (self.line_lengths[taut] / distances[taut])[:, None])
        return corrected, bool(taut.any())

    def _check_opening(self):
        # The enclosing rectangle is a cheap upper bound; only a true union can trigger.
        extent = np.ptp(self.positions[:, [0, 2]], axis=0)
        threshold = .9 * self.open_area
        rectangle_area = np.prod(extent)
        if rectangle_area < threshold:
            return
        # The footprint lies inside the convex hull, including when folds
        # overlap. Avoid an expensive triangle union while the skirt is narrow.
        try:
            hull_area = ConvexHull(self.positions[:, [0, 2]]).volume
        except QhullError:
            hull_area = rectangle_area
        if hull_area + 1e-10 * rectangle_area >= threshold:
            if footprint(self.positions, self.triangles) >= threshold:
                self.opened_at = self.time

    def step(self, dt):
        super().step(dt)
        if self.opened_at is None:
            self._check_opening()


def __getattr__(name):
    # Preserve previously documented canopy.deployment:ClassName commands.
    if name in {"DeploymentCanopy", "SinglePassDeploymentCanopy", "SingleStepDeploymentCanopy"}:
        from . import xpbd_contact
        return getattr(xpbd_contact, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
