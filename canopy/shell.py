"""Lecture discrete shell energies and an explicit time integrator."""

import math

import numpy as np

from .base import Canopy


def _interior_hinges(triangles):
    """Return (edge start, edge end, first opposite, second opposite) rows."""
    opposites = {}
    for i, j, k in triangles:
        for start, end, opposite in ((i, j, k), (j, k, i), (k, i, j)):
            edge = (min(start, end), max(start, end))
            opposites.setdefault(edge, []).append(opposite)
    # Orient the two faces locally as (i, j, k) and (j, i, l).
    # This convention also works when source faces have inconsistent winding.
    hinges = [(*edge, *vertices) for edge, vertices in opposites.items() if len(vertices) == 2]
    return np.asarray(hinges, dtype=np.intp).reshape(-1, 4)


def _hinge_geometry(points):
    start, end, first, second = points.transpose(1, 0, 2)
    edge = end - start
    first_arm, second_arm = first - start, second - start
    edge_length = np.linalg.norm(edge, axis=1)
    first_normal = np.cross(edge, first_arm)
    second_normal = np.cross(second_arm, edge)
    first_area2 = np.linalg.norm(first_normal, axis=1)
    second_area2 = np.linalg.norm(second_normal, axis=1)
    if np.any((first_area2 == 0) | (second_area2 == 0) | (edge_length == 0)):
        raise FloatingPointError("Shell dihedral angle is undefined at a collapsed hinge")
    first_normal /= first_area2[:, None]
    second_normal /= second_area2[:, None]
    tangent = edge / edge_length[:, None]
    sine = np.sum(tangent * np.cross(first_normal, second_normal), axis=1)
    cosine = np.sum(first_normal * second_normal, axis=1)
    angle = np.arctan2(sine, cosine)
    return angle, edge_length, tangent, first_arm, second_arm, first_normal, second_normal, first_area2, second_area2


class ShellCanopy(Canopy):
    """Edge length, triangle area, and signed dihedral energies from Lecture 6."""

    def __init__(self, scene, *, k_length=150., k_area=100., k_bend=0.005, max_substep=1/2880):
        super().__init__(scene)
        stiffness = np.asarray([k_length, k_area, k_bend])
        if not np.isfinite(stiffness).all() or np.any(stiffness < 0):
            raise ValueError("Shell stiffnesses must be finite and nonnegative")
        if not math.isfinite(max_substep) or max_substep <= 0:
            raise ValueError("max_substep must be finite and positive")
        self.k_length, self.k_area, self.k_bend = stiffness
        self.max_substep = max_substep
        self.edges = scene.edges
        self.triangles = scene.triangles
        self.hinges = _interior_hinges(self.triangles)
        rest = scene.rest_positions
        self.rest_lengths = np.linalg.norm(rest[self.edges[:, 1]] - rest[self.edges[:, 0]], axis=1)
        a, b, c = rest[self.triangles].transpose(1, 0, 2)
        self.rest_areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        self.rest_angles, lengths, *_, first_area2, second_area2 = _hinge_geometry(rest[self.hinges])
        # Rest diamond area is one third of the sum of incident face areas.
        self.hinge_weights = 6 * lengths**2 / (first_area2 + second_area2)

    def _elastic_response(self, positions, forces=None):
        """Calculate the three energies and optionally accumulate -grad(E)."""
        a, b = positions[self.edges].transpose(1, 0, 2)
        edge_vectors = b - a
        lengths = np.linalg.norm(edge_vectors, axis=1)
        length_error = lengths - self.rest_lengths
        length_energy = self.k_length * np.sum(length_error**2)
        if forces is not None and self.k_length:
            if np.any(lengths == 0):
                raise FloatingPointError("Shell edge-length gradient is undefined at a collapsed edge")
            edge_force = (2 * self.k_length * length_error / lengths)[:, None] * edge_vectors
            np.add.at(forces, self.edges[:, 0], edge_force)
            np.add.at(forces, self.edges[:, 1], -edge_force)

        a, b, c = positions[self.triangles].transpose(1, 0, 2)
        ab, ac = b - a, c - a
        cross = np.cross(ab, ac)
        twice_area = np.linalg.norm(cross, axis=1)
        area_error = 0.5 * twice_area / self.rest_areas - 1
        area_energy = self.k_area * np.sum(self.rest_areas * area_error**2)
        if forces is not None and self.k_area:
            if np.any(twice_area == 0):
                raise FloatingPointError("Shell area gradient is undefined at a collapsed triangle")
            normal = cross / twice_area[:, None]
            scale = (-self.k_area * area_error)[:, None]
            force_b = scale * np.cross(ac, normal)
            force_c = scale * np.cross(normal, ab)
            np.add.at(forces, self.triangles[:, 0], -force_b - force_c)
            np.add.at(forces, self.triangles[:, 1], force_b)
            np.add.at(forces, self.triangles[:, 2], force_c)

        bending_energy = 0.
        if self.k_bend:
            angle, length, tangent, arm_c, arm_d, normal_c, normal_d, area2_c, area2_d = (
                _hinge_geometry(positions[self.hinges])
            )
            # Use the nearest equivalent angle so crossing atan2's branch cut
            # does not produce a jump when the rest hinge itself is curved.
            error = angle - self.rest_angles
            error = np.arctan2(np.sin(error), np.cos(error))
            weighted_stiffness = self.k_bend * self.hinge_weights
            bending_energy = np.sum(weighted_stiffness * error**2)
            if forces is not None:
                # Opposite-vertex angle gradients are minus normal/altitude.
                # Edge endpoints balance these using the projected arm lengths.
                scale = 2 * weighted_stiffness * error * length
                force_c = (scale / area2_c)[:, None] * normal_c
                force_d = (scale / area2_d)[:, None] * normal_d
                fraction_c = np.sum(arm_c * tangent, axis=1) / length
                fraction_d = np.sum(arm_d * tangent, axis=1) / length
                force_b = -fraction_c[:, None] * force_c - fraction_d[:, None] * force_d
                force_a = -force_b - force_c - force_d
                for column, force in enumerate((force_a, force_b, force_c, force_d)):
                    np.add.at(forces, self.hinges[:, column], force)
        return length_energy, area_energy, bending_energy

    def elastic_energies(self, positions):
        """Return (length, area, bending) energies at the supplied positions."""
        return self._elastic_response(positions)

    def internal_forces(self, positions):
        """Return one elastic force vector per vertex, including pin reactions."""
        forces = np.zeros_like(self.positions)
        self._elastic_response(positions, forces)
        return forces

    def _step(self, dt):
        count = math.ceil(dt / self.max_substep)
        h = dt / count
        damping = math.exp(-self.scene.material.damping * h)
        for substep in range(count):
            external = self.external_forces(time=self.time + substep * h)
            total = external + self.internal_forces(self.positions)
            self.velocities += h * self.inverse_masses[:, None] * total
            self.velocities *= damping
            self._advance(h)
            self.enforce_pins()

    def _advance(self, dt):
        self.positions += dt * self.velocities
