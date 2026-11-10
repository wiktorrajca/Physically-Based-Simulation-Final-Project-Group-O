"""Small NumPy position-projection demo, not a calibrated cloth candidate.

No bending or self-collision model. Intended to exercise the shared harness.
"""
import numpy as np
from .base import Canopy


class ReferenceCanopy(Canopy):
    def __init__(self, scene):
        super().__init__(scene)
        self.edges = scene.edges
        self.rest_lengths = np.linalg.norm(
            scene.rest_positions[self.edges[:, 1]]-scene.rest_positions[self.edges[:, 0]], axis=1)
        # Independent edge groups allow vectorized Gauss-Seidel projections.
        groups = []
        for edge_index, (a, b) in enumerate(self.edges):
            for used, indices in groups:
                if a not in used and b not in used:
                    used.update((a, b))
                    indices.append(edge_index)
                    break
            else:
                groups.append(({a, b}, [edge_index]))
        self.groups = [np.asarray(indices) for _, indices in groups]

    def _step(self, dt):
        old = self.positions.copy()
        self.velocities += dt * self.external_forces() * self.inverse_masses[:, None]
        self.velocities *= np.exp(-self.scene.material.damping * dt)
        self.positions += dt * self.velocities
        for _ in range(12):
            for group in self.groups:
                a, b = self.edges[group].T
                delta = self.positions[b] - self.positions[a]
                length = np.linalg.norm(delta, axis=1)
                wa, wb = self.inverse_masses[a], self.inverse_masses[b]
                correction = ((length-self.rest_lengths[group]) /
                              np.maximum(length*(wa+wb), 1e-12))[:, None] * delta
                self.positions[a] += wa[:, None] * correction
                self.positions[b] -= wb[:, None] * correction
        self.velocities[:] = (self.positions-old) / dt
