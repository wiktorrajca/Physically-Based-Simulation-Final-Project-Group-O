"""Copy this file to start your own implementation."""
from .base import Canopy


class MyCanopy(Canopy):
    def __init__(self, scene):
        super().__init__(scene)
        # Precompute rest geometry, constraints, matrices, or Taichi fields here.

    def _step(self, dt):
        # Use self.external_forces() and self.scene.material.damping.
        # Solve internal cloth behavior with self.inverse_masses (zero at pins).
        # Publish self.positions and self.velocities; do not advance self.time.
        raise NotImplementedError("Implement your cloth solver here")
