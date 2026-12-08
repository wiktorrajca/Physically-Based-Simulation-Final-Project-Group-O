"""Public interface for every group's implementation."""
from abc import ABC, abstractmethod
import numpy as np
from .scene import Scene


class Canopy(ABC):
    """Override _step(dt), publishing updated positions and velocities.

    Arrays are float64 NumPy arrays of shape (N, 3), in metres and m/s.
    A Taichi implementation may keep its own fields but must synchronize these
    arrays at the end of _step. The constructor receives the shared Scene.
    Never change rest_positions to match the bundled initial configuration.
    """

    def __init__(self, scene: Scene):
        self.scene = scene
        self.positions = scene.initial_positions.copy()
        self.velocities = np.zeros_like(self.positions)
        self.pin_velocities = np.zeros_like(self.positions)
        self.masses = scene.masses
        self.inverse_masses = 1 / self.masses
        self.inverse_masses[scene.pinned_indices] = 0
        self.time = 0.0
        self.enforce_pins()

    def enforce_pins(self):
        self.positions[self.scene.pinned_indices] = self.scene.pin_positions
        self.velocities[self.scene.pinned_indices] = self.pin_velocities[self.scene.pinned_indices]

    def external_forces(self, positions=None, velocities=None, time=None):
        """Shared load model, callable at intermediate solver states too."""
        return self.scene.external_forces(
            self.positions if positions is None else positions,
            self.velocities if velocities is None else velocities,
            self.time if time is None else time)

    def step(self, dt):
        """Public stepping wrapper; runner controls the common timestep."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        self.enforce_pins()
        self._step(dt)
        self.enforce_pins()
        if not (np.isfinite(self.positions).all() and np.isfinite(self.velocities).all()):
            raise FloatingPointError(f"Non-finite cloth state at t={self.time:g}")
        self.time += dt

    @abstractmethod
    def _step(self, dt):
        """Implement integration and internal cloth behavior for dt seconds.

        Apply the shared external_forces(), damping convention, and fixed pins.
        Pins must participate as immovable vertices inside your solve, not just
        be overwritten afterward. Internal substeps/iterations are solver-owned.
        Damping convention: velocity *= exp(-scene.material.damping * dt).
        """
        raise NotImplementedError
