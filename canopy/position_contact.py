"""Discrete shell dynamics with unilateral XPBD position constraints."""

import math

import numpy as np

from .shell import ShellCanopy
from .shell_contact import SelfContact


class PositionSelfContact(SelfContact):
    """Solve signed contact gaps, then advance along a verified path."""

    def __init__(self, *args, compliance=0., iterations=40, **kwargs):
        super().__init__(*args, **kwargs)
        if not math.isfinite(compliance) or compliance < 0:
            raise ValueError("Contact compliance must be finite and nonnegative")
        if iterations < 1:
            raise ValueError("Expected at least one contact iteration")
        self.compliance = compliance
        self.iterations = iterations

    def _project_positions(self, feasible, predicted, dt, separation):
        """Project onto contact planes linearized on the incoming side."""
        system = self._contact_system(feasible)
        if system is None:
            return predicted
        distances, jacobian, response, relaxation, diagonal = system

        # Solve the XPBD multiplier equations with simultaneous projections.
        # A nonnegative multiplier can push layers apart and releases at zero.
        alpha = self.compliance / dt**2
        # Linearized signed gap preserves the incoming side even if predicted
        # positions tunnel. Rebuild the linearization only at safe positions.
        initial_gap = distances - separation + jacobian @ (predicted - feasible).ravel()
        step = relaxation / (diagonal + alpha)
        multipliers = extrapolated = np.zeros(len(diagonal))
        for iteration in range(self.iterations):
            residual = initial_gap + jacobian @ (response @ extrapolated) + alpha * extrapolated
            updated = np.maximum(0., extrapolated - step * residual)
            if np.max(np.abs(updated - multipliers)) < 1e-12:
                multipliers = updated
                break
            extrapolated = updated + iteration / (iteration + 3) * (updated - multipliers)
            multipliers = updated
        return predicted + (response @ multipliers).reshape(predicted.shape)

    def advance(self, positions, velocities, dt):
        predicted = positions + dt * velocities
        feasible = positions
        separation = 4 * self.clearance
        # Rebuild and relinearize near each blocking contact. Only accept
        # segments whose complete swept motion passes CCD.
        for _ in range(3):
            travel = np.linalg.norm(predicted - feasible, axis=1).max()
            reach = separation + 2 * travel
            self.candidates.build(self.mesh, feasible, reach / 2, self.broad_phase)
            self.contacts.build(self.candidates, self.mesh, feasible, reach)
            if self.contacts.empty():
                feasible = predicted
                break
            corrected = self._project_positions(feasible, predicted, dt, separation)
            candidate, fraction = self._advance_safely(feasible, corrected, corrected - feasible, reach)
            feasible = candidate
            if fraction == 1:
                break
        return feasible, (feasible - positions) / dt


class PositionContactShellCanopy(ShellCanopy):
    """Original shell forces with XPBD contact and swept step validation."""

    def __init__(self, scene, *, clearance=5e-5, compliance=0., **options):
        super().__init__(scene, **options)
        self.contact = PositionSelfContact(
            scene.rest_positions, self.edges, self.triangles, self.positions,
            self.inverse_masses, clearance, compliance=compliance,
        )

    def _advance(self, dt):
        positions, velocities = self.contact.advance(self.positions, self.velocities, dt)
        self.positions[:] = positions
        self.velocities[:] = velocities
