"""Frictionless cloth self-contact for the discrete shell solver."""

import math

import numpy as np

try:
    import ipctk
except ModuleNotFoundError as exc:
    if exc.name != "ipctk":
        raise
    raise ModuleNotFoundError(
        "ContactShellCanopy requires IPC Toolkit. Install requirements-contact.txt."
    ) from exc

from scipy.sparse import csr_matrix

from .shell import ShellCanopy


class SelfContact:
    """Project contact velocities, then limit the step with swept CCD.

    The projection is a local linear approximation to the distance constraints.
    CCD checks the resulting linear motion against the actual moving primitives.
    """

    def __init__(self, rest, edges, faces, positions, inverse_masses, clearance=5e-5):
        if not math.isfinite(clearance) or clearance <= 0:
            raise ValueError("Self-contact clearance must be finite and positive")
        self.edges = np.asfortranarray(edges, dtype=np.int32)
        self.faces = np.asfortranarray(faces, dtype=np.int32)
        self.mesh = ipctk.CollisionMesh(rest, self.edges, self.faces)
        self.contacts = ipctk.NormalCollisions()
        self.candidates = ipctk.Candidates()
        self.broad_phase = ipctk.LBVH()
        self.clearance = clearance
        self.inverse_masses = inverse_masses
        self.ccd = ipctk.TightInclusionCCD(tolerance=1e-8, max_iterations=1000)
        self.guard_distance = clearance / 20
        if self.has_intersections(positions):
            raise ValueError("Self-contact requires a starting pose without intersections")
        self.contacts.build(self.mesh, positions, clearance)
        if self.contacts.compute_minimum_distance(self.mesh, positions) <= clearance**2:
            raise ValueError("Starting pose is closer than the self-contact clearance")

    def has_intersections(self, positions):
        return ipctk.has_intersections(self.mesh, positions)

    def _contact_system(self, positions):
        """Assemble signed gap gradients and the corresponding mass response."""
        vertices = np.empty((len(self.contacts), 4), dtype=np.intp)
        jacobian = np.zeros((len(self.contacts), 4, 3))
        gaps = np.empty(len(self.contacts))
        for row, contact in enumerate(self.contacts):
            ids = contact.vertex_ids(self.edges, self.faces)
            dof = contact.dof(positions, self.edges, self.faces)
            distance = math.sqrt(contact.compute_distance(dof))
            if distance == 0:
                raise FloatingPointError("Cannot resolve self-contact at zero separation")
            # IPC returns squared distance and its gradient.
            gradient = contact.compute_distance_gradient(dof).reshape(-1, 3) / (2 * distance)
            # Pad to four vertices for one vectorized solve over all contact types.
            vertices[row] = [max(vertex, 0) for vertex in ids]
            jacobian[row, :len(gradient)] = gradient
            gaps[row] = distance
        weighted = jacobian * self.inverse_masses[vertices, None]
        diagonal = np.sum(jacobian * weighted, axis=(1, 2))
        movable = diagonal > 0
        if not movable.any():
            return None
        vertices, jacobian, gaps, weighted, diagonal = (
            array[movable] for array in (vertices, jacobian, gaps, weighted, diagonal)
        )

        # Bound the effect of constraints sharing vertices for the projected solve.
        touched = np.any(weighted != 0, axis=2)
        degree = np.bincount(vertices[touched], minlength=len(positions))
        relaxation = 1 / np.max(np.where(touched, degree[vertices], 1), axis=1)
        columns = (3 * vertices[:, :, None] + np.arange(3)).reshape(-1)
        starts = np.arange(len(vertices) + 1) * 12
        shape = (len(vertices), positions.size)
        gradient = csr_matrix((jacobian.ravel(), columns, starts), shape=shape)
        gradient.eliminate_zeros()
        response = csr_matrix((weighted.ravel(), columns, starts), shape=shape).T
        response.eliminate_zeros()
        return gaps, gradient, response, relaxation, diagonal

    def _project_velocities(self, positions, velocities, dt, target):
        system = self._contact_system(positions)
        if system is None:
            return velocities
        gaps, gradient, response, relaxation, diagonal = system
        min_speed = (target - gaps) / dt
        initial = velocities.ravel()
        rhs = min_speed - gradient @ initial
        step_scale = relaxation / diagonal
        impulses = extrapolated = np.zeros_like(diagonal)
        for iteration in range(40):
            residual = rhs - gradient @ (response @ extrapolated)
            updated = np.maximum(0., extrapolated + step_scale * residual)
            if np.max(np.abs(updated - impulses)) < 1e-10:
                impulses = updated
                break
            extrapolated = updated + iteration / (iteration + 3) * (updated - impulses)
            impulses = updated
        return (initial + response @ impulses).reshape(velocities.shape)

    def advance(self, positions, velocities, dt):
        """Return positions and velocities after an intersection-limited move."""
        target = 4 * self.clearance
        travel = dt * np.linalg.norm(velocities, axis=1).max()
        reach = target + 2 * travel
        self.candidates.build(self.mesh, positions, reach / 2, self.broad_phase)
        self.contacts.build(self.candidates, self.mesh, positions, reach)
        if self.contacts.empty():
            # With linear vertex motion, the gap between two primitives can
            # shrink by at most twice the longest vertex displacement. Every
            # eligible pair starts outside reach, leaving at least target.
            return positions + dt * velocities, velocities

        projected = self._project_velocities(positions, velocities, dt, target)
        step = dt * projected
        accepted, fraction = self._advance_safely(positions, positions + step, step, reach)
        return accepted, fraction * projected

    def _advance_safely(self, positions, proposed, step, reach):
        """Check the swept segment and return its accepted endpoint and fraction."""
        gap_limit = 2 * self.guard_distance
        # Reuse the start-of-step broad phase if it covers both projected
        # trajectories plus the guard gap. Otherwise rebuild swept candidates.
        if 2 * np.linalg.norm(step, axis=1).max() + gap_limit >= reach:
            self.candidates.build(self.mesh, positions, proposed, gap_limit / 2, self.broad_phase)
        fraction = self.candidates.compute_collision_free_stepsize(
            self.mesh, positions, proposed, min_distance=self.guard_distance,
            narrow_phase_ccd=self.ccd,
        )
        if fraction < 1:
            # Leave a little room for roundoff at the reported time of impact.
            fraction *= 0.9
        # A static check also catches cases near the CCD tolerance.
        for _ in range(12):
            candidate = positions + fraction * step
            self.contacts.build(self.candidates, self.mesh, candidate, gap_limit)
            if self.contacts.empty() and not self.has_intersections(candidate):
                return candidate, fraction
            fraction *= 0.5
        return positions, 0.


class ContactShellCanopy(ShellCanopy):
    """The baseline shell energies with an additional self-contact solve."""

    def __init__(self, scene, *, clearance=5e-5, **shell_options):
        super().__init__(scene, **shell_options)
        self.contact = SelfContact(scene.rest_positions, self.edges, self.triangles,
                                   self.positions, self.inverse_masses, clearance)

    def _advance(self, dt):
        positions, velocities = self.contact.advance(self.positions, self.velocities, dt)
        self.positions[:] = positions
        self.velocities[:] = velocities
