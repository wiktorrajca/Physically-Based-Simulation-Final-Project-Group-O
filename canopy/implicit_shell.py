"""Linearly implicit integration of the lecture shell with the existing contact laws."""
import math
from copy import copy
from dataclasses import replace

import ipctk
import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.sparse import csr_matrix, diags, vstack
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import spsolve

from .contact_sweeps import ContactForceCache, predict_active_contacts
from .deployment import SuspensionLines
from .mesh import edge_counts
from .position_contact import SweptPositionSelfContact, _solve_contact_dual
from .shell import ShellCanopy, _hinge_geometry
from .shell_contact import SelfContact


class _ImplicitShellStep:
    """Use the Gauss–Newton tangent of the three shell energies at the current pose."""

    def _elastic_linearization(self):
        """Weighted residual and derivative for length, area, and hinge angle."""
        x = self.positions
        i, j = self.edges.T
        edge = x[j] - x[i]
        lengths = np.linalg.norm(edge, axis=1)
        if np.any(lengths == 0):
            raise FloatingPointError("Collapsed shell edge")
        direction = edge / lengths[:, None]
        a, b, c = x[self.triangles].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        twice_area = np.linalg.norm(normal, axis=1)
        if np.any(twice_area == 0):
            raise FloatingPointError("Collapsed shell triangle")
        normal /= twice_area[:, None]
        db = 0.5 * np.cross(c - a, normal)
        dc = 0.5 * np.cross(normal, b - a)

        angle, length, tangent, arm_c, arm_d, n_c, n_d, area_c, area_d = _hinge_geometry(x[self.hinges])
        gc = -(length / area_c)[:, None] * n_c
        gd = -(length / area_d)[:, None] * n_d
        gb = -(np.sum(arm_c * tangent, axis=1) / length)[:, None] * gc
        gb -= (np.sum(arm_d * tangent, axis=1) / length)[:, None] * gd

        def rows(vertices, gradients, weights):
            values = np.stack(gradients, axis=1) * np.sqrt(weights)
            columns = 3 * vertices[:, :, None] + np.arange(3)
            offsets = np.arange(len(vertices) + 1) * (3 * vertices.shape[1])
            return csr_matrix((values.ravel(), columns.ravel(), offsets),
                              shape=(len(vertices), x.size))

        jacobian = vstack([
            rows(self.edges, [-direction, direction], 2 * self.k_length),
            rows(self.triangles, [-db-dc, db, dc], (2 * self.k_area / self.rest_areas)[:, None, None]),
            rows(self.hinges, [-gb-gc-gd, gb, gc, gd], (2 * self.k_bend * self.hinge_weights)[:, None, None]),
        ], format="csr")
        error = angle - self.rest_angles
        residual = np.concatenate((
            np.sqrt(2 * self.k_length) * (lengths - self.rest_lengths),
            np.sqrt(2 * self.k_area / self.rest_areas) * (0.5 * twice_area - self.rest_areas),
            np.sqrt(2 * self.k_bend * self.hinge_weights) * np.arctan2(np.sin(error), np.cos(error)),
        ))
        return jacobian, residual

    def _solve_elastic_system(self, system, rhs):
        # The mass term makes this system positive definite. For a sheet a
        # bandwidth-reducing permutation often makes banded Cholesky cheaper
        # than general sparse LU.
        if not len(rhs):
            return rhs.copy()
        if not hasattr(self, "_elastic_order"):
            self._elastic_order = reverse_cuthill_mckee(system, symmetric_mode=True)
        order = self._elastic_order
        # When consecutive poses are close, the last factor is a useful
        # preconditioner. Always verify the residual against the current matrix.
        factor = getattr(self, "_elastic_factor", None)
        if factor is not None:
            solution = np.zeros_like(rhs)
            residual = rhs
            norm = np.linalg.norm(rhs)
            target_error = 1e-11 * norm
            for _ in range(4):
                solution[order] += cho_solve_banded((factor, True), residual[order], check_finite=False)
                residual = rhs - system @ solution
                error = np.linalg.norm(residual)
                if error <= target_error:
                    return solution
                if error > 0.02 * norm:
                    break
                norm = error
        lower = system[order][:, order].tocoo()
        keep = lower.row >= lower.col
        offsets = lower.row[keep] - lower.col[keep]
        width = int(offsets.max(initial=0)) + 1
        # Wide bands require quadratic factorization work per column. Bound
        # both that work and the temporary storage on less strip-like meshes.
        if width > 384 or width * len(rhs) > 4_000_000:
            self._elastic_factor = None
            return spsolve(system, rhs)
        band = np.zeros((width, len(rhs)), order="F")
        band[offsets, lower.col[keep]] = lower.data[keep]
        solution = np.empty_like(rhs)
        try:
            self._elastic_factor = cholesky_banded(band, lower=True, overwrite_ab=True, check_finite=False)
            solution[order] = cho_solve_banded((self._elastic_factor, True), rhs[order], check_finite=False)
        except np.linalg.LinAlgError:
            self._elastic_factor = None
            return spsolve(system, rhs)
        return solution

    last_sweep_fraction = 1.0
    last_vertex_motion = 0.0

    def _checked_contact_move(self, start, proposed, step):
        accepted, fraction = self.contact._advance_safely(start, proposed, step)
        self.last_sweep_fraction = min(self.last_sweep_fraction, fraction)
        return accepted, fraction

    def _explicit_loads(self, time):
        return self.external_forces(time=time)

    def _step(self, dt):
        count = math.ceil(dt / self.max_substep)
        h = dt / count
        free = np.repeat(self.inverse_masses > 0, 3)
        mass = np.repeat(self.masses, 3)[free]
        for index in range(count):
            jac, residual = self._elastic_linearization()
            # E = 0.5 * ||residual||^2. Reuse its derivative for both the
            # elastic force and the stiffness matrix at exactly this pose.
            if not free.all():
                jac = jac[:, free]
            loads = self._explicit_loads(self.time + index*h)
            free_force = loads.ravel()[free] - jac.T @ residual
            # Linearized backward Euler, with a positive semidefinite elastic tangent.
            system = diags(mass) + h*h * (jac.T @ jac)
            rhs = mass * self.velocities.ravel()[free] + h * free_force
            self.velocities.ravel()[free] = math.exp(-self.scene.material.damping*h) * self._solve_elastic_system(system, rhs)
            start = self.positions.copy()
            self.last_sweep_fraction = 1.0
            self._advance(h)
            self.enforce_pins()
            # Validate the actual published segment with a fresh full-mesh
            # broad phase. Truncation and tether projection can change its path.
            for _ in range(12):
                fraction = ipctk.compute_collision_free_stepsize(
                    self.contact.mesh, start, self.positions,
                    min_distance=self.contact.guard_distance, narrow_phase_ccd=self.contact.ccd)
                if fraction == 1:
                    break
                self.last_sweep_fraction *= 0.9 * fraction
                self.positions[:] = start + (0.9 * fraction) * (self.positions - start)
                self.velocities[:] = (self.positions - start) / h
            else:
                self.positions[:] = start
                self.velocities.fill(0.)
                self.last_sweep_fraction = 0.0
            self.last_vertex_motion = float(np.linalg.norm(self.positions - start, axis=1).max())


class _VelocityContact(SelfContact):
    """Resolve incoming normal velocity with nonnegative contact impulses."""

    def advance(self, positions, velocities, dt):
        predicted = positions + dt * velocities
        target = 4 * self.clearance
        reach = target + 2 * np.linalg.norm(predicted - positions, axis=1).max()
        self.candidates.build(self.mesh, positions, predicted, target / 2, self.broad_phase)
        self.contacts.build(self.candidates, self.mesh, positions, reach)
        system = self._contact_system(positions, include_vertices=True)
        if system is not None:
            gaps, gradient, response, _, diagonal, _ = system
            # Relative normal speed must leave at least the target gap after dt.
            free_speed = gradient @ velocities.ravel() + (gaps - target) / dt
            tolerance = 1e-6 / dt
            active = free_speed < tolerance
            for _ in range(8):
                if not active.any():
                    break
                rows = np.flatnonzero(active)
                zeros = np.zeros(len(rows))
                impulses, _ = _solve_contact_dual(
                    gradient[rows], response[:, rows], diagonal[rows], 0.,
                    free_speed[rows], zeros, zeros, tolerance, 2000)
                correction = response[:, rows] @ impulses
                predicted = positions + dt * (velocities + correction.reshape(velocities.shape))
                missing = ~active & ((free_speed + gradient @ correction) < -tolerance)
                if not missing.any():
                    break
                active |= missing
        accepted, self.last_fraction = self._advance_safely(positions, predicted, predicted - positions)
        return accepted, (accepted - positions) / dt


class ImplicitVelocityShell(_ImplicitShellStep, ShellCanopy):
    """Lecture shell with velocity-level self-contact."""

    def __init__(self, scene, *, clearance=5e-5, **options):
        super().__init__(scene, **options)
        self.contact = _VelocityContact(scene.rest_positions, self.edges, self.triangles,
                                        self.positions, self.inverse_masses, clearance)

    def _advance(self, dt):
        positions, velocities = self.contact.advance(self.positions, self.velocities, dt)
        self.last_sweep_fraction = self.contact.last_fraction
        self.positions[:] = positions
        self.velocities[:] = velocities


class ImplicitPositionShell(_ImplicitShellStep, ShellCanopy):
    """Lecture shell with swept XPBD position constraints on the predicted step."""

    def __init__(self, scene, *, clearance=5e-5, compliance=0., **options):
        super().__init__(scene, **options)
        self.contact_force_cache = ContactForceCache.for_native_solver()
        self.contact = SweptPositionSelfContact(scene.rest_positions, self.edges, self.triangles,
                                                self.positions, self.inverse_masses, clearance,
                                                compliance=compliance)

    def _advance(self, dt):
        start = self.positions
        predicted = start + dt * self.velocities
        corrected, _, info = self.contact.project_coupled(
            start, predicted, dt, {}, active_guess=predict_active_contacts,
            force_cache=self.contact_force_cache)
        if info["contacts"]:
            accepted, _ = self._checked_contact_move(start, corrected, corrected - start)
        else:
            # No movable pair in reach of the prediction. The final full-mesh
            # check still verifies the published path after any line correction.
            accepted = corrected
        self.velocities[:] = (accepted - start) / dt
        self.positions[:] = accepted


class _SuspendedShell(SuspensionLines):
    def _advance(self, dt):
        # Limit the free prediction first, then check whether contact moved
        # an attachment beyond the end of its line.
        start = self.positions.copy()
        predicted, changed = self._limit_lines(start + dt * self.velocities)
        if changed:
            self.velocities[:] = (predicted - start) / dt
        super()._advance(dt)
        limited, changed = self._limit_lines(self.positions)
        if changed:
            # The anchor spheres are convex, so every CCD-truncated point
            # from the feasible start toward this endpoint satisfies the lines.
            line_step = limited - start
            accepted, fraction = self._checked_contact_move(start, limited, line_step)
            if fraction < 0.01:
                accepted = self._retry_taut_contact(start, limited, accepted, dt)
            self.positions[:] = accepted
            self.velocities[:] = (accepted - start) / dt

    def _retry_taut_contact(self, start, limited, accepted, dt):
        return accepted


class DeploymentVelocityShell(_SuspendedShell, ImplicitVelocityShell):
    """Four suspension lines and velocity-level contact."""


class DeploymentPositionShell(_SuspendedShell, ImplicitPositionShell):
    """Four suspension lines and XPBD position-level contact."""

    def _retry_taut_contact(self, start, limited, accepted, dt):
        # Keep the four proposed, line-feasible skirt points in place during
        # the retry. The other side of a blocking fold must supply the contact
        # correction, so tightening the line cannot undo the separation again.
        contact = copy(self.contact)
        contact.inverse_masses = self.inverse_masses.copy()
        contact.inverse_masses[self.attachments] = 0.
        corrected, _, info = contact.project_coupled(
            start, limited, dt, {}, active_guess=predict_active_contacts)
        candidate, scale = contact._advance_safely(start, corrected, corrected - start)
        desired = self.masses[:, None] * (limited - start)
        # A converged, fully accepted projection can separate near-touching
        # folds by moving sideways or against the free prediction. When the
        # first path is fully blocked, that separating motion is still useful.
        unblocks = scale == 1. and info["converged"] and np.array_equal(accepted, start)
        if unblocks or np.sum(desired * (candidate - accepted)) > 0:
            self.last_sweep_fraction = scale
            return candidate
        return accepted


class InflatingDeploymentShell(DeploymentPositionShell):
    """Suspended shell with a uniform excess pressure from the updraft."""

    def __init__(self, scene, *, k_length=300., **options):
        super().__init__(scene, k_length=k_length, **options)
        rest = scene.rest_positions[self.triangles]
        area_vectors = np.cross(rest[:, 1] - rest[:, 0], rest[:, 2] - rest[:, 0])
        # Choose the outward side once from the dome in its upright rest pose.
        # Keep that material side even when individual triangles fold over.
        self._outward_sign = np.sign(area_vectors[:, 1].sum())
        if not self._outward_sign:
            raise ValueError("Inflation requires an oriented canopy with an open underside")

    def external_forces(self, positions=None, velocities=None, time=None):
        positions = self.positions if positions is None else positions
        time = self.time if time is None else time
        velocities = self.velocities if velocities is None else velocities
        # Prescribed pressure difference, ramped over 0.2 s after release.
        up = max(0., self.scene.wind.up)
        pressure = 0.5 * self.scene.material.air_density * up**2 * min(time / 0.2, 1.)
        return self.scene.external_forces(positions, velocities, time,
                                          pressure_difference=self._outward_sign * pressure)


class DistributedSuspensionShell(InflatingDeploymentShell):
    """Subdivide each original skirt arc into four line-supported spans."""

    def __init__(self, scene, **options):
        super().__init__(scene, **options)
        edges, counts = edge_counts(scene.triangles)
        neighbors = {}
        for a, b in edges[counts == 1]:
            neighbors.setdefault(a, []).append(b)
            neighbors.setdefault(b, []).append(a)
        start = scene.pinned_indices[0]
        loop = [start]
        previous, current = None, start
        while True:
            adjacent = neighbors.get(current, [])
            if len(adjacent) != 2:
                raise ValueError("Suspension attachments require a simple skirt boundary")
            following = adjacent[1] if adjacent[0] == previous else adjacent[0]
            if following == start:
                break
            loop.append(following)
            previous, current = current, following

        rim = np.asarray(loop)
        original = np.flatnonzero(np.isin(rim, scene.pinned_indices))
        if len(original) != 4:
            raise ValueError("All four original attachments must lie on the same skirt")
        ids = []
        for first, last in zip(original, np.r_[original[1:], original[0] + len(rim)]):
            arc = rim[np.arange(first, last + 1) % len(rim)]
            lengths = np.linalg.norm(np.diff(scene.rest_positions[arc], axis=0), axis=1)
            distance = np.r_[0., np.cumsum(lengths)]
            targets = distance[-1] * np.arange(4) / 4
            ids.extend(arc[np.abs(distance[:, None] - targets).argmin(axis=0)])
        self.attachments = np.unique(ids)
        if len(self.attachments) != 16:
            raise ValueError("The skirt needs enough distinct vertices for 16 lines")
        # Retain the four-line reference placement, anchor, and original line lengths.
        shift = (scene.initial_positions - scene.rest_positions)[scene.pinned_indices].mean(axis=0)
        skirt = scene.initial_positions[self.attachments]
        rest_skirt = scene.rest_positions[self.attachments] + shift
        self.line_lengths = np.maximum(np.linalg.norm(rest_skirt-self.suspension_anchor, axis=1),
                                       np.linalg.norm(skirt-self.suspension_anchor, axis=1))
        self.scene = replace(scene, pinned_indices=self.attachments, pin_positions=skirt)


class ReinforcedCrownShell(DistributedSuspensionShell):
    """A shape-matching crown panel that engages as the skirt spreads."""

    def __init__(self, scene, **options):
        super().__init__(scene, **options)
        rest = scene.rest_positions
        height = np.ptp(rest[:, 1])
        if height <= 0:
            raise ValueError("Crown reinforcement requires a domed rest mesh")
        relative_height = (rest[:, 1] - rest[:, 1].min()) / height
        taper = np.clip((relative_height - 0.50) / 0.27, 0., 1.)
        self._crown = taper > 0
        weight = (taper**2 * (3 - 2*taper))[self._crown]
        self._panel_mass = self.masses[self._crown] * weight
        panel = rest[self._crown]
        self._rest_panel = panel - np.average(panel, axis=0, weights=self._panel_mass)
        skirt = rest[self.attachments]
        self._rest_spread = np.linalg.norm(skirt - skirt.mean(axis=0))
        self._vent_region = relative_height >= .98
        self._rest_rise = np.linalg.norm(rest[self._vent_region].mean(axis=0) - skirt.mean(axis=0))
        if self._rest_rise <= 0.:
            raise ValueError("Crown reinforcement requires separated skirt and vent regions")

    def _explicit_loads(self, time):
        loads = super()._explicit_loads(time)
        skirt = self.positions[self.attachments]
        spread = np.linalg.norm(skirt - skirt.mean(axis=0)) / self._rest_spread
        # The mouth can spread while the upper panel is still tucked inside.
        # Wait for both the mouth and the skirt-to-vent span to develop.
        vent = self.positions[self._vent_region].mean(axis=0)
        rise = np.linalg.norm(vent - skirt.mean(axis=0)) / self._rest_rise
        engage = np.clip(min((spread - .60) / .20, (rise - .85) / .25), 0., 1.)
        if engage == 0.:
            return loads
        # Fit only a proper rotation and translation. This force cannot pin
        # the crown in space or prefer a particular direction of flight.
        panel = self.positions[self._crown]
        centered = panel - np.average(panel, axis=0, weights=self._panel_mass)
        covariance = (self._rest_panel * self._panel_mass[:, None]).T @ centered
        left, _, right = np.linalg.svd(covariance)
        if np.linalg.det(left @ right) < 0:
            left[:, -1] *= -1.
        error = self._rest_panel @ (left @ right) - centered
        error -= np.average(error, axis=0, weights=self._panel_mass)
        gain = 2e6 * engage**2 * (3 - 2*engage)  # acceleration per metre, s^-2
        loads[self._crown] += (gain * self._panel_mass[:, None]) * error
        return loads
