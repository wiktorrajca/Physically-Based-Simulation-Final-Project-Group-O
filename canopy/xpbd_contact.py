"""Sequential and coupled CPU self-contact for the Taichi XPBD cloth solver."""

import math
import numpy as np

from .deployment import SuspensionLines
from .position_contact import PositionSelfContact, SweptPositionSelfContact
from .shell_contact import SelfContact
import ipctk
from .xpbd import XPBDCanopy


class ContactXPBDCanopy(XPBDCanopy):
    """XPBD stretching/bending with velocity-based contact after each substep."""

    contact_type = SelfContact

    def __init__(self, scene, *, clearance=5e-5, **xpbd_options):
        super().__init__(scene, **xpbd_options)
        # Contact must validate the actual float32 geometry used by Taichi.
        initial = self.positions.astype(np.float32).astype(np.float64)
        # XPBD's self.edges field is reordered and may include bending springs.
        # Collision detection uses only the surface mesh's geometric edges.
        self.contact = self.contact_type(
            scene.rest_positions, scene.edges, self.triangles, initial,
            self.inverse_masses, clearance,
        )

    def _after_constraints(self, dt):
        # XPBD reconstructs velocities from the accepted endpoint and prev_ti
        # before its next prediction, including the final substep of the frame.
        start = self.prev_ti.to_numpy().astype(np.float64)
        predicted = self.pos_ti.to_numpy().astype(np.float64)
        if not np.isfinite(predicted).all():
            raise FloatingPointError("XPBD contact received non-finite predicted positions")
        # Include displacement from both external loads and cloth constraints.
        velocity = (predicted - start) / dt
        accepted, _ = self.contact.advance(start, velocity, dt)
        self._publish_positions(start, accepted)

    def _publish_positions(self, start, accepted):
        """Publish a rounded, swept-checked endpoint and return its step scale."""
        # Rounding can erase a narrow gap. Verify the complete straight path to
        # the actual float32 endpoint, rebuilding candidates for that path.
        scale = 1.
        for _ in range(12):
            published = accepted.astype(np.float32)
            endpoint = published.astype(np.float64)
            accepted, fraction = self.contact._advance_safely(
                start, endpoint, endpoint - start,
            )
            if fraction == 1:
                self.pos_ti.from_numpy(published)
                return endpoint, scale
            scale *= fraction
        self.pos_ti.from_numpy(start.astype(np.float32))
        return start, 0.


class SequentialPositionContactXPBDCanopy(ContactXPBDCanopy):
    """XPBD stretching/bending with XPBD position contact after each substep."""

    contact_type = PositionSelfContact


class PositionContactXPBDCanopy(SequentialPositionContactXPBDCanopy):
    """Alternate cloth and contact solves, retaining multipliers within a substep."""

    def __init__(self, scene, *, coupling_iterations=8, contact_iterations=2000,
                 contact_tolerance=1e-6, **options):
        if coupling_iterations < 1 or contact_iterations < 1:
            raise ValueError("Coupling and contact iterations must be positive")
        if not math.isfinite(contact_tolerance) or contact_tolerance <= 0:
            raise ValueError("Contact tolerance must be finite and positive")
        self.coupling_iterations = int(coupling_iterations)
        self.contact_iterations = int(contact_iterations)
        self.contact_tolerance = contact_tolerance
        self.contact_statistics = {
            "passes": 0, "limited_passes": 0, "unconverged_passes": 0,
            "accepted_fraction_sum": 0., "last_gap_error_m": 0.,
        }
        super().__init__(scene, **options)

    def _accept_correction(self, reference, corrected, contacts):
        if contacts:
            return self.contact._advance_safely(reference, corrected, corrected - reference)
        return corrected, 1.

    def _solve_constraints(self, inv_h2, iterations):
        dt = 1 / math.sqrt(inv_h2)
        reference = self.prev_ti.to_numpy().astype(np.float64)
        multipliers = {}
        fields = (self.edge_lambda, self.hinge_lambda)
        previous_material = [field.to_numpy() for field in fields]
        super()._solve_constraints(inv_h2, iterations)
        for iteration in range(self.coupling_iterations):
            predicted = self.pos_ti.to_numpy().astype(np.float64)
            if not np.isfinite(predicted).all():
                raise FloatingPointError("Non-finite XPBD cloth constraint prediction")
            corrected, updated, info = self.contact.project_coupled(
                reference, predicted, dt, multipliers,
                tolerance=self.contact_tolerance, max_iterations=self.contact_iterations,
            )
            accepted, scales = self._accept_correction(reference, corrected, info["contacts"])
            accepted, rounding_fraction = self._publish_positions(reference, accepted)
            scales *= rounding_fraction
            local = np.ndim(scales) != 0
            fraction = float(np.min(scales)) if local else scales

            # A constraint spans several vertices. Retain at most the fraction
            # applied to all its movable vertices when a patch was shortened.
            if fraction < 1:
                for index, (field, previous) in enumerate(zip(fields, previous_material)):
                    scale = scales[self.material_stencils[index]].min(axis=1) if local else fraction
                    current = field.to_numpy()
                    field.from_numpy(previous + scale * (current - previous))
            keys = multipliers.keys() | updated.keys()
            retained = {}
            for key in keys:
                previous = multipliers.get(key, 0.)
                scale = min(scales[v] for v in key if v >= 0) if local else fraction
                value = previous + scale * (updated.get(key, 0.) - previous)
                if value > 0.:
                    retained[key] = value
            multipliers = retained
            stats = self.contact_statistics
            stats["passes"] += 1
            stats["limited_passes"] += int(fraction < 1)
            stats["unconverged_passes"] += int(not info["converged"])
            stats["accepted_fraction_sum"] += fraction
            stats["last_gap_error_m"] = info["gap_error_m"]

            proposed_motion = np.linalg.norm(corrected - reference, axis=1).max()
            if not info["contacts"] or (fraction == 1 and info["converged"]
                                        and proposed_motion <= self.contact_tolerance):
                break
            reference = accepted
            if iteration + 1 < self.coupling_iterations:
                previous_material = [field.to_numpy() for field in fields]
                super()._solve_constraints(inv_h2, 1)

    def _after_constraints(self, dt):
        """Each coupled pass has already published a swept-checked endpoint."""
        pass

    def solver_settings(self):
        return {
            **super().solver_settings(), "self_contact": "coupled XPBD",
            "coupling_iterations": self.coupling_iterations,
            "contact_iterations": self.contact_iterations,
            "contact_tolerance_m": self.contact_tolerance,
        }


class SweptContactXPBDCanopy(PositionContactXPBDCanopy):
    """Coupled XPBD with candidate pairs selected from swept primitive boxes."""

    contact_type = SweptPositionSelfContact

    def solver_settings(self):
        return {**super().solver_settings(), "contact_search": "swept primitive boxes"}


class LocalContactXPBDCanopy(SweptContactXPBDCanopy):
    """Try a shorter displacement on blocking contact stencils before global clipping."""

    def __init__(self, scene, **options):
        super().__init__(scene, **options)
        self.material_stencils = self.edges.to_numpy(), self.hinges.to_numpy()
        self.contact_statistics.update(local_attempts=0, local_accepts=0,
                                       retained_motion_sum=0., global_motion_sum=0.)

    def _accept_correction(self, reference, corrected, contacts):
        fallback, fraction = super()._accept_correction(reference, corrected, contacts)
        if fraction == 1:
            return fallback, fraction

        step = corrected - reference
        contact = self.contact
        stats = self.contact_statistics
        stats["local_attempts"] += 1
        weights = self.masses * np.einsum("ij,ij->i", step, step)
        total = weights.sum()
        stats["global_motion_sum"] += fraction
        scales = np.ones(len(reference))
        # _advance_safely built these candidates for the whole original path.
        # Screen groups in native IPC, then identify the individual limiting
        # stencils inside each small group. FV and EE cover triangle surfaces.
        start_f = np.asfortranarray(reference)
        end_f = np.asfortranarray(corrected)
        for name in ("fv_candidates", "ee_candidates"):
            pairs = getattr(contact.candidates, name)
            if pairs:
                self._limit_pairs(name, pairs, start_f, end_f, scales)

        # CCD uses a smaller guard than the static endpoint clearance check.
        contact.contacts.build(contact.mesh, corrected, 2 * contact.guard_distance)
        for pair in contact.contacts:
            ids = [v for v in pair.vertex_ids(contact.edges, contact.faces) if v >= 0]
            scales[ids] = np.minimum(scales[ids], fraction)
        scales[self.inverse_masses == 0.] = 1.
        if np.any(scales < 1.) and total > 0:
            local_step = scales[:, None] * step
            candidate, verified = contact._advance_safely(reference, reference + local_step, local_step)
            scales *= verified
            # Measure progress along the proposed displacement in the mass norm.
            retained = float(weights @ scales / total)
            if retained > fraction + 1e-8:
                scales[self.inverse_masses == 0.] = 1.
                stats["local_accepts"] += 1
                stats["retained_motion_sum"] += retained
                return candidate, scales
        stats["retained_motion_sum"] += fraction
        return fallback, fraction

    def _limit_pairs(self, name, pairs, start, end, scales):
        contact = self.contact
        group = ipctk.Candidates()
        setattr(group, name, pairs)
        limit = group.compute_collision_free_stepsize(
            contact.mesh, start, end, min_distance=contact.guard_distance,
            narrow_phase_ccd=contact.ccd,
        )
        if limit >= 1.:
            return
        if len(pairs) <= 8:
            for pair in pairs:
                ids = pair.vertex_ids(contact.edges, contact.faces)
                hit, toi = pair.ccd(start[ids].ravel(), end[ids].ravel(),
                                    min_distance=contact.guard_distance, narrow_phase_ccd=contact.ccd)
                if hit:
                    scales[ids] = np.minimum(scales[ids], 0.9 * toi)
            return
        middle = len(pairs) // 2
        self._limit_pairs(name, pairs[:middle], start, end, scales)
        self._limit_pairs(name, pairs[middle:], start, end, scales)

    def solver_settings(self):
        return {**super().solver_settings(), "contact_limiting": "local patch with swept verification"}


class DeploymentCanopy(SuspensionLines, SweptContactXPBDCanopy):
    def _accept_correction(self, reference, corrected, contacts):
        corrected, limited = self._limit_lines(corrected)
        return super()._accept_correction(reference, corrected, contacts or limited)


class SinglePassDeploymentCanopy(DeploymentCanopy):
    """Run the swept contact solve once per XPBD substep."""

    def __init__(self, scene, **options):
        super().__init__(scene, coupling_iterations=1, **options)


class SingleStepDeploymentCanopy(SinglePassDeploymentCanopy):
    """Take one XPBD substep and one swept contact solve per public step."""

    def __init__(self, scene, **options):
        super().__init__(scene, substeps=1, **options)
