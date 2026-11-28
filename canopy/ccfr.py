"""CPU prototype of the geometric core of Convex Collision-Free Regions.

Reference: Kikuchi and Kanai, arXiv:2607.26901, Algorithms 2--4.
The local Euclidean projection uses a feasible active-set solver in 3D instead
of the paper's Plesnik ERO implementation. Optional pairwise XPBD repulsion is
used in place of the paper's visibility-weighted response. Friction is omitted.
"""

import math
from time import perf_counter

import numpy as np

from .shell_contact import SelfContact, ipctk
from .xpbd import XPBDCanopy


def project_halfspaces(target, normals, distances, *, max_iterations=128, tolerance=1e-12):
    """Project onto N @ displacement + distances >= 0, with feasible origin.

    A working set contains at most three independent planes. Start at the
    feasible origin, move toward the target in the working set's tangent space,
    and add blocking planes. Negative multipliers release unnecessary planes.
    Failure returns zero displacement and a false convergence flag.
    """
    if len(normals) == 0 or np.min(normals @ target + distances) >= -tolerance:
        return target.copy(), True
    current = np.zeros(3)
    active = []
    for _ in range(max_iterations):
        direction = target - current
        if active:
            working = normals[active]
            gram = working @ working.T
            tangent, _, _, _ = np.linalg.lstsq(gram, working @ direction, rcond=1e-12)
            direction -= working.T @ tangent
        if np.linalg.norm(direction) <= tolerance:
            if not active:
                return current, True
            multipliers, _, _, _ = np.linalg.lstsq(
                gram, working @ (current - target), rcond=1e-12,
            )
            if multipliers.min() >= -tolerance:
                if np.min(normals @ current + distances) >= -tolerance:
                    return current, True
                return np.zeros(3), False
            del active[int(np.argmin(multipliers))]
            continue
        change = normals @ direction
        slack = np.maximum(0., normals @ current + distances)
        approaching = change < -tolerance
        if active:
            approaching[active] = False
        steps = np.full(len(normals), np.inf)
        steps[approaching] = slack[approaching] / -change[approaching]
        blocker = int(np.argmin(steps))
        fraction = min(1., float(steps[blocker]))
        current += fraction * direction
        if fraction < 1.:
            if len(active) == 3:
                return np.zeros(3), False
            trial = normals[active + [blocker]]
            if np.linalg.matrix_rank(trial, tol=1e-12) < len(trial):
                return np.zeros(3), False
            active.append(blocker)
    return np.zeros(3), False


class CCFRContact(SelfContact):
    """Construct mass-shared local regions and project vertices independently."""

    def __init__(self, *args, search_radius=0.005, numerical_margin=1e-6,
                 projection_iterations=128, repulsion_range=0.,
                 repulsion_compliance=1e-3, audit=True, **options):
        if not math.isfinite(search_radius) or search_radius <= 0:
            raise ValueError("CCFR search radius must be finite and positive")
        if (not math.isfinite(numerical_margin) or numerical_margin <= 0
                or numerical_margin >= search_radius):
            raise ValueError("CCFR numerical margin must be positive and smaller than its radius")
        if projection_iterations < 1:
            raise ValueError("CCFR projection iterations must be positive")
        if not math.isfinite(repulsion_range) or not 0 <= repulsion_range < 2 * search_radius:
            raise ValueError("Repulsion range must lie within the CCFR search neighborhood")
        if not math.isfinite(repulsion_compliance) or repulsion_compliance <= 0:
            raise ValueError("Repulsion compliance must be finite and positive")
        super().__init__(*args, **options)
        self.search_radius = search_radius
        self.numerical_margin = numerical_margin
        self.projection_iterations = int(projection_iterations)
        self.repulsion_range = repulsion_range
        self.repulsion_compliance = repulsion_compliance
        self.response_multipliers = {}
        self.audit = audit
        self.audit_ccd = ipctk.AdditiveCCD()
        self.audit_candidates = ipctk.Candidates()
        self.statistics = {
            "passes": 0, "pairs": 0, "planes": 0, "projected_vertices": 0,
            "halted_vertices": 0, "rounding_backoffs": 0, "audited_segments": 0,
            "separating_plane_audits": 0,
            "repulsion_contacts": 0, "response_seconds": 0.,
            "build_seconds": 0., "projection_seconds": 0., "audit_seconds": 0.,
        }

    def _regions(self, reference):
        radius = self.search_radius
        self.candidates.build(self.mesh, reference, radius + self.clearance / 2, self.broad_phase)
        vertex_batches, normal_batches, distance_batches = [], [], []
        pairs = 0
        for candidates, split in ((self.candidates.fv_candidates, 1),
                                  (self.candidates.ee_candidates, 2)):
            if not candidates:
                continue
            ids = np.empty((len(candidates), 4), dtype=np.intp)
            vectors = np.empty((len(candidates), 3))
            coefficients = np.empty((len(candidates), 4))
            for row, candidate in enumerate(candidates):
                ids[row] = candidate.vertex_ids(self.edges, self.faces)
                points = candidate.dof(reference, self.edges, self.faces)
                vectors[row], coefficients[row] = candidate.compute_distance_vector_with_coefficients(points)
            lengths = np.linalg.norm(vectors, axis=1)
            near = lengths - self.clearance < 2 * radius
            ids, vectors, coefficients, lengths = (
                array[near] for array in (ids, vectors, coefficients, lengths)
            )
            if not len(ids):
                continue
            gap = lengths - self.clearance
            if np.any(lengths == 0) or np.any(gap < -1e-10):
                raise FloatingPointError("CCFR reference violates its contact offset")
            gap = np.maximum(0., gap)
            normals = vectors / lengths[:, None]
            inverse = self.inverse_masses[ids]
            first_weight = np.sum(np.abs(coefficients[:, :split]) * inverse[:, :split], axis=1)
            second_weight = np.sum(np.abs(coefficients[:, split:]) * inverse[:, split:], axis=1)
            total = first_weight + second_weight
            share = np.divide(first_weight, total, out=np.full(len(ids), 0.5), where=total > 0)
            points = reference[ids]
            projections = np.einsum("ijk,ik->ij", points - points[:, :1], normals)
            first_support = projections[:, :split].min(axis=1)
            second_support = projections[:, split:].max(axis=1)
            # Each primitive stays on its side of a common supporting plane.
            # All endpoints participate, including zero-barycentric endpoints.
            # Endpoints behind a closest point retain their extra geometric slack.
            limits = np.empty_like(projections)
            limits[:, :split] = (share * gap)[:, None] + np.maximum(
                0., projections[:, :split] - first_support[:, None],
            )
            limits[:, split:] = ((1 - share) * gap)[:, None] + np.maximum(
                0., second_support[:, None] - projections[:, split:],
            )
            directions = np.repeat(normals[:, None, :], 4, axis=1)
            directions[:, split:] *= -1
            free = inverse.ravel() > 0
            vertex_batches.append(ids.ravel()[free])
            normal_batches.append(directions.reshape(-1, 3)[free])
            distance_batches.append(limits.ravel()[free])
            pairs += len(ids)
        if not vertex_batches:
            return [(np.empty((0, 3)), np.empty(0)) for _ in reference], pairs
        vertices = np.concatenate(vertex_batches)
        order = np.argsort(vertices, kind="stable")
        normals = np.concatenate(normal_batches)[order]
        distances = np.concatenate(distance_batches)[order]
        counts = np.bincount(vertices, minlength=len(reference))
        starts = np.r_[0, np.cumsum(counts)]
        return [(normals[a:b], distances[a:b]) for a, b in zip(starts[:-1], starts[1:])], pairs

    def begin_substep(self):
        self.response_multipliers.clear()

    def _repel(self, reference, predicted, dt):
        """A local XPBD sweep over unique closest-feature normal contacts."""
        target = self.clearance + self.repulsion_range
        self.contacts.build(self.candidates, self.mesh, reference, target)
        alpha = self.repulsion_compliance / dt**2
        result = predicted.copy()
        retained = {}
        for contact in self.contacts:
            identifiers = contact.vertex_ids(self.edges, self.faces)
            points = contact.dof(reference, self.edges, self.faces)
            distance = math.sqrt(contact.compute_distance(points))
            if distance == 0:
                raise FloatingPointError("Repulsion requires separated primitives")
            gradient = contact.compute_distance_gradient(points).reshape(-1, 3) / (2 * distance)
            ids = np.asarray(identifiers[:len(gradient)])
            inverse = self.inverse_masses[ids]
            response = float(np.sum(inverse[:, None] * gradient**2))
            if response == 0:
                continue
            key = tuple(identifiers)
            previous = self.response_multipliers.get(key, 0.)
            gap = distance - target + np.sum(gradient * (result[ids] - reference[ids]))
            updated = max(0., previous - (gap + alpha * previous) / (response + alpha))
            result[ids] += inverse[:, None] * gradient * (updated - previous)
            if updated > 0:
                retained[key] = updated
                self.statistics["repulsion_contacts"] += 1
        self.response_multipliers = retained
        return result

    def _separated_swept_primitives(self, reference, endpoint):
        """Certify disjoint swept convex hulls when conservative CCD cuts early.

        Rebuild candidates for the actual published segment independently of
        the region search. A plane must strictly separate every endpoint of
        both moving primitives, which separates their full linear sweeps.
        """
        self.audit_candidates.build(
            self.mesh, reference, endpoint, self.guard_distance / 2, self.broad_phase,
        )
        for candidates, split in ((self.audit_candidates.fv_candidates, 1),
                                  (self.audit_candidates.ee_candidates, 2)):
            for candidate in candidates:
                ids = candidate.vertex_ids(self.edges, self.faces)
                vector = candidate.compute_distance_vector(candidate.dof(reference, self.edges, self.faces))
                length = np.linalg.norm(vector)
                if length == 0:
                    return False
                normal = vector / length
                origin = reference[ids[0]]
                initial = (reference[ids] - origin) @ normal
                final = (endpoint[ids] - origin) @ normal
                low = min(initial[:split].min(), final[:split].min())
                high = max(initial[split:].max(), final[split:].max())
                if low - high <= self.guard_distance:
                    return False
        return True

    def _round_within_region(self, reference, displacement, normals, distances, dtype):
        """Find a representable feasible endpoint without halving all tangential motion."""
        def feasible(point):
            delta = point - reference
            return (np.linalg.norm(delta) <= self.search_radius
                    and (len(normals) == 0 or np.min(normals @ delta + distances) >= -1e-12))

        endpoint = (reference + displacement).astype(dtype).astype(np.float64)
        if feasible(endpoint):
            return endpoint, 1., 0
        # Origin feasibility is guaranteed. Search the reference-to-target
        # segment for a closer representable endpoint instead of accepting a
        # coarse half-step after a sub-micrometre rounding error.
        low, high = 0., 1.
        endpoint = reference.copy()
        for _ in range(16):
            fraction = (low + high) / 2
            candidate = (reference + fraction * displacement).astype(dtype).astype(np.float64)
            if feasible(candidate):
                low, endpoint = fraction, candidate
            else:
                high = fraction
        return endpoint, low, 16

    def project(self, reference, predicted, *, output_dtype=np.float64, dt=None):
        """Project a complete pass and optionally audit the actual output path."""
        reference = np.asarray(reference, dtype=np.float64)
        predicted = np.asarray(predicted, dtype=np.float64)
        if (reference.shape != (len(self.inverse_masses), 3)
                or predicted.shape != reference.shape or not np.isfinite(predicted).all()
                or not np.isfinite(reference).all()):
            raise ValueError("CCFR positions must be finite matching arrays")
        if not np.array_equal(reference, reference.astype(output_dtype).astype(np.float64)):
            raise ValueError("CCFR reference must be representable in its output precision")
        start = perf_counter()
        regions, pairs = self._regions(reference)
        stats = self.statistics
        stats["build_seconds"] += perf_counter() - start
        stats["pairs"] += pairs
        stats["planes"] += sum(len(n) for n, _ in regions)
        if self.repulsion_range > 0:
            if dt is None or not math.isfinite(dt) or dt <= 0:
                raise ValueError("CCFR repulsion requires a positive timestep")
            start = perf_counter()
            predicted = self._repel(reference, predicted, dt)
            stats["response_seconds"] += perf_counter() - start
        start = perf_counter()
        result = reference.copy()
        for vertex, (normals, distances) in enumerate(regions):
            if self.inverse_masses[vertex] == 0:
                continue
            desired = predicted[vertex] - reference[vertex]
            projected, converged = project_halfspaces(
                desired, normals, distances, max_iterations=self.projection_iterations,
            )
            if not converged:
                stats["halted_vertices"] += 1
            changed = np.linalg.norm(projected - desired) > 1e-12
            length = np.linalg.norm(projected)
            limit = self.search_radius - self.numerical_margin
            if length > limit:
                projected *= limit / length
                changed = True
            if changed:
                stats["projected_vertices"] += 1
                length = np.linalg.norm(projected)
                projected *= max(0., 1 - self.numerical_margin / max(length, 1e-30))
            endpoint, fraction, backoffs = self._round_within_region(
                reference[vertex], projected, normals, distances, output_dtype,
            )
            result[vertex] = endpoint
            stats["rounding_backoffs"] += backoffs
            if fraction == 0 and np.linalg.norm(projected) > 0:
                stats["halted_vertices"] += 1
        stats["projection_seconds"] += perf_counter() - start
        stats["passes"] += 1
        if self.audit:
            start = perf_counter()
            fraction = ipctk.compute_collision_free_stepsize(
                self.mesh, reference, result, min_distance=self.guard_distance,
                narrow_phase_ccd=self.audit_ccd,
            )
            if fraction < 1:
                if not self._separated_swept_primitives(reference, result):
                    raise FloatingPointError(f"CCFR swept audit was inconclusive ({fraction:g})")
                stats["separating_plane_audits"] += 1
            if self.has_intersections(result):
                raise FloatingPointError(f"CCFR audit rejected a proposed movement ({fraction:g})")
            stats["audited_segments"] += 1
            stats["audit_seconds"] += perf_counter() - start
        return result


class CCFRXPBDCanopy(XPBDCanopy):
    """XPBD cloth with independently projected CCFR regions after each sweep."""

    def __init__(self, scene, *, search_radius=0.005, clearance=5e-5,
                 repulsion_range=0.0005, repulsion_compliance=1e-3, audit=True, **options):
        super().__init__(scene, **options)
        initial = self.positions.astype(np.float32).astype(np.float64)
        self.contact = CCFRContact(
            scene.rest_positions, scene.edges, self.triangles, initial,
            self.inverse_masses, clearance, search_radius=search_radius, audit=audit,
            repulsion_range=repulsion_range, repulsion_compliance=repulsion_compliance,
        )

    def _solve_constraints(self, inv_h2, iterations):
        reference = self.prev_ti.to_numpy().astype(np.float64)
        self.contact.begin_substep()
        dt = 1 / math.sqrt(inv_h2)
        for _ in range(iterations):
            super()._solve_constraints(inv_h2, 1)
            predicted = self.pos_ti.to_numpy().astype(np.float64)
            accepted = self.contact.project(reference, predicted, output_dtype=np.float32, dt=dt)
            self.pos_ti.from_numpy(accepted.astype(np.float32))
            reference = accepted

    def solver_settings(self):
        return {
            **super().solver_settings(), "self_contact": "CCFR geometric prototype",
            "contact_search_radius_m": self.contact.search_radius,
            "contact_offset_m": self.contact.clearance, "contact_audit": self.contact.audit,
            "contact_repulsion_range_m": self.contact.repulsion_range,
            "contact_repulsion_compliance": self.contact.repulsion_compliance,
            "contact_friction": False,
        }
