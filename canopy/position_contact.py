"""Discrete shell dynamics with unilateral XPBD position constraints."""

import math

import numpy as np
from scipy.optimize import minimize
from scipy import sparse

try:
    import clarabel
except ModuleNotFoundError as exc:
    if exc.name != "clarabel":
        raise
    clarabel = None

from .shell import ShellCanopy
from .shell_contact import SelfContact


def _solve_contact_primal(jacobian, inverse_mass_sqrt, free_gap, alpha, tolerance, max_iterations):
    """Find the least mass-weighted vertex motion satisfying the active gaps.

    In mass-normalized coordinates u, the gaps are free_gap + B u, where
    B = J sqrt(M^-1). Compliant contacts get one extra slack coordinate each.
    The inequality multipliers are the total XPBD contact multipliers.
    """
    matrix = jacobian.multiply(inverse_mass_sqrt).tocsc()
    matrix.eliminate_zeros()
    matrix = matrix[:, np.diff(matrix.indptr) != 0]
    if alpha:
        slack = math.sqrt(alpha) * sparse.eye(len(free_gap), format="csc")
        matrix = sparse.hstack((matrix, slack), format="csc")
    size = matrix.shape[1]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.direct_solve_method = "qdldl"
    settings.max_threads = 1
    settings.max_iter = max_iterations
    # Express displacements in tolerance units so micron-scale gaps are
    # numerically significant. Convert the dual solution back to physical units.
    settings.tol_gap_abs = 1e-12
    settings.tol_gap_rel = settings.tol_feas = 1e-12
    solver = clarabel.DefaultSolver(
        sparse.eye(size, format="csc"), np.zeros(size), -matrix, free_gap / tolerance,
        [clarabel.NonnegativeConeT(len(free_gap))], settings,
    )
    result = solver.solve()
    if result.status in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved):
        if np.isfinite(result.z).all():
            return np.maximum(0., result.z) * tolerance, result.iterations
    return None


def _solve_contact_dual(jacobian, weighted, diagonal, alpha, rhs, previous, initial,
                        tolerance, max_iterations):
    """Original bound-constrained solver, also usable without Clarabel."""
    scale = np.sqrt(diagonal + alpha)

    def objective(scaled_change):
        delta = scaled_change / scale
        residual = jacobian @ (weighted @ delta) + alpha * delta
        value = 0.5 * delta @ residual + rhs @ delta
        return value, (residual + rhs) / scale

    result = minimize(
        objective, initial * scale, jac=True, method="L-BFGS-B",
        bounds=list(zip(-previous * scale, np.full(len(previous), np.inf))),
        options={"maxiter": max_iterations, "gtol": tolerance / (10 * scale.max()),
                 "ftol": 0., "maxls": 40, "maxcor": 20},
    )
    if not (np.isfinite(result.x).all() and np.isfinite(result.fun)):
        raise FloatingPointError("Non-finite XPBD contact multiplier update")
    return result.x / scale, result.nit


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

    def _build_coupled_candidates(self, reference, predicted, separation, reach):
        self.candidates.build(self.mesh, reference, reach / 2, self.broad_phase)

    def project_coupled(self, reference, predicted, dt, multipliers, *,
                        tolerance=1e-6, max_iterations=2000, active_guess=None, force_cache=None):
        """Solve a contact block, retaining XPBD multipliers within the substep.

        Distances and normals come from a previously accepted configuration.
        Constraint generation includes pairs that a correction would newly
        violate. The caller must still validate the nonlinear swept movement.
        """
        separation = 4 * self.clearance
        travel = np.linalg.norm(predicted - reference, axis=1).max()
        reach = separation + 2 * travel
        self._build_coupled_candidates(reference, predicted, separation, reach)
        self.contacts.build(self.candidates, self.mesh, reference, reach)
        system = self._contact_system(reference, include_vertices=True)
        if system is None:
            if force_cache is not None:
                force_cache.saved = None
            return predicted, {}, {
                "contacts": 0, "gap_error_m": 0., "converged": True,
                "iterations": 0, "residual_error_m": 0.,
            }
        distances, gradient, response, _, diagonal, identifiers = system
        previous = np.zeros(len(distances))
        if multipliers:
            previous = np.fromiter((multipliers.get(tuple(ids), 0.) for ids in identifiers),
                                   dtype=float, count=len(distances))
        alpha = self.compliance / dt**2
        gap = distances - separation + gradient @ (predicted - reference).ravel()
        rhs = gap + alpha * previous
        active = (gap < tolerance) | (previous > 0.)
        change = np.zeros(len(gap))
        inverse_mass_sqrt = np.repeat(np.sqrt(self.inverse_masses), 3)
        free_gap = gap - gradient @ (response @ previous)
        iterations = 0
        predicted_set = False
        keys = None
        if force_cache is not None:
            if np.count_nonzero(active) >= 128:
                keys = force_cache.keys(identifiers, len(reference))
            else:
                force_cache.saved = None
        if active_guess is not None and not multipliers:
            options = {"cache": force_cache, "keys": keys} if keys is not None else {}
            guessed = active_guess(gradient, inverse_mass_sqrt, gap, alpha, tolerance, active, **options)
            predicted_set = not np.array_equal(guessed, active)
            active = guessed
        for _ in range(8):
            if not active.any():
                break
            rows = np.flatnonzero(active)
            jacobian = gradient[rows]
            solution = None
            if clarabel is not None:
                solution = _solve_contact_primal(
                    jacobian, inverse_mass_sqrt, free_gap[rows], alpha,
                    tolerance, max_iterations,
                )
            if solution is not None:
                total, count = solution
                iterations += count
                change[rows] = total - previous[rows]
            else:
                delta, count = _solve_contact_dual(
                    jacobian, response[:, rows], diagonal[rows], alpha, rhs[rows],
                    previous[rows], change[rows], tolerance, max_iterations,
                )
                iterations += count
                change[rows] = delta
            residual = rhs + gradient @ (response @ change) + alpha * change
            missing = (~active) & (residual < -tolerance)
            if not missing.any():
                break
            active |= missing

        corrected = predicted + (response @ change).reshape(predicted.shape)
        updated = np.maximum(0., previous + change)
        residual = gap + gradient @ (corrected - predicted).ravel() + alpha * updated
        gap_error = max(0., float(-residual.min()))
        projected = np.maximum(0., updated - residual / (diagonal + alpha))
        residual_error = float(np.max(np.abs(updated - projected) * (diagonal + alpha)))
        if predicted_set and not (gap_error <= tolerance and residual_error <= tolerance):
            # A poor guess can exhaust the row-addition budget. Retry with the
            # standard initial set before returning to swept verification.
            if force_cache is not None:
                force_cache.saved = None
            return self.project_coupled(reference, predicted, dt, multipliers,
                                        tolerance=tolerance, max_iterations=max_iterations)
        if keys is not None:
            if residual_error <= tolerance and gap_error <= tolerance:
                force_cache.remember(keys, updated, diagonal, tolerance)
            else:
                force_cache.saved = None
        values = {tuple(identifiers[i]): updated[i] for i in np.flatnonzero(updated > 0.)}
        return corrected, values, {
            "contacts": len(gap), "gap_error_m": gap_error,
            "converged": residual_error <= tolerance, "iterations": iterations,
            "residual_error_m": residual_error,
        }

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


class SweptPositionSelfContact(PositionSelfContact):
    """Select pairs along the current prediction before linearizing their gaps."""

    def _build_coupled_candidates(self, reference, predicted, separation, reach):
        # A correction can leave these swept boxes. The coupled solver rebuilds
        # candidates for its CCD check on the actual corrected path.
        self.candidates.build(self.mesh, reference, predicted, separation / 2, self.broad_phase)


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
