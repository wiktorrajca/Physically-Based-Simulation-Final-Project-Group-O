import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from canopy.scene import Scene, make_scene

try:
    from canopy.implicit_shell import DeploymentPositionShell, ImplicitPositionShell, ImplicitVelocityShell, InflatingDeploymentShell
except ModuleNotFoundError as exc:
    if exc.name not in {"ipctk", "shapely", "taichi", "scipy"}:
        raise
    ImplicitPositionShell = None


@unittest.skipIf(ImplicitPositionShell is None, "optional simulation dependencies unavailable")
class ImplicitShellTests(unittest.TestCase):
    def test_crown_assist_is_local_and_free_to_rotate(self):
        from canopy.implicit_shell import ReinforcedCrownShell
        meshes = Path(__file__).resolve().parents[1] / "meshes"
        scene = make_scene("bundled", mesh_path=meshes / "24Spheroid-rest.obj",
                           initial_mesh=meshes / "24Spheroid-packed-pleats.obj")
        shell = ReinforcedCrownShell(scene)

        def assist():
            return shell._explicit_loads(.5) - shell.external_forces(time=.5)

        np.testing.assert_array_equal(assist(), 0.)
        rotation = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
        shell.positions[:] = scene.rest_positions @ rotation + [1., -2., 3.]
        np.testing.assert_allclose(assist(), 0., atol=1e-10)
        shell.positions[np.argmax(scene.rest_positions[:, 1]), 0] += .01
        force = assist()
        self.assertGreater(np.linalg.norm(force), 0.01)
        np.testing.assert_array_equal(force[~shell._crown], 0.)
        np.testing.assert_allclose(force.sum(axis=0), 0., atol=1e-8)
        np.testing.assert_allclose(np.cross(shell.positions, force).sum(axis=0), 0., atol=1e-8)

    def test_distributed_lines_keep_the_original_anchor_and_support_only_the_skirt(self):
        from canopy.implicit_shell import DistributedSuspensionShell
        from canopy.playback import Playback, TrajectoryCapture
        from tempfile import TemporaryDirectory

        meshes = Path(__file__).resolve().parents[1] / "meshes"
        scene = make_scene("bundled", mesh_path=meshes / "24Spheroid-rest.obj",
                           initial_mesh=meshes / "24Spheroid-packed-pleats.obj")
        four = InflatingDeploymentShell(scene)
        sixteen = DistributedSuspensionShell(scene)
        ids = sixteen.attachments
        self.assertEqual(len(np.unique(ids)), 16)
        np.testing.assert_allclose(sixteen.suspension_anchor, four.suspension_anchor)
        original = [np.flatnonzero(ids == v).item() for v in four.attachments]
        np.testing.assert_allclose(sixteen.line_lengths[original], four.line_lengths)
        np.testing.assert_allclose(scene.rest_positions[ids, 1], scene.rest_positions[:, 1].min())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "rim.npz"
            capture = TrajectoryCapture()
            capture.sample(sixteen)
            capture.save(path, sixteen.scene, "DistributedSuspensionShell")
            np.testing.assert_array_equal(Playback(path).scene.pinned_indices, ids)

    def test_inflation_uses_rest_winding_and_updraft(self):
        from dataclasses import replace
        scene = make_scene("open", resolution=3)
        for faces in (scene.triangles, scene.triangles[:, ::-1].copy()):
            shell = InflatingDeploymentShell(replace(scene, triangles=faces))
            shell.scene.wind.up = 5.
            def added_force(time):
                baseline = shell.scene.external_forces(shell.positions, shell.velocities, time)
                return (shell.external_forces(time=time) - baseline).sum(axis=0)

            np.testing.assert_allclose(added_force(0.), 0., atol=1e-12)
            x = shell.positions[faces]
            projected_area = abs(np.cross(x[:, 1]-x[:, 0], x[:, 2]-x[:, 0])[:, 1].sum())/2
            expected = 0.5 * shell.scene.material.air_density * 5.**2 * projected_area
            self.assertAlmostEqual(added_force(.2)[1], expected)
            self.assertAlmostEqual(added_force(.1)[1], .5 * expected)
            shell.scene.wind.up = 0.
            np.testing.assert_allclose(added_force(1.), 0., atol=1e-12)

    def test_packed_spheroid_preserves_connectivity_and_reduces_initial_strain(self):
        meshes = Path(__file__).resolve().parents[1] / "meshes"
        def load(start):
            return make_scene("bundled", mesh_path=meshes / "24Spheroid-rest.obj",
                              initial_mesh=meshes / start)

        from canopy.deployment import footprint
        old = load("archive/24Spheroid-accordion-start.obj")
        scene = load("24Spheroid-packed-pleats.obj")
        shell = InflatingDeploymentShell(scene)
        a, b = shell.edges.T
        def mean_strain(x):
            return np.abs(np.linalg.norm(x[a]-x[b], axis=1)/shell.rest_lengths-1).mean()

        self.assertLess(mean_strain(shell.positions), mean_strain(old.initial_positions))
        self.assertLess(footprint(shell.positions, shell.triangles),
                        footprint(old.initial_positions, old.triangles))
        self.assertFalse(shell.contact.has_intersections(shell.positions))

    def test_opening_uses_rotated_footprint(self):
        shell = DeploymentPositionShell(make_scene("open", resolution=3))
        xz = shell.scene.rest_positions[:, [0, 2]]
        rotation = np.array([[1., -1.], [1., 1.]]) / np.sqrt(2.)
        shell.positions[:, [0, 2]] = 0.8 * xz @ rotation
        with patch("canopy.deployment.footprint", side_effect=AssertionError("union unnecessary")):
            shell._check_opening()
        self.assertIsNone(shell.opened_at)
        shell.positions[:, [0, 2]] = xz @ rotation
        shell.time = .5
        shell._check_opening()
        self.assertEqual(shell.opened_at, .5)

    def test_elastic_tangent_matches_force_derivative_at_rest(self):
        scene = make_scene("open", resolution=5)
        shell = ImplicitPositionShell(scene)
        shell.positions[:] = scene.rest_positions
        delta = np.random.default_rng(9).normal(size=shell.positions.shape)
        jac = shell._elastic_linearization()[0]
        predicted = -(jac.T @ (jac @ delta.ravel())).reshape(delta.shape)
        eps = 1e-6
        measured = (shell.internal_forces(shell.positions + eps * delta)
                    - shell.internal_forces(shell.positions - eps * delta)) / (2 * eps)
        np.testing.assert_allclose(predicted, measured, atol=1e-6)

    def test_residual_force_matches_lecture_forces_on_a_bent_mesh(self):
        shell = ImplicitPositionShell(make_scene("open", resolution=5))
        shell.positions[:, 1] += .07 * np.sin(4 * shell.positions[:, 0])
        jac, residual = shell._elastic_linearization()
        np.testing.assert_allclose(-jac.T @ residual, shell.internal_forces(shell.positions).ravel(),
                                   atol=1e-11)

    def test_banded_elastic_solve_matches_sparse_lu_as_geometry_changes(self):
        from scipy.sparse import diags
        from scipy.sparse.linalg import spsolve

        shell = ImplicitPositionShell(make_scene("open", resolution=7))
        free = np.repeat(shell.inverse_masses > 0, 3)
        mass = np.repeat(shell.masses, 3)[free]
        rhs = np.random.default_rng(3).normal(size=len(mass))
        for amplitude in (0., .05):
            shell.positions[:, 1] += amplitude * np.sin(3 * shell.positions[:, 0])
            jac = shell._elastic_linearization()[0][:, free]
            system = diags(mass) + shell.max_substep**2 * (jac.T @ jac)
            expected = spsolve(system, rhs)
            actual = shell._solve_elastic_system(system, rhs)
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)

    def test_cached_factor_is_checked_against_the_new_system(self):
        from scipy.sparse import diags
        from canopy import implicit_shell

        shell = ImplicitPositionShell(make_scene("open", resolution=3))
        diagonal = np.arange(1., 11.)
        rhs = np.arange(10., 0., -1.)
        with patch.object(implicit_shell, "cholesky_banded",
                          wraps=implicit_shell.cholesky_banded) as factor:
            for scale in (1., 1.000001, 3.):
                matrix = diags(scale * diagonal, format="csr")
                solution = shell._solve_elastic_system(matrix, rhs)
                np.testing.assert_allclose(matrix @ solution, rhs, rtol=1e-11)
            self.assertEqual(factor.call_count, 2)

    def test_moving_triangle_cannot_pass_through_fixed_face(self):
        rest = np.array([[-1., 0., -1.], [1., 0., -1.], [0., 0., 1.],
                         [0., .2, 0.], [0., .3, -.1], [0., .3, .1]])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        pins = np.arange(3)
        scene = Scene("impact", rest, faces, rest.copy(), pins, rest[pins].copy())
        for cls in (ImplicitVelocityShell, ImplicitPositionShell):
            with self.subTest(cls=cls.__name__):
                shell = cls(scene)
                shell.velocities[3:, 1] = -4.
                shell._advance(.1)
                np.testing.assert_array_equal(shell.positions[pins], rest[pins])
                self.assertGreater(shell.positions[3:, 1].min(), 0.)
                self.assertLess(shell.positions[3, 1], .2)
                self.assertFalse(shell.contact.has_intersections(shell.positions))

    def test_retry_moves_fold_while_preserving_tethered_endpoints(self):
        rest = np.array([[-1., 1., -1.], [1., 1., -1.], [0., 1., 1.],
                         [0., 1.01, 0.], [.2, 1.01, 0.], [2., 1.3, -.5]])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        skirt = np.array([0, 1, 2, 5])
        scene = Scene("test", rest, faces, rest.copy(), skirt, rest[skirt].copy())
        shell = DeploymentPositionShell(scene)
        # Lower the free fold towards the tethered face while moving its
        # fourth attachment sideways. The contact solve can lift the free side.
        proposed = rest.copy()
        proposed[3:5, 1] -= .02
        proposed[5, 0] -= .05
        result = shell._retry_taut_contact(rest, proposed, rest, .001)
        np.testing.assert_allclose(result[skirt], proposed[skirt], atol=1e-12)
        self.assertTrue((result[3:5, 1] > 1.).all())
        self.assertFalse(shell.contact.has_intersections(result))
        self.assertTrue((shell.inverse_masses[skirt] > 0).all())

    def test_blocked_retry_can_separate_a_fold_against_the_prediction(self):
        rest = np.array([[-1., 1., -1.], [1., 1., -1.], [0., 1., 1.],
                         [0., 1.0001, 0.], [.2, 1.0001, 0.], [2., 1.3, -.5]])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        skirt = np.array([0, 1, 2, 5])
        scene = Scene("test", rest, faces, rest.copy(), skirt, rest[skirt].copy())
        shell = DeploymentPositionShell(scene)
        proposed = rest.copy()
        proposed[3:5, 1] -= 1e-6
        result = shell._retry_taut_contact(rest, proposed, rest, .001)
        self.assertTrue((result[3:5, 1] > rest[3:5, 1]).all())
        np.testing.assert_array_equal(result[skirt], rest[skirt])
        self.assertFalse(shell.contact.has_intersections(result))

    def test_full_mesh_guard_rechecks_the_shortened_published_step(self):
        shell = ImplicitPositionShell(make_scene("open", resolution=3))
        start = shell.positions.copy()
        proposed = start.copy()
        proposed[4, 1] += .01
        dt = shell.max_substep
        with patch.object(shell, "_advance", side_effect=lambda _: shell.positions.__setitem__(slice(None), proposed)), \
             patch("canopy.implicit_shell.ipctk.compute_collision_free_stepsize",
                   side_effect=[.5, 1.]) as verify:
            shell.step(dt)
        self.assertEqual(verify.call_count, 2)
        np.testing.assert_allclose(shell.positions, start + .45 * (proposed - start))
        np.testing.assert_allclose(shell.velocities, (shell.positions - start) / dt)
