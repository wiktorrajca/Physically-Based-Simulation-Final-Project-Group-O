"""Validate local CCFR projection, moving primitives, and float32 publication."""

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import taichi as ti

from canopy.mesh import edge_counts
from canopy.scene import make_scene

if importlib.util.find_spec("ipctk") is not None:
    from scipy.optimize import minimize
    from canopy.ccfr import CCFRContact, CCFRXPBDCanopy, project_halfspaces


@unittest.skipUnless(importlib.util.find_spec("ipctk"), "Install requirements-contact.txt")
class CCFRTests(unittest.TestCase):
    def contact(self, positions, faces, inverse, radius=1., **options):
        edges, _ = edge_counts(faces)
        return CCFRContact(positions, edges, faces, positions, inverse,
                           search_radius=radius, **options)

    def test_local_projection_matches_a_constrained_optimization_oracle(self):
        rng = np.random.default_rng(7)
        for _ in range(20):
            normals = rng.normal(size=(30, 3))
            normals /= np.linalg.norm(normals, axis=1)[:, None]
            distances = rng.uniform(0.001, 0.01, size=30)
            target = rng.normal(size=3) * 0.03
            actual, converged = project_halfspaces(target, normals, distances)
            oracle = minimize(
                lambda x: (0.5 * np.sum((x - target)**2), x - target),
                np.zeros(3), jac=True, method="SLSQP",
                constraints={"type": "ineq", "fun": lambda x: normals @ x + distances,
                             "jac": lambda x: normals},
                options={"ftol": 1e-13, "maxiter": 100},
            )
            self.assertTrue(converged)
            self.assertTrue(oracle.success)
            self.assertGreaterEqual(np.min(normals @ actual + distances), -1e-12)
            np.testing.assert_allclose(actual, oracle.x, atol=1e-7)

    def test_failed_local_solve_returns_the_feasible_origin(self):
        displacement, converged = project_halfspaces(
            np.array([1., -1., 0.]), np.array([[0., 1., 0.]]), np.array([0.1]),
            max_iterations=1,
        )
        self.assertFalse(converged)
        np.testing.assert_array_equal(displacement, 0.)

    def test_float32_rounding_keeps_almost_all_sliding_motion(self):
        positions = np.array([
            [-1., 0., -1.], [1., 0., -1.], [0., 0., 1.],
            [-1., 0.2, -1.], [1., 0.2, -1.], [0., 0.2, 1.],
        ])
        contact = self.contact(positions, np.array([[0, 1, 2], [3, 4, 5]]), np.ones(6))
        reference = np.full(3, 1.5)
        normal = np.array([[1., 1., 0.]]) / np.sqrt(2)
        distances = np.array([0.0001])
        desired = np.array([0.004, -0.004 - np.sqrt(2) * distances[0], 0.])
        rounded = (reference + desired).astype(np.float32).astype(np.float64)
        self.assertLess((normal @ (rounded - reference) + distances).min(), 0.)
        endpoint, fraction, _ = contact._round_within_region(
            reference, desired, normal, distances, np.float32,
        )
        self.assertGreater(fraction, 0.99)
        self.assertGreaterEqual((normal @ (endpoint - reference) + distances).min(), -1e-12)

    def test_vertex_face_contact_preserves_sliding(self):
        positions = np.array([
            [-10., 0., -10.], [10., 0., -10.], [0., 0., 10.],
            [0., 0.2, 0.], [0.1, 0.2, 0.], [0., 0.2, 0.1],
        ])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        contact = self.contact(positions, faces, np.array([0., 0., 0., 1., 1., 1.]))
        predicted = positions.copy()
        predicted[3:] += [0.2, -0.4, 0.]
        result = contact.project(positions, predicted)
        np.testing.assert_array_equal(result[:3], positions[:3])
        self.assertGreaterEqual(result[3:, 1].min(), contact.clearance)
        np.testing.assert_allclose(result[3:, 0], predicted[3:, 0], atol=2e-6)
        self.assertEqual(contact.statistics["audited_segments"], 1)

    def test_both_layers_receive_mass_shared_bounds(self):
        positions = np.array([
            [-1., 0., -1.], [1., 0., -1.], [0., 0., 1.],
            [-1., 0.2, -1.], [1., 0.2, -1.], [0., 0.2, 1.],
        ])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        contact = self.contact(positions, faces, np.array([2., 2., 2., 1., 1., 1.]))
        predicted = positions.copy()
        predicted[:3, 1] += 0.3
        predicted[3:, 1] -= 0.3
        result = contact.project(positions, predicted)
        self.assertGreaterEqual(result[3:, 1].min() - result[:3, 1].max(), contact.clearance)
        lower_movement = result[:3, 1] - positions[:3, 1]
        upper_movement = positions[3:, 1] - result[3:, 1]
        np.testing.assert_allclose(lower_movement, 2 * upper_movement, atol=3e-6)

    def test_edge_edge_contact_does_not_stop_an_unrelated_piece(self):
        positions = np.array([
            [-1., 0., 0.], [1., 0., 0.], [-1., 0., -1.],
            [0., 0.2, -2.], [0., 0.2, 2.], [1., 0.2, 2.],
            [20., 0., 0.], [21., 0., 0.], [20., 0., 1.],
        ])
        faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
        inverse = np.ones(9)
        inverse[:3] = 0.
        contact = self.contact(positions, faces, inverse)
        predicted = positions.copy()
        predicted[3:6, 1] -= 0.4
        predicted[6:] += [0.4, 0.3, 0.]
        result = contact.project(positions, predicted)
        self.assertGreater(result[3:6, 1].min(), 0.)
        np.testing.assert_array_equal(result[6:], predicted[6:])

    def test_movement_bound_protects_pairs_outside_the_search_radius(self):
        positions = np.array([
            [-1., 0., -1.], [1., 0., -1.], [0., 0., 1.],
            [-1., 0.2, -1.], [1., 0.2, -1.], [0., 0.2, 1.],
        ])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        contact = self.contact(positions, faces, np.ones(6), radius=0.05)
        predicted = positions.copy()
        predicted[:3, 1] += 0.4
        predicted[3:, 1] -= 0.4
        result = contact.project(positions, predicted)
        self.assertLessEqual(np.linalg.norm(result - positions, axis=1).max(), 0.05)
        self.assertGreater(result[3:, 1].min() - result[:3, 1].max(), 0.1)

    def test_far_face_endpoints_keep_their_supporting_plane_slack(self):
        positions = np.array([
            [0., 0., 0.], [2., 0., 0.], [0., 0., 2.],
            [-0.1, 0.2, -0.1], [-0.1, 0.3, -0.1], [-0.2, 0.2, -0.1],
        ])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        inverse = np.ones(6)
        inverse[0] = 0.
        contact = self.contact(positions, faces, inverse, radius=0.5)
        regions, _ = contact._regions(positions)
        normal = positions[3] - positions[0]
        normal /= np.linalg.norm(normal)
        normals, distances = regions[2]
        matching = normals @ (-normal) > 1 - 1e-12
        self.assertTrue(matching.any())
        self.assertGreater(distances[matching].min(), 0.5)

    def test_repulsion_moves_free_layers_apart_and_resets_each_substep(self):
        positions = np.array([
            [-1., 0., -1.], [1., 0., -1.], [0., 0., 1.],
            [-1., 0.0002, -1.], [1., 0.0002, -1.], [0., 0.0002, 1.],
        ])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        contact = self.contact(positions, faces, np.full(6, 1000.), repulsion_range=0.0005)
        contact.begin_substep()
        result = contact.project(positions, positions, dt=1/1920)
        self.assertGreater(result[3:, 1].min() - result[:3, 1].max(), 0.000201)
        np.testing.assert_allclose(result.sum(axis=0), positions.sum(axis=0), atol=1e-10)
        self.assertTrue(contact.response_multipliers)
        self.assertGreater(contact.statistics["repulsion_contacts"], 0)
        contact.begin_substep()
        self.assertFalse(contact.response_multipliers)

    def test_conservative_ccd_cut_requires_a_separate_swept_certificate(self):
        positions = np.array([
            [-10., 0., -10.], [10., 0., -10.], [0., 0., 10.],
            [0., 0.2, 0.], [0.1, 0.2, 0.], [0., 0.2, 0.1],
        ])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        contact = self.contact(positions, faces, np.array([0., 0., 0., 1., 1., 1.]))
        proposed = positions.copy()
        proposed[3:] += [0.2, -0.4, 0.]
        self.assertFalse(contact._separated_swept_primitives(positions, proposed))
        with patch("canopy.ccfr.ipctk.compute_collision_free_stepsize", return_value=0.5):
            result = contact.project(positions, proposed)
        self.assertTrue(contact._separated_swept_primitives(positions, result))
        self.assertEqual(contact.statistics["separating_plane_audits"], 1)

    def test_compact_pleat_and_float32_publication_pass_the_audit(self):
        ti.init(arch=ti.cpu, cpu_max_num_threads=2)
        meshes = Path(__file__).resolve().parents[1] / "meshes"
        scene = make_scene("bundled", mesh_path=meshes / "compact-pleat-rest.obj",
                           initial_mesh=meshes / "compact-pleat-start.obj")
        cloth = CCFRXPBDCanopy(scene, substeps=1, verbose=False)
        for _ in range(4):
            cloth.step(1/1920)
            np.testing.assert_array_equal(cloth.positions[scene.pinned_indices], scene.pin_positions)
            self.assertFalse(cloth.contact.has_intersections(cloth.positions))
            self.assertTrue(np.isfinite(cloth.velocities).all())
        self.assertEqual(cloth.contact.statistics["audited_segments"], 8)
        self.assertGreater(np.linalg.norm(cloth.positions - scene.initial_positions), 1e-5)
