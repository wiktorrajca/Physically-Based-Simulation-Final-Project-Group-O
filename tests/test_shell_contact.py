"""Regression tests for swept self-contact. Uses the optional IPC dependency."""

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from canopy import make_scene
from canopy.mesh import edge_counts
from canopy.metrics import measure

if importlib.util.find_spec("ipctk") is not None:
    from canopy.position_contact import PositionContactShellCanopy, PositionSelfContact
    from canopy.shell_contact import ContactShellCanopy, SelfContact


class ContactForceCacheTests(unittest.TestCase):
    def test_only_matching_loaded_rows_are_seeded_after_reordering(self):
        from canopy.contact_sweeps import ContactForceCache
        for vertex_count in (4000, 100000):
            cache = ContactForceCache()
            ids = np.array([[0, 2, -1, -1], [1, 0, 2, 3], [2, 3, 1, vertex_count - 1]])
            keys = cache.keys(ids, vertex_count)
            cache.remember(keys, np.array([0., 2., 3.]), np.ones(3), 1e-6)
            next_ids = ids[[2, 0, 1, 1]].copy()
            next_ids[-1, -1] = 0
            forces = np.zeros(4)
            self.assertTrue(cache.seed(cache.keys(next_ids, vertex_count), forces))
            np.testing.assert_array_equal(forces, [3., 0., 2., 0.])

    def test_native_sweeps_can_release_previous_force(self):
        from canopy.contact_sweeps import _kernel
        kernel = _kernel()
        if kernel is None:
            self.skipTest("Build the seeded native helper")
        forces = np.array([2., 4.])
        kernel(2, 2, np.array([0, 1, 2], np.int32), np.array([0, 1], np.int32),
               np.ones(2), np.array([1., -3.]), 0., 1e-9, 4, forces)
        np.testing.assert_array_equal(forces, [0., 3.])


@unittest.skipUnless(importlib.util.find_spec("ipctk"), "Install requirements-contact.txt")
class ShellContactTests(unittest.TestCase):
    def setUp(self):
        self.triangles = np.array([[0, 1, 2], [3, 4, 5]])
        self.edges, _ = edge_counts(self.triangles)
        self.positions = np.array([
            [-1., 0., -1.], [1., 0., -1.], [0., 0., 1.],
            [0., 0.2, 0.], [0., 0.3, -0.1], [0., 0.3, 0.1],
        ])
        self.inverse_masses = np.array([0., 0., 0., 1., 1., 1.])

    def test_clear_layers_take_the_full_step(self):
        contact = SelfContact(self.positions, self.edges, self.triangles,
                              self.positions, self.inverse_masses)
        velocities = np.zeros_like(self.positions)
        velocities[3:, 1] = -0.1
        dt = 0.1
        positions, updated = contact.advance(self.positions, velocities, dt)
        np.testing.assert_array_equal(positions, self.positions + dt * velocities)
        np.testing.assert_array_equal(updated, velocities)

    def test_vertex_cannot_tunnel_through_fixed_triangle(self):
        contact = SelfContact(self.positions, self.edges, self.triangles,
                              self.positions, self.inverse_masses)
        velocities = np.zeros_like(self.positions)
        velocities[3:, 1] = -4.
        # The unconstrained end pose is wholly on the other side of the face.
        dt = 0.1
        self.assertFalse(contact.has_intersections(self.positions + dt * velocities))
        positions, _ = contact.advance(self.positions, velocities, dt)
        self.assertGreater(positions[3:, 1].min(), 0.)
        self.assertLess(positions[3, 1], self.positions[3, 1])
        np.testing.assert_array_equal(positions[:3], self.positions[:3])
        self.assertFalse(contact.has_intersections(positions))

    def test_edge_edge_impact_preserves_side(self):
        self.positions[:] = [
            [-1., 0., 0.], [1., 0., 0.], [-1., 0., -1.],
            [0., 0.2, -2.], [0., 0.2, 2.], [1., 0.2, 2.],
        ]
        velocities = np.zeros_like(self.positions)
        velocities[3:, 1] = -4.
        for solver in (SelfContact, PositionSelfContact):
            with self.subTest(solver=solver.__name__):
                contact = solver(self.positions, self.edges, self.triangles,
                                 self.positions, self.inverse_masses)
                positions, _ = contact.advance(self.positions, velocities, 0.1)
                # The interiors of the first two edges meet above (0, 0, 0).
                self.assertGreater(np.mean(positions[[3, 4], 1]), 0.)
                self.assertFalse(contact.has_intersections(positions))

    def test_position_constraints_preserve_the_incoming_side(self):
        contact = PositionSelfContact(self.positions, self.edges, self.triangles,
                                      self.positions, self.inverse_masses)
        velocities = np.zeros_like(self.positions)
        velocities[3:, 1] = -4.
        dt = 0.1
        predicted = self.positions + dt * velocities
        self.assertLess(predicted[3:, 1].max(), 0.)
        positions, updated = contact.advance(self.positions, velocities, dt)
        self.assertGreater(positions[3:, 1].min(), 0.)
        self.assertLess(positions[3, 1], self.positions[3, 1])
        np.testing.assert_array_equal(positions[:3], self.positions[:3])
        np.testing.assert_allclose(updated, (positions - self.positions) / dt)
        self.assertFalse(contact.has_intersections(positions))

    def test_coupled_contact_retains_compliant_multipliers_between_sweeps(self):
        contact = PositionSelfContact(
            self.positions, self.edges, self.triangles, self.positions,
            self.inverse_masses, compliance=1e-6,
        )
        predicted = self.positions.copy()
        predicted[3:, 1] -= 0.4
        first, multipliers, info = contact.project_coupled(
            self.positions, predicted, 0.1, {}, tolerance=1e-8,
        )
        self.assertTrue(info["converged"])
        self.assertTrue(multipliers)
        self.assertTrue(all(value >= 0 for value in multipliers.values()))
        second, _, info = contact.project_coupled(
            self.positions, first, 0.1, multipliers, tolerance=1e-8,
        )
        self.assertTrue(info["converged"])
        np.testing.assert_allclose(second, first, atol=1e-7)
        np.testing.assert_array_equal(second[:3], self.positions[:3])

    @unittest.skipUnless(importlib.util.find_spec("clarabel"), "Install requirements-contact.txt")
    def test_primal_and_dual_solve_the_same_compliant_contact(self):
        contact = PositionSelfContact(self.positions, self.edges, self.triangles,
                                      self.positions, self.inverse_masses, compliance=1e-5)
        predicted = self.positions.copy()
        predicted[3:, 1] -= 0.4
        _, previous, _ = contact.project_coupled(self.positions, predicted, 0.1, {})
        predicted[3:, 1] += 0.025
        arguments = self.positions, predicted, 0.1, previous
        primal, _, primal_info = contact.project_coupled(*arguments)
        with patch("canopy.position_contact.clarabel", None):
            dual, _, dual_info = contact.project_coupled(*arguments)
        self.assertTrue(primal_info["converged"] and dual_info["converged"])
        np.testing.assert_allclose(primal, dual, atol=1e-7, rtol=0.)

    def test_empty_contact_prediction_recovers_missed_constraints(self):
        contact = PositionSelfContact(self.positions, self.edges, self.triangles,
                                      self.positions, self.inverse_masses)
        predicted = self.positions.copy()
        predicted[3:, 1] -= 0.4
        args = self.positions, predicted, 0.1, {}
        baseline, _, _ = contact.project_coupled(*args)
        corrected, _, info = contact.project_coupled(
            *args, active_guess=lambda *inputs: np.zeros_like(inputs[-1]))
        self.assertGreater(info["contacts"], 0)
        self.assertLessEqual(info["gap_error_m"], 1e-6)
        np.testing.assert_allclose(corrected, baseline, rtol=0., atol=1e-7)

    def test_batched_contact_rows_match_ipc(self):
        meshes = Path(__file__).resolve().parents[1] / "meshes"
        scene = make_scene("bundled", mesh_path=meshes / "compact-pleat-rest.obj",
                           initial_mesh=meshes / "compact-pleat-start.obj")
        positions = scene.initial_positions
        contact = SelfContact(scene.rest_positions, scene.edges, scene.triangles,
                              positions, np.ones(len(positions)))
        contact.contacts.build(contact.mesh, positions, 0.015)
        self.assertGreater(len(contact.contacts), 128)
        self.assertTrue(contact.contacts.vv_collisions and contact.contacts.ev_collisions)
        scalar = contact._contact_system(positions)
        batched = contact._contact_system(positions, include_vertices=True)
        np.testing.assert_allclose(batched[0], scalar[0], atol=1e-14)
        for bulk, original in zip(batched[1:3], scalar[1:3]):
            np.testing.assert_allclose((bulk - original).data, 0., atol=1e-11)
        ids = [c.vertex_ids(contact.edges, contact.faces) for c in contact.contacts]
        np.testing.assert_array_equal(batched[-1], ids)

    def test_batched_surface_rows_on_packed_spheroid_match_ipc(self):
        meshes = Path(__file__).resolve().parents[1] / "meshes"
        scene = make_scene("bundled", mesh_path=meshes / "24Spheroid-rest.obj",
                           initial_mesh=meshes / "archive" / "24Spheroid-accordion-start.obj")
        positions = scene.initial_positions
        contact = SelfContact(scene.rest_positions, scene.edges, scene.triangles,
                              positions, 1 / scene.masses)
        contact.contacts.build(contact.mesh, positions, 0.008)
        self.assertTrue(contact.contacts.ee_collisions and contact.contacts.fv_collisions)
        scalar = contact._contact_system(positions)
        bulk = contact._contact_system(positions, include_vertices=True)
        np.testing.assert_allclose(bulk[0], scalar[0], atol=1e-14)
        np.testing.assert_allclose((bulk[1] - scalar[1]).data, 0., atol=1e-10)
        np.testing.assert_array_equal(bulk[-1], [
            row.vertex_ids(contact.edges, contact.faces) for row in contact.contacts])

    def test_compact_pleat_opens_without_crossing(self):
        meshes = Path(__file__).resolve().parents[1] / "meshes"
        scene = make_scene("bundled", mesh_path=meshes / "compact-pleat-rest.obj",
                           initial_mesh=meshes / "compact-pleat-start.obj")
        shell = ContactShellCanopy(scene)
        area0 = measure(shell)["summed_projected_area_m2"]
        for _ in range(12):
            shell.step(1/240)
            self.assertFalse(shell.contact.has_intersections(shell.positions))
        self.assertGreater(measure(shell)["summed_projected_area_m2"], 10 * area0)
        np.testing.assert_array_equal(shell.positions[scene.pinned_indices], scene.pin_positions)

    def test_position_contact_opens_the_detailed_pleat(self):
        meshes = Path(__file__).resolve().parents[1] / "meshes"
        scene = make_scene("bundled", mesh_path=meshes / "compact-pleat-rest.obj",
                           initial_mesh=meshes / "compact-pleat-start.obj")
        shell = PositionContactShellCanopy(scene)
        for _ in range(12):
            shell.step(1/240)
            self.assertFalse(shell.contact.has_intersections(shell.positions))
        metrics = measure(shell)
        self.assertGreater(metrics["mean_height_m"], scene.pin_positions[:, 1].mean())
        self.assertGreater(metrics["summed_projected_area_m2"], 0.15)
        np.testing.assert_array_equal(shell.positions[scene.pinned_indices], scene.pin_positions)

    @unittest.skipUnless(
        (Path(__file__).resolve().parents[1] / "canopy" / "_preview_contact.so").is_file(),
        "Build the preview library using the README command",
    )
    def test_live_preview_opens_and_preserves_its_pins(self):
        from canopy.preview_contact import PreviewContactShellCanopy

        meshes = Path(__file__).resolve().parents[1] / "meshes"
        scene = make_scene("bundled", mesh_path=meshes / "preview-pleat-rest.obj",
                           initial_mesh=meshes / "preview-pleat-start.obj")
        shell = PreviewContactShellCanopy(scene)
        np.testing.assert_allclose(np.ptp(scene.pin_positions, axis=0), [0.08, 0., 0.08])
        area0 = measure(shell)["summed_projected_area_m2"]
        for _ in range(120):
            shell.step(1/240)
            self.assertFalse(shell.contact.has_intersections(shell.positions))
        self.assertGreater(measure(shell)["summed_projected_area_m2"], 20 * area0)
        np.testing.assert_array_equal(shell.positions[scene.pinned_indices], scene.pin_positions)
