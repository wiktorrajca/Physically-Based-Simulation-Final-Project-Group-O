"""Regression tests for swept self-contact. Uses the optional IPC dependency."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np

from canopy import make_scene
from canopy.mesh import edge_counts
from canopy.metrics import measure

if importlib.util.find_spec("ipctk") is not None:
    from canopy.position_contact import PositionContactShellCanopy, PositionSelfContact
    from canopy.shell_contact import ContactShellCanopy, SelfContact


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
