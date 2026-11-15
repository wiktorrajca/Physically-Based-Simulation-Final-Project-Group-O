"""Regression tests for swept self-contact. Uses the optional IPC dependency."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np

from canopy import make_scene
from canopy.mesh import edge_counts
from canopy.metrics import measure

if importlib.util.find_spec("ipctk") is not None:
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
        contact = SelfContact(self.positions, self.edges, self.triangles,
                              self.positions, self.inverse_masses)
        velocities = np.zeros_like(self.positions)
        velocities[3:, 1] = -4.
        positions, _ = contact.advance(self.positions, velocities, 0.1)
        # The interiors of the first two edges meet above (0, 0, 0).
        self.assertGreater(np.mean(positions[[3, 4], 1]), 0.)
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
