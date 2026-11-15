"""Checks for the geometry and derivatives that drive the shell solver."""

from pathlib import Path
import unittest

import numpy as np

from canopy.scene import Scene, make_scene
from canopy.shell import ShellCanopy


class ShellTests(unittest.TestCase):
    def make_hinge(self, rest=None, **settings):
        if rest is None:
            rest = np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 1.], [0., 0., -1.]])
        triangles = np.array([[0, 1, 2], [1, 0, 3]])
        pins = np.array([0, 1])
        scene = Scene("hinge", rest, triangles, rest.copy(), pins, rest[pins].copy())
        return ShellCanopy(scene, **settings)

    def test_fold_changes_only_bending_and_pull_changes_membrane(self):
        shell = self.make_hinge()
        rest = shell.scene.rest_positions
        self.assertEqual(len(shell.hinges), 1)
        folded = rest.copy()
        folded[3] = [0., -1., 0.]
        length, area, bending = shell.elastic_energies(folded)
        self.assertAlmostEqual(length, 0)
        self.assertAlmostEqual(area, 0)
        self.assertAlmostEqual(bending, shell.k_bend * 3 * (np.pi/2)**2)
        pulled = rest.copy()
        pulled[3, 2] = -1.2
        length, area, bending = shell.elastic_energies(pulled)
        self.assertGreater(length, 0)
        self.assertGreater(area, 0)
        self.assertAlmostEqual(bending, 0)

    def test_curved_rest_shape_and_rigid_transform(self):
        rest = self.make_hinge().scene.rest_positions.copy()
        rest[3] = [0., -0.6, -0.8]
        shell = self.make_hinge(rest)
        np.testing.assert_allclose(shell.internal_forces(rest), 0, atol=1e-12)
        rotated = rest[:, [2, 0, 1]] + [2., -3., 1.]
        np.testing.assert_allclose(shell.elastic_energies(rotated), 0, atol=1e-12)
        flattened = self.make_hinge().scene.rest_positions
        self.assertGreater(shell.elastic_energies(flattened)[2], 0)

    def test_each_force_matches_energy_finite_difference(self):
        for term, stiffness in enumerate(("k_length", "k_area", "k_bend")):
            with self.subTest(stiffness=stiffness):
                settings = dict(k_length=0., k_area=0., k_bend=0.)
                settings[stiffness] = 1.7
                shell = self.make_hinge(**settings)
                positions = shell.positions + np.array([
                    [0.03, 0.04, -0.08], [0.11, -0.12, 0.04],
                    [0.23, 0.54, -0.11], [-0.38, 0.44, 0.34],
                ])
                numerical = np.empty_like(positions)
                eps = 1e-6
                for index in np.ndindex(positions.shape):
                    plus, minus = positions.copy(), positions.copy()
                    plus[index] += eps
                    minus[index] -= eps
                    numerical[index] = -(shell.elastic_energies(plus)[term]
                                         - shell.elastic_energies(minus)[term]) / (2 * eps)
                np.testing.assert_allclose(shell.internal_forces(positions), numerical, atol=1e-8)

    def test_both_scenes_keep_exact_pins_while_cloth_moves(self):
        for name in ("open", "bundled"):
            with self.subTest(scene=name):
                scene = make_scene(name, resolution=9)
                shell = ShellCanopy(scene)
                for _ in range(60):
                    shell.step(1/240)
                np.testing.assert_array_equal(shell.positions[scene.pinned_indices], scene.pin_positions)
                np.testing.assert_array_equal(shell.velocities[scene.pinned_indices], 0)
                self.assertGreater(np.linalg.norm(shell.positions - scene.initial_positions), 0.01)

    def test_folded_sheet_starts_with_bending_energy_only(self):
        meshes = Path(__file__).resolve().parents[1] / "meshes"
        scene = make_scene("bundled", mesh_path=meshes / "SqSheet-fold-rest.obj",
                           initial_mesh=meshes / "SqSheet-folded.obj")
        np.testing.assert_allclose(np.ptp(scene.pin_positions, axis=0), [0.5, 0., 0.5])
        np.testing.assert_allclose(scene.pin_positions[:, 1], 1.5)
        self.assertGreaterEqual(scene.initial_positions[:, 1].min(), 1.5)
        self.assertGreater(scene.initial_positions[:, 1].max(), 1.5)
        shell = ShellCanopy(scene)
        length, area, bending = shell.elastic_energies(shell.positions)
        self.assertLess(length, 1e-14)
        self.assertLess(area, 1e-14)
        self.assertGreater(bending, 0)

    def test_compact_pleat_preserves_fabric_with_close_pins(self):
        meshes = Path(__file__).resolve().parents[1] / "meshes"
        scene = make_scene("bundled", mesh_path=meshes / "compact-pleat-rest.obj",
                           initial_mesh=meshes / "compact-pleat-start.obj")
        np.testing.assert_allclose(np.ptp(scene.pin_positions, axis=0), [0.08, 0., 0.08])
        np.testing.assert_allclose(scene.pin_positions[:, 1], 1.5)
        self.assertGreaterEqual(scene.initial_positions[:, 1].min(), 1.5)
        a, b = scene.edges.T
        rest_lengths = np.linalg.norm(scene.rest_positions[b] - scene.rest_positions[a], axis=1)
        pose_lengths = np.linalg.norm(scene.initial_positions[b] - scene.initial_positions[a], axis=1)
        np.testing.assert_allclose(pose_lengths, rest_lengths, rtol=0, atol=2e-12)
        length, area, bending = ShellCanopy(scene).elastic_energies(scene.initial_positions)
        self.assertLess(length, 1e-14)
        self.assertLess(area, 1e-14)
        self.assertGreater(bending, 0)
