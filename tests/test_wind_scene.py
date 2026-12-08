import sys
import unittest
from pathlib import Path

import numpy as np
import taichi as ti

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "XPBD R"))

from atmosphere import sample_air
from falling_payload import SKIRT_START
from run_scene import DropScene


class TestWindScene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ti.init(arch=ti.cpu)

    def test_wind_is_coherent_and_varies_in_space_and_time(self):
        p = (0., 150., 0.)
        def sample(position, seconds, strength=1.):
            return sample_air(position, seconds, strength).to_numpy()

        reference = sample(p, 0.)
        self.assertGreater(np.linalg.norm(reference - sample((40., 150., 0.), 0.)), 0.25)
        self.assertGreater(np.linalg.norm(reference - sample(p, 3.)), 0.25)
        self.assertLess(np.linalg.norm(reference - sample((0.1, 150., 0.), 0.)), 0.04)
        np.testing.assert_array_equal(sample(p, 3., 0.), np.zeros(3))

    def test_rigid_shapes_keep_dimensions_at_ground(self):
        scene = DropScene(wind_strength=0.)
        for drop in scene.drops:
            with self.subTest(shape=drop.spec.shape):
                original = drop.body_points.to_numpy()
                positions = drop.pos_ti.to_numpy()
                # Put a tilted, slightly distorted payload in contact with the floor.
                angle = 0.35
                c, s = np.cos(angle), np.sin(angle)
                rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
                positions[drop.body_start:drop.swivel] = original @ rotation.T
                positions[drop.body_start, 0] += 0.03
                positions[drop.body_start:, 1] -= drop.spec.origin[1]
                drop.pos_ti.from_numpy(positions)
                drop._project_payload(solve_ground=True)
                center = drop.body_center[None].to_numpy()
                projected = drop.pos_ti.to_numpy()
                rigid = projected[drop.body_start:drop.swivel] - center
                basis = drop.body_rotation[None].to_numpy()
                self.assertAlmostEqual(np.linalg.det(basis), 1., places=5)
                np.testing.assert_allclose(rigid, original @ basis.T, atol=1.5e-5)
                np.testing.assert_allclose(projected[drop.swivel], center, atol=1e-6)
                support = (drop.half_size[0] if drop.is_sphere else
                           np.dot(abs(basis[1]), drop.half_size))
                self.assertAlmostEqual(center[1] - drop.ground_y, support, places=4)

    def test_skirt_separates_cloth_from_lines_and_payload(self):
        drop = DropScene(wind_strength=0.).drops[0]
        positions = drop.pos_ti.to_numpy()
        positions[1, 1] = -0.4
        positions[SKIRT_START, 1] += 0.5
        drop.pos_ti.from_numpy(positions)
        drop._project_payload(solve_ground=True)
        world, center, basis = drop.snapshot()
        rim = world[SKIRT_START:drop.body_start]
        axis = rim.mean(axis=0) - center
        axis /= np.linalg.norm(axis)
        rim_depths = (rim - center) @ axis
        fabric_depths = (world[:SKIRT_START] - center) @ axis
        self.assertLess(np.ptp(rim_depths), 2e-6)
        self.assertGreater(fabric_depths.min(), rim_depths.max())
        np.testing.assert_array_equal(drop.tethers[:, 1], np.full(len(drop.tethers), drop.swivel))
        segments = drop.visible_tethers(world, center, basis)
        end = (segments[:, 1] - center) @ basis
        np.testing.assert_allclose(np.max(np.abs(end) / drop.half_size, axis=1), 1., atol=1e-6)
        self.assertLess(np.max((segments[:, 1] - center) @ axis), rim_depths.min())

    def test_rebase_keeps_world_positions(self):
        drop = DropScene(wind_strength=1.).drops[0]
        before, _, _ = drop.snapshot()
        drop._shift_origin((18., -20., 2.))
        after, _, _ = drop.snapshot()
        np.testing.assert_allclose(after, before, atol=2e-6)

    def test_crown_reinforcement_recovers_shape_after_release(self):
        drop = DropScene(wind_strength=0.).drops[0]
        rest = drop.rest_positions
        moved = rest.copy()
        moved[:20, 0] += 0.08
        drop.pos_ti.from_numpy(moved.astype(np.float32))
        drop._reinforce_crown()
        np.testing.assert_array_equal(drop.pos_ti.to_numpy(), moved.astype(np.float32))
        drop.opening[None] = 1.
        drop._reinforce_crown()
        reinforced = drop.pos_ti.to_numpy()
        self.assertLess(np.linalg.norm(reinforced[:20] - rest[:20]), np.linalg.norm(moved[:20] - rest[:20]))

    def test_opening_measure_separates_tilt_from_spread(self):
        drop = DropScene(wind_strength=0.).drops[0]
        rest = drop.rest_positions
        # Rotate the rest shape by 60 degrees around Z without changing its area.
        c, s = 0.5, np.sqrt(0.75)
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        mouth, vertical = drop.skirt_opening(rest @ rotation.T, np.zeros(3))
        self.assertAlmostEqual(mouth, 1.)
        self.assertAlmostEqual(vertical, 0.5)
        mouth, _ = drop.skirt_opening(drop.packed_positions, np.zeros(3))
        self.assertAlmostEqual(mouth, 0.04)
