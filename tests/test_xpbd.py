"""Unit tests for the XPBD solver.

Run from the project root:
    python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import taichi as ti

ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR)

from canopy import Wind, make_scene
from canopy.xpbd import XPBDCanopy, dihedral_numpy, dihedral_terms, greedy_colour

MESH = os.path.join(ROOT, "meshes", "SqSheet.obj")


def _sheet_scene():
    # Keyword arguments, matching run_all_meshes.py. The second positional
    # parameter of make_scene is not the mesh path, so positional calls fail.
    return make_scene("open", mesh_path=MESH, wind=Wind(5.0, 2.0, 0.35))


@ti.kernel
def _dihedral_kernel(P: ti.types.ndarray(dtype=ti.types.vector(3, ti.f32), ndim=1),
                     out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
    d, g1, g2, g3, g4, L1, L2 = dihedral_terms(P[0], P[1], P[2], P[3])
    out[0] = d
    for k in ti.static(range(3)):
        out[1 + k] = g1[k]
        out[4 + k] = g2[k]
        out[7 + k] = g3[k]
        out[10 + k] = g4[k]


class TestDihedral(unittest.TestCase):
    def test_numpy_gradients_match_finite_differences(self):
        rng = np.random.default_rng(0)
        worst = 0.0
        for _ in range(200):
            P = rng.normal(size=(4, 3))
            _, g, _, _ = dihedral_numpy(*P)
            h = 1e-6
            for i in range(4):
                for k in range(3):
                    Pp, Pm = P.copy(), P.copy()
                    Pp[i, k] += h
                    Pm[i, k] -= h
                    fd = (dihedral_numpy(*Pp)[0] - dihedral_numpy(*Pm)[0]) / (2 * h)
                    worst = max(worst, abs(fd - g[i][k]))
        self.assertLess(worst, 1e-6)

    def test_taichi_matches_numpy(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            P = rng.normal(size=(4, 3)).astype(np.float32)
            out = np.zeros(13, np.float32)
            _dihedral_kernel(P, out)
            d, g, _, _ = dihedral_numpy(*P.astype(np.float64))
            self.assertAlmostEqual(float(out[0]), d, places=4)
            self.assertLess(np.abs(out[1:].reshape(4, 3) - np.array(g)).max(), 1e-3)


class TestColouring(unittest.TestCase):
    def test_colours_are_conflict_free_and_contiguous(self):
        c = XPBDCanopy(_sheet_scene(), projection="colored", verbose=False)
        edges = c.edges.to_numpy()
        for start, count in c.edge_ranges:
            verts = edges[start:start + count].ravel()
            self.assertEqual(len(np.unique(verts)), len(verts),
                             "two edges in one colour share a vertex")
        self.assertEqual(sum(cnt for _, cnt in c.edge_ranges), c.num_edges)

    def test_greedy_colour_small_example(self):
        sets = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
        col = greedy_colour(sets, 4)
        for a in range(len(sets)):
            for b in range(a + 1, len(sets)):
                if set(sets[a]) & set(sets[b]):
                    self.assertNotEqual(col[a], col[b])


class TestSolver(unittest.TestCase):
    def _make(self, **kw):
        return XPBDCanopy(_sheet_scene(), verbose=False, **kw)

    def test_calibration_succeeds_and_taichi_loads_match_base(self):
        # Does not assume a particular drag constant: the real base class defines it.
        c = self._make()
        self.assertEqual(c.load_mode, "taichi", c.calibration)
        self.assertTrue(np.isfinite(c.drag_k))
        self.assertGreater(c.drag_k, 0.0)
        self.assertLess(c.calibration["load_fit_relative_residual"], 1e-3)
        self.assertLess(c.calibration["load_parity_relative_error"], 1e-4)

    def test_pins_stay_exact_and_state_stays_finite(self):
        c = self._make()
        pins = c.scene.pinned_indices
        for _ in range(200):
            c.step(1 / 240)
            self.assertTrue(np.all(np.isfinite(c.positions)))
            self.assertTrue(np.all(np.isfinite(c.velocities)))
        np.testing.assert_allclose(c.positions[pins], c.scene.pin_positions, atol=0.0)
        np.testing.assert_allclose(c.velocities[pins], 0.0, atol=0.0)

    def test_kinematic_pins_follow_moving_targets_and_velocities(self):
        c = self._make()
        pins = c.scene.pinned_indices
        targets = c.positions[pins] + np.array([0.1, 0.2, -0.05])
        velocities = np.tile([0.5, 1.0, -0.25], (len(pins), 1))

        c.set_kinematic_pins(pins, targets, velocities)
        c.step(1 / 240)

        np.testing.assert_allclose(c.positions[pins], targets, atol=0.0)
        np.testing.assert_allclose(c.velocities[pins], velocities, atol=1e-6)

    def test_kinematic_pins_interpolate_through_substeps(self):
        c = self._make(substeps=4)
        c.step(1 / 240)
        pins = c.scene.pinned_indices
        start = c.positions[pins].copy()
        delta = np.array([0.04, 0.08, -0.02])
        target = start + delta
        samples = []
        substep = c._k_substep_fused

        def record_pin_positions(*args):
            substep(*args)
            samples.append(c.pos_ti.to_numpy()[pins])

        c._k_substep_fused = record_pin_positions
        c.set_kinematic_pins(pins, target, interpolate=True)
        c.step(1 / 240)

        expected = start[None, :, :] + np.arange(1, 5)[:, None, None] * delta / 4
        np.testing.assert_allclose(samples, expected, atol=1e-6)
        np.testing.assert_allclose(c.positions[pins], target, atol=0.0)

    def test_deterministic(self):
        a, b = self._make(projection="colored"), self._make(projection="colored")
        for _ in range(100):
            a.step(1 / 240)
            b.step(1 / 240)
        np.testing.assert_array_equal(a.positions, b.positions)

    def test_serial_and_colored_agree_at_discretisation_level(self):
        # At 8 substeps x 1 iteration the Gauss-Seidel order matters. On the stand-in
        # mesh the difference was ~4.6 mm mean and ~44 mm max after 2 s. Check that the
        # orderings agree to that level; exact equality is not expected.
        a = self._make(projection="serial")
        b = self._make(projection="colored")
        for _ in range(240):
            a.step(1 / 240)
            b.step(1 / 240)
        diff = np.linalg.norm(a.positions - b.positions, axis=1)
        self.assertLess(diff.mean(), 0.0125)
        self.assertLess(diff.max(), 0.10)

    def test_bending_changes_shape_but_not_pins(self):
        a = self._make(enable_bending=False)
        b = self._make(enable_bending=True)
        for _ in range(240):
            a.step(1 / 240)
            b.step(1 / 240)
        self.assertGreater(np.abs(a.positions - b.positions).max(), 1e-4)
        np.testing.assert_allclose(b.positions[b.scene.pinned_indices], b.scene.pin_positions, atol=0.0)

    def test_numpy_fallback_path_runs(self):
        c = self._make(loads="numpy")
        for _ in range(20):
            c.step(1 / 240)
        self.assertTrue(np.all(np.isfinite(c.positions)))


if __name__ == "__main__":
    unittest.main()
