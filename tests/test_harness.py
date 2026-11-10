"""Run with: python -m unittest discover -s tests -v"""
import unittest
import numpy as np
from canopy import Canopy, Wind, make_scene
from canopy.metrics import measure
from canopy.reference import ReferenceCanopy


class HarnessTests(unittest.TestCase):
    def test_shared_rest_mesh_and_distinct_initial_states(self):
        opened, bundled = make_scene("open"), make_scene("bundled")
        np.testing.assert_array_equal(opened.rest_positions, bundled.rest_positions)
        np.testing.assert_array_equal(opened.triangles, bundled.triangles)
        np.testing.assert_allclose(opened.masses.sum(), 4*0.15)
        self.assertGreater(np.ptp(opened.pin_positions[:, 0]), np.ptp(bundled.pin_positions[:, 0]))
        for scene in (opened, bundled):
            p = scene.initial_positions[scene.triangles]
            self.assertTrue((np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1) > 0).all())

    def test_drag_direction_winding_and_gravity(self):
        scene = make_scene(resolution=5, wind=Wind(5, 0))
        x = scene.rest_positions.copy()
        v = np.zeros_like(x)
        forces = scene.external_forces(x, v, 0)
        expected_drag = 0.5*1.225*4*25
        self.assertAlmostEqual(forces[:, 1].sum(), expected_drag-scene.masses.sum()*9.81)
        scene.triangles = scene.triangles[:, ::-1].copy()
        np.testing.assert_allclose(scene.external_forces(x, v, 0), forces)
        v[:, 1] = 5  # moving with wind means no aerodynamic load
        np.testing.assert_allclose(scene.external_forces(x, v, 0), scene.masses[:, None]*scene.gravity)

    def test_degenerate_triangles_have_finite_loads(self):
        scene = make_scene(resolution=5)
        x = np.zeros_like(scene.initial_positions)
        forces = scene.external_forces(x, x, 0)
        np.testing.assert_allclose(forces, scene.masses[:, None]*scene.gravity)

    def test_pins_stability_and_reproducibility(self):
        for name in ("open", "bundled"):
            a = ReferenceCanopy(make_scene(name, resolution=9))
            b = ReferenceCanopy(make_scene(name, resolution=9))
            for _ in range(120):
                a.step(1/240)
                b.step(1/240)
                np.testing.assert_array_equal(a.positions[a.scene.pinned_indices], a.scene.pin_positions)
                np.testing.assert_array_equal(a.velocities[a.scene.pinned_indices], 0)
            np.testing.assert_array_equal(a.positions, b.positions)
            self.assertTrue(np.isfinite(list(measure(a).values())).all())
            self.assertGreater(np.linalg.norm(a.positions-a.scene.initial_positions), 0.01)

    def test_base_contract(self):
        with self.assertRaises(TypeError):
            Canopy(make_scene())
        canopy = ReferenceCanopy(make_scene(resolution=3))
        for dt in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                canopy.step(dt)


if __name__ == "__main__":
    unittest.main()
