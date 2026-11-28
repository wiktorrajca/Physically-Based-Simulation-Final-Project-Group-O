"""Check contact inside Taichi substeps, including published float32 geometry."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import taichi as ti

from canopy.mesh import edge_counts
from canopy.scene import Scene, Wind, make_scene

if importlib.util.find_spec("ipctk") is not None:
    import ipctk
    from canopy.xpbd import XPBDCanopy
    from canopy.xpbd_contact import (
        ContactXPBDCanopy, PositionContactXPBDCanopy, SequentialPositionContactXPBDCanopy,
        SweptContactXPBDCanopy, LocalContactXPBDCanopy,
    )


@unittest.skipUnless(importlib.util.find_spec("ipctk"), "Install requirements-contact.txt")
class XPBDContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ti.init(arch=ti.cpu, cpu_max_num_threads=2)

    def test_contact_checks_every_substep_and_updates_recovered_velocity(self):
        positions = np.array([
            [-1., 1.5, -1.], [1., 1.5, -1.], [0., 1.5, 1.],
            [0., 1.7, 0.], [0., 1.8, -0.1], [0., 1.8, 0.1],
        ])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        pins = np.array([0, 1, 2, 5])
        scene = Scene("layers", positions, faces, positions.copy(), pins,
                      positions[pins].copy(), wind=Wind(0., 0.), gravity=np.zeros(3))
        scene.material.damping = 0.
        for implementation in (ContactXPBDCanopy, PositionContactXPBDCanopy, SweptContactXPBDCanopy):
            with self.subTest(implementation=implementation.__name__):
                cloth = implementation(
                    scene, substeps=3, stretch_compliance=1e12, enable_bending=False,
                    projection="serial", loads="numpy", verbose=False,
                )
                cloth.velocities[3:5, 1] = -4.
                checked = []
                resolve = cloth._after_constraints

                def audit(h):
                    start = cloth.prev_ti.to_numpy().astype(np.float64)
                    resolve(h)
                    endpoint = cloth.pos_ti.to_numpy().astype(np.float64)
                    fraction = ipctk.compute_collision_free_stepsize(
                        cloth.contact.mesh, start, endpoint,
                        min_distance=cloth.contact.guard_distance,
                        narrow_phase_ccd=cloth.contact.ccd,
                    )
                    self.assertEqual(fraction, 1.)
                    self.assertFalse(cloth.contact.has_intersections(endpoint))
                    self.assertTrue((endpoint[3:5, 1] > 1.5).all())
                    checked.append(h)

                cloth._after_constraints = audit
                cloth.step(0.12)
                self.assertEqual(len(checked), 3)
                np.testing.assert_array_equal(cloth.positions[pins], scene.pin_positions)
                previous = cloth.prev_ti.to_numpy().astype(np.float64)
                expected = (cloth.pos_ti.to_numpy().astype(np.float64) - previous) / 0.04
                np.testing.assert_allclose(cloth.velocities, expected, atol=1e-5)
                self.assertGreater(cloth.positions[3, 1], 1.5)
                self.assertLess(cloth.positions[3, 1], 1.7)

    def test_blocked_layer_leaves_distant_triangle_free(self):
        positions = np.array([
            [-1., 0., -1.], [1., 0., -1.], [0., 0., 1.],
            [-.1, .1, -.1], [.1, .1, -.1], [0., .1, .1],
            [4., 1., 0.], [5., 1., 0.], [4., 1., 1.],
        ])
        faces = np.arange(9).reshape(3, 3)
        pins = np.arange(3)
        scene = Scene("local", positions, faces, positions.copy(), pins, positions[pins].copy())
        cloth = LocalContactXPBDCanopy(scene, loads="numpy", verbose=False)
        start = positions.astype(np.float32).astype(float)
        proposal = start.copy()
        # The endpoint is already beyond the fixed triangle. Only a swept
        # check identifies this impact.
        proposal[3:6, 1] = -0.1
        proposal[6:, 1] += 0.5
        accepted, scales = cloth._accept_correction(start, proposal, True)
        self.assertEqual(cloth.contact_statistics["local_accepts"], 1)
        self.assertTrue(np.all(scales[3:6] < 1.))
        published, _ = cloth._publish_positions(start, accepted)
        np.testing.assert_array_equal(published[6:], proposal[6:])
        np.testing.assert_array_equal(published[pins], start[pins])
        self.assertTrue((published[3:6, 1] > 0).all())
        self.assertEqual(ipctk.compute_collision_free_stepsize(
            cloth.contact.mesh, start, published, min_distance=cloth.contact.guard_distance,
            narrow_phase_ccd=cloth.contact.ccd), 1.)
        self.assertFalse(cloth.contact.has_intersections(published))

    def test_clear_cloth_matches_the_original_xpbd_solver(self):
        scene = make_scene("open", resolution=3)
        options = dict(substeps=2, projection="serial", loads="numpy", verbose=False)
        original = XPBDCanopy(scene, **options)
        adapters = [implementation(scene, **options)
                    for implementation in (ContactXPBDCanopy, PositionContactXPBDCanopy)]
        for _ in range(4):
            original.step(1/240)
            for cloth in adapters:
                cloth.step(1/240)
                np.testing.assert_array_equal(cloth.positions, original.positions)
                np.testing.assert_array_equal(cloth.velocities, original.velocities)

    def test_rounding_an_initial_gap_closed_is_rejected(self):
        positions = np.array([
            [-1., 10000., -1.], [1., 10000., -1.], [0., 10000., 1.],
            [0., 10000.0001, 0.], [0.1, 10000.0001, 0.], [0., 10000.0001, 0.1],
        ])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        edges, _ = edge_counts(faces)
        mesh = ipctk.CollisionMesh(positions, edges, faces)
        self.assertFalse(ipctk.has_intersections(mesh, positions))
        pins = np.array([0, 1, 2, 5])
        scene = Scene("layers", positions, faces, positions.copy(), pins,
                      positions[pins].copy())
        for implementation in (ContactXPBDCanopy, PositionContactXPBDCanopy):
            with self.subTest(implementation=implementation.__name__):
                with self.assertRaises(ValueError):
                    implementation(scene, loads="numpy", verbose=False)

    def test_publishing_contact_results_cannot_round_a_gap_closed(self):
        positions = np.array([
            [-1., 1000., -1.], [1., 1000., -1.], [0., 1000., 1.],
            [0., 1000.2, 0.], [0., 1000.3, -0.1], [0., 1000.3, 0.1],
        ])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        pins = np.array([0, 1, 2, 5])
        scene = Scene("layers", positions, faces, positions.copy(), pins,
                      positions[pins].copy())
        for implementation in (ContactXPBDCanopy, PositionContactXPBDCanopy):
            with self.subTest(implementation=implementation.__name__):
                cloth = implementation(scene, loads="numpy", verbose=False)
                start = positions.astype(np.float32)
                cloth.prev_ti.from_numpy(start)
                cloth.pos_ti.from_numpy(start)
                accepted = start.astype(np.float64)
                accepted[3, 1] = 1000.000006
                self.assertEqual(accepted.astype(np.float32)[3, 1], 1000.)
                cloth._publish_positions(start.astype(np.float64), accepted)
                published = cloth.pos_ti.to_numpy().astype(np.float64)
                self.assertGreater(published[3, 1], 1000.)
                self.assertFalse(cloth.contact.has_intersections(published))

    def test_coupling_moves_the_pleat_further_without_crossings(self):
        meshes = Path(__file__).resolve().parents[1] / "meshes"
        scene = make_scene("bundled", mesh_path=meshes / "compact-pleat-rest.obj",
                           initial_mesh=meshes / "compact-pleat-start.obj")
        movement = {}
        for implementation in (SequentialPositionContactXPBDCanopy, PositionContactXPBDCanopy):
            with self.subTest(implementation=implementation.__name__):
                cloth = implementation(scene, substeps=1, verbose=False)
                publish = cloth._publish_positions

                def audited_publish(start, proposed):
                    endpoint, fraction = publish(start, proposed)
                    safe_fraction = ipctk.compute_collision_free_stepsize(
                        cloth.contact.mesh, start, endpoint,
                        min_distance=cloth.contact.guard_distance,
                        narrow_phase_ccd=cloth.contact.ccd,
                    )
                    self.assertEqual(safe_fraction, 1.)
                    self.assertFalse(cloth.contact.has_intersections(endpoint))
                    return endpoint, fraction

                cloth._publish_positions = audited_publish
                for _ in range(2):
                    cloth.step(1/1920)
                    self.assertFalse(cloth.contact.has_intersections(cloth.positions))
                    self.assertTrue(np.isfinite(cloth.velocities).all())
                    np.testing.assert_array_equal(cloth.positions[scene.pinned_indices],
                                                  scene.pin_positions)
                movement[implementation] = np.linalg.norm(cloth.positions - scene.initial_positions)
                self.assertGreater(movement[implementation], 1e-6)
                if implementation is PositionContactXPBDCanopy:
                    stats = cloth.contact_statistics
                    self.assertLess(stats["limited_passes"], stats["passes"])
        self.assertGreater(movement[PositionContactXPBDCanopy],
                           5 * movement[SequentialPositionContactXPBDCanopy])
