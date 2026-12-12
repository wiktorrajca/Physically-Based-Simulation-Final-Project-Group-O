"""Exercise the self-colliding XPBD solver through the present demo."""

import unittest
from importlib import import_module
from unittest.mock import patch

import numpy as np
import taichi as ti

from run_present_scene import DT, PresentScene


class TestPresentScene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ti.init(arch=ti.cpu, cpu_max_num_threads=1, log_level=ti.ERROR)

    def test_spawn_steps_original_cloth_and_moving_box(self):
        scene = PresentScene(ti, capacity=1, height=12.)
        self.assertTrue(scene.spawn())
        present = scene.active[0]
        cloth = present.canopy
        original_solver = import_module("XPBD R.xpbd").XPBDCloth
        self.assertIsInstance(cloth, original_solver)
        with (
            patch.object(cloth, "_k_vt_contact", wraps=cloth._k_vt_contact) as vertex_triangle,
            patch.object(cloth, "_k_ee_contact", wraps=cloth._k_ee_contact) as edge_edge,
            patch.object(cloth, "_k_edge_tri_untangle", wraps=cloth._k_edge_tri_untangle) as untangle,
        ):
            scene.step()
        self.assertEqual(vertex_triangle.call_count, 2 * cloth.substeps)
        self.assertEqual(edge_edge.call_count, cloth.substeps)
        self.assertEqual(untangle.call_count, cloth.substeps // 2)
        self.assertLess(present.box.position[1], 12.)
        self.assertAlmostEqual(cloth.time, DT)
        anchors, speeds = present._anchors()
        np.testing.assert_allclose(cloth.pos_ti.to_numpy()[cloth.pinned_indices], anchors, atol=2e-6)
        np.testing.assert_allclose(cloth.vel_ti.to_numpy()[cloth.pinned_indices], speeds, atol=2e-6)
