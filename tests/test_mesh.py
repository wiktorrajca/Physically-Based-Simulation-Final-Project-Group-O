"""Import, topology, attachment selection, and runner integration checks."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

from canopy import make_scene
from canopy.mesh import load_mesh, validate_mesh
from canopy.reference import ReferenceCanopy


class MeshTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.vertices = np.array([[-1., 0, -1], [1, 0, -1], [-1, 0, 1], [1, 0, 1], [0, 0, 0]])
        self.triangles = np.array([[0, 4, 1], [1, 4, 3], [3, 4, 2], [2, 4, 0]], dtype=np.int32)
        self.npz = self.root / "rest.npz"
        np.savez(self.npz, vertices=self.vertices, triangles=self.triangles)

    def test_obj_order_indices_and_axis_conversion(self):
        obj = self.root / "rest.obj"
        obj.write_text("# A quad split into triangles\n"
                       "v -1 -1 0\nv 1 -1 0\nv -1 1 0\nv 1 1 0\n"
                       "vt 0 0\nvn 0 0 1\n"
                       "f 1/1/1 2/1/1 3/1/1\nf -3//1 -1//1 -2//1 # negative indices\n")
        vertices, triangles = load_mesh(obj, scale=2, up_axis="z")
        np.testing.assert_array_equal(vertices[0], [-2, 0, 2])
        np.testing.assert_array_equal(triangles, [[0, 1, 2], [1, 3, 2]])

    def test_non_triangular_obj_rejected(self):
        obj = self.root / "quad.obj"
        obj.write_text("v 0 0 0\nv 1 0 0\nv 1 0 1\nv 0 0 1\nf 1 2 3 4\n")
        with self.assertRaisesRegex(ValueError, "triangulate"):
            load_mesh(obj)

    def test_shared_imported_rest_and_pins_in_both_scenes(self):
        for name in ("open", "bundled"):
            scene = make_scene(name, mesh_path=self.npz)
            np.testing.assert_array_equal(scene.rest_positions, self.vertices)
            np.testing.assert_array_equal(scene.triangles, self.triangles)
            np.testing.assert_array_equal(scene.pinned_indices, [0, 1, 2, 3])
            self.assertAlmostEqual(scene.masses.sum(), 0.6)
            solver = ReferenceCanopy(scene)
            for _ in range(30):
                solver.step(1/240)
            np.testing.assert_array_equal(solver.positions[scene.pinned_indices], scene.pin_positions)
        explicit = make_scene(mesh_path=self.npz, pins=[1, 3, 2, 0])
        np.testing.assert_array_equal(explicit.pinned_indices, [1, 3, 2, 0])
        for pins in ([0, 0, 1, 2], [0, 1, 2, 99], [0, 1, 2]):
            with self.assertRaisesRegex(ValueError, "four distinct"):
                make_scene(mesh_path=self.npz, pins=pins)

    def test_custom_initial_state_preserves_rest_and_accepts_reordered_faces(self):
        initial = self.vertices.copy()
        initial[:, 1] = [2, 2, 2, 2, 3]
        path = self.root / "initial.npz"
        np.savez(path, vertices=initial, triangles=self.triangles[::-1, ::-1])
        scene = make_scene(mesh_path=self.npz, initial_mesh=path)
        np.testing.assert_array_equal(scene.initial_positions, initial)
        np.testing.assert_array_equal(scene.rest_positions, self.vertices)
        np.testing.assert_array_equal(scene.pin_positions, initial[scene.pinned_indices])
        changed = self.triangles.copy()
        changed[0] = [0, 2, 1]
        np.savez(path, vertices=initial, triangles=changed)
        with self.assertRaisesRegex(ValueError, "connectivity"):
            make_scene(mesh_path=self.npz, initial_mesh=path)

    def test_invalid_geometry(self):
        for bad in (self.vertices * np.nan, np.vstack([self.vertices, [5, 5, 5]])):
            with self.assertRaises(ValueError):
                validate_mesh(bad, self.triangles)
        collapsed = self.vertices.copy()
        collapsed[4] = collapsed[0]
        with self.assertRaisesRegex(ValueError, "degenerate"):
            validate_mesh(collapsed, self.triangles)
        with self.assertRaisesRegex(ValueError, "integers"):
            validate_mesh(self.vertices, self.triangles.astype(float))

    def test_disconnected_unanchored_piece_rejected(self):
        vertices = np.vstack([self.vertices, [[5, 0, 0], [6, 0, 0], [5, 0, 1]]])
        triangles = np.vstack([self.triangles, [5, 6, 7]])
        np.savez(self.npz, vertices=vertices, triangles=triangles)
        with self.assertRaisesRegex(ValueError, "disconnected"):
            make_scene(mesh_path=self.npz, pins=[0, 1, 2, 3])

    def test_cli_inspection_and_recording(self):
        project = Path(__file__).resolve().parents[1]
        common = [sys.executable, str(project / "run_test.py"), "--mesh", str(self.npz)]
        inspected = subprocess.run(common+["--inspect-mesh"], capture_output=True, text=True, check=True)
        info = json.loads(inspected.stdout)
        self.assertEqual(info["vertices"], 5)
        self.assertEqual(info["pins"], [0, 1, 2, 3])
        subprocess.run(common+["--headless", "--seconds", "0.05", "--csv", str(self.root / "run.csv")],
                       capture_output=True, text=True, check=True)
        metadata = json.loads((self.root / "run.json").read_text())
        self.assertEqual(metadata["resolved_pins"], [0, 1, 2, 3])
        self.assertEqual(len(metadata["mesh_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
