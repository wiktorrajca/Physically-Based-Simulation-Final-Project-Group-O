import unittest
import numpy as np

from canopy import RigidBody, RigidBodyWorld


def octahedron(radius=0.5):
    vertices = radius * np.array([
        [1., 0., 0.], [-1., 0., 0.], [0., 1., 0.],
        [0., -1., 0.], [0., 0., 1.], [0., 0., -1.],
    ])
    triangles = np.array([
        [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
        [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
    ], dtype=np.int64)
    return vertices, triangles


class RigidBodyTests(unittest.TestCase):
    def test_mesh_step_and_static_body(self):
        vertices, triangles = octahedron()
        body = RigidBody(vertices, triangles, position=[0, 1, 0],
                         velocity=[1, 0, 0], mass=2)
        body.gravity = np.zeros(3)
        body.step(0.1)
        np.testing.assert_allclose(body.position, [0.1, 1, 0])

        static = RigidBody(vertices, triangles, position=[0, 0, 0], is_static=True)
        static.step(0.1)
        np.testing.assert_array_equal(static.position, [0, 0, 0])
        self.assertEqual(static.inverse_mass, 0)

    def test_mesh_collision_impulse(self):
        vertices, triangles = octahedron()
        a = RigidBody(vertices, triangles, position=[0, 0, 0],
                      velocity=[1, 0, 0], restitution=0.8)
        b = RigidBody(vertices, triangles, position=[0.8, 0, 0],
                      velocity=[-1, 0, 0], restitution=0.8)
        self.assertTrue(a.resolve_collision(b))
        self.assertLess(a.velocity[0], 0)
        self.assertGreater(b.velocity[0], 0)

    def test_world_and_canopy_mesh_collision(self):
        world = RigidBodyWorld(gravity=[0, 0, 0])
        vertices, triangles = octahedron(0.2)
        body = world.add(RigidBody(vertices, triangles, position=[0, 1, 0]))
        world.step(0.01)
        self.assertGreater(body.position[1], 0)

        cloth_vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]], float)
        cloth_triangles = np.array([[0, 1, 2]])
        body.position[:] = [0.25, 0.1, 0.25]
        body.velocity[:] = [0, -1, 0]
        self.assertTrue(body.resolve_mesh(cloth_vertices, cloth_triangles))
        self.assertGreater(body.position[1], 0)
        self.assertGreater(body.minimum_height(), -1e-12)


if __name__ == "__main__":
    unittest.main()
