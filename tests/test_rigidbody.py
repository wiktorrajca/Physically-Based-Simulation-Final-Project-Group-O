import unittest
import numpy as np

from canopy import RigidBody, RigidBodyWorld


class RigidBodyTests(unittest.TestCase):
    def test_sphere_step_and_static_body(self):
        body = RigidBody(position=[0, 1, 0], velocity=[1, 0, 0],
                         mass=2, radius=0.5)
        body.gravity = np.zeros(3)
        body.step(0.1)
        np.testing.assert_allclose(body.position, [0.1, 1, 0])

        static = RigidBody(position=[0, 0, 0], is_static=True)
        static.step(0.1)
        np.testing.assert_array_equal(static.position, [0, 0, 0])
        self.assertEqual(static.inverse_mass, 0)

    def test_sphere_collision_impulse(self):
        a = RigidBody(position=[0, 0, 0], velocity=[1, 0, 0],
                      radius=0.5, restitution=0.8)
        b = RigidBody(position=[0.9, 0, 0], velocity=[-1, 0, 0],
                      radius=0.5, restitution=0.8)
        self.assertTrue(a.resolve_collision(b))
        self.assertLess(a.velocity[0], 0)
        self.assertGreater(b.velocity[0], 0)

    def test_world_and_canopy_mesh_collision(self):
        world = RigidBodyWorld(gravity=[0, 0, 0])
        body = world.add(RigidBody(position=[0, 1, 0], radius=0.2))
        world.step(0.01)
        self.assertGreater(body.position[1], 0)

        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]], float)
        triangles = np.array([[0, 1, 2]])
        body.position[:] = [0.25, 0.1, 0.25]
        body.velocity[:] = [0, -1, 0]
        self.assertTrue(body.resolve_mesh(vertices, triangles))
        self.assertGreater(body.position[1], 0)


if __name__ == "__main__":
    unittest.main()
