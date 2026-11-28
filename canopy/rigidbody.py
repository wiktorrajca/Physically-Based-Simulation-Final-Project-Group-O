"""Simple rigid-body dynamics for objects that interact with the canopy."""

import numpy as np


def _vector(value, name="value"):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite array with shape (3,)")
    return result


def _quaternion(value):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (4,) or not np.isfinite(result).all():
        raise ValueError("orientation must be a finite quaternion with shape (4,)")
    length = np.linalg.norm(result)
    if length <= np.finfo(float).eps:
        raise ValueError("orientation quaternion must not be zero")
    return result / length


def quaternion_from_axis_angle(axis, angle):
    """Create a unit quaternion from an axis and an angle in radians."""
    axis = _vector(axis, "axis")
    length = np.linalg.norm(axis)
    if length <= np.finfo(float).eps:
        raise ValueError("rotation axis must not be zero")
    axis = axis / length
    q = np.concatenate(([np.cos(angle / 2)], np.sin(angle / 2) * axis))
    return q


def quaternion_multiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.asarray([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    ], dtype=np.float64)


def quaternion_rotate(q, vectors):
    """Rotate vectors by a unit quaternion."""
    q = _quaternion(q)
    vectors = np.asarray(vectors, dtype=np.float64)
    imaginary = q[1:]
    return (vectors + 2*np.cross(imaginary, np.cross(imaginary, vectors)
                                + q[0]*vectors))


def rotation_matrix(q):
    q = _quaternion(q)
    w, x, y, z = q
    return np.asarray([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ])


def _closest_point_on_triangle(point, a, b, c):
    ab, ac, ap = b-a, c-a, point-a
    d1, d2 = np.dot(ab, ap), np.dot(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return a

    bp = point-b
    d3, d4 = np.dot(ab, bp), np.dot(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return b

    vc = d1*d4-d3*d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return a + (d1/(d1-d3))*ab

    cp = point-c
    d5, d6 = np.dot(ab, cp), np.dot(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return c

    vb = d5*d2-d1*d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return a + (d2/(d2-d6))*ac

    va = d3*d6-d5*d4
    if va <= 0 and d4-d3 >= 0 and d5-d6 >= 0:
        return b + ((d4-d3)/((d4-d3)+(d5-d6)))*(c-b)

    denom = 1/(va+vb+vc)
    return a + ab*(vb*denom) + ac*(vc*denom)


def _segment_intersects_triangle(start, end, a, b, c):
    direction = end-start
    edge1, edge2 = b-a, c-a
    p = np.cross(direction, edge2)
    determinant = np.dot(edge1, p)
    if abs(determinant) < 1e-12:
        return False
    inverse = 1/determinant
    offset = start-a
    u = np.dot(offset, p)*inverse
    if u < 0 or u > 1:
        return False
    q = np.cross(offset, edge1)
    v = np.dot(direction, q)*inverse
    return v >= 0 and u+v <= 1 and 0 <= np.dot(edge2, q)*inverse <= 1


class RigidBody:
    """A dynamic 3D rigid body with a triangle-mesh collider.

    Positions and velocities use metres and metres/second. The orientation is
    stored as a unit quaternion ``[w, x, y, z]``. Collider vertices are in the
    body's local coordinates and triangles contain zero-based vertex indices.
    """

    def __init__(self, vertices, triangles, position=None, velocity=None,
                 mass=1.0, inertia=None, orientation=None, angular_velocity=None,
                 restitution=0.3, friction=0.5, is_static=False, gravity=None):
        self.position = _vector([0., 0., 0.] if position is None else position, "position")
        self.velocity = _vector([0., 0., 0.] if velocity is None else velocity, "velocity")
        self.orientation = _quaternion([1., 0., 0., 0.] if orientation is None else orientation)
        self.angular_velocity = _vector(
            [0., 0., 0.] if angular_velocity is None else angular_velocity,
            "angular_velocity")

        if not np.isfinite(mass) or mass <= 0:
            raise ValueError("mass must be finite and positive")
        inertia_mass = float(mass)
        self.mass = float(mass)
        self.inverse_mass = 0.0 if is_static else 1.0 / mass
        self.is_static = bool(is_static)

        vertices = np.asarray(vertices, dtype=np.float64)
        triangles = np.asarray(triangles)
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3
                or not np.isfinite(vertices).all()):
            raise ValueError("vertices must be a finite array with shape (N, 3), N >= 3")
        if (triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) < 1
                or not np.issubdtype(triangles.dtype, np.integer)):
            raise ValueError("triangles must be an integer array with shape (T, 3), T >= 1")
        if np.any(triangles < 0) or np.any(triangles >= len(vertices)):
            raise ValueError("triangle indices must refer to vertices")
        if np.any(np.linalg.norm(
                np.cross(vertices[triangles[:, 1]]-vertices[triangles[:, 0]],
                         vertices[triangles[:, 2]]-vertices[triangles[:, 0]]),
                axis=1) < 1e-12):
            raise ValueError("triangles must not be degenerate")
        self.mesh_vertices = vertices.copy()
        self.mesh_triangles = triangles.astype(np.int64, copy=True)

        if inertia is None:
            dimensions = np.ptp(vertices, axis=0)
            dimensions = np.maximum(dimensions, 1e-6)
            h = dimensions/2
            inertia = np.diag([
                inertia_mass*(h[1]**2 + h[2]**2)/3,
                inertia_mass*(h[0]**2 + h[2]**2)/3,
                inertia_mass*(h[0]**2 + h[1]**2)/3,
            ])
        inertia = np.asarray(inertia, dtype=np.float64)
        if inertia.shape == (3,):
            inertia = np.diag(inertia)
        if inertia.shape != (3, 3) or not np.isfinite(inertia).all() or np.any(inertia < 0):
            raise ValueError("inertia must be a finite shape (3,) or (3, 3)")
        self.inertia = inertia.copy()
        self.inverse_inertia = np.zeros((3, 3) if is_static else inertia.shape)
        if not is_static:
            self.inverse_inertia = np.linalg.inv(inertia)

        if not np.isfinite(restitution) or restitution < 0 or restitution > 1:
            raise ValueError("restitution must be between 0 and 1")
        if not np.isfinite(friction) or friction < 0:
            raise ValueError("friction must be non-negative")
        self.restitution = float(restitution)
        self.friction = float(friction)
        self.force = np.zeros(3)
        self.torque = np.zeros(3)
        self.gravity = np.array([0., -9.81, 0.] if gravity is None else gravity,
                                dtype=np.float64)

    # Compatibility aliases make the class convenient for both low-level and
    # scene-level code.
    @property
    def pos(self):
        return self.position

    @pos.setter
    def pos(self, value):
        self.position = _vector(value, "position")

    @property
    def vel(self):
        return self.velocity

    @vel.setter
    def vel(self, value):
        self.velocity = _vector(value, "velocity")

    @property
    def linear_velocity(self):
        return self.velocity

    @linear_velocity.setter
    def linear_velocity(self, value):
        self.velocity = _vector(value, "velocity")

    @property
    def inv_mass(self):
        return self.inverse_mass

    def apply_force(self, force, point=None):
        force = _vector(force, "force")
        self.force += force
        if point is not None:
            point = _vector(point, "point")
            self.torque += np.cross(point - self.position, force)

    add_force = apply_force

    def apply_impulse(self, impulse, point=None):
        impulse = _vector(impulse, "impulse")
        if self.is_static:
            return
        self.velocity += self.inverse_mass * impulse
        if point is not None:
            point = _vector(point, "point")
            world_inverse = rotation_matrix(self.orientation).dot(
                self.inverse_inertia).dot(rotation_matrix(self.orientation).T)
            self.angular_velocity += world_inverse.dot(np.cross(point - self.position, impulse))

    def clear_forces(self):
        self.force[:] = 0
        self.torque[:] = 0

    def step(self, dt, external_force=None):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        if external_force is not None:
            self.apply_force(external_force)
        if not self.is_static:
            acceleration = self.force * self.inverse_mass + self.gravity
            self.velocity += dt * acceleration
            self.position += dt * self.velocity

            world_inverse = rotation_matrix(self.orientation).dot(
                self.inverse_inertia).dot(rotation_matrix(self.orientation).T)
            self.angular_velocity += dt * world_inverse.dot(self.torque)
            w, x, y, z = np.r_[0., self.angular_velocity]
            spin = 0.5 * quaternion_multiply(np.array([w, x, y, z]),
                                               self.orientation)
            self.orientation = _quaternion(self.orientation + dt * spin)
        self.clear_forces()
        if not (np.isfinite(self.position).all() and np.isfinite(self.velocity).all()
                and np.isfinite(self.orientation).all()):
            raise FloatingPointError("Non-finite rigid-body state")

    integrate = step

    def support_points(self):
        return self.world_vertices()

    def world_vertices(self):
        """Return the collider vertices transformed into world coordinates."""
        return self.position + self.mesh_vertices @ rotation_matrix(self.orientation).T

    def bounding_sphere_radius(self):
        return float(np.linalg.norm(self.mesh_vertices, axis=1).max())

    def minimum_height(self):
        return float(self.world_vertices()[:, 1].min())

    def collides_with(self, other):
        if not isinstance(other, RigidBody):
            raise TypeError("other must be a RigidBody")
        self_vertices, other_vertices = self.world_vertices(), other.world_vertices()
        if (np.any(self_vertices.max(axis=0) < other_vertices.min(axis=0)-1e-8)
                or np.any(other_vertices.max(axis=0) < self_vertices.min(axis=0)-1e-8)):
            return False

        self_triangles = self_vertices[self.mesh_triangles]
        other_triangles = other_vertices[other.mesh_triangles]
        self_min, self_max = self_triangles.min(axis=1), self_triangles.max(axis=1)
        other_min, other_max = other_triangles.min(axis=1), other_triangles.max(axis=1)
        for triangle in self_triangles:
            triangle_min, triangle_max = triangle.min(axis=0), triangle.max(axis=0)
            candidates = np.flatnonzero(np.all(
                (triangle_max >= other_min-1e-8)
                & (triangle_min <= other_max+1e-8), axis=1))
            for a, b, c in other_triangles[candidates]:
                if any(np.linalg.norm(vertex-_closest_point_on_triangle(vertex, a, b, c)) < 1e-8
                       for vertex in triangle):
                    return True
                if any(_segment_intersects_triangle(triangle[i], triangle[(i+1) % 3], a, b, c)
                       for i in range(3)):
                    return True
        for triangle in other_triangles:
            triangle_min, triangle_max = triangle.min(axis=0), triangle.max(axis=0)
            candidates = np.flatnonzero(np.all(
                (triangle_max >= self_min-1e-8)
                & (triangle_min <= self_max+1e-8), axis=1))
            for a, b, c in self_triangles[candidates]:
                if any(np.linalg.norm(vertex-_closest_point_on_triangle(vertex, a, b, c)) < 1e-8
                       for vertex in triangle):
                    return True
                if any(_segment_intersects_triangle(triangle[i], triangle[(i+1) % 3], a, b, c)
                       for i in range(3)):
                    return True
        return False

    def resolve_collision(self, other):
        if not self.collides_with(other):
            return False

        self_vertices, other_vertices = self.world_vertices(), other.world_vertices()
        self_min, self_max = self_vertices.min(axis=0), self_vertices.max(axis=0)
        other_min, other_max = other_vertices.min(axis=0), other_vertices.max(axis=0)
        overlap = np.minimum(self_max, other_max)-np.maximum(self_min, other_min)
        axis = int(np.argmin(overlap))
        direction = other.position-self.position
        normal = np.zeros(3)
        normal[axis] = 1. if direction[axis] >= 0 else -1.
        penetration = max(float(overlap[axis]), 0.)

        inv_a, inv_b = self.inverse_mass, other.inverse_mass
        inv_sum = inv_a+inv_b
        if inv_sum > 0:
            correction = normal*penetration/inv_sum
            self.position -= inv_a*correction
            other.position += inv_b*correction

        relative = other.velocity-self.velocity
        velocity_normal = np.dot(relative, normal)
        if velocity_normal < 0:
            restitution = min(self.restitution, other.restitution)
            impulse = -(1+restitution)*velocity_normal/(inv_sum if inv_sum > 0 else 1)
            j = normal*impulse
            self.apply_impulse(-j)
            other.apply_impulse(j)

            tangent = relative-normal*np.dot(relative, normal)
            if np.dot(tangent, tangent) > 1e-12:
                tangent /= np.linalg.norm(tangent)
                friction = np.sqrt(self.friction*other.friction)
                jt = -np.dot(relative, tangent)/(inv_sum if inv_sum > 0 else 1)
                jt = np.clip(jt, -friction*impulse, friction*impulse)
                j_tangent = tangent*jt
                self.apply_impulse(-j_tangent)
                other.apply_impulse(j_tangent)
        return True

    def resolve_mesh(self, vertices, triangles, velocities=None):
        """Resolve collisions between this body and a triangle mesh."""
        vertices = np.asarray(vertices, dtype=np.float64)
        triangles = np.asarray(triangles)
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3
                or not np.isfinite(vertices).all()):
            raise ValueError("vertices must be a finite array with shape (N, 3), N >= 3")
        if (triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) < 1
                or not np.issubdtype(triangles.dtype, np.integer)
                or np.any(triangles < 0) or np.any(triangles >= len(vertices))):
            raise ValueError("triangles must be an integer array with valid indices and shape (T, 3)")
        if np.any(np.linalg.norm(
                np.cross(vertices[triangles[:, 1]]-vertices[triangles[:, 0]],
                         vertices[triangles[:, 2]]-vertices[triangles[:, 0]]),
                axis=1) < 1e-12):
            raise ValueError("triangles must not be degenerate")
        if velocities is not None:
            velocities = np.asarray(velocities, dtype=np.float64)
            if velocities.shape != vertices.shape or not np.isfinite(velocities).all():
                raise ValueError("velocities must be a finite array matching vertices")
        if self.is_static:
            return False

        tri_vertices = vertices[triangles]
        triangle_min = tri_vertices.min(axis=1)
        triangle_max = tri_vertices.max(axis=1)
        body_vertices = self.world_vertices()
        body_triangles = body_vertices[self.mesh_triangles]
        collision_margin = 0.002
        collided = False
        contacts = []
        for point in body_vertices:
            candidates = np.flatnonzero(np.all(
                (point >= triangle_min-collision_margin)
                & (point <= triangle_max+collision_margin), axis=1))
            for i in candidates:
                a, b, c = tri_vertices[i]
                closest = _closest_point_on_triangle(point, a, b, c)
                delta = point-closest
                distance = np.linalg.norm(delta)
                if distance <= collision_margin:
                    contacts.append((delta, distance, a, b, c, i, point))
        for body_triangle in body_triangles:
            body_min, body_max = body_triangle.min(axis=0), body_triangle.max(axis=0)
            candidates = np.flatnonzero(np.all(
                (body_max >= triangle_min-1e-8)
                & (body_min <= triangle_max+1e-8), axis=1))
            for i in candidates:
                a, b, c = tri_vertices[i]
                if any(_segment_intersects_triangle(
                        body_triangle[j], body_triangle[(j+1) % 3], a, b, c)
                       for j in range(3)):
                    point = body_triangle.mean(axis=0)
                    contacts.append((np.zeros(3), 0., a, b, c, i, point))
                    break

        for delta, distance, a, b, c, triangle_index, point in contacts:
            normal = np.cross(b-a, c-a)
            normal_length = np.linalg.norm(normal)
            if normal_length < 1e-12:
                continue
            normal /= normal_length
            if np.linalg.norm(delta) > 1e-12:
                if np.dot(delta, normal) < 0:
                    normal = -normal
                penetration = max(collision_margin-distance, 0.)
            else:
                side = np.dot(self.position-point, normal)
                if side < 0 or (abs(side) < 1e-12 and np.dot(self.velocity, normal) > 0):
                    normal = -normal
                penetration = max(
                    collision_margin,
                    collision_margin-np.min((body_vertices-point).dot(normal)))
            if penetration:
                self.position += normal*penetration
            cloth_velocity = velocities[triangles[triangle_index]].mean(axis=0) \
                if velocities is not None else np.zeros(3)
            relative = self.velocity-cloth_velocity
            normal_speed = np.dot(relative, normal)
            if normal_speed < 0:
                impulse = -(1+self.restitution)*normal_speed
                self.velocity += normal*impulse
                if velocities is not None:
                    velocities[triangles[triangle_index]] -= normal*(impulse/3)
            collided = True
        return collided

    # A descriptive mesh API is useful to callers without exposing NumPy arrays.
    collide_with_mesh = resolve_mesh


class RigidBodyWorld:
    def __init__(self, gravity=None):
        self.bodies = []
        self.gravity = np.array([0., -9.81, 0.] if gravity is None else gravity,
                                dtype=np.float64)

    def add(self, body):
        if not isinstance(body, RigidBody):
            raise TypeError("body must be a RigidBody")
        self.bodies.append(body)
        body.gravity = self.gravity.copy()
        return body

    def step(self, dt):
        for body in self.bodies:
            body.step(dt)
        for i, a in enumerate(self.bodies):
            for b in self.bodies[i+1:]:
                a.resolve_collision(b)


# Common spellings used by Python projects.
Rigidbody = RigidBody
RigidBodyObject = RigidBody

__all__ = [
    "RigidBody", "Rigidbody", "RigidBodyObject", "RigidBodyWorld",
    "quaternion_from_axis_angle", "quaternion_multiply", "quaternion_rotate",
    "rotation_matrix",
]