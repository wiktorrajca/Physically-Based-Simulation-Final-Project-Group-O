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


class RigidBody:
    """A dynamic 3D rigid body with sphere or box collision geometry.

    Positions and velocities use metres and metres/second. The orientation is
    stored as a unit quaternion ``[w, x, y, z]``.
    """

    def __init__(self, position=None, velocity=None, mass=1.0, inertia=None,
                 orientation=None, angular_velocity=None, shape="sphere",
                 size=None, radius=None, restitution=0.3, friction=0.5,
                 is_static=False, gravity=None):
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

        self.shape = str(shape).lower()
        if self.shape not in ("sphere", "box"):
            raise ValueError("shape must be 'sphere' or 'box'")

        if radius is not None:
            if size is not None:
                raise ValueError("Specify radius or size, not both")
            size = [2*radius, 2*radius, 2*radius]
        if size is None:
            size = [1., 1., 1.] if self.shape == "box" else [1., 1., 1.]
        size = np.asarray(size, dtype=np.float64)
        if size.shape not in ((3,),) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError("size must contain three finite positive values")
        self.size = size.copy()

        if inertia is None:
            if self.shape == "sphere":
                r = float(size.min()/2)
                inertia = np.eye(3) * (0.4 * inertia_mass * r*r)
            else:
                h = size / 2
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
        if self.shape == "sphere":
            return self.position[None, :].copy()
        r = rotation_matrix(self.orientation)
        offsets = np.array([[sx, sy, sz] for sx in (-1, 1)
                            for sy in (-1, 1) for sz in (-1, 1)])
        return self.position + (offsets * (self.size/2)) @ r.T

    def bounding_sphere_radius(self):
        if self.shape == "sphere":
            return float(self.size.min()/2)
        return float(np.linalg.norm(self.size/2))

    def collides_with(self, other):
        if not isinstance(other, RigidBody):
            raise TypeError("other must be a RigidBody")
        if self.shape == "sphere" and other.shape == "sphere":
            delta = other.position - self.position
            radii = self.bounding_sphere_radius() + other.bounding_sphere_radius()
            return np.dot(delta, delta) <= radii*radii
        if self.shape == "sphere" or other.shape == "sphere":
            sphere = self if self.shape == "sphere" else other
            box = other if sphere is self else self
            local = rotation_matrix(box.orientation).T.dot(sphere.position - box.position)
            closest = np.clip(local, -box.size/2, box.size/2)
            closest_world = box.position + rotation_matrix(box.orientation).dot(closest)
            radius = sphere.bounding_sphere_radius()
            return np.dot(sphere.position-closest_world, sphere.position-closest_world) <= radius*radius
        # A conservative AABB test is used for rotated boxes.  The more
        # expensive SAT/feature algorithm can be added without changing this API.
        a = np.abs(rotation_matrix(self.orientation)) .dot(self.size/2)
        b = np.abs(rotation_matrix(other.orientation)) .dot(other.size/2)
        delta = np.abs(other.position-self.position)
        return np.all(delta <= a+b)

    def resolve_collision(self, other):
        if not self.collides_with(other):
            return False

        normal = None
        penetration = 0.0
        if self.shape == "sphere" and other.shape == "sphere":
            delta = other.position-self.position
            distance = np.linalg.norm(delta)
            radii = self.bounding_sphere_radius()+other.bounding_sphere_radius()
            normal = np.array([1., 0., 0.] if distance < 1e-12 else delta/distance)
            penetration = radii-distance
        elif self.shape == "sphere" or other.shape == "sphere":
            sphere = self if self.shape == "sphere" else other
            box = other if sphere is self else self
            local = rotation_matrix(box.orientation).T.dot(sphere.position-box.position)
            closest = np.clip(local, -box.size/2, box.size/2)
            closest_world = box.position+rotation_matrix(box.orientation).dot(closest)
            delta = sphere.position-closest_world
            distance = np.linalg.norm(delta)
            normal = (np.array([1., 0., 0.] if distance < 1e-12
                               else delta/distance))
            penetration = sphere.bounding_sphere_radius()-distance
        else:
            delta = other.position-self.position
            distance = np.linalg.norm(delta)
            normal = (np.array([1., 0., 0.] if distance < 1e-12
                               else delta/distance))
            penetration = 0.05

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
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("vertices must have shape (N, 3)")
        if triangles.ndim != 2 or triangles.shape[1] != 3:
            raise ValueError("triangles must have shape (T, 3)")
        if self.is_static:
            return False

        tri_vertices = vertices[triangles]
        if self.shape == "sphere":
            radius = self.bounding_sphere_radius()
            points = self.position[None, :]
        else:
            points = self.support_points()

        collided = False
        for point in points:
            for i, (a, b, c) in enumerate(tri_vertices):
                ab, ac = b-a, c-a
                aa, ap = np.dot(ab, ab), np.dot(ac, ac)
                bb, bc = np.dot(ab, ac), np.dot(point-a, ab)
                cc, cp = np.dot(ac, ac), np.dot(point-a, ac)
                denom = aa*cc-bb*bb
                s = (bc*cc-bb*cp)/denom if abs(denom) > 1e-12 else 0
                t = (aa*cp-bb*bc)/denom if abs(denom) > 1e-12 else 0
                if s < 0 or t < 0 or s+t > 1:
                    continue
                closest = a+s*ab+t*ac
                delta = point-closest
                distance = np.linalg.norm(delta)
                distance_limit = radius if self.shape == "sphere" else 0
                if distance <= distance_limit:
                    normal = np.cross(ab, ac)
                    normal_length = np.linalg.norm(normal)
                    if normal_length < 1e-12:
                        continue
                    normal /= normal_length
                    if np.dot(delta, normal) < 0:
                        normal = -normal
                    penetration = radius-distance if self.shape == "sphere" else 0.002
                    if penetration < 1e-8 and self.shape == "sphere":
                        continue
                    self.position += normal*penetration
                    if velocities is not None:
                        normal_velocity = np.dot(normal, self.velocity)
                        cloth_velocity = np.zeros(3)
                        if velocities.shape == vertices.shape:
                            cloth_velocity = velocities[triangles[i]].mean(axis=0)
                        relative = self.velocity-cloth_velocity
                        normal_speed = np.dot(relative, normal)
                        if normal_speed > 0:
                            impulse = -(1+self.restitution)*normal_speed
                            self.velocity -= normal*impulse
                            velocities[triangles[i]] += normal*(impulse/3)
                    elif np.dot(self.velocity, normal) > 0:
                        self.velocity -= (1+self.restitution)*np.dot(self.velocity, normal)*normal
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