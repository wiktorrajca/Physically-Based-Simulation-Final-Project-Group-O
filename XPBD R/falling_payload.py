"""Couple a rigid payload and a deploying canopy in the same XPBD solve."""

import math
from dataclasses import dataclass
from itertools import product

import numpy as np
import taichi as ti

from atmosphere import AIR_DENSITY, air_velocity, sample_air
from run_all import compute_vertex_masses
from xpbd import XPBDCloth, signed_dihedral_numpy


@dataclass(frozen=True)
class DropSpec:
    shape: str
    dimensions: tuple
    mass: float
    canopy_scale: float
    origin: tuple
    release: float
    opening_seconds: float
    color: tuple


@ti.data_oriented
class FallingPayload(XPBDCloth):
    def __init__(self, spec, mesh, wind_strength):
        vertices, triangles, lines = mesh
        canopy_nodes, remapped = np.unique(triangles, return_inverse=True)
        skirt = np.searchsorted(canopy_nodes, np.intersect1d(lines, canopy_nodes))
        canopy = vertices[canopy_nodes] * spec.canopy_scale
        canopy[:, 1] += 0.20 * spec.canopy_scale
        triangles = remapped.reshape(triangles.shape)

        self.spec = spec
        self.wind_strength = float(wind_strength)
        self.body_start = len(canopy)
        self.is_sphere = spec.shape == "sphere"
        self.half_size = tuple(d / 2.0 for d in spec.dimensions)
        # Eight equal masses match the homogeneous body's principal inertias.
        # The visible shape and its ground support use the full dimensions.
        signs = np.array(list(product((-1, 1), repeat=3)))
        body_points = signs * self.half_size / math.sqrt(5 if self.is_sphere else 3)
        upper = np.flatnonzero(signs[:, 1] > 0)
        delta = canopy[skirt, None, :] - body_points[upper]
        anchors = upper[np.argmin(np.sum(delta**2, axis=2), axis=1)]
        self.tethers = np.column_stack((skirt, self.body_start + anchors)).astype(np.int32)
        rest = np.vstack((canopy, body_points))
        packed = rest.copy()
        packed[:self.body_start, ::2] *= 0.20
        masses = np.append(compute_vertex_masses(canopy, triangles), np.full(8, spec.mass / 8))

        super().__init__(
            rest, packed, triangles, masses, np.empty(0, dtype=np.int64),
            extra_edges=self.tethers, extra_edge_compliance=1e-7,
            seam_vertices=np.arange(21)[:, None] * 120 + np.arange(24) * 5,
            seam_stiffness_mult=4.0, bending_compliance=1e-5, damping=0.03,
            drag_k=0.5 * AIR_DENSITY,
            substeps=4, iterations=4, thickness=0.008, max_velocity=60.0,
            ground_y=-spec.origin[1],
        )
        self.packed_positions = packed
        self.body_points = ti.Vector.field(3, ti.f32, shape=8)
        self.body_points.from_numpy(body_points.astype(np.float32))
        self.body_rotation = ti.Matrix.field(3, 3, ti.f32, shape=())
        self.body_center = ti.Vector.field(3, ti.f32, shape=())
        self.origin = ti.Vector.field(3, ti.f32, shape=())
        self.body_drag = ti.Vector.field(3, ti.f32, shape=())
        self.pilot_drag = ti.Vector.field(3, ti.f32, shape=())
        self.incoming_air = ti.Vector.field(3, ti.f32, shape=())
        self.opening = ti.field(ti.f32, shape=())

        e = self.edges.to_numpy()
        h = self.hinges.to_numpy()[:self.num_hinges]
        packed_length = np.linalg.norm(packed[e[:, 0]] - packed[e[:, 1]], axis=1)
        # Lines have their final length throughout deployment. They can go slack.
        tether_mask = self.edge_tension_only.to_numpy() != 0
        packed_length[tether_mask] = self.edge_rest.to_numpy()[tether_mask]
        packed_angles = np.array([signed_dihedral_numpy(*packed[row]) for row in h])
        open_angles = self.hinge_phi.to_numpy()
        angle_offsets = (packed_angles - open_angles + math.pi) % math.tau - math.pi
        self.packed_lengths = ti.field(ti.f32, shape=self.num_edges)
        self.packed_lengths.from_numpy(packed_length.astype(np.float32))
        self.packed_angle_offset = ti.field(ti.f32, shape=self.num_hinges)
        self.packed_angle_offset.from_numpy(angle_offsets.astype(np.float32))
        self.restart()

    def restart(self):
        self.reset(self.packed_positions)
        release_air = sample_air(self.spec.origin, 0., self.wind_strength)
        velocity = np.array([release_air[0], 0., release_air[2]], dtype=np.float32)
        self.vel_ti.from_numpy(np.repeat(velocity[None, :], self.num_verts, axis=0))
        self.origin[None] = self.spec.origin
        self.ground_y = -self.spec.origin[1]
        self.body_rotation[None] = np.eye(3, dtype=np.float32)
        self.body_center[None] = (0, 0, 0)
        self.opening[None] = 0

    @ti.func
    def _air_velocity(self, position, elapsed, uniform_wind):
        return air_velocity(position + self.origin[None], elapsed, self.wind_strength)

    @ti.func
    def _prepare_external_loads(self, elapsed):
        u = ti.min(1.0, ti.max(0.0, (elapsed - self.spec.release) / self.spec.opening_seconds))
        self.opening[None] = u * u * (3.0 - 2.0 * u)
        body_velocity = ti.Vector.zero(ti.f32, 3)
        for j in ti.static(range(8)):
            body_velocity += self.vel_ti[self.body_start + j] / 8.0
        relative = self._air_velocity(self.body_center[None], elapsed, ti.Vector.zero(ti.f32, 3)) - body_velocity
        self.incoming_air[None] = relative
        speed = relative.norm()
        area_cd = 0.0
        if ti.static(self.is_sphere):
            area_cd = 0.47 * math.pi * self.half_size[0] ** 2
        else:
            hx, hy, hz = self.half_size
            local = ti.abs(self.body_rotation[None].transpose() @ relative) / ti.max(speed, 1e-6)
            area_cd = 1.05 * 4.0 * (hy * hz * local.x + hx * hz * local.y + hx * hy * local.z)
        self.body_drag[None] = (0.5 * AIR_DENSITY * area_cd * speed / 8.0) * relative

        # A pilot chute pulls at the crown while the main canopy is packed.
        # The main canopy takes most of the load once it has opened.
        crown = ti.Vector.zero(ti.f32, 3)
        crown_velocity = ti.Vector.zero(ti.f32, 3)
        for j in range(120):
            crown += self.pos_ti[j] / 120.0
            crown_velocity += self.vel_ti[j] / 120.0
        pilot_air = self._air_velocity(crown, elapsed, ti.Vector.zero(ti.f32, 3)) - crown_velocity
        pilot_area_cd = 0.65 * self.spec.canopy_scale**2 * (1.0 - 0.80 * self.opening[None])
        self.pilot_drag[None] = (0.5 * AIR_DENSITY * pilot_area_cd * pilot_air.norm() / 120.0) * pilot_air

    @ti.func
    def _external_load(self, vertex):
        force = ti.Vector.zero(ti.f32, 3)
        if vertex >= self.body_start:
            force = self.body_drag[None]
        elif vertex < 120:
            force = self.pilot_drag[None]
        return force

    @ti.func
    def _air_exposure(self):
        # Packed fabric presents less effective area while its layers overlap.
        return 0.10 + 0.90 * self.opening[None]

    @ti.func
    def _edge_target(self, edge):
        return self.packed_lengths[edge] + self.opening[None] * (self.edge_rest[edge] - self.packed_lengths[edge])

    @ti.func
    def _hinge_target(self, hinge):
        target = self.hinge_phi[hinge] + (1.0 - self.opening[None]) * self.packed_angle_offset[hinge]
        return target - math.tau * ti.floor((target + math.pi) / math.tau)

    @ti.kernel
    def _rigid_projection(self, ground: ti.f32, collide: ti.i32):
        center = ti.Vector.zero(ti.f32, 3)
        for j in ti.static(range(8)):
            center += self.pos_ti[self.body_start + j] / 8.0
        covariance = ti.Matrix.zero(ti.f32, 3, 3)
        for j in ti.static(range(8)):
            covariance += (self.pos_ti[self.body_start + j] - center).outer_product(self.body_points[j])
        u, _, v = ti.svd(covariance, ti.f32)
        rotation = u @ v.transpose()
        if rotation.determinant() < 0.0:
            for j in ti.static(range(3)):
                u[j, 2] = -u[j, 2]
            rotation = u @ v.transpose()
        if collide:
            support = self.half_size[0]
            if ti.static(not self.is_sphere):
                support = 0.0
                for j in ti.static(range(3)):
                    support += ti.abs(rotation[1, j]) * self.half_size[j]
            center.y = ti.max(center.y, ground + support)
        for j in ti.static(range(8)):
            self.pos_ti[self.body_start + j] = center + rotation @ self.body_points[j]
        self.body_rotation[None] = rotation
        self.body_center[None] = center

    def _project_payload(self, solve_ground):
        self._rigid_projection(self.ground_y, int(solve_ground))
        if solve_ground:
            self._project_inflation(self.ground_y + self.thickness)

    @ti.kernel
    def _project_inflation(self, floor: ti.f32):
        # Approximate internal pressure with a one-sided dome-height constraint.
        # It is active only for a deployed canopy with airflow into the skirt.
        crown = ti.Vector.zero(ti.f32, 3)
        rim = ti.Vector.zero(ti.f32, 3)
        weights = 0.0
        for j in range(120):
            crown += self.pos_ti[j] / 120.0
            rim += self.pos_ti[2400 + j] / 120.0
            weights += self.inv_ti[j] + self.inv_ti[2400 + j]
        direction = rim - self.body_center[None]
        axis = direction / ti.max(direction.norm(), 1e-6)
        airflow = self.incoming_air[None].dot(axis)
        inflation = self.opening[None] * ti.min(1.0, ti.max(0.0, (airflow - 0.5) / 2.5))
        depth = (crown - rim).dot(axis)
        correction = ti.min(0.013, ti.max(0.0, 0.55 * self.spec.canopy_scale * inflation - depth))
        if inflation > 0.0 and correction > 0.0:
            push = 120.0 * correction * axis / weights
            for j in range(120):
                top = self.pos_ti[j] + self.inv_ti[j] * push
                skirt = self.pos_ti[2400 + j] - self.inv_ti[2400 + j] * push
                top.y = ti.max(top.y, floor)
                skirt.y = ti.max(skirt.y, floor)
                self.pos_ti[j] = top
                self.pos_ti[2400 + j] = skirt

    @ti.kernel
    def _shift_origin(self, shift: ti.types.vector(3, ti.f32)):
        for i in range(self.num_verts):
            self.pos_ti[i] -= shift
            self.prev_ti[i] -= shift
        self.body_center[None] -= shift
        self.origin[None] += shift

    def rebase(self):
        center = self.body_center[None].to_numpy()
        if np.max(np.abs(center)) > 16.0:
            self._shift_origin(center)
            self.ground_y -= float(center[1])

    def snapshot(self):
        origin = self.origin[None].to_numpy()
        return (self.pos_ti.to_numpy() + origin,
                self.body_center[None].to_numpy() + origin,
                self.body_rotation[None].to_numpy())
