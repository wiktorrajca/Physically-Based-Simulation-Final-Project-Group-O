"""Couple a rigid payload and a deploying canopy in the same XPBD solve."""

import math
from dataclasses import dataclass
from itertools import product

import numpy as np
import taichi as ti

from atmosphere import AIR_DENSITY, air_velocity, sample_air
from run_all import compute_vertex_masses
from xpbd import XPBDCloth, signed_dihedral_numpy


RING_SIZE = 120
SKIRT_START = 20 * RING_SIZE
SWIVEL_MASS_FRACTION = 0.10
BODY_SAMPLE_MASS_FRACTION = (1.0 - SWIVEL_MASS_FRACTION) / 8.0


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
        a, b, c = canopy[triangles].transpose(1, 0, 2)
        self.outward_sign = float(np.sign(np.cross(b - a, c - a)[:, 1].sum()))
        rest_skirt = canopy[SKIRT_START:] - canopy[SKIRT_START:].mean(axis=0)
        self.skirt_area = float(0.5 * abs(np.cross(rest_skirt, np.roll(rest_skirt, -1, axis=0))[:, 1].sum()))
        self.rest_skirt_spread = float(np.linalg.norm(rest_skirt))

        self.spec = spec
        self.wind_strength = float(wind_strength)
        self.body_start = len(canopy)
        self.swivel = self.body_start + 8
        self.is_sphere = spec.shape == "sphere"
        self.half_size = tuple(d / 2.0 for d in spec.dimensions)
        # Interior mass samples reproduce the homogeneous body's principal
        # inertias. A center-of-mass swivel carries suspension load without
        # winding the lines around the body when the body rotates.
        signs = np.array(list(product((-1, 1), repeat=3)))
        inertia_scale = math.sqrt((5 if self.is_sphere else 3) * (1.0 - SWIVEL_MASS_FRACTION))
        body_points = signs * self.half_size / inertia_scale
        self.tethers = np.column_stack((skirt, np.full(len(skirt), self.swivel))).astype(np.int32)
        rest = np.vstack((canopy, body_points, np.zeros((1, 3))))
        packed = rest.copy()
        packed[:self.body_start, ::2] *= 0.20
        masses = np.concatenate((compute_vertex_masses(canopy, triangles),
                                 np.full(8, spec.mass * BODY_SAMPLE_MASS_FRACTION),
                                 [spec.mass * SWIVEL_MASS_FRACTION]))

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
        self.dome_depth = ti.field(ti.f32, shape=self.body_start)
        rim_height = canopy[SKIRT_START:, 1].mean()
        self.dome_depth.from_numpy(np.maximum(0, canopy[:, 1] - rim_height).astype(np.float32))
        self.body_rotation = ti.Matrix.field(3, 3, ti.f32, shape=())
        self.body_center = ti.Vector.field(3, ti.f32, shape=())
        self.origin = ti.Vector.field(3, ti.f32, shape=())
        self.body_drag = ti.Vector.field(3, ti.f32, shape=())
        self.pilot_drag = ti.Vector.field(3, ti.f32, shape=())
        self.incoming_air = ti.Vector.field(3, ti.f32, shape=())
        self.opening = ti.field(ti.f32, shape=())
        self.skirt_axis = ti.Vector.field(3, ti.f32, shape=())
        self.pressure = ti.field(ti.f32, shape=())

        height = canopy[:, 1] - rim_height
        self.rest_rise = float(canopy[:RING_SIZE, 1].mean() - rim_height)
        taper = np.clip((height / self.rest_rise - 0.50) / 0.27, 0., 1.)
        crown = np.flatnonzero(taper > 0)
        weight = taper[crown]**2 * (3.0 - 2.0 * taper[crown])
        panel_mass = masses[crown] * weight
        panel_mass /= panel_mass.sum()
        rest_crown = canopy[crown] - panel_mass @ canopy[crown]
        self.crown_count = len(crown)
        self.crown_vertices = ti.field(ti.i32, shape=self.crown_count)
        self.crown_vertices.from_numpy(crown.astype(np.int32))
        self.crown_weights = ti.field(ti.f32, shape=self.crown_count)
        self.crown_weights.from_numpy(weight.astype(np.float32))
        self.crown_mass = ti.field(ti.f32, shape=self.crown_count)
        self.crown_mass.from_numpy(panel_mass.astype(np.float32))
        self.rest_crown = ti.Vector.field(3, ti.f32, shape=self.crown_count)
        self.rest_crown.from_numpy(rest_crown.astype(np.float32))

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
        self.skirt_axis[None] = (0., 1., 0.)
        self.pressure[None] = 0.

    @ti.func
    def _air_velocity(self, position, elapsed, uniform_wind):
        return air_velocity(position + self.origin[None], elapsed, self.wind_strength)

    @ti.func
    def _prepare_external_loads(self, elapsed):
        u = ti.min(1.0, ti.max(0.0, (elapsed - self.spec.release) / self.spec.opening_seconds))
        self.opening[None] = u * u * (3.0 - 2.0 * u)
        body_velocity = SWIVEL_MASS_FRACTION * self.vel_ti[self.swivel]
        for j in ti.static(range(8)):
            body_velocity += BODY_SAMPLE_MASS_FRACTION * self.vel_ti[self.body_start + j]
        relative = self._air_velocity(self.body_center[None], elapsed, ti.Vector.zero(ti.f32, 3)) - body_velocity
        self.incoming_air[None] = relative
        intake = ti.max(0.0, relative.dot(self.skirt_axis[None]))
        self.pressure[None] = self.outward_sign * (0.5 * AIR_DENSITY * intake**2) * self.opening[None]
        speed = relative.norm()
        area_cd = 0.0
        if ti.static(self.is_sphere):
            area_cd = 0.47 * math.pi * self.half_size[0] ** 2
        else:
            hx, hy, hz = self.half_size
            local = ti.abs(self.body_rotation[None].transpose() @ relative) / ti.max(speed, 1e-6)
            area_cd = 1.05 * 4.0 * (hy * hz * local.x + hx * hz * local.y + hx * hy * local.z)
        self.body_drag[None] = (0.5 * AIR_DENSITY * area_cd * speed) * relative

        # A pilot chute pulls at the crown while the main canopy is packed.
        # The main canopy takes most of the load once it has opened.
        crown = ti.Vector.zero(ti.f32, 3)
        crown_velocity = ti.Vector.zero(ti.f32, 3)
        for j in range(RING_SIZE):
            crown += self.pos_ti[j] / RING_SIZE
            crown_velocity += self.vel_ti[j] / RING_SIZE
        pilot_air = self._air_velocity(crown, elapsed, ti.Vector.zero(ti.f32, 3)) - crown_velocity
        pilot_area_cd = 0.65 * self.spec.canopy_scale**2 * (1.0 - 0.80 * self.opening[None])
        self.pilot_drag[None] = (0.5 * AIR_DENSITY * pilot_area_cd * pilot_air.norm() / RING_SIZE) * pilot_air

    @ti.func
    def _external_load(self, vertex):
        force = ti.Vector.zero(ti.f32, 3)
        if vertex == self.swivel:
            force = SWIVEL_MASS_FRACTION * self.body_drag[None]
        elif vertex >= self.body_start:
            force = BODY_SAMPLE_MASS_FRACTION * self.body_drag[None]
        elif vertex < RING_SIZE:
            force = self.pilot_drag[None]
        return force

    @ti.func
    def _air_exposure(self):
        # Packed fabric presents less effective area while its layers overlap.
        return 0.10 + 0.90 * self.opening[None]

    @ti.func
    def _surface_pressure(self):
        return self.pressure[None]

    @ti.func
    def _edge_target(self, edge):
        return self.packed_lengths[edge] + self.opening[None] * (self.edge_rest[edge] - self.packed_lengths[edge])

    @ti.func
    def _hinge_target(self, hinge):
        target = self.hinge_phi[hinge] + (1.0 - self.opening[None]) * self.packed_angle_offset[hinge]
        return target - math.tau * ti.floor((target + math.pi) / math.tau)

    @ti.kernel
    def _rigid_projection(self, ground: ti.f32, collide: ti.i32):
        center = SWIVEL_MASS_FRACTION * self.pos_ti[self.swivel]
        for j in ti.static(range(8)):
            center += BODY_SAMPLE_MASS_FRACTION * self.pos_ti[self.body_start + j]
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
        self.pos_ti[self.swivel] = center
        self.body_rotation[None] = rotation
        self.body_center[None] = center

    def _project_payload(self, solve_ground):
        self._rigid_projection(self.ground_y, int(solve_ground))
        if solve_ground:
            self._reinforce_crown()
            self._project_skirt_clearance(self.ground_y + self.thickness)

    @ti.kernel
    def _reinforce_crown(self):
        # The shell branch's tapered crown panel, expressed as a local position
        # correction. Fit a proper rotation so it can move with the fabric.
        rim = ti.Vector.zero(ti.f32, 3)
        vent = ti.Vector.zero(ti.f32, 3)
        for j in range(RING_SIZE):
            rim += self.pos_ti[SKIRT_START + j] / RING_SIZE
            vent += self.pos_ti[j] / RING_SIZE
        spread_sq = 0.0
        for j in range(SKIRT_START, self.body_start):
            spread_sq += (self.pos_ti[j] - rim).norm_sqr()
        spread = ti.sqrt(spread_sq) / self.rest_skirt_spread
        rise = (vent - rim).norm() / self.rest_rise
        engage = ti.min((spread - 0.60) / 0.20, (rise - 0.85) / 0.25)
        engage = self.opening[None] * ti.min(1.0, ti.max(0.0, engage))
        if engage > 0.0:
            center = ti.Vector.zero(ti.f32, 3)
            for j in range(self.crown_count):
                center += self.crown_mass[j] * self.pos_ti[self.crown_vertices[j]]
            covariance = ti.Matrix.zero(ti.f32, 3, 3)
            for j in range(self.crown_count):
                p = self.pos_ti[self.crown_vertices[j]] - center
                covariance += self.crown_mass[j] * p.outer_product(self.rest_crown[j])
            u, _, v = ti.svd(covariance, ti.f32)
            rotation = u @ v.transpose()
            if rotation.determinant() < 0.0:
                for j in ti.static(range(3)):
                    u[j, 2] = -u[j, 2]
                rotation = u @ v.transpose()
            gain = 0.18 * engage**2 * (3.0 - 2.0 * engage)
            for j in range(self.crown_count):
                index = self.crown_vertices[j]
                target = center + rotation @ self.rest_crown[j]
                self.pos_ti[index] += gain * self.crown_weights[j] * (target - self.pos_ti[index])

    @ti.kernel
    def _project_skirt_clearance(self, floor: ti.f32):
        # A planar, tilting skirt separates the fabric dome from its suspension
        # cone. The rest of the cloth can deform on the upper side of the skirt.
        rim = ti.Vector.zero(ti.f32, 3)
        for j in range(SKIRT_START, self.body_start):
            rim += self.pos_ti[j] / RING_SIZE
        center = self.body_center[None]
        offset = rim - center
        distance = offset.norm()
        axis = ti.Vector([0., 1., 0.])
        if distance > 1e-5:
            axis = offset / distance
        self.skirt_axis[None] = axis
        # A plane beyond the body's support also separates it from the fabric.
        support = self.half_size[0]
        if ti.static(not self.is_sphere):
            local = ti.abs(self.body_rotation[None].transpose() @ axis)
            support = local.dot(ti.Vector(self.half_size))
        plane = ti.max(distance, support + 2.0 * self.thickness)
        airflow = self.incoming_air[None].dot(axis)
        inflation = self.opening[None] * ti.min(1.0, ti.max(0.0, (airflow - 0.5) / 2.5))
        for j in range(self.body_start):
            p = self.pos_ti[j]
            height = (p - center).dot(axis)
            correction = plane - height
            if j < SKIRT_START:
                correction = ti.max(0., correction + self.thickness + 0.65 * inflation * self.dome_depth[j])
            p += correction * axis
            p.y = ti.max(p.y, floor)
            self.pos_ti[j] = p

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

    def skirt_opening(self, vertices, center):
        """Return mouth area relative to its rest area, and the axis's vertical component."""
        skirt = vertices[SKIRT_START:self.body_start]
        rim = skirt.mean(axis=0)
        offset = skirt - rim
        area_vector = 0.5 * np.cross(offset, np.roll(offset, -1, axis=0)).sum(axis=0)
        axis = rim - center
        axis /= max(np.linalg.norm(axis), 1e-8)
        return abs(area_vector @ axis) / self.skirt_area, axis[1]

    def visible_tethers(self, vertices, center, rotation):
        segments = vertices[self.tethers].copy()
        directions = segments[:, 0] - center
        if self.is_sphere:
            fraction = self.half_size[0] / np.maximum(np.linalg.norm(directions, axis=1), 1e-8)
        else:
            local = np.abs(directions @ rotation)
            fraction = np.min(np.asarray(self.half_size) / np.maximum(local, 1e-8), axis=1)
        segments[:, 1] = center + directions * np.minimum(fraction, 1.0)[:, None]
        return segments
