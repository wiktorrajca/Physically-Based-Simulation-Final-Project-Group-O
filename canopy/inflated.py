"""Canopy deployment, pressure, and crown projection from the wind scene."""

from dataclasses import dataclass
from importlib import import_module

import numpy as np
import taichi as ti

# Import the existing descent solver from its original directory.
descent_xpbd = import_module("XPBD R.xpbd")
XPBDCloth = descent_xpbd.XPBDCloth
signed_dihedral_numpy = descent_xpbd.signed_dihedral_numpy

RELEASE_DELAY = 0.75
OPENING_DURATION = 0.65
PACKED_WIDTH = 0.09
PACKED_HEIGHT = 0.09
PACK_PLEATS = 4
PACK_PLEAT_DEPTH = 0.04
PACK_CLEARANCE = 0.01
PILOT_DRAG_AREA = 0.65
CROWN_MAX_CORRECTION = 0.07


@dataclass
class InflationEffects:
    pressure: bool = True


def _rim_area_vector(rim):
    centered = rim - rim.mean(axis=0)
    return 0.5 * np.cross(centered, np.roll(centered, -1, axis=0)).sum(axis=0)


@ti.data_oriented
class InflatedCanopy(XPBDCloth):
    """Release a bundled canopy and blend its constraints to the open shape."""

    def __init__(self, scene, *, extra_edges, effects=None, **kwargs):
        self.scene = scene
        super().__init__(
            scene.rest_positions, scene.initial_positions, scene.triangles, scene.masses,
            scene.pinned_indices, extra_edges=extra_edges,
            gravity=scene.gravity, damping=scene.material.damping,
            drag_k=0.5 * scene.material.air_density * scene.material.drag_coefficient,
            kinematic_pins=True, max_velocity=60., **kwargs,
        )
        self.positions = scene.initial_positions.copy()
        self.velocities = np.zeros_like(self.positions)
        self.pin_velocities = np.zeros_like(scene.pin_positions)
        self.pressure_ti = ti.field(ti.f32, shape=())
        self.effects = effects if effects is not None else InflationEffects()
        fabric = np.unique(self.triangles)
        rim = np.intersect1d(fabric, extra_edges)
        if len(rim) < 3:
            raise ValueError("Inflation requires suspension lines attached around the canopy rim")
        rest_rim = self.rest_positions[rim]
        centered = rest_rim - rest_rim.mean(axis=0)
        order = np.argsort(np.arctan2(-centered[:, 2], centered[:, 0]))
        self.rim = rim[order]
        self.rest_area = np.linalg.norm(_rim_area_vector(rest_rim[order]))
        self.rest_spread = np.linalg.norm(centered)
        height = self.rest_positions[:, 1] - rest_rim[:, 1].mean()
        self.vent = fabric[np.isclose(height[fabric], height[fabric].max())]
        self.rest_rise = float(height[self.vent].mean())
        if self.rest_area <= 0 or self.rest_rise <= 0:
            raise ValueError("Inflation requires a raised canopy with an open rim")

        self.packed_positions = scene.initial_positions.copy()
        rim_center = self.packed_positions[self.rim].mean(axis=0)
        packed_scale = np.array([PACKED_WIDTH, PACKED_HEIGHT, PACKED_WIDTH])
        fabric_positions = self.packed_positions[fabric] - rim_center
        across = fabric_positions[:, 0]
        fold_phase = PACK_PLEATS * (across - across.min()) / np.ptp(across)
        pleats = 1. - np.abs(2. * (fold_phase % 1.) - 1.)
        packed_fabric = fabric_positions * packed_scale
        # Gather the fabric into accordion pleats while keeping the mesh connected.
        packed_fabric[:, 1] += PACK_PLEAT_DEPTH * pleats
        self.packed_positions[fabric] = rim_center + packed_fabric
        anchor_center = scene.pin_positions.mean(axis=0)
        pack_base = anchor_center[1] + PACK_CLEARANCE
        self.packed_positions[fabric] += anchor_center - rim_center
        self.packed_positions[fabric, 1] += pack_base - self.packed_positions[fabric, 1].min()
        junctions = np.setdiff1d(extra_edges, np.concatenate((fabric, scene.pinned_indices)))
        self.packed_positions[junctions] = anchor_center + PACKED_WIDTH * (
            self.packed_positions[junctions] - anchor_center
        )
        self.packed_positions[junctions, 1] = anchor_center[1] + PACK_CLEARANCE / 2

        self.open_lengths = self.edge_rest.to_numpy()
        edges = self.edges.to_numpy()
        self.packed_lengths = self.open_lengths.copy()
        fabric_edges = self.edge_tension_only.to_numpy() == 0
        a, b = self.packed_positions[edges[fabric_edges]].transpose(1, 0, 2)
        self.packed_lengths[fabric_edges] = np.linalg.norm(a - b, axis=1)

        self.open_angles = self.hinge_phi.to_numpy()
        self.packed_angle_offsets = np.zeros_like(self.open_angles)
        if self.num_hinges:
            hinges = self.hinges.to_numpy()[:self.num_hinges]
            angles = np.array([signed_dihedral_numpy(*pose) for pose in self.packed_positions[hinges]])
            offsets = angles - self.open_angles[:self.num_hinges]
            self.packed_angle_offsets[:self.num_hinges] = (offsets + np.pi) % (2. * np.pi) - np.pi
        self.release_time = 0.
        self.opening = 1.

        # Face winding determines the sign of pressure in the cloth load kernel.
        a, b, c = self.rest_positions[self.triangles].transpose(1, 0, 2)
        self.outward_sign = float(np.sign(np.cross(b - a, c - a)[:, 1].sum()))
        taper = np.clip((height[fabric] / self.rest_rise - 0.50) / 0.27, 0., 1.)
        panel = (taper > 0) & (self.inverse_masses[fabric] > 0)
        crown = fabric[panel]
        taper = taper[panel]
        weights = taper**2 * (3. - 2. * taper)
        panel_mass = self.masses[crown] * weights
        panel_mass /= panel_mass.sum()
        rest_crown = self.rest_positions[crown] - panel_mass @ self.rest_positions[crown]
        self.crown_count = len(crown)
        self.crown = ti.field(ti.i32, shape=self.crown_count)
        self.crown_weights = ti.field(ti.f32, shape=self.crown_count)
        self.crown_mass = ti.field(ti.f32, shape=self.crown_count)
        self.rest_crown = ti.Vector.field(3, ti.f32, shape=self.crown_count)
        self.crown.from_numpy(crown.astype(np.int32))
        self.crown_weights.from_numpy(weights.astype(np.float32))
        self.crown_mass.from_numpy(panel_mass.astype(np.float32))
        self.rest_crown.from_numpy(rest_crown.astype(np.float32))

    def restart_deployment(self, scene_time):
        self.release_time = scene_time
        self._set_opening(0.)
        return self.packed_positions

    def _set_opening(self, opening):
        if opening != self.opening:
            self.opening = opening
            self.edge_rest.from_numpy((1. - opening) * self.packed_lengths + opening * self.open_lengths)
            angles = self.open_angles + (1. - opening) * self.packed_angle_offsets
            self.hinge_phi.from_numpy((angles + np.pi) % (2. * np.pi) - np.pi)

    def reset_coupled_state(self, positions, scene_time):
        self.reset(positions)
        self.positions[:] = positions
        self.velocities.fill(0.)
        self.pin_velocities.fill(0.)
        self.pressure_ti[None] = 0.
        self.time = scene_time

    def set_kinematic_pins(self, indices, positions, velocities, *, interpolate=False):
        # The rigid-body runner always supplies all pins, in scene order.
        self.scene.pin_positions[:] = positions
        self.pin_velocities[:] = velocities
        self._set_pin_targets(
            indices.astype(np.int32), positions.astype(np.float32),
            velocities.astype(np.float32), int(interpolate),
        )

    @ti.kernel
    def _set_pin_targets(
        self,
        indices: ti.types.ndarray(dtype=ti.i32, ndim=1),
        positions: ti.types.ndarray(dtype=ti.f32, ndim=2),
        velocities: ti.types.ndarray(dtype=ti.f32, ndim=2),
        interpolate: ti.i32,
    ):
        for row in range(indices.shape[0]):
            index = indices[row]
            position = ti.Vector([positions[row, 0], positions[row, 1], positions[row, 2]])
            velocity = ti.Vector([velocities[row, 0], velocities[row, 1], velocities[row, 2]])
            self.fixed_pos_ti[index] = position
            self.fixed_vel_ti[index] = velocity
            self.vel_ti[index] = velocity
            if interpolate == 0:
                self.pos_ti[index] = position

    def step(self, dt):
        elapsed = self.time - self.release_time
        progress = float(np.clip((elapsed - RELEASE_DELAY) / OPENING_DURATION, 0., 1.))
        self._set_opening(progress**2 * (3. - 2. * progress))
        wind = self.scene.wind.velocity(np.zeros((1, 3)), self.time)[0]
        if self.opening < 1.:
            self._pull_pack(dt, *wind, PILOT_DRAG_AREA * (1. - self.opening))
        self.pressure_ti[None] = self._pressure_from_air(wind)
        super().step(dt, wind)
        np.copyto(self.positions, self.pos_ti.to_numpy())
        np.copyto(self.velocities, self.vel_ti.to_numpy())
        self.positions[self.pinned_indices] = self.scene.pin_positions
        self.velocities[self.pinned_indices] = self.pin_velocities
        if not (np.isfinite(self.positions).all() and np.isfinite(self.velocities).all()):
            raise FloatingPointError(f"Non-finite cloth state at t={self.time:g}")

    @ti.func
    def _surface_pressure(self):
        return self.pressure_ti[None]

    @ti.kernel
    def _pull_pack(self, dt: ti.f32, wx: ti.f32, wy: ti.f32, wz: ti.f32, drag_area: ti.f32):
        # An unrendered pilot chute extracts the pack while the fabric unfolds.
        velocity = ti.Vector.zero(ti.f32, 3)
        for j in range(self.crown_count):
            velocity += self.crown_mass[j] * self.vel_ti[self.crown[j]]
        air = ti.Vector([wx, wy, wz]) - velocity
        if air.y > 0.0:
            impulse = 0.5 * self.scene.material.air_density * drag_area * air.norm() * air * dt
            for j in range(self.crown_count):
                index = self.crown[j]
                self.vel_ti[index] += self.crown_mass[j] * self.inv_ti[index] * impulse

    def _pressure_from_air(self, wind):
        if not self.effects.pressure:
            return 0.
        area_vector = _rim_area_vector(self.positions[self.rim])
        area = np.linalg.norm(area_vector)
        if area <= 1e-10:
            return 0.
        # Kinematic terminals carry the velocity of the attached payload.
        relative_air = wind - self.pin_velocities.mean(axis=0)
        intake = max(0., float(relative_air @ area_vector / area))
        opening = self.opening * min(1., area / self.rest_area)
        return self.outward_sign * 0.5 * self.scene.material.air_density * intake**2 * opening

    def _finish_step(self):
        rim = self.positions[self.rim]
        rim_center = rim.mean(axis=0)
        spread = np.linalg.norm(rim - rim_center) / self.rest_spread
        rise = np.linalg.norm(self.positions[self.vent].mean(axis=0) - rim_center) / self.rest_rise
        engage = float(np.clip(min((spread - 0.60) / 0.20, (rise - 0.85) / 0.25), 0., 1.))
        engage *= self.opening
        if engage > 0.:
            self._reinforce_crown(CROWN_MAX_CORRECTION * engage**2 * (3. - 2. * engage))

    @ti.kernel
    def _reinforce_crown(self, gain: ti.f32):
        # Fit a proper rotation to the live crown so the panel follows the cloth.
        center = ti.Vector.zero(ti.f32, 3)
        for j in range(self.crown_count):
            center += self.crown_mass[j] * self.pos_ti[self.crown[j]]
        covariance = ti.Matrix.zero(ti.f32, 3, 3)
        for j in range(self.crown_count):
            relative = self.pos_ti[self.crown[j]] - center
            covariance += self.crown_mass[j] * relative.outer_product(self.rest_crown[j])
        u, _, v = ti.svd(covariance, ti.f32)
        rotation = u @ v.transpose()
        if rotation.determinant() < 0.:
            for j in ti.static(range(3)):
                u[j, 2] = -u[j, 2]
            rotation = u @ v.transpose()
        for j in range(self.crown_count):
            index = self.crown[j]
            target = center + rotation @ self.rest_crown[j]
            self.pos_ti[index] += gain * self.crown_weights[j] * (target - self.pos_ti[index])
