"""
XPBD canopy solver, v1 — hybrid projection (Colored GS stretch + Jacobi bend),
compile-time static color-range unrolling, race-free fused substep, zero-sync
GPU stepping, and optional tension-only suspension-line constraints.
"""

import math
from typing import Optional

import numpy as np
import taichi as ti

from canopy.base import Canopy, Scene

TRI_STIFFNESS_FACTOR = 3.0 * math.sqrt(3.0) / 4.0  # EA = factor * k, regular triangulation
DEFAULT_FABRIC_EA = 1.0e5                           # N/m
EPS_D = 1.0e-4                                      # f32-safe clamp on cos(theta) away from +/-1


def stretch_compliance_from_EA(EA: float) -> float:
    """XPBD compliance alpha = 1/k [m/N] for a membrane of in-plane stiffness EA [N/m]."""
    if not (math.isfinite(EA) and EA > 0):
        raise ValueError("EA must be finite and > 0")
    return TRI_STIFFNESS_FACTOR / float(EA)


def dihedral_numpy(p1, p2, p3, p4):
    e = p2 - p1
    a = p3 - p1
    b = p4 - p1
    n1 = np.cross(e, a)
    n2 = np.cross(e, b)
    L1 = float(np.linalg.norm(n1))
    L2 = float(np.linalg.norm(n2))
    u1 = n1 / L1
    u2 = n2 / L2
    d = float(np.dot(u1, u2))
    v1 = u2 - d * u1
    v2 = u1 - d * u2
    g3 = np.cross(v1, e) / L1
    g4 = np.cross(v2, e) / L2
    g2 = np.cross(a, v1) / L1 + np.cross(b, v2) / L2
    g1 = -(g2 + g3 + g4)
    return d, (g1, g2, g3, g4), L1, L2


@ti.func
def dihedral_terms(p1, p2, p3, p4):
    e = p2 - p1
    a = p3 - p1
    b = p4 - p1
    n1 = e.cross(a)
    n2 = e.cross(b)
    L1 = n1.norm()
    L2 = n2.norm()
    d = 0.0
    g1 = ti.Vector([0.0, 0.0, 0.0])
    g2 = ti.Vector([0.0, 0.0, 0.0])
    g3 = ti.Vector([0.0, 0.0, 0.0])
    g4 = ti.Vector([0.0, 0.0, 0.0])
    if L1 > 1.0e-6 and L2 > 1.0e-6:
        u1 = n1 / L1
        u2 = n2 / L2
        d = ti.math.clamp(u1.dot(u2), -1.0 + EPS_D, 1.0 - EPS_D)
        v1 = u2 - d * u1
        v2 = u1 - d * u2
        g3 = v1.cross(e) / L1
        g4 = v2.cross(e) / L2
        g2 = a.cross(v1) / L1 + b.cross(v2) / L2
        g1 = -(g2 + g3 + g4)
    return d, g1, g2, g3, g4, L1, L2


@ti.data_oriented
class XPBDCanopy(Canopy):
    SOLVER_SETTINGS = {
        "method": "XPBD v5.3 / small-step symplectic Euler / hybrid (Colored GS stretch + Jacobi bend)",
        "reference": "Macklin et al. 2019 (small steps); Muller et al. 2007 (dihedral)",
    }

    def __init__(
        self,
        scene: Scene,
        substeps: int = 8,
        iterations: int = 2,
        fabric_EA: float = DEFAULT_FABRIC_EA,
        stretch_compliance: Optional[float] = None,
        enable_bending: bool = True,
        bending_compliance: float = 1.0e-2,
        bending_mode: str = "dihedral",   # "dihedral" or "distance"
        max_velocity: float = 60.0,
        projection: str = "hybrid",       # "hybrid", "colored", or "serial"
        jacobi_omega: float = 0.8,
        loads: str = "taichi",
        calibrate: bool = True,
        verbose: bool = True,
        extra_edges: Optional[np.ndarray] = None,
        extra_edge_compliance: float = 1.0e-5,
        extra_edges_tension_only: bool = True,
        ground_height: Optional[float] = None,
    ) -> None:
        super().__init__(scene)

        self.substeps = int(substeps)
        self.iterations = int(iterations)
        self.enable_bending = bool(enable_bending)
        self.bending_mode = bending_mode
        self.max_velocity = float(max_velocity)
        self.jacobi_omega = float(jacobi_omega)
        self.verbose = bool(verbose)
        self.has_ground = ground_height is not None
        self.ground_height = float(ground_height) if self.has_ground else 0.

        if self.substeps < 1 or self.iterations < 1:
            raise ValueError("substeps and iterations must both be >= 1")
        if projection not in ("hybrid", "colored", "serial"):
            raise ValueError("projection must be 'hybrid', 'colored', or 'serial'")
        if bending_mode not in ("dihedral", "distance"):
            raise ValueError("bending_mode must be 'dihedral' or 'distance'")
        if loads not in ("taichi", "numpy"):
            raise ValueError("loads must be 'taichi' or 'numpy'")
        if not (math.isfinite(self.max_velocity) and self.max_velocity > 0):
            raise ValueError("max_velocity must be finite and > 0")
        self.projection = projection
        self.load_mode = loads

        self.stretch_compliance = (
            stretch_compliance_from_EA(fabric_EA) if stretch_compliance is None else float(stretch_compliance)
        )
        self.bending_compliance = float(bending_compliance)
        if not (math.isfinite(self.stretch_compliance) and self.stretch_compliance >= 0):
            raise ValueError("stretch_compliance must be finite and >= 0")
        if not (math.isfinite(self.bending_compliance) and self.bending_compliance >= 0):
            raise ValueError("bending_compliance must be finite and >= 0")

        # ---- rest mesh, masses, pins ----
        self.rest_positions = np.asarray(
            self._get_array_from_scene(scene, ("rest_positions", "rest_vertices", "X", "rest_pos")),
            dtype=np.float64,
        )
        self.triangles = np.asarray(
            self._get_array_from_scene(scene, ("triangles", "faces", "tris")), dtype=np.int32
        )
        inv = np.asarray(
            self._get_array_from_scene(scene, ("inverse_masses", "inv_masses", "inv_mass"), allow_masses=True),
            dtype=np.float64,
        ).reshape(-1)
        self._validate_mesh(self.rest_positions, self.triangles)
        n = len(self.rest_positions)
        if inv.shape != (n,) or not np.all(np.isfinite(inv)) or np.any(inv < 0):
            raise ValueError("inverse masses must have shape (N,) and be finite and non-negative")

        pins = self._find_optional_pins(scene)
        if pins is not None:
            pins = np.asarray(pins, dtype=np.int64).reshape(-1)
            if pins.size and (pins.min() < 0 or pins.max() >= n):
                raise ValueError("pin index outside vertex range")
            inv = inv.copy()
            inv[pins] = 0.0
        self.inverse_masses = inv

        true_m = None
        for obj in (scene, self):
            if getattr(obj, "masses", None) is not None:
                true_m = np.asarray(obj.masses, dtype=np.float64).reshape(-1)
                break
        if true_m is None:
            true_m = np.where(inv > 0.0, 1.0 / np.maximum(inv, 1e-300), 0.0)
        if true_m.shape != (n,):
            raise ValueError("masses must have shape (N,)")
        self.masses = true_m

        self.positions = np.asarray(self.positions, dtype=np.float64).copy()
        self.velocities = np.asarray(self.velocities, dtype=np.float64).copy()
        if self.positions.shape != (n, 3) or self.velocities.shape != (n, 3):
            raise ValueError("positions and velocities must both have shape (N, 3)")
        if not (np.all(np.isfinite(self.positions)) and np.all(np.isfinite(self.velocities))):
            raise ValueError("initial state contains NaN or infinity")
        self._fixed_positions = self.positions.copy()

        self.num_verts = n
        self.num_tris = len(self.triangles)
        self._buf_pos_f32 = np.empty((n, 3), dtype=np.float32)
        self._buf_vel_f32 = np.empty((n, 3), dtype=np.float32)

        # GPU-resident state flags (sync_cpu=True by default for unit tests / harness)
        self.sync_cpu = True
        self._gpu_dirty = True
        self._interpolate_pins = False

        # ---- topology and colouring ----
        edges, rest_len, hinges, phi0 = self._build_topology(self.rest_positions, self.triangles)
        edge_comp = np.full(len(edges), self.stretch_compliance, dtype=np.float32)
        edge_tension_only = np.zeros(len(edges), dtype=np.int32)

        if self.enable_bending and self.bending_mode == "distance" and len(hinges) > 0:
            bend_edges = hinges[:, [2, 3]]
            bend_len = np.linalg.norm(
                self.rest_positions[bend_edges[:, 0]] - self.rest_positions[bend_edges[:, 1]], axis=1
            )
            valid = bend_len > 1e-10
            bend_edges = bend_edges[valid]
            bend_len = bend_len[valid]
            edges = np.vstack([edges, bend_edges])
            rest_len = np.concatenate([rest_len, bend_len])
            edge_comp = np.concatenate([edge_comp, np.full(len(bend_edges), self.bending_compliance, np.float32)])
            edge_tension_only = np.concatenate([edge_tension_only, np.zeros(len(bend_edges), np.int32)])
            hinges = np.zeros((0, 4), dtype=np.int32)
            phi0 = np.zeros(0, dtype=np.float64)

        # Optional suspension lines / riser cables
        self.num_extra_edges = 0
        if extra_edges is not None:
            ex = np.asarray(extra_edges, dtype=np.int32).reshape(-1, 2)
            if len(ex) > 0:
                if ex.min() < 0 or ex.max() >= n:
                    raise ValueError("extra_edges index outside vertex range")
                ex_len = np.linalg.norm(self.rest_positions[ex[:, 0]] - self.rest_positions[ex[:, 1]], axis=1)
                valid = ex_len > 1e-10
                ex = ex[valid]
                ex_len = ex_len[valid]
                if len(ex) > 0:
                    self.num_extra_edges = len(ex)
                    edges = np.vstack([edges, ex])
                    rest_len = np.concatenate([rest_len, ex_len])
                    edge_comp = np.concatenate([edge_comp, np.full(len(ex), float(extra_edge_compliance), np.float32)])
                    t_flag = 1 if extra_edges_tension_only else 0
                    edge_tension_only = np.concatenate([edge_tension_only, np.full(len(ex), t_flag, np.int32)])

        self.num_edges = len(edges)
        self.num_hinges = len(hinges) if (self.enable_bending and self.bending_mode == "dihedral") else 0
        if self.num_edges == 0:
            raise ValueError("mesh has no structural edges")

        if projection in ("colored", "hybrid"):
            e_order, self.edge_ranges = colour_order(edges, n)
            edges = edges[e_order]
            rest_len = rest_len[e_order]
            edge_comp = edge_comp[e_order]
            edge_tension_only = edge_tension_only[e_order]
            if projection == "colored" and self.num_hinges:
                h_order, self.hinge_ranges = colour_order(hinges, n)
                hinges, phi0 = hinges[h_order], phi0[h_order]
            else:
                self.hinge_ranges = [(0, self.num_hinges)] if self.num_hinges else []
        else:
            self.edge_ranges = [(0, self.num_edges)]
            self.hinge_ranges = [(0, self.num_hinges)] if self.num_hinges else []

        self.n_ecol = len(self.edge_ranges)
        self.n_hcol = len(self.hinge_ranges)

        # ---- Taichi fields ----
        nh = max(1, self.num_hinges)
        nt = max(1, self.num_tris)

        self.pos_ti = ti.Vector.field(3, ti.f32, shape=n)
        self.prev_ti = ti.Vector.field(3, ti.f32, shape=n)
        self.vel_ti = ti.Vector.field(3, ti.f32, shape=n)
        self.inv_ti = ti.field(ti.f32, shape=n)
        self.mass_ti = ti.field(ti.f32, shape=n)
        self.fx = ti.field(ti.f32, shape=n)
        self.fy = ti.field(ti.f32, shape=n)
        self.fz = ti.field(ti.f32, shape=n)
        self.tri_ti = ti.Vector.field(3, ti.i32, shape=nt)
        self.tri_force = ti.Vector.field(3, ti.f32, shape=nt)

        # Jacobi accumulators (used for dihedral bending in hybrid mode)
        self.dx_ti = ti.Vector.field(3, ti.f32, shape=n)
        self.dcount_ti = ti.field(ti.i32, shape=n)

        self.edges = ti.Vector.field(2, ti.i32, shape=self.num_edges)
        self.edge_rest = ti.field(ti.f32, shape=self.num_edges)
        self.edge_comp = ti.field(ti.f32, shape=self.num_edges)
        self.edge_tension_only = ti.field(ti.i32, shape=self.num_edges)
        self.edge_lambda = ti.field(ti.f32, shape=self.num_edges)
        self.hinges = ti.Vector.field(4, ti.i32, shape=nh)
        self.hinge_phi = ti.field(ti.f32, shape=nh)
        self.hinge_comp = ti.field(ti.f32, shape=nh)
        self.hinge_lambda = ti.field(ti.f32, shape=nh)
        self.fixed_pos_ti = ti.Vector.field(3, ti.f32, shape=n)
        self.fixed_vel_ti = ti.Vector.field(3, ti.f32, shape=n)

        self.inv_ti.from_numpy(inv.astype(np.float32))
        self.mass_ti.from_numpy(self.masses.astype(np.float32))
        self.fixed_pos_ti.from_numpy(self._fixed_positions.astype(np.float32))
        self.fixed_vel_ti.from_numpy(self.pin_velocities.astype(np.float32))
        tri_pad = np.zeros((nt, 3), np.int32)
        tri_pad[: self.num_tris] = self.triangles
        self.tri_ti.from_numpy(tri_pad)
        self.edges.from_numpy(edges.astype(np.int32))
        self.edge_rest.from_numpy(rest_len.astype(np.float32))
        self.edge_comp.from_numpy(edge_comp.astype(np.float32))
        self.edge_tension_only.from_numpy(edge_tension_only.astype(np.int32))
        self.edge_lambda.from_numpy(np.zeros(self.num_edges, np.float32))

        hin_pad = np.zeros((nh, 4), np.int32)
        phi_pad = np.zeros(nh, np.float32)
        if self.num_hinges:
            hin_pad[: self.num_hinges] = hinges[: self.num_hinges]
            phi_pad[: self.num_hinges] = phi0[: self.num_hinges]
        self.hinges.from_numpy(hin_pad)
        self.hinge_phi.from_numpy(phi_pad)
        self.hinge_comp.from_numpy(np.full(nh, self.bending_compliance, np.float32))
        self.hinge_lambda.from_numpy(np.zeros(nh, np.float32))

        # vertex -> incident triangle CSR
        vt = [[] for _ in range(n)]
        for t_id, (a, b, c) in enumerate(self.triangles):
            vt[a].append(t_id)
            vt[b].append(t_id)
            vt[c].append(t_id)
        vt_ptr = np.concatenate(([0], np.cumsum([len(x) for x in vt]))).astype(np.int32)
        vt_idx = np.asarray([t_id for x in vt for t_id in x] or [0], dtype=np.int32)
        self.vt_ptr = ti.field(ti.i32, shape=n + 1)
        self.vt_idx = ti.field(ti.i32, shape=len(vt_idx))
        self.vt_ptr.from_numpy(vt_ptr)
        self.vt_idx.from_numpy(vt_idx)

        # ---- shared loads calibration ----
        self.drag_k = 0.0
        self.gravity_vec = np.asarray(getattr(scene, "gravity", (0.0, -9.81, 0.0)), dtype=np.float64)
        self.calibration = {}
        if self.load_mode == "taichi" and calibrate:
            if not self._calibrate_loads():
                self.load_mode = "numpy"
        elif self.load_mode == "taichi":
            self.load_mode = "numpy"

        self._cached_damping = self._damping()

        if self.verbose:
            extra_str = f" (+{self.num_extra_edges} lines)" if self.num_extra_edges else ""
            print(
                f"[XPBD v5.3] {self.num_verts} verts, {self.num_tris} tris, {self.num_edges} edges{extra_str} "
                f"({self.n_ecol} colors), {self.num_hinges} hinges | {self.substeps} substeps x {self.iterations} iter | "
                f"projection={self.projection} | bending={self.bending_mode} | loads={self.load_mode}"
            )

    def solver_settings(self) -> dict:
        return {
            "method": self.SOLVER_SETTINGS["method"],
            "substeps": self.substeps,
            "iterations": self.iterations,
            "stretch_compliance_m_per_N": self.stretch_compliance,
            "implied_fabric_EA_N_per_m": TRI_STIFFNESS_FACTOR / self.stretch_compliance,
            "enable_bending": self.enable_bending,
            "bending_mode": self.bending_mode,
            "bending_compliance": self.bending_compliance,
            "max_velocity_m_s": self.max_velocity,
            "projection": self.projection,
            "loads": self.load_mode,
            "extra_edges": self.num_extra_edges,
            "drag_k_calibrated": self.drag_k,
            "gravity_calibrated": self.gravity_vec.tolist(),
            **self.calibration,
        }

    # ------------------------------------------------------------------
    # Scene access helpers
    # ------------------------------------------------------------------
    def _get_array_from_scene(self, scene, names, allow_masses=False):
        for obj in (self, scene):
            for name in names:
                if hasattr(obj, name):
                    value = getattr(obj, name)
                    if value is not None:
                        return np.asarray(value)
        if allow_masses:
            for obj in (self, scene):
                if hasattr(obj, "masses"):
                    masses = np.asarray(obj.masses, dtype=np.float64).reshape(-1)
                    if np.any(masses < 0) or not np.all(np.isfinite(masses)):
                        raise ValueError("masses must be finite and non-negative")
                    return np.divide(1.0, masses, out=np.zeros_like(masses), where=masses > 0.0)
        raise AttributeError(f"Could not find Scene/Canopy data among {names}")

    def _find_optional_pins(self, scene):
        for obj in (self, scene):
            for name in ("pins", "pinned_vertices", "fixed_vertices"):
                if hasattr(obj, name):
                    value = getattr(obj, name)
                    if value is not None:
                        return value
        return None

    def reset_coupled_state(self, positions, scene_time):
        self.positions[:] = positions
        self.velocities.fill(0.)
        self.pin_velocities.fill(0.)
        self.time = scene_time
        self._fixed_positions[:] = positions
        init = positions.astype(np.float32)
        self.pos_ti.from_numpy(init)
        self.prev_ti.from_numpy(init)
        self.vel_ti.fill(0.)
        self.edge_lambda.fill(0.)
        self.hinge_lambda.fill(0.)
        self._gpu_dirty = False
        self._interpolate_pins = False

    def set_kinematic_pins(self, indices, positions, velocities=None, *, interpolate=False):
        """Set pinned targets, optionally reaching them over the next cloth step."""
        indices = np.asarray(indices)
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("indices must be a one-dimensional integer array")
        indices = indices.astype(np.int64, copy=False)
        if (indices.size and (indices.min() < 0 or indices.max() >= self.num_verts)):
            raise ValueError("pin index outside vertex range")
        if len(np.unique(indices)) != len(indices):
            raise ValueError("pin indices must be unique")
        if np.any(self.inverse_masses[indices] != 0.0):
            raise ValueError("kinematic pins must have zero inverse mass")
        pin_slots = {int(index): slot for slot, index in
                     enumerate(self.scene.pinned_indices)}
        if any(int(index) not in pin_slots for index in indices):
            raise ValueError("kinematic pins must be listed in scene.pinned_indices")

        positions = np.asarray(positions, dtype=np.float64)
        if positions.shape != (len(indices), 3) or not np.isfinite(positions).all():
            raise ValueError("positions must be a finite array with shape (len(indices), 3)")
        if velocities is None:
            velocities = np.zeros_like(positions)
        else:
            velocities = np.asarray(velocities, dtype=np.float64)
            if velocities.shape != positions.shape or not np.isfinite(velocities).all():
                raise ValueError("velocities must be a finite array matching positions")

        self._fixed_positions[indices] = positions
        self.pin_velocities[indices] = velocities
        self.positions[indices] = positions
        self.velocities[indices] = velocities
        for index, position in zip(indices, positions):
            self.scene.pin_positions[pin_slots[int(index)]] = position
        self._set_pin_fields(indices.astype(np.int32), positions.astype(np.float32),
                             velocities.astype(np.float32), int(interpolate))
        self._interpolate_pins |= interpolate

    @ti.kernel
    def _set_pin_fields(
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

    @staticmethod
    def _validate_mesh(rest, triangles):
        if rest.ndim != 2 or rest.shape[1] != 3 or len(rest) < 3:
            raise ValueError("rest_positions must have shape (N, 3), N >= 3")
        if triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) < 1:
            raise ValueError("triangles must have shape (F, 3), F >= 1")
        if not np.all(np.isfinite(rest)):
            raise ValueError("rest mesh contains NaN or infinity")
        if triangles.min() < 0 or triangles.max() >= len(rest):
            raise ValueError("triangle index outside vertex range")
        if np.any((triangles[:, 0] == triangles[:, 1]) | (triangles[:, 1] == triangles[:, 2]) | (triangles[:, 2] == triangles[:, 0])):
            raise ValueError("mesh contains a triangle with repeated vertex indices")
        tp = rest[triangles]
        dA = np.linalg.norm(np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0]), axis=1)
        scale = max(float(np.ptp(rest, axis=0).max()), 1.0)
        if np.any(dA <= 1.0e-12 * scale * scale):
            raise ValueError("mesh contains degenerate or near-zero-area triangles")
        if len(np.unique(np.sort(triangles, axis=1), axis=0)) != len(triangles):
            raise ValueError("mesh contains duplicate triangles")

    @staticmethod
    def _build_topology(rest, triangles):
        emap = {}
        for a, b, c in triangles:
            for u, v, o in ((a, b, c), (b, c, a), (c, a, b)):
                key = (min(int(u), int(v)), max(int(u), int(v)))
                emap.setdefault(key, []).append(int(o))
        for key, opp in emap.items():
            if len(opp) > 2:
                raise ValueError(f"non-manifold edge {key} has {len(opp)} incident faces")
        keys = sorted(emap)
        edges = np.asarray(keys, dtype=np.int32).reshape(-1, 2)
        rest_len = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
        if np.any(rest_len <= 1e-10):
            raise ValueError("mesh contains zero-length structural edges")
        hinge_rows = [(k[0], k[1], emap[k][0], emap[k][1]) for k in keys if len(emap[k]) == 2]
        hinges = np.asarray(hinge_rows, dtype=np.int32).reshape(-1, 4)
        phi0 = np.zeros(len(hinges), np.float64)
        for h, (i1, i2, i3, i4) in enumerate(hinges):
            d, *_ = dihedral_numpy(rest[i1], rest[i2], rest[i3], rest[i4])
            phi0[h] = math.acos(min(max(d, -1.0 + EPS_D), 1.0 - EPS_D))
        return edges, rest_len, hinges, phi0

    def _damping(self):
        for obj in (self, getattr(self, "scene", None)):
            if obj is None:
                continue
            material = getattr(obj, "material", None)
            if material is not None and hasattr(material, "damping"):
                value = float(material.damping)
                if math.isfinite(value) and value >= 0.0:
                    return value
            for name in ("damping", "velocity_damping"):
                if hasattr(obj, name):
                    value = float(getattr(obj, name))
                    if math.isfinite(value) and value >= 0.0:
                        return value
        return 0.3

    # ------------------------------------------------------------------
    # Shared loads calibration
    # ------------------------------------------------------------------
    def _drag_basis_numpy(self, p, v, t):
        F = self.triangles
        q = p[F]
        cr = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        A2 = np.linalg.norm(cr, axis=1)
        mask = A2 > 1e-14
        n = np.zeros_like(cr)
        n[mask] = cr[mask] / A2[mask, None]
        A = 0.5 * A2
        vc = v[F].mean(axis=1)
        w = np.asarray(self.scene.wind.velocity(p[:1], t)[0], dtype=np.float64)
        un = np.einsum("ij,ij->i", w[None] - vc, n)
        Fd = (A * np.abs(un) * un)[:, None] * n
        out = np.zeros_like(p)
        np.add.at(out, F.ravel(), np.repeat(Fd / 3.0, 3, axis=0))
        return out

    def _calibrate_loads(self) -> bool:
        try:
            rng = np.random.default_rng(12345)
            free = self.inverse_masses > 0.0
            idx = np.where(free)[0]
            span = max(float(np.ptp(self.positions, axis=0).max()), 1.0)
            rows, rhs = [], []
            for t in (0.0, 0.37, 1.1, 2.3):
                p = self.positions + rng.normal(0.0, 0.02 * span, size=self.positions.shape)
                v = rng.normal(0.0, 1.0, size=self.positions.shape)
                fb = np.asarray(self.external_forces(positions=p, velocities=v, time=t), dtype=np.float64)
                D = self._drag_basis_numpy(p, v, t)
                m = self.masses
                for c in range(3):
                    gcol = np.zeros((len(idx), 3))
                    gcol[:, c] = 1.0
                    rows.append(np.column_stack([D[idx, c], m[idx, None] * gcol]))
                    rhs.append(fb[idx, c])
            A = np.vstack(rows)
            b = np.concatenate(rhs)
            x, *_ = np.linalg.lstsq(A, b, rcond=None)
            rel = float(np.linalg.norm(A @ x - b) / max(np.linalg.norm(b), 1e-30))
            self.drag_k = float(x[0])
            self.gravity_vec = np.asarray(x[1:4], dtype=np.float64)
            self.calibration["load_fit_relative_residual"] = rel

            p = self.positions + rng.normal(0.0, 0.02 * span, size=self.positions.shape)
            v = rng.normal(0.0, 1.0, size=self.positions.shape)
            fb = np.asarray(self.external_forces(positions=p, velocities=v, time=0.9), dtype=np.float64)
            ft = self._taichi_loads_numpy(p, v, 0.9)
            parity = float(np.linalg.norm(ft[free] - fb[free]) / max(np.linalg.norm(fb[free]), 1e-30))
            self.calibration["load_parity_relative_error"] = parity

            ok = (rel < 1e-3) and (parity < 1e-4) and (self.drag_k > 0.0)
            if self.verbose:
                if ok:
                    print(
                        f"[XPBD v5.3] calibrated drag k={self.drag_k:.5g}, "
                        f"gravity={np.round(self.gravity_vec, 5).tolist()}, "
                        f"fit residual {rel:.1e}, Taichi parity {parity:.1e}"
                    )
                else:
                    print(f"[XPBD v5.3] load calibration failed (fit {rel:.2e}, parity {parity:.2e}); using NumPy loads.")
            return ok
        except TypeError:
            if self.verbose:
                print("[XPBD v5.3] base external_forces does not accept (positions, velocities, time); using NumPy loads.")
            return False

    def _taichi_loads_numpy(self, p, v, t):
        self.pos_ti.from_numpy(p.astype(np.float32))
        self.vel_ti.from_numpy(v.astype(np.float32))
        self._evaluate_taichi_loads(t)
        return np.column_stack([self.fx.to_numpy(), self.fy.to_numpy(), self.fz.to_numpy()]).astype(np.float64)

    def _evaluate_taichi_loads(self, t):
        w = np.asarray(self.scene.wind.velocity(np.zeros((1, 3)), t)[0], dtype=np.float64)
        g = self.gravity_vec
        self._k_loads_only(
            float(w[0]), float(w[1]), float(w[2]), float(self.drag_k),
            float(g[0]), float(g[1]), float(g[2]),
        )

    # ------------------------------------------------------------------
    # Taichi kernels
    # ------------------------------------------------------------------
    @ti.func
    def _tri_load(
        self, t: ti.i32, wx: ti.f32, wy: ti.f32, wz: ti.f32, k: ti.f32, pressure: ti.f32,
    ):
        a = self.tri_ti[t][0]
        b = self.tri_ti[t][1]
        c = self.tri_ti[t][2]
        pa = self.pos_ti[a]
        cr = (self.pos_ti[b] - pa).cross(self.pos_ti[c] - pa)
        A2 = cr.norm()
        out = ti.Vector([0.0, 0.0, 0.0])
        if A2 > 1.0e-14:
            n = cr / A2
            A = 0.5 * A2
            vc = (self.vel_ti[a] + self.vel_ti[b] + self.vel_ti[c]) / 3.0
            un = (ti.Vector([wx, wy, wz]) - vc).dot(n)
            out = (A * (k * ti.abs(un) * un + pressure)) * n
        return out

    @ti.kernel
    def _k_loads_only(self, wx: ti.f32, wy: ti.f32, wz: ti.f32, k: ti.f32, gx: ti.f32, gy: ti.f32, gz: ti.f32):
        for t in range(self.num_tris):
            self.tri_force[t] = self._tri_load(t, wx, wy, wz, k, 0.0) / 3.0
        for i in range(self.num_verts):
            f = ti.Vector([gx, gy, gz]) * self.mass_ti[i]
            for kk in range(self.vt_ptr[i], self.vt_ptr[i + 1]):
                f += self.tri_force[self.vt_idx[kk]]
            self.fx[i] = f[0]
            self.fy[i] = f[1]
            self.fz[i] = f[2]

    @ti.func
    def _recover_free_vertex(self, i: ti.i32, inv_h: ti.f32, vmax: ti.f32):
        position = self.pos_ti[i]
        previous = self.prev_ti[i]
        if ti.static(self.has_ground):
            if position.y < self.ground_height:
                # Inelastic contact with some tangential friction. Position and
                # recovered velocity must agree before the next XPBD substep.
                position = previous + 0.8 * (position - previous)
                position.y = self.ground_height
                previous.y = self.ground_height
                self.pos_ti[i] = position
        velocity = (position - previous) * inv_h
        speed = velocity.norm()
        if speed > vmax:
            velocity *= vmax / speed
        self.vel_ti[i] = velocity

    @ti.kernel
    def _k_recover_and_pins(self, inv_h: ti.f32, vmax: ti.f32, finish_pins: ti.i32):
        for i in range(self.num_verts):
            if self.inv_ti[i] > 0.0:
                self._recover_free_vertex(i, inv_h, vmax)
            elif finish_pins:
                self.pos_ti[i] = self.fixed_pos_ti[i]
                self.vel_ti[i] = self.fixed_vel_ti[i]

    @ti.kernel
    def _k_substep_fused(
        self, h: ti.f32, damp: ti.f32, vmax: ti.f32, inv_hprev: ti.f32,
        do_recover: ti.i32, do_taichi_loads: ti.i32, pin_fraction: ti.f32,
        wx: ti.f32, wy: ti.f32, wz: ti.f32, k: ti.f32,
        gx: ti.f32, gy: ti.f32, gz: ti.f32, pressure: ti.f32,
    ):
        if do_recover == 1:
            for i in range(self.num_verts):
                if self.inv_ti[i] > 0.0:
                    self._recover_free_vertex(i, inv_hprev, vmax)

        if do_taichi_loads == 1:
            for t in range(self.num_tris):
                self.tri_force[t] = self._tri_load(t, wx, wy, wz, k, pressure) / 3.0

        for i in range(self.num_verts):
            w = self.inv_ti[i]
            self.prev_ti[i] = self.pos_ti[i]
            if w > 0.0:
                f = ti.Vector([self.fx[i], self.fy[i], self.fz[i]])
                if do_taichi_loads == 1:
                    f = ti.Vector([gx, gy, gz]) * self.mass_ti[i]
                    for kk in range(self.vt_ptr[i], self.vt_ptr[i + 1]):
                        f += self.tri_force[self.vt_idx[kk]]
                v = (self.vel_ti[i] + h * w * f) * damp
                s = v.norm()
                if s > vmax:
                    v *= vmax / s
                self.vel_ti[i] = v
                self.pos_ti[i] += h * v
            else:
                self.pos_ti[i] += pin_fraction * (self.fixed_pos_ti[i] - self.pos_ti[i])
                self.vel_ti[i] = self.fixed_vel_ti[i]

        for idx in range(ti.max(self.num_edges, self.num_hinges)):
            if idx < self.num_edges:
                self.edge_lambda[idx] = 0.0
            if idx < self.num_hinges:
                self.hinge_lambda[idx] = 0.0

    @ti.func
    def _edge_proj(self, e: ti.i32, inv_h2: ti.f32):
        i = self.edges[e][0]
        j = self.edges[e][1]
        wi = self.inv_ti[i]
        wj = self.inv_ti[j]
        wsum = wi + wj
        if wsum > 1.0e-12:
            d = self.pos_ti[i] - self.pos_ti[j]
            L = d.norm()
            if L > 1.0e-9:
                C = L - self.edge_rest[e]
                if self.edge_tension_only[e] == 0 or C > 0.0:
                    g = d / L
                    alpha = self.edge_comp[e] * inv_h2
                    lam = self.edge_lambda[e]
                    dl = (-C - alpha * lam) / (wsum + alpha)
                    self.edge_lambda[e] = lam + dl
                    self.pos_ti[i] += wi * dl * g
                    self.pos_ti[j] -= wj * dl * g

    @ti.func
    def _bend_proj(self, b: ti.i32, inv_h2: ti.f32):
        i1 = self.hinges[b][0]
        i2 = self.hinges[b][1]
        i3 = self.hinges[b][2]
        i4 = self.hinges[b][3]
        w1 = self.inv_ti[i1]
        w2 = self.inv_ti[i2]
        w3 = self.inv_ti[i3]
        w4 = self.inv_ti[i4]
        if w1 + w2 + w3 + w4 > 1.0e-12:
            d, g1, g2, g3, g4, L1, L2 = dihedral_terms(
                self.pos_ti[i1], self.pos_ti[i2], self.pos_ti[i3], self.pos_ti[i4]
            )
            if L1 > 1.0e-6 and L2 > 1.0e-6:
                s = ti.sqrt(ti.max(1.0 - d * d, 0.0))
                if s > 1.0e-3:
                    wsum = (w1 * g1.dot(g1) + w2 * g2.dot(g2) + w3 * g3.dot(g3) + w4 * g4.dot(g4)) / (s * s)
                    C = ti.acos(d) - self.hinge_phi[b]
                    alpha = self.hinge_comp[b] * inv_h2
                    lam = self.hinge_lambda[b]
                    denom = wsum + alpha
                    if denom > 1.0e-20:
                        dl = (-C - alpha * lam) / denom
                        self.hinge_lambda[b] = lam + dl
                        inv_s = -dl / s
                        self.pos_ti[i1] += w1 * inv_s * g1
                        self.pos_ti[i2] += w2 * inv_s * g2
                        self.pos_ti[i3] += w3 * inv_s * g3
                        self.pos_ti[i4] += w4 * inv_s * g4

    @ti.kernel
    def _k_constraints_hybrid(self, inv_h2: ti.f32, omega: ti.f32, iters: ti.template()):
        for _ in ti.static(range(iters)):
            # 1. Stretch & cable edges: compile-time (start, count) -> ZERO GPU->CPU syncs
            for start, count in ti.static(self.edge_ranges):
                for k in range(count):
                    self._edge_proj(start + k, inv_h2)

            # 2. Dihedral bending: Jacobi (isolated from stretch)
            if ti.static(self.num_hinges > 0):
                for i in range(self.num_verts):
                    self.dx_ti[i] = ti.Vector([0.0, 0.0, 0.0])
                    self.dcount_ti[i] = 0

                for b in range(self.num_hinges):
                    i1 = self.hinges[b][0]
                    i2 = self.hinges[b][1]
                    i3 = self.hinges[b][2]
                    i4 = self.hinges[b][3]
                    w1 = self.inv_ti[i1]
                    w2 = self.inv_ti[i2]
                    w3 = self.inv_ti[i3]
                    w4 = self.inv_ti[i4]
                    if w1 + w2 + w3 + w4 > 1.0e-12:
                        d, g1, g2, g3, g4, L1, L2 = dihedral_terms(
                            self.pos_ti[i1], self.pos_ti[i2], self.pos_ti[i3], self.pos_ti[i4]
                        )
                        if L1 > 1.0e-6 and L2 > 1.0e-6:
                            s = ti.sqrt(ti.max(1.0 - d * d, 0.0))
                            if s > 1.0e-3:
                                wsum = (w1 * g1.dot(g1) + w2 * g2.dot(g2) + w3 * g3.dot(g3) + w4 * g4.dot(g4)) / (s * s)
                                C = ti.acos(d) - self.hinge_phi[b]
                                alpha = self.hinge_comp[b] * inv_h2
                                lam = self.hinge_lambda[b]
                                denom = wsum + alpha
                                if denom > 1.0e-20:
                                    dl = (-C - alpha * lam) / denom
                                    self.hinge_lambda[b] = lam + 0.25 * dl
                                    inv_s = -dl / s
                                    if w1 > 0.0:
                                        ti.atomic_add(self.dx_ti[i1], w1 * inv_s * g1)
                                        ti.atomic_add(self.dcount_ti[i1], 1)
                                    if w2 > 0.0:
                                        ti.atomic_add(self.dx_ti[i2], w2 * inv_s * g2)
                                        ti.atomic_add(self.dcount_ti[i2], 1)
                                    if w3 > 0.0:
                                        ti.atomic_add(self.dx_ti[i3], w3 * inv_s * g3)
                                        ti.atomic_add(self.dcount_ti[i3], 1)
                                    if w4 > 0.0:
                                        ti.atomic_add(self.dx_ti[i4], w4 * inv_s * g4)
                                        ti.atomic_add(self.dcount_ti[i4], 1)

                for i in range(self.num_verts):
                    cnt = self.dcount_ti[i]
                    if cnt > 0:
                        self.pos_ti[i] += (omega / ti.cast(cnt, ti.f32)) * self.dx_ti[i]

    @ti.kernel
    def _k_constraints_colored(self, inv_h2: ti.f32, iters: ti.template()):
        for _ in ti.static(range(iters)):
            for start, count in ti.static(self.edge_ranges):
                for k in range(count):
                    self._edge_proj(start + k, inv_h2)
            for start, count in ti.static(self.hinge_ranges):
                for k in range(count):
                    self._bend_proj(start + k, inv_h2)

    @ti.kernel
    def _k_constraints_serial(self, inv_h2: ti.f32, iters: ti.template()):
        for _ in ti.static(range(iters)):
            for start, count in ti.static(self.edge_ranges):
                ti.loop_config(serialize=True)
                for k in range(count):
                    self._edge_proj(start + k, inv_h2)
            for start, count in ti.static(self.hinge_ranges):
                ti.loop_config(serialize=True)
                for k in range(count):
                    self._bend_proj(start + k, inv_h2)

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def _numpy_loads_into_fields(self, t):
        p = self.pos_ti.to_numpy().astype(np.float64)
        v = self.vel_ti.to_numpy().astype(np.float64)
        f = np.asarray(self.external_forces(positions=p, velocities=v, time=t), dtype=np.float64)
        if f.shape != (self.num_verts, 3) or not np.all(np.isfinite(f)):
            raise FloatingPointError("external_forces returned a bad array")
        self.fx.from_numpy(f[:, 0].astype(np.float32))
        self.fy.from_numpy(f[:, 1].astype(np.float32))
        self.fz.from_numpy(f[:, 2].astype(np.float32))

    def _before_substeps(self, dt, wind):
        pass

    def _surface_pressure(self, wind):
        return 0.0

    def _project_shape(self):
        pass

    def _step(self, dt: float):
        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0.0:
            return

        if self._gpu_dirty:
            p0 = np.asarray(self.positions, dtype=np.float64)
            v0 = np.asarray(self.velocities, dtype=np.float64)
            if p0.shape != (self.num_verts, 3) or v0.shape != (self.num_verts, 3):
                raise ValueError("public positions/velocities changed shape")
            np.copyto(self._buf_pos_f32, p0, casting="unsafe")
            np.copyto(self._buf_vel_f32, v0, casting="unsafe")
            self.pos_ti.from_numpy(self._buf_pos_f32)
            self.vel_ti.from_numpy(self._buf_vel_f32)
            self._gpu_dirty = False

        h = dt / self.substeps
        inv_h = 1.0 / h
        inv_h2 = inv_h * inv_h
        damp = math.exp(-self._cached_damping * h)
        g = self.gravity_vec
        k = float(self.drag_k)
        t0 = float(self.time)
        taichi_loads = self.load_mode == "taichi"

        if taichi_loads:
            w = np.asarray(self.scene.wind.velocity(np.zeros((1, 3)), t0)[0], dtype=np.float64)
            wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
            gx, gy, gz = float(g[0]), float(g[1]), float(g[2])
            self._before_substeps(dt, w)
            pressure = self._surface_pressure(w)

        for s in range(self.substeps):
            pin_fraction = 1. / (self.substeps - s) if self._interpolate_pins else 0.
            if taichi_loads:
                self._k_substep_fused(
                    h, damp, self.max_velocity, inv_h,
                    1 if s > 0 else 0, 1, pin_fraction,
                    wx, wy, wz, k, gx, gy, gz, pressure,
                )
            else:
                t = t0 + s * h
                if s > 0:
                    self._k_recover_and_pins(inv_h, self.max_velocity, 0)
                self._numpy_loads_into_fields(t)
                self._k_substep_fused(
                    h, damp, self.max_velocity, inv_h,
                    0, 0, pin_fraction,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                )

            if self.projection == "hybrid":
                self._k_constraints_hybrid(inv_h2, self.jacobi_omega, self.iterations)
            elif self.projection == "serial":
                self._k_constraints_serial(inv_h2, self.iterations)
            else:
                self._k_constraints_colored(inv_h2, self.iterations)

        self._project_shape()
        self._k_recover_and_pins(inv_h, self.max_velocity, 1)
        self._interpolate_pins = False

        if self.sync_cpu:
            new_p = self.pos_ti.to_numpy()
            new_v = self.vel_ti.to_numpy()
            if not (np.isfinite(new_p).all() and np.isfinite(new_v).all()):
                raise FloatingPointError("XPBD produced NaN or infinity; step rejected")
            np.copyto(self.positions, new_p)
            np.copyto(self.velocities, new_v)


# ---------------------------------------------------------------------------
# Graph colouring
# ---------------------------------------------------------------------------
def greedy_colour(vertex_sets, n_verts: int) -> np.ndarray:
    vertex_sets = np.asarray(vertex_sets)
    used = [set() for _ in range(n_verts)]
    colours = np.empty(len(vertex_sets), dtype=np.int64)
    for m, vs in enumerate(vertex_sets):
        taken = set()
        for v in vs:
            taken |= used[v]
        c = 0
        while c in taken:
            c += 1
        colours[m] = c
        for v in vs:
            used[v].add(c)
    return colours


def colour_order(vertex_sets, n_verts: int):
    if len(vertex_sets) == 0:
        return np.zeros(0, np.int64), []
    col = greedy_colour(vertex_sets, n_verts)
    order = np.argsort(col, kind="stable")
    counts = np.bincount(col)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    ranges = [(int(s), int(c)) for s, c in zip(starts, counts) if c > 0]
    return order, ranges


CanopyImpl = XPBDCanopy
XPBDCaopy = XPBDCanopy
