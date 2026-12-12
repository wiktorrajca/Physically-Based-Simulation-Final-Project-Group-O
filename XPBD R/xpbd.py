"""
Standalone GPU-Only XPBD Cloth Solver (V3.0-Fast)
Minimal-diff optimization on top of proven V3.0:
  - Colored Gauss-Seidel stretch + tension-only suspension lines + gore-seam reinforcement
  - Colored Gauss-Seidel unwrapped Discrete Shells signed dihedral bending (single-iter kernel)
  - 4096-cell 2-Pass Prefix-Sum Swept-AABB GPU Spatial Hashes (Triangles + Edges)
  - AABB-culled Swept-Ray VT CCD + Proximity Contact + EE Contact with Coulomb friction
  - Zero-Energy Edge-Triangle Untangling Pass (every 2nd substep)
"""

import math
from typing import Optional

import numpy as np
import taichi as ti

TRI_STIFFNESS_FACTOR = 3.0 * math.sqrt(3.0) / 4.0
DEFAULT_FABRIC_EA = 1.0e5

HASH_SIZE = 4096
MAX_HASH_ENTRIES = 262144


def stretch_compliance_from_EA(EA: float) -> float:
    return TRI_STIFFNESS_FACTOR / float(EA)


def signed_dihedral_numpy(p1, p2, p3, p4):
    """Signed dihedral angle in [-pi, pi] using n1 = e x a, n2 = b x e (0 when flat)."""
    e = p2 - p1
    e_len = float(np.linalg.norm(e))
    if e_len < 1e-12:
        return 0.0
    e_hat = e / e_len
    n1 = np.cross(e, p3 - p1)
    n2 = np.cross(p4 - p1, e)
    L1 = float(np.linalg.norm(n1))
    L2 = float(np.linalg.norm(n2))
    if L1 < 1e-12 or L2 < 1e-12:
        return 0.0
    u1 = n1 / L1
    u2 = n2 / L2
    cos_p = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
    sin_p = float(np.dot(np.cross(u1, u2), e_hat))
    return math.atan2(sin_p, cos_p)


@ti.func
def signed_dihedral_terms(p1, p2, p3, p4):
    """Singularity-free signed dihedral angle and exact analytical gradients."""
    e = p2 - p1
    a = p3 - p1
    b = p4 - p1
    e_len = e.norm()
    n1 = e.cross(a)
    n2 = b.cross(e)
    L1 = n1.norm()
    L2 = n2.norm()

    phi = 0.0
    g1 = ti.Vector([0.0, 0.0, 0.0])
    g2 = ti.Vector([0.0, 0.0, 0.0])
    g3 = ti.Vector([0.0, 0.0, 0.0])
    g4 = ti.Vector([0.0, 0.0, 0.0])
    valid = 0

    if e_len > 1.0e-6 and L1 > 1.0e-6 and L2 > 1.0e-6:
        valid = 1
        e_hat = e / e_len
        u1 = n1 / L1
        u2 = n2 / L2
        cos_p = ti.math.clamp(u1.dot(u2), -1.0, 1.0)
        sin_p = (u1.cross(u2)).dot(e_hat)
        phi = ti.atan2(sin_p, cos_p)

        g3 = -(e_len / L1) * u1
        g4 = -(e_len / L2) * u2
        c1 = a.dot(e_hat) / e_len
        c2 = b.dot(e_hat) / e_len
        g2 = -c1 * g3 - c2 * g4
        g1 = -(g2 + g3 + g4)

    return phi, g1, g2, g3, g4, valid


@ti.func
def closest_point_on_triangle(p, a, b, c):
    """Ericson Voronoi-region closest point on triangle (a, b, c) with barycentric weights."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = ab.dot(ap)
    d2 = ac.dot(ap)

    res_p = a
    u, v, w = 1.0, 0.0, 0.0
    done = 0

    if d1 <= 0.0 and d2 <= 0.0:
        res_p = a
        u, v, w = 1.0, 0.0, 0.0
        done = 1

    bp = p - b
    d3 = ab.dot(bp)
    d4 = ac.dot(bp)
    if done == 0 and d3 >= 0.0 and d4 <= d3:
        res_p = b
        u, v, w = 0.0, 1.0, 0.0
        done = 1

    vc = d1 * d4 - d3 * d2
    if done == 0 and vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        t = d1 / ti.max(d1 - d3, 1.0e-12)
        res_p = a + t * ab
        u, v, w = 1.0 - t, t, 0.0
        done = 1

    cp = p - c
    d5 = ab.dot(cp)
    d6 = ac.dot(cp)
    if done == 0 and d6 >= 0.0 and d5 <= d6:
        res_p = c
        u, v, w = 0.0, 0.0, 1.0
        done = 1

    vb = d5 * d2 - d1 * d6
    if done == 0 and vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        t = d2 / ti.max(d2 - d6, 1.0e-12)
        res_p = a + t * ac
        u, v, w = 1.0 - t, 0.0, t
        done = 1

    va = d3 * d6 - d5 * d4
    if done == 0 and va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        t = (d4 - d3) / ti.max((d4 - d3) + (d5 - d6), 1.0e-12)
        res_p = b + t * (c - b)
        u, v, w = 0.0, 1.0 - t, t
        done = 1

    if done == 0:
        denom = 1.0 / ti.max(va + vb + vc, 1.0e-12)
        v = vb * denom
        w = vc * denom
        u = 1.0 - v - w
        res_p = a + ab * v + ac * w

    return res_p, u, v, w


@ti.func
def closest_points_segments(p1, q1, p2, q2):
    """Ericson closest points between segments (p1, q1) and (p2, q2)."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = d1.dot(d1)
    e = d2.dot(d2)
    f = d2.dot(r)

    s = 0.0
    t = 0.0
    if a <= 1.0e-12 and e <= 1.0e-12:
        s = 0.0
        t = 0.0
    elif a <= 1.0e-12:
        t = ti.math.clamp(f / e, 0.0, 1.0)
    else:
        c = d1.dot(r)
        if e <= 1.0e-12:
            s = ti.math.clamp(-c / a, 0.0, 1.0)
        else:
            b = d1.dot(d2)
            denom = a * e - b * b
            if denom > 1.0e-12:
                s = ti.math.clamp((b * f - c * e) / denom, 0.0, 1.0)
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = ti.math.clamp(-c / a, 0.0, 1.0)
            elif t > 1.0:
                t = 1.0
                s = ti.math.clamp((b - c) / a, 0.0, 1.0)

    return s, t, p1 + s * d1, p2 + t * d2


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


@ti.data_oriented
class XPBDCloth:
    def __init__(
        self,
        rest_positions: np.ndarray,
        initial_positions: np.ndarray,
        triangles: np.ndarray,
        masses: np.ndarray,
        pinned_indices: np.ndarray,
        extra_edges: Optional[np.ndarray] = None,
        seam_vertices: Optional[np.ndarray] = None,
        seam_stiffness_mult: float = 4.0,
        substeps: int = 8,
        iterations: int = 2,
        fabric_EA: float = DEFAULT_FABRIC_EA,
        bending_compliance: float = 1.0,
        extra_edge_compliance: float = 1.0e-5,
        damping: float = 0.45,
        drag_k: float = 0.6125,
        backface_drag_ratio: float = 1.0,
        gravity: tuple = (0.0, -9.81, 0.0),
        max_velocity: float = 12.0,
        thickness: float = 0.004,
        friction: float = 0.10,
        ground_y: float = 0.0,
        cube_center: tuple = (0.0, 0.85, 0.0),
        cube_half_extent: float = 0.32,
        self_collision_interval: int = 1,
        kinematic_pins: bool = False,
    ) -> None:
        self.rest_positions = np.asarray(rest_positions, dtype=np.float64)
        self.initial_positions = np.asarray(initial_positions, dtype=np.float64)
        self.triangles = np.asarray(triangles, dtype=np.int32)
        self.masses = np.asarray(masses, dtype=np.float64).reshape(-1)
        self.pinned_indices = np.asarray(pinned_indices, dtype=np.int64).reshape(-1)

        n = len(self.rest_positions)
        self.num_verts = n
        self.num_tris = len(self.triangles)
        self.substeps = int(substeps)
        self.iterations = max(2, int(iterations))
        self.stretch_compliance = stretch_compliance_from_EA(fabric_EA)
        self.bending_compliance = float(bending_compliance)
        self.damping = float(damping)
        self.drag_k = float(drag_k)
        self.backface_drag_ratio = float(backface_drag_ratio)
        self.gravity = tuple(float(x) for x in gravity)
        self.max_velocity = float(max_velocity)
        self.thickness = float(thickness)
        self.friction = float(friction)
        self.ground_y = float(ground_y)
        self.cube_center = tuple(float(x) for x in cube_center)
        self.cube_half_extent = float(cube_half_extent)
        self.self_collision_interval = max(1, int(self_collision_interval))

        self.enable_self_collision = True
        self.enable_ee_collision = True
        self.enable_untangling = True
        self.enable_obstacle = False
        self.kinematic_pins = kinematic_pins
        self.time = 0.0

        inv = np.where(self.masses > 0.0, 1.0 / np.maximum(self.masses, 1e-30), 0.0)
        inv[self.pinned_indices] = 0.0
        self.inverse_masses = inv

        # ---- Build topology (edges + Discrete Shells signed dihedral hinges) ----
        edges, rest_len, hinges, phi0, hinge_geom = self._build_topology(
            self.rest_positions, self.triangles
        )
        edge_comp = np.full(len(edges), self.stretch_compliance, dtype=np.float32)

        if seam_vertices is not None and len(seam_vertices) > 0:
            seam_mask = np.zeros(n, dtype=bool)
            seam_mask[np.asarray(seam_vertices, dtype=np.int64)] = True
            both_seam = seam_mask[edges[:, 0]] & seam_mask[edges[:, 1]]
            edge_comp[both_seam] /= max(float(seam_stiffness_mult), 1.0)

        edge_tension_only = np.zeros(len(edges), dtype=np.int32)

        self.num_extra_edges = 0
        if extra_edges is not None and len(extra_edges) > 0:
            ex = np.asarray(extra_edges, dtype=np.int32).reshape(-1, 2)
            ex_len = np.linalg.norm(
                self.rest_positions[ex[:, 0]] - self.rest_positions[ex[:, 1]], axis=1
            )
            valid = ex_len > 1e-10
            ex, ex_len = ex[valid], ex_len[valid]
            self.num_extra_edges = len(ex)
            edges = np.vstack([edges, ex])
            rest_len = np.concatenate([rest_len, ex_len])
            edge_comp = np.concatenate(
                [edge_comp, np.full(len(ex), float(extra_edge_compliance), np.float32)]
            )
            edge_tension_only = np.concatenate(
                [edge_tension_only, np.ones(len(ex), np.int32)]
            )

        self.num_edges = len(edges)
        self.num_hinges = len(hinges)

        e_order, self.edge_ranges = colour_order(edges, n)
        edges = edges[e_order]
        rest_len = rest_len[e_order]
        edge_comp = edge_comp[e_order]
        edge_tension_only = edge_tension_only[e_order]

        h_order, self.hinge_ranges = colour_order(hinges, n)
        if self.num_hinges > 0:
            hinges = hinges[h_order]
            phi0 = phi0[h_order]
            hinge_geom = hinge_geom[h_order]

        # ---- Taichi GPU Fields ----
        nh = max(1, self.num_hinges)
        nt = max(1, self.num_tris)

        self.pos_ti = ti.Vector.field(3, ti.f32, shape=n)
        self.rest_ti = ti.Vector.field(3, ti.f32, shape=n)
        self.prev_ti = ti.Vector.field(3, ti.f32, shape=n)
        self.vel_ti = ti.Vector.field(3, ti.f32, shape=n)
        self.inv_ti = ti.field(ti.f32, shape=n)
        self.mass_ti = ti.field(ti.f32, shape=n)
        self.fixed_pos_ti = ti.Vector.field(3, ti.f32, shape=n)
        if self.kinematic_pins:
            self.fixed_vel_ti = ti.Vector.field(3, ti.f32, shape=n)

        self.tri_ti = ti.Vector.field(3, ti.i32, shape=nt)
        self.tri_force = ti.Vector.field(3, ti.f32, shape=nt)

        self.dx_ti = ti.Vector.field(3, ti.f32, shape=n)
        self.dcount_ti = ti.field(ti.i32, shape=n)

        self.edges = ti.Vector.field(2, ti.i32, shape=self.num_edges)
        self.edge_rest = ti.field(ti.f32, shape=self.num_edges)
        self.edge_comp = ti.field(ti.f32, shape=self.num_edges)
        self.edge_tension_only = ti.field(ti.i32, shape=self.num_edges)
        self.edge_lambda = ti.field(ti.f32, shape=self.num_edges)

        self.hinges = ti.Vector.field(4, ti.i32, shape=nh)
        self.hinge_phi = ti.field(ti.f32, shape=nh)
        self.hinge_geom = ti.field(ti.f32, shape=nh)
        self.hinge_lambda = ti.field(ti.f32, shape=nh)

        # 2-Pass Prefix-Sum Swept-AABB Spatial Hash for Triangles
        self.tri_cell_count = ti.field(ti.i32, shape=HASH_SIZE)
        self.tri_cell_start = ti.field(ti.i32, shape=HASH_SIZE + 1)
        self.tri_cell_cursor = ti.field(ti.i32, shape=HASH_SIZE)
        self.sorted_tris = ti.field(ti.i32, shape=MAX_HASH_ENTRIES)

        # 2-Pass Prefix-Sum Swept-AABB Spatial Hash for Edges (EE Contacts)
        self.edge_cell_count = ti.field(ti.i32, shape=HASH_SIZE)
        self.edge_cell_start = ti.field(ti.i32, shape=HASH_SIZE + 1)
        self.edge_cell_cursor = ti.field(ti.i32, shape=HASH_SIZE)
        self.sorted_edges = ti.field(ti.i32, shape=MAX_HASH_ENTRIES)

        # Upload static data
        self.rest_ti.from_numpy(self.rest_positions.astype(np.float32))
        self.inv_ti.from_numpy(inv.astype(np.float32))
        self.mass_ti.from_numpy(self.masses.astype(np.float32))
        self.tri_ti.from_numpy(self.triangles.astype(np.int32))
        self.edges.from_numpy(edges.astype(np.int32))
        self.edge_rest.from_numpy(rest_len.astype(np.float32))
        self.edge_comp.from_numpy(edge_comp.astype(np.float32))
        self.edge_tension_only.from_numpy(edge_tension_only.astype(np.int32))

        hin_pad = np.zeros((nh, 4), np.int32)
        phi_pad = np.zeros(nh, np.float32)
        geom_pad = np.ones(nh, np.float32)
        if self.num_hinges:
            hin_pad[: self.num_hinges] = hinges
            phi_pad[: self.num_hinges] = phi0
            geom_pad[: self.num_hinges] = hinge_geom
        self.hinges.from_numpy(hin_pad)
        self.hinge_phi.from_numpy(phi_pad)
        self.hinge_geom.from_numpy(geom_pad)

        # Vertex -> incident triangle CSR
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

        self.reset(self.initial_positions)
        print(
            f"[XPBD V3.0-Fast GPU] {n} verts, {self.num_tris} tris, {self.num_edges} edges "
            f"({len(self.edge_ranges)} colors), {self.num_hinges} hinges "
            f"({len(self.hinge_ranges)} colors) | {self.substeps} substeps/tick x {self.iterations} iter"
        )

    @staticmethod
    def _build_topology(rest, triangles):
        emap = {}
        for a, b, c in triangles:
            for u, v, o in ((a, b, c), (b, c, a), (c, a, b)):
                key = (min(int(u), int(v)), max(int(u), int(v)))
                emap.setdefault(key, []).append((int(u), int(v), int(o)))
        keys = sorted(emap)
        edges = np.asarray(keys, dtype=np.int32).reshape(-1, 2)
        rest_len = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)

        hinge_rows = []
        for k in keys:
            if len(emap[k]) == 2:
                u0, v0, o0 = emap[k][0]
                u1, v1, o1 = emap[k][1]
                hinge_rows.append((u0, v0, o0, o1))
        hinges = np.asarray(hinge_rows, dtype=np.int32).reshape(-1, 4)
        phi0 = np.zeros(len(hinges), dtype=np.float64)
        hinge_geom = np.ones(len(hinges), dtype=np.float64)

        for h, (i1, i2, i3, i4) in enumerate(hinges):
            p1, p2, p3, p4 = rest[i1], rest[i2], rest[i3], rest[i4]
            phi0[h] = signed_dihedral_numpy(p1, p2, p3, p4)
            e = p2 - p1
            e_len2 = float(np.dot(e, e))
            a1 = 0.5 * float(np.linalg.norm(np.cross(e, p3 - p1)))
            a2 = 0.5 * float(np.linalg.norm(np.cross(p4 - p1, e)))
            hinge_geom[h] = (a1 + a2) / max(3.0 * e_len2, 1e-10)

        return edges, rest_len, hinges, phi0, hinge_geom

    def reset(self, init_positions: Optional[np.ndarray] = None):
        """Instant GPU-side state reset."""
        if init_positions is not None:
            self.initial_positions = np.asarray(init_positions, dtype=np.float64).copy()
        init_f32 = self.initial_positions.astype(np.float32)
        self.pos_ti.from_numpy(init_f32)
        self.prev_ti.from_numpy(init_f32)
        self.fixed_pos_ti.from_numpy(init_f32)
        if self.kinematic_pins:
            self.fixed_vel_ti.fill(0.0)
        self.vel_ti.fill(0.0)
        self.edge_lambda.fill(0.0)
        self.hinge_lambda.fill(0.0)
        self.time = 0.0

    # ------------------------------------------------------------------
    # Taichi GPU Helpers & Prediction
    # ------------------------------------------------------------------
    @ti.func
    def _hash_cell(self, ix: ti.i32, iy: ti.i32, iz: ti.i32) -> ti.i32:
        h = (ix * 92837111) ^ (iy * 689287499) ^ (iz * 283923481)
        return h & (HASH_SIZE - 1)

    @ti.func
    def _air_velocity(self, position, elapsed, uniform_wind):
        return uniform_wind

    @ti.func
    def _prepare_external_loads(self, elapsed):
        pass

    @ti.func
    def _external_load(self, vertex):
        return ti.Vector.zero(ti.f32, 3)

    @ti.func
    def _air_exposure(self):
        return 1.0

    @ti.func
    def _surface_pressure(self):
        return 0.0

    @ti.func
    def _edge_target(self, edge):
        return self.edge_rest[edge]

    @ti.func
    def _hinge_target(self, hinge):
        return self.hinge_phi[hinge]

    def _project_payload(self, solve_ground):
        pass

    def _finish_step(self):
        pass

    @ti.func
    def _tri_load(
        self, t: ti.i32, wx: ti.f32, wy: ti.f32, wz: ti.f32, k: ti.f32, back_ratio: ti.f32, elapsed: ti.f32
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
            center = (pa + self.pos_ti[b] + self.pos_ti[c]) / 3.0
            air = self._air_velocity(center, elapsed, ti.Vector([wx, wy, wz]))
            un = (air - vc).dot(n)
            k_eff = k if un < 0.0 else k * back_ratio
            out = (k_eff * A * ti.abs(un) * un * self._air_exposure()) * n
            out += (A * self._surface_pressure()) * n
        return out

    @ti.kernel
    def _k_substep_predict(
        self,
        h: ti.f32,
        damp: ti.f32,
        vmax: ti.f32,
        inv_hprev: ti.f32,
        do_recover: ti.i32,
        pin_fraction: ti.f32,
        wx: ti.f32,
        wy: ti.f32,
        wz: ti.f32,
        k: ti.f32,
        back_ratio: ti.f32,
        gx: ti.f32,
        gy: ti.f32,
        gz: ti.f32,
        elapsed: ti.f32,
    ):
        if do_recover == 1:
            for i in range(self.num_verts):
                if self.inv_ti[i] > 0.0:
                    vr = (self.pos_ti[i] - self.prev_ti[i]) * inv_hprev
                    sr = vr.norm()
                    if sr > vmax:
                        vr *= vmax / sr
                    self.vel_ti[i] = vr

        self._prepare_external_loads(elapsed)
        for t in range(self.num_tris):
            self.tri_force[t] = self._tri_load(t, wx, wy, wz, k, back_ratio, elapsed) / 3.0

        for i in range(self.num_verts):
            w = self.inv_ti[i]
            self.prev_ti[i] = self.pos_ti[i]
            if w > 0.0:
                f = ti.Vector([gx, gy, gz]) * self.mass_ti[i] + self._external_load(i)
                for kk in range(self.vt_ptr[i], self.vt_ptr[i + 1]):
                    f += self.tri_force[self.vt_idx[kk]]
                v = (self.vel_ti[i] + h * w * f) * damp
                s = v.norm()
                if s > vmax:
                    v *= vmax / s
                self.vel_ti[i] = v
                self.pos_ti[i] += h * v
            else:
                if ti.static(self.kinematic_pins):
                    self.pos_ti[i] += pin_fraction * (self.fixed_pos_ti[i] - self.pos_ti[i])
                    self.vel_ti[i] = self.fixed_vel_ti[i]
                else:
                    self.vel_ti[i] = ti.Vector([0.0, 0.0, 0.0])

        for idx in range(ti.max(self.num_edges, self.num_hinges)):
            if idx < self.num_edges:
                self.edge_lambda[idx] = 0.0
            if idx < self.num_hinges:
                self.hinge_lambda[idx] = 0.0

    # ------------------------------------------------------------------
    # Colored Gauss-Seidel Stretch + Unwrapped Discrete Shells Bending
    # ------------------------------------------------------------------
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
                C = L - self._edge_target(e)
                if self.edge_tension_only[e] == 0 or C > 0.0:
                    g = d / L
                    alpha = self.edge_comp[e] * inv_h2
                    lam = self.edge_lambda[e]
                    dl = (-C - alpha * lam) / (wsum + alpha)
                    self.edge_lambda[e] = lam + dl
                    self.pos_ti[i] += wi * dl * g
                    self.pos_ti[j] -= wj * dl * g

    @ti.func
    def _hinge_proj(self, b: ti.i32, inv_h2: ti.f32, bend_comp: ti.f32, max_disp: ti.f32):
        i1 = self.hinges[b][0]
        i2 = self.hinges[b][1]
        i3 = self.hinges[b][2]
        i4 = self.hinges[b][3]
        w1 = self.inv_ti[i1]
        w2 = self.inv_ti[i2]
        w3 = self.inv_ti[i3]
        w4 = self.inv_ti[i4]
        if w1 + w2 + w3 + w4 > 1.0e-12:
            phi, g1, g2, g3, g4, valid = signed_dihedral_terms(
                self.pos_ti[i1], self.pos_ti[i2], self.pos_ti[i3], self.pos_ti[i4]
            )
            if valid == 1:
                wsum = w1 * g1.dot(g1) + w2 * g2.dot(g2) + w3 * g3.dot(g3) + w4 * g4.dot(g4)
                C = phi - self._hinge_target(b)
                alpha_b = (bend_comp * self.hinge_geom[b]) * inv_h2
                lam = self.hinge_lambda[b]
                denom = wsum + alpha_b
                if denom > 1.0e-20:
                    dl = (-C - alpha_b * lam) / denom
                    d1 = (w1 * dl * g1).norm()
                    d2 = (w2 * dl * g2).norm()
                    d3 = (w3 * dl * g3).norm()
                    d4 = (w4 * dl * g4).norm()
                    dmax = ti.max(ti.max(d1, d2), ti.max(d3, d4))
                    if dmax > max_disp:
                        dl *= max_disp / dmax
                    self.hinge_lambda[b] = lam + dl
                    if w1 > 0.0:
                        self.pos_ti[i1] += w1 * dl * g1
                    if w2 > 0.0:
                        self.pos_ti[i2] += w2 * dl * g2
                    if w3 > 0.0:
                        self.pos_ti[i3] += w3 * dl * g3
                    if w4 > 0.0:
                        self.pos_ti[i4] += w4 * dl * g4

    @ti.kernel
    def _k_solve_cloth_iter(self, inv_h2: ti.f32, bend_comp: ti.f32, max_bend_disp: ti.f32):
        for start, count in ti.static(self.edge_ranges):
            for k in range(count):
                self._edge_proj(start + k, inv_h2)

        if ti.static(self.num_hinges > 0):
            for start, count in ti.static(self.hinge_ranges):
                for k in range(count):
                    self._hinge_proj(start + k, inv_h2, bend_comp, max_bend_disp)

    # ------------------------------------------------------------------
    # 2-Pass Prefix-Sum Swept-AABB GPU Spatial Hashes (4096 Cells)
    # ------------------------------------------------------------------
    @ti.kernel
    def _k_tri_hash_build(self, inv_cell: ti.f32, pad: ti.f32):
        for c in range(HASH_SIZE):
            self.tri_cell_count[c] = 0

        for t in range(self.num_tris):
            ia, ib, ic = self.tri_ti[t][0], self.tri_ti[t][1], self.tri_ti[t][2]
            pa, pb, pc = self.pos_ti[ia], self.pos_ti[ib], self.pos_ti[ic]
            pa0, pb0, pc0 = self.prev_ti[ia], self.prev_ti[ib], self.prev_ti[ic]
            lo = ti.min(ti.min(pa, ti.min(pb, pc)), ti.min(pa0, ti.min(pb0, pc0))) - pad
            hi = ti.max(ti.max(pa, ti.max(pb, pc)), ti.max(pa0, ti.max(pb0, pc0))) + pad

            ix0 = ti.cast(ti.floor(lo[0] * inv_cell), ti.i32)
            iy0 = ti.cast(ti.floor(lo[1] * inv_cell), ti.i32)
            iz0 = ti.cast(ti.floor(lo[2] * inv_cell), ti.i32)
            ix1 = ti.min(ix0 + 6, ti.cast(ti.floor(hi[0] * inv_cell), ti.i32))
            iy1 = ti.min(iy0 + 6, ti.cast(ti.floor(hi[1] * inv_cell), ti.i32))
            iz1 = ti.min(iz0 + 6, ti.cast(ti.floor(hi[2] * inv_cell), ti.i32))

            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    for iz in range(iz0, iz1 + 1):
                        h = self._hash_cell(ix, iy, iz)
                        ti.atomic_add(self.tri_cell_count[h], 1)

        ti.loop_config(serialize=True)
        running = 0
        for c in range(HASH_SIZE):
            self.tri_cell_start[c] = running
            self.tri_cell_cursor[c] = running
            running += self.tri_cell_count[c]
        self.tri_cell_start[HASH_SIZE] = running

        for t in range(self.num_tris):
            ia, ib, ic = self.tri_ti[t][0], self.tri_ti[t][1], self.tri_ti[t][2]
            pa, pb, pc = self.pos_ti[ia], self.pos_ti[ib], self.pos_ti[ic]
            pa0, pb0, pc0 = self.prev_ti[ia], self.prev_ti[ib], self.prev_ti[ic]
            lo = ti.min(ti.min(pa, ti.min(pb, pc)), ti.min(pa0, ti.min(pb0, pc0))) - pad
            hi = ti.max(ti.max(pa, ti.max(pb, pc)), ti.max(pa0, ti.max(pb0, pc0))) + pad

            ix0 = ti.cast(ti.floor(lo[0] * inv_cell), ti.i32)
            iy0 = ti.cast(ti.floor(lo[1] * inv_cell), ti.i32)
            iz0 = ti.cast(ti.floor(lo[2] * inv_cell), ti.i32)
            ix1 = ti.min(ix0 + 6, ti.cast(ti.floor(hi[0] * inv_cell), ti.i32))
            iy1 = ti.min(iy0 + 6, ti.cast(ti.floor(hi[1] * inv_cell), ti.i32))
            iz1 = ti.min(iz0 + 6, ti.cast(ti.floor(hi[2] * inv_cell), ti.i32))

            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    for iz in range(iz0, iz1 + 1):
                        h = self._hash_cell(ix, iy, iz)
                        slot = ti.atomic_add(self.tri_cell_cursor[h], 1)
                        if slot < MAX_HASH_ENTRIES:
                            self.sorted_tris[slot] = t

    @ti.kernel
    def _k_edge_hash_build(self, inv_cell: ti.f32, pad: ti.f32):
        for c in range(HASH_SIZE):
            self.edge_cell_count[c] = 0

        for e in range(self.num_edges):
            i, j = self.edges[e][0], self.edges[e][1]
            pi, pj = self.pos_ti[i], self.pos_ti[j]
            pi0, pj0 = self.prev_ti[i], self.prev_ti[j]
            lo = ti.min(ti.min(pi, pj), ti.min(pi0, pj0)) - pad
            hi = ti.max(ti.max(pi, pj), ti.max(pi0, pj0)) + pad

            ix0 = ti.cast(ti.floor(lo[0] * inv_cell), ti.i32)
            iy0 = ti.cast(ti.floor(lo[1] * inv_cell), ti.i32)
            iz0 = ti.cast(ti.floor(lo[2] * inv_cell), ti.i32)
            ix1 = ti.min(ix0 + 6, ti.cast(ti.floor(hi[0] * inv_cell), ti.i32))
            iy1 = ti.min(iy0 + 6, ti.cast(ti.floor(hi[1] * inv_cell), ti.i32))
            iz1 = ti.min(iz0 + 6, ti.cast(ti.floor(hi[2] * inv_cell), ti.i32))

            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    for iz in range(iz0, iz1 + 1):
                        h = self._hash_cell(ix, iy, iz)
                        ti.atomic_add(self.edge_cell_count[h], 1)

        ti.loop_config(serialize=True)
        running = 0
        for c in range(HASH_SIZE):
            self.edge_cell_start[c] = running
            self.edge_cell_cursor[c] = running
            running += self.edge_cell_count[c]
        self.edge_cell_start[HASH_SIZE] = running

        for e in range(self.num_edges):
            i, j = self.edges[e][0], self.edges[e][1]
            pi, pj = self.pos_ti[i], self.pos_ti[j]
            pi0, pj0 = self.prev_ti[i], self.prev_ti[j]
            lo = ti.min(ti.min(pi, pj), ti.min(pi0, pj0)) - pad
            hi = ti.max(ti.max(pi, pj), ti.max(pi0, pj0)) + pad

            ix0 = ti.cast(ti.floor(lo[0] * inv_cell), ti.i32)
            iy0 = ti.cast(ti.floor(lo[1] * inv_cell), ti.i32)
            iz0 = ti.cast(ti.floor(lo[2] * inv_cell), ti.i32)
            ix1 = ti.min(ix0 + 6, ti.cast(ti.floor(hi[0] * inv_cell), ti.i32))
            iy1 = ti.min(iy0 + 6, ti.cast(ti.floor(hi[1] * inv_cell), ti.i32))
            iz1 = ti.min(iz0 + 6, ti.cast(ti.floor(hi[2] * inv_cell), ti.i32))

            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    for iz in range(iz0, iz1 + 1):
                        h = self._hash_cell(ix, iy, iz)
                        slot = ti.atomic_add(self.edge_cell_cursor[h], 1)
                        if slot < MAX_HASH_ENTRIES:
                            self.sorted_edges[slot] = e

    # ------------------------------------------------------------------
    # AABB-Culled Swept VT CCD + Proximity Contact + Coulomb Friction
    # ------------------------------------------------------------------
    @ti.kernel
    def _k_vt_contact(self, thick: ti.f32, inv_cell: ti.f32, mu_f: ti.f32):
        for i in range(self.num_verts):
            self.dx_ti[i] = ti.Vector([0.0, 0.0, 0.0])
            self.dcount_ti[i] = 0

        max_push = 2.5 * thick
        thick2 = thick * thick

        for i in range(self.num_verts):
            wi = self.inv_ti[i]
            if wi > 0.0:
                pi = self.pos_ti[i]
                pi_prev = self.prev_ti[i]
                ri = self.rest_ti[i]

                lo = ti.min(pi, pi_prev)
                hi = ti.max(pi, pi_prev)
                v_lo = lo - thick
                v_hi = hi + thick

                ix0 = ti.cast(ti.floor(lo[0] * inv_cell), ti.i32)
                iy0 = ti.cast(ti.floor(lo[1] * inv_cell), ti.i32)
                iz0 = ti.cast(ti.floor(lo[2] * inv_cell), ti.i32)
                ix1 = ti.min(ix0 + 2, ti.cast(ti.floor(hi[0] * inv_cell), ti.i32))
                iy1 = ti.min(iy0 + 2, ti.cast(ti.floor(hi[1] * inv_cell), ti.i32))
                iz1 = ti.min(iz0 + 2, ti.cast(ti.floor(hi[2] * inv_cell), ti.i32))

                for ix in range(ix0, ix1 + 1):
                    for iy in range(iy0, iy1 + 1):
                        for iz in range(iz0, iz1 + 1):
                            h = self._hash_cell(ix, iy, iz)
                            start = self.tri_cell_start[h]
                            end = ti.min(self.tri_cell_start[h + 1], MAX_HASH_ENTRIES)

                            for s_idx in range(start, end):
                                t = self.sorted_tris[s_idx]
                                ia = self.tri_ti[t][0]
                                ib = self.tri_ti[t][1]
                                ic = self.tri_ti[t][2]
                                if i != ia and i != ib and i != ic:
                                    pa, pb, pc = self.pos_ti[ia], self.pos_ti[ib], self.pos_ti[ic]
                                    pa0, pb0, pc0 = self.prev_ti[ia], self.prev_ti[ib], self.prev_ti[ic]

                                    t_lo = ti.min(ti.min(pa, ti.min(pb, pc)), ti.min(pa0, ti.min(pb0, pc0)))
                                    t_hi = ti.max(ti.max(pa, ti.max(pb, pc)), ti.max(pa0, ti.max(pb0, pc0)))
                                    if (
                                        v_hi[0] >= t_lo[0] and v_lo[0] <= t_hi[0]
                                        and v_hi[1] >= t_lo[1] and v_lo[1] <= t_hi[1]
                                        and v_hi[2] >= t_lo[2] and v_lo[2] <= t_hi[2]
                                    ):
                                        e1 = pb - pa
                                        e2 = pc - pa

                                        hit = 0
                                        q_contact = pa
                                        n = ti.Vector([0.0, 1.0, 0.0])
                                        pen = 0.0
                                        u, v, w = 0.0, 0.0, 0.0

                                        # 1. Moving-triangle linearized swept-ray CCD
                                        v_tri = ((pa - pa0) + (pb - pb0) + (pc - pc0)) / 3.0
                                        d_rel = (pi - pi_prev) - v_tri
                                        pi_rel0 = pi_prev + v_tri

                                        h_vec = d_rel.cross(e2)
                                        det = e1.dot(h_vec)
                                        if ti.abs(det) > 1.0e-8:
                                            inv_det = 1.0 / det
                                            s_vec = pi_rel0 - pa
                                            u_r = s_vec.dot(h_vec) * inv_det
                                            if u_r >= 0.0 and u_r <= 1.0:
                                                q_vec = s_vec.cross(e1)
                                                v_r = d_rel.dot(q_vec) * inv_det
                                                if v_r >= 0.0 and u_r + v_r <= 1.0:
                                                    t_hit = e2.dot(q_vec) * inv_det
                                                    if t_hit >= 0.0 and t_hit <= 1.0:
                                                        w_r = 1.0 - u_r - v_r
                                                        q_rest = (
                                                            w_r * self.rest_ti[ia]
                                                            + u_r * self.rest_ti[ib]
                                                            + v_r * self.rest_ti[ic]
                                                        )
                                                        d_eff = ti.min(thick, 0.85 * (ri - q_rest).norm())
                                                        if d_eff > 1.0e-4:
                                                            nt_raw = e1.cross(e2)
                                                            nt0_raw = (pb0 - pa0).cross(pc0 - pa0)
                                                            ntl = nt_raw.norm()
                                                            nt0l = nt0_raw.norm()
                                                            if ntl > 1.0e-8 and nt0l > 1.0e-8:
                                                                nt = nt_raw / ntl
                                                                nt0 = nt0_raw / nt0l
                                                                q_prev = w_r * pa0 + u_r * pb0 + v_r * pc0
                                                                side = 1.0 if (pi_prev - q_prev).dot(nt0) >= 0.0 else -1.0
                                                                n = side * nt
                                                                q_contact = w_r * pa + u_r * pb + v_r * pc
                                                                pen = d_eff - (pi - q_contact).dot(n)
                                                                u, v, w = w_r, u_r, v_r
                                                                hit = 1

                                        # 2. Discrete proximity contact with rest-distance clamping
                                        if hit == 0:
                                            q, u_c, v_c, w_c = closest_point_on_triangle(pi, pa, pb, pc)
                                            diff = pi - q
                                            d2 = diff.norm_sqr()
                                            if d2 < thick2 and d2 > 1.0e-12:
                                                q_rest = (
                                                    u_c * self.rest_ti[ia]
                                                    + v_c * self.rest_ti[ib]
                                                    + w_c * self.rest_ti[ic]
                                                )
                                                d_eff = ti.min(thick, 0.85 * (ri - q_rest).norm())
                                                if d_eff > 1.0e-4 and d2 < d_eff * d_eff:
                                                    d = ti.sqrt(d2)
                                                    n = diff / d
                                                    pen = d_eff - d
                                                    q_contact = q
                                                    u, v, w = u_c, v_c, w_c
                                                    if u > 0.01 and v > 0.01 and w > 0.01:
                                                        nt_raw = e1.cross(e2)
                                                        nt0_raw = (pb0 - pa0).cross(pc0 - pa0)
                                                        ntl = nt_raw.norm()
                                                        nt0l = nt0_raw.norm()
                                                        if ntl > 1.0e-8 and nt0l > 1.0e-8:
                                                            nt = nt_raw / ntl
                                                            nt0 = nt0_raw / nt0l
                                                            q_prev = u * pa0 + v * pb0 + w * pc0
                                                            side = 1.0 if (pi_prev - q_prev).dot(nt0) >= 0.0 else -1.0
                                                            n = side * nt
                                                            pen = d_eff - diff.dot(n)
                                                    hit = 1

                                        if hit == 1 and pen > 0.0:
                                            qx = ti.math.clamp(ti.cast(ti.floor(q_contact[0] * inv_cell), ti.i32), ix0, ix1)
                                            qy = ti.math.clamp(ti.cast(ti.floor(q_contact[1] * inv_cell), ti.i32), iy0, iy1)
                                            qz = ti.math.clamp(ti.cast(ti.floor(q_contact[2] * inv_cell), ti.i32), iz0, iz1)
                                            if qx == ix and qy == iy and qz == iz:
                                                wa, wb, wc = self.inv_ti[ia], self.inv_ti[ib], self.inv_ti[ic]
                                                wsum = wi + wa * u * u + wb * v * v + wc * w * w
                                                if wsum > 1.0e-12:
                                                    pen_c = ti.min(pen, max_push)
                                                    sc = pen_c / wsum

                                                    dp_rel = (pi - pi_prev) - (
                                                        u * (pa - pa0) + v * (pb - pb0) + w * (pc - pc0)
                                                    )
                                                    dp_t = dp_rel - dp_rel.dot(n) * n
                                                    dp_t_len = dp_t.norm()
                                                    fric = ti.Vector([0.0, 0.0, 0.0])
                                                    if dp_t_len > 1.0e-9 and mu_f > 0.0:
                                                        f_scale = ti.min(1.0, (mu_f * pen_c) / dp_t_len)
                                                        fric = -(f_scale / wsum) * dp_t

                                                    impulse = sc * n + fric
                                                    ti.atomic_add(self.dx_ti[i], wi * impulse)
                                                    ti.atomic_add(self.dcount_ti[i], 1)
                                                    if wa > 0.0:
                                                        ti.atomic_add(self.dx_ti[ia], (-wa * u) * impulse)
                                                        ti.atomic_add(self.dcount_ti[ia], 1)
                                                    if wb > 0.0:
                                                        ti.atomic_add(self.dx_ti[ib], (-wb * v) * impulse)
                                                        ti.atomic_add(self.dcount_ti[ib], 1)
                                                    if wc > 0.0:
                                                        ti.atomic_add(self.dx_ti[ic], (-wc * w) * impulse)
                                                        ti.atomic_add(self.dcount_ti[ic], 1)

        for i in range(self.num_verts):
            hits = self.dcount_ti[i]
            if hits > 0:
                denom = ti.max(1.0, 0.5 * ti.cast(hits, ti.f32))
                self.pos_ti[i] += (1.0 / denom) * self.dx_ti[i]

    # ------------------------------------------------------------------
    # AABB-Culled Non-Adjacent Edge-Edge (EE) Contact + Friction
    # ------------------------------------------------------------------
    @ti.kernel
    def _k_ee_contact(self, thick: ti.f32, inv_cell: ti.f32, mu_f: ti.f32):
        for i in range(self.num_verts):
            self.dx_ti[i] = ti.Vector([0.0, 0.0, 0.0])
            self.dcount_ti[i] = 0

        max_push = 2.0 * thick
        thick2 = thick * thick

        for e1 in range(self.num_edges):
            a0, a1 = self.edges[e1][0], self.edges[e1][1]
            wa0, wa1 = self.inv_ti[a0], self.inv_ti[a1]
            if wa0 + wa1 > 1.0e-12:
                pa0, pa1 = self.pos_ti[a0], self.pos_ti[a1]
                e1_lo = ti.min(pa0, pa1) - thick
                e1_hi = ti.max(pa0, pa1) + thick

                ix0 = ti.cast(ti.floor(e1_lo[0] * inv_cell), ti.i32)
                iy0 = ti.cast(ti.floor(e1_lo[1] * inv_cell), ti.i32)
                iz0 = ti.cast(ti.floor(e1_lo[2] * inv_cell), ti.i32)
                ix1 = ti.min(ix0 + 3, ti.cast(ti.floor(e1_hi[0] * inv_cell), ti.i32))
                iy1 = ti.min(iy0 + 3, ti.cast(ti.floor(e1_hi[1] * inv_cell), ti.i32))
                iz1 = ti.min(iz0 + 3, ti.cast(ti.floor(e1_hi[2] * inv_cell), ti.i32))

                for ix in range(ix0, ix1 + 1):
                    for iy in range(iy0, iy1 + 1):
                        for iz in range(iz0, iz1 + 1):
                            h = self._hash_cell(ix, iy, iz)
                            start = self.edge_cell_start[h]
                            end = ti.min(self.edge_cell_start[h + 1], MAX_HASH_ENTRIES)

                            for s_idx in range(start, end):
                                e2 = self.sorted_edges[s_idx]
                                if e1 < e2:
                                    b0, b1 = self.edges[e2][0], self.edges[e2][1]
                                    if a0 != b0 and a0 != b1 and a1 != b0 and a1 != b1:
                                        pb0, pb1 = self.pos_ti[b0], self.pos_ti[b1]

                                        e2_lo = ti.min(pb0, pb1)
                                        e2_hi = ti.max(pb0, pb1)
                                        if (
                                            e1_hi[0] >= e2_lo[0] and e1_lo[0] <= e2_hi[0]
                                            and e1_hi[1] >= e2_lo[1] and e1_lo[1] <= e2_hi[1]
                                            and e1_hi[2] >= e2_lo[2] and e1_lo[2] <= e2_hi[2]
                                        ):
                                            s, t, c1, c2 = closest_points_segments(pa0, pa1, pb0, pb1)
                                            diff = c1 - c2
                                            d2 = diff.norm_sqr()
                                            if d2 < thick2:
                                                mid = 0.5 * (c1 + c2)
                                                mx = ti.math.clamp(ti.cast(ti.floor(mid[0] * inv_cell), ti.i32), ix0, ix1)
                                                my = ti.math.clamp(ti.cast(ti.floor(mid[1] * inv_cell), ti.i32), iy0, iy1)
                                                mz = ti.math.clamp(ti.cast(ti.floor(mid[2] * inv_cell), ti.i32), iz0, iz1)
                                                if mx == ix and my == iy and mz == iz:
                                                    c1_rest = (1.0 - s) * self.rest_ti[a0] + s * self.rest_ti[a1]
                                                    c2_rest = (1.0 - t) * self.rest_ti[b0] + t * self.rest_ti[b1]
                                                    d_eff = ti.min(thick, 0.85 * (c1_rest - c2_rest).norm())

                                                    if d_eff > 1.0e-4 and d2 < d_eff * d_eff:
                                                        pa0_prev, pa1_prev = self.prev_ti[a0], self.prev_ti[a1]
                                                        pb0_prev, pb1_prev = self.prev_ti[b0], self.prev_ti[b1]
                                                        c1_prev = (1.0 - s) * pa0_prev + s * pa1_prev
                                                        c2_prev = (1.0 - t) * pb0_prev + t * pb1_prev
                                                        diff0 = c1_prev - c2_prev
                                                        d0_sq = diff0.norm_sqr()

                                                        n = ti.Vector([0.0, 1.0, 0.0])
                                                        pen = 0.0
                                                        valid_n = 0

                                                        if d2 > 1.0e-12:
                                                            d = ti.sqrt(d2)
                                                            n = diff / d
                                                            pen = d_eff - d
                                                            valid_n = 1
                                                            if d0_sq > 1.0e-12 and diff.dot(diff0) < 0.0:
                                                                n = diff0 / ti.sqrt(d0_sq)
                                                                pen = d_eff - diff.dot(n)
                                                        elif d0_sq > 1.0e-12:
                                                            n = diff0 / ti.sqrt(d0_sq)
                                                            pen = d_eff
                                                            valid_n = 1

                                                        if valid_n == 1 and pen > 0.0:
                                                            wb0, wb1 = self.inv_ti[b0], self.inv_ti[b1]
                                                            u0, u1 = 1.0 - s, s
                                                            v0, v1 = 1.0 - t, t
                                                            wsum = (
                                                                wa0 * u0 * u0
                                                                + wa1 * u1 * u1
                                                                + wb0 * v0 * v0
                                                                + wb1 * v1 * v1
                                                            )
                                                            if wsum > 1.0e-12:
                                                                pen_c = ti.min(pen, max_push)
                                                                sc = pen_c / wsum

                                                                dp_rel = (c1 - c1_prev) - (c2 - c2_prev)
                                                                dp_t = dp_rel - dp_rel.dot(n) * n
                                                                dp_t_len = dp_t.norm()
                                                                fric = ti.Vector([0.0, 0.0, 0.0])
                                                                if dp_t_len > 1.0e-9 and mu_f > 0.0:
                                                                    f_scale = ti.min(1.0, (mu_f * pen_c) / dp_t_len)
                                                                    fric = -(f_scale / wsum) * dp_t

                                                                impulse = sc * n + fric
                                                                if wa0 > 0.0:
                                                                    ti.atomic_add(self.dx_ti[a0], (wa0 * u0) * impulse)
                                                                    ti.atomic_add(self.dcount_ti[a0], 1)
                                                                if wa1 > 0.0:
                                                                    ti.atomic_add(self.dx_ti[a1], (wa1 * u1) * impulse)
                                                                    ti.atomic_add(self.dcount_ti[a1], 1)
                                                                if wb0 > 0.0:
                                                                    ti.atomic_add(self.dx_ti[b0], (-wb0 * v0) * impulse)
                                                                    ti.atomic_add(self.dcount_ti[b0], 1)
                                                                if wb1 > 0.0:
                                                                    ti.atomic_add(self.dx_ti[b1], (-wb1 * v1) * impulse)
                                                                    ti.atomic_add(self.dcount_ti[b1], 1)

        for i in range(self.num_verts):
            hits = self.dcount_ti[i]
            if hits > 0:
                denom = ti.max(1.0, 0.5 * ti.cast(hits, ti.f32))
                self.pos_ti[i] += (1.0 / denom) * self.dx_ti[i]

    # ------------------------------------------------------------------
    # AABB-Culled Zero-Energy Edge-Triangle Untangling Pass
    # ------------------------------------------------------------------
    @ti.kernel
    def _k_edge_tri_untangle(self, thick: ti.f32, inv_cell: ti.f32):
        for i in range(self.num_verts):
            self.dx_ti[i] = ti.Vector([0.0, 0.0, 0.0])
            self.dcount_ti[i] = 0

        max_pull = 2.0 * thick

        for e in range(self.num_edges):
            i = self.edges[e][0]
            j = self.edges[e][1]
            wi = self.inv_ti[i]
            wj = self.inv_ti[j]
            if wi + wj > 1.0e-12:
                p = self.pos_ti[i]
                q = self.pos_ti[j]
                d = q - p

                lo = ti.min(p, q)
                hi = ti.max(p, q)
                ix0 = ti.cast(ti.floor(lo[0] * inv_cell), ti.i32)
                iy0 = ti.cast(ti.floor(lo[1] * inv_cell), ti.i32)
                iz0 = ti.cast(ti.floor(lo[2] * inv_cell), ti.i32)
                ix1 = ti.min(ix0 + 3, ti.cast(ti.floor(hi[0] * inv_cell), ti.i32))
                iy1 = ti.min(iy0 + 3, ti.cast(ti.floor(hi[1] * inv_cell), ti.i32))
                iz1 = ti.min(iz0 + 3, ti.cast(ti.floor(hi[2] * inv_cell), ti.i32))

                for ix in range(ix0, ix1 + 1):
                    for iy in range(iy0, iy1 + 1):
                        for iz in range(iz0, iz1 + 1):
                            h = self._hash_cell(ix, iy, iz)
                            start = self.tri_cell_start[h]
                            end = ti.min(self.tri_cell_start[h + 1], MAX_HASH_ENTRIES)

                            for s_idx in range(start, end):
                                t = self.sorted_tris[s_idx]
                                ia = self.tri_ti[t][0]
                                ib = self.tri_ti[t][1]
                                ic = self.tri_ti[t][2]
                                if i != ia and i != ib and i != ic and j != ia and j != ib and j != ic:
                                    a = self.pos_ti[ia]
                                    b = self.pos_ti[ib]
                                    c = self.pos_ti[ic]

                                    t_lo = ti.min(a, ti.min(b, c))
                                    t_hi = ti.max(a, ti.max(b, c))
                                    if (
                                        hi[0] >= t_lo[0] and lo[0] <= t_hi[0]
                                        and hi[1] >= t_lo[1] and lo[1] <= t_hi[1]
                                        and hi[2] >= t_lo[2] and lo[2] <= t_hi[2]
                                    ):
                                        e1 = b - a
                                        e2 = c - a
                                        h_vec = d.cross(e2)
                                        det = e1.dot(h_vec)
                                        if ti.abs(det) > 1.0e-8:
                                            inv_det = 1.0 / det
                                            s_vec = p - a
                                            u = s_vec.dot(h_vec) * inv_det
                                            if u >= 0.0 and u <= 1.0:
                                                q_vec = s_vec.cross(e1)
                                                v = d.dot(q_vec) * inv_det
                                                if v >= 0.0 and u + v <= 1.0:
                                                    t_hit = e2.dot(q_vec) * inv_det
                                                    if t_hit > 0.02 and t_hit < 0.98:
                                                        hit_pt = p + t_hit * d
                                                        hx = ti.math.clamp(ti.cast(ti.floor(hit_pt[0] * inv_cell), ti.i32), ix0, ix1)
                                                        hy = ti.math.clamp(ti.cast(ti.floor(hit_pt[1] * inv_cell), ti.i32), iy0, iy1)
                                                        hz = ti.math.clamp(ti.cast(ti.floor(hit_pt[2] * inv_cell), ti.i32), iz0, iz1)
                                                        if hx == ix and hy == iy and hz == iz:
                                                            n_raw = e1.cross(e2)
                                                            nl = n_raw.norm()
                                                            if nl > 1.0e-8:
                                                                n = n_raw / nl
                                                                w_bary = 1.0 - u - v
                                                                wa = self.inv_ti[ia]
                                                                wb = self.inv_ti[ib]
                                                                wc = self.inv_ti[ic]

                                                                if t_hit < 0.5:
                                                                    dir_sign = 1.0 if d.dot(n) >= 0.0 else -1.0
                                                                    n_pull = dir_sign * n
                                                                    depth = ti.min(ti.abs((p - a).dot(n)) + 0.5 * thick, max_pull)
                                                                    wsum = wi + wa * w_bary * w_bary + wb * u * u + wc * v * v
                                                                    if wsum > 1.0e-12:
                                                                        sc = depth / wsum
                                                                        if wi > 0.0:
                                                                            ti.atomic_add(self.dx_ti[i], (wi * sc) * n_pull)
                                                                            ti.atomic_add(self.dcount_ti[i], 1)
                                                                        if wa > 0.0:
                                                                            ti.atomic_add(self.dx_ti[ia], (-wa * w_bary * sc) * n_pull)
                                                                            ti.atomic_add(self.dcount_ti[ia], 1)
                                                                        if wb > 0.0:
                                                                            ti.atomic_add(self.dx_ti[ib], (-wb * u * sc) * n_pull)
                                                                            ti.atomic_add(self.dcount_ti[ib], 1)
                                                                        if wc > 0.0:
                                                                            ti.atomic_add(self.dx_ti[ic], (-wc * v * sc) * n_pull)
                                                                            ti.atomic_add(self.dcount_ti[ic], 1)
                                                                else:
                                                                    dir_sign = -1.0 if d.dot(n) >= 0.0 else 1.0
                                                                    n_pull = dir_sign * n
                                                                    depth = ti.min(ti.abs((q - a).dot(n)) + 0.5 * thick, max_pull)
                                                                    wsum = wj + wa * w_bary * w_bary + wb * u * u + wc * v * v
                                                                    if wsum > 1.0e-12:
                                                                        sc = depth / wsum
                                                                        if wj > 0.0:
                                                                            ti.atomic_add(self.dx_ti[j], (wj * sc) * n_pull)
                                                                            ti.atomic_add(self.dcount_ti[j], 1)
                                                                        if wa > 0.0:
                                                                            ti.atomic_add(self.dx_ti[ia], (-wa * w_bary * sc) * n_pull)
                                                                            ti.atomic_add(self.dcount_ti[ia], 1)
                                                                        if wb > 0.0:
                                                                            ti.atomic_add(self.dx_ti[ib], (-wb * u * sc) * n_pull)
                                                                            ti.atomic_add(self.dcount_ti[ib], 1)
                                                                        if wc > 0.0:
                                                                            ti.atomic_add(self.dx_ti[ic], (-wc * v * sc) * n_pull)
                                                                            ti.atomic_add(self.dcount_ti[ic], 1)

        for i in range(self.num_verts):
            hits = self.dcount_ti[i]
            if hits > 0:
                corr = (0.75 / ti.cast(hits, ti.f32)) * self.dx_ti[i]
                self.pos_ti[i] += corr
                self.prev_ti[i] += 0.9 * corr

    # ------------------------------------------------------------------
    # Environment Collisions & Velocity Recovery
    # ------------------------------------------------------------------
    @ti.kernel
    def _k_env_collision(
        self,
        thick: ti.f32,
        ground_y: ti.f32,
        do_obs: ti.i32,
        cx: ti.f32,
        cy: ti.f32,
        cz: ti.f32,
        half_e: ti.f32,
    ):
        margin = thick + 0.03
        center = ti.Vector([cx, cy, cz])
        b = ti.Vector([half_e, half_e, half_e])

        for i in range(self.num_verts):
            if self.inv_ti[i] > 0.0:
                p = self.pos_ti[i]
                if p[1] < ground_y + thick:
                    p[1] = ground_y + thick

                if do_obs == 1:
                    rel = p - center
                    q = ti.abs(rel) - b
                    outside = ti.max(q, 0.0)
                    out_len = outside.norm()
                    if out_len > 0.0:
                        if out_len < margin:
                            s = ti.Vector([
                                1.0 if rel[0] >= 0.0 else -1.0,
                                1.0 if rel[1] >= 0.0 else -1.0,
                                1.0 if rel[2] >= 0.0 else -1.0,
                            ])
                            n = (outside / out_len) * s
                            p += (margin - out_len) * n
                    else:
                        if q[0] >= q[1] and q[0] >= q[2]:
                            p[0] = cx + (half_e + margin) * (1.0 if rel[0] >= 0.0 else -1.0)
                        elif q[1] >= q[0] and q[1] >= q[2]:
                            p[1] = cy + (half_e + margin) * (1.0 if rel[1] >= 0.0 else -1.0)
                        else:
                            p[2] = cz + (half_e + margin) * (1.0 if rel[2] >= 0.0 else -1.0)

                self.pos_ti[i] = p

    @ti.kernel
    def _k_recover_and_pins(self, inv_h: ti.f32, vmax: ti.f32):
        for i in range(self.num_verts):
            if self.inv_ti[i] > 0.0:
                v = (self.pos_ti[i] - self.prev_ti[i]) * inv_h
                s = v.norm()
                if s > vmax:
                    v *= vmax / s
                self.vel_ti[i] = v
            else:
                self.pos_ti[i] = self.fixed_pos_ti[i]
                if ti.static(self.kinematic_pins):
                    self.vel_ti[i] = self.fixed_vel_ti[i]
                else:
                    self.vel_ti[i] = ti.Vector([0.0, 0.0, 0.0])

    # ------------------------------------------------------------------
    # Interleaved Substep Loop
    # ------------------------------------------------------------------
    def step(self, dt: float, wind_vec: tuple = (0.0, 5.0, 0.0)):
        h = float(dt) / self.substeps
        inv_h = 1.0 / h
        inv_h2 = inv_h * inv_h
        damp = math.exp(-self.damping * h)
        wx, wy, wz = float(wind_vec[0]), float(wind_vec[1]), float(wind_vec[2])
        gx, gy, gz = self.gravity

        cell_size = max(self.thickness * 4.0, 0.06)
        inv_cell = 1.0 / cell_size
        hash_pad = self.thickness + 0.025
        max_bend_disp = 0.5 * self.thickness
        do_obs = 1 if self.enable_obstacle else 0
        cx, cy, cz = self.cube_center
        last_it = self.iterations - 1

        for s in range(self.substeps):
            self._k_substep_predict(
                h,
                damp,
                self.max_velocity,
                inv_h,
                1 if s > 0 else 0,
                1. / (self.substeps - s),
                wx,
                wy,
                wz,
                self.drag_k,
                self.backface_drag_ratio,
                gx,
                gy,
                gz,
                self.time + s * h,
            )

            need_tri_hash = self.enable_self_collision or self.enable_untangling
            need_edge_hash = self.enable_self_collision and self.enable_ee_collision
            if s % self.self_collision_interval == 0:
                if need_tri_hash:
                    self._k_tri_hash_build(inv_cell, hash_pad)
                if need_edge_hash:
                    self._k_edge_hash_build(inv_cell, hash_pad)

            for it in range(self.iterations):
                self._k_solve_cloth_iter(inv_h2, self.bending_compliance, max_bend_disp)
                self._project_payload(False)
                if self.enable_self_collision and (it == 0 or it == last_it):
                    self._k_vt_contact(self.thickness, inv_cell, self.friction)
                    if it == last_it and self.enable_ee_collision:
                        self._k_ee_contact(self.thickness, inv_cell, self.friction)

            if self.enable_untangling and (s % 2 == 1):
                self._k_edge_tri_untangle(self.thickness, inv_cell)

            self._k_env_collision(
                self.thickness, self.ground_y, do_obs, cx, cy, cz, self.cube_half_extent
            )
            self._project_payload(True)

        self._finish_step()
        self._k_recover_and_pins(inv_h, self.max_velocity)
        self.time += float(dt)
