"""
Standalone GPU XPBD V3.0-Fast Viewer & Collision Sandbox
Tests SqSheet and 24Spheroid (with suspension lines) in Open, Bundled (Accordion),
and Compact Nested 3-Layer Z-Fold states.

Usage:
  python run_all.py
  python run_all.py --backend cuda
"""

import argparse
import math
import numpy as np
import taichi as ti

from xpbd import XPBDCloth


MESH_CONFIGS = [
    {"key": "1", "name": "Flat (SqSheet)", "file": "meshes/SqSheet.obj", "color": (0.25, 0.65, 0.95)},
    {"key": "2", "name": "Spheroid (24-Gore)", "file": "meshes/24Spheroid.obj", "color": (0.2, 0.8, 0.8)},
]


def parse_obj_with_lines(filepath: str):
    """Parse vertices, triangles, and explicit 'l' suspension lines from an OBJ."""
    verts, faces, lines = [], [], []
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "v" and len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif tag == "f" and len(parts) >= 4:
                n_v = len(verts)
                idx = [int(t.split("/")[0]) for t in parts[1:]]
                idx = [i - 1 if i > 0 else n_v + i for i in idx]
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[k], idx[k + 1]])
            elif tag == "l" and len(parts) >= 3:
                n_v = len(verts)
                idx = [int(t.split("/")[0]) for t in parts[1:]]
                idx = [i - 1 if i > 0 else n_v + i for i in idx]
                for k in range(len(idx) - 1):
                    lines.append([idx[k], idx[k + 1]])
    return (
        np.asarray(verts, dtype=np.float64),
        np.asarray(faces, dtype=np.int32).reshape(-1, 3),
        np.asarray(lines, dtype=np.int32).reshape(-1, 2),
    )


def make_cube_mesh(center=(0.0, 0.85, 0.0), half_extent=0.32):
    """Build a triangulated cube mesh (8 verts, 12 tris, outward normals)."""
    cx, cy, cz = center
    h = half_extent
    verts = np.array([
        [cx - h, cy - h, cz - h], [cx + h, cy - h, cz - h],
        [cx + h, cy + h, cz - h], [cx - h, cy + h, cz - h],
        [cx - h, cy - h, cz + h], [cx + h, cy - h, cz + h],
        [cx + h, cy + h, cz + h], [cx - h, cy + h, cz + h],
    ], dtype=np.float32)
    tris = np.array([
        [0, 2, 1], [0, 3, 2],  # -z
        [4, 5, 6], [4, 6, 7],  # +z
        [0, 1, 5], [0, 5, 4],  # -y
        [2, 3, 7], [2, 7, 6],  # +y
        [0, 4, 7], [0, 7, 3],  # -x
        [1, 2, 6], [1, 6, 5],  # +x
    ], dtype=np.int32)
    return verts, tris


def compute_vertex_masses(
    verts: np.ndarray,
    tris: np.ndarray,
    rho_area: float = 0.15,
    string_node_mass: float = 0.00015,
):
    """Area-weighted canopy masses with bounded apex mass ratio + lightweight string nodes."""
    masses = np.zeros(len(verts), dtype=np.float64)
    tp = verts[tris]
    areas = 0.5 * np.linalg.norm(np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0]), axis=1)
    np.add.at(masses, tris.ravel(), np.repeat(areas * rho_area / 3.0, 3))

    canopy_mask = masses > 0.0
    if np.any(canopy_mask):
        med_mass = float(np.median(masses[canopy_mask]))
        min_canopy_mass = 0.25 * med_mass
        masses[canopy_mask] = np.maximum(masses[canopy_mask], min_canopy_mass)

    masses[~canopy_mask] = float(string_node_mass)
    return masses


def _pleat_outer_radius(
    L_gore_target: float,
    ri: float,
    dtheta: float,
    local_u: np.ndarray,
    rad_frac: np.ndarray,
) -> float:
    """Solve exactly for r_out >= ri so the 5-segment pleated gore matches L_gore_target."""
    u_ext = np.append(local_u, 1.0)
    rf_ext = np.append(rad_frac, rad_frac[0])
    ang = u_ext * dtheta
    cos_a = np.cos(ang)
    sin_a = np.sin(ang)

    def gore_len(dr: float) -> float:
        r = ri + rf_ext * dr
        x = r * cos_a
        z = r * sin_a
        return float(np.hypot(np.diff(x), np.diff(z)).sum())

    if gore_len(0.0) >= L_gore_target:
        return ri

    lo, hi = 0.0, 0.5 * L_gore_target
    while gore_len(hi) < L_gore_target:
        hi *= 1.5
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if gore_len(mid) < L_gore_target:
            lo = mid
        else:
            hi = mid
    return ri + 0.5 * (lo + hi)


def fold_24spheroid_isometric(
    rest_pos: np.ndarray,
    tris: np.ndarray,
    lines: np.ndarray,
    pinned_indices: np.ndarray,
    d_clear: float = 0.030,
    skirt_y: float = 1.65,
    z_fold: bool = False,
) -> np.ndarray:
    """
    Isometrically folds the 21x120 (24-gore) 24Spheroid canopy into a low-strain,
    intersection-free radial accordion or compact in-phase nested 3-layer Z-fold.
    """
    n_rings, n_per_ring, n_gores = 21, 120, 24
    n_canopy = n_rings * n_per_ring
    verts_per_gore = n_per_ring // n_gores  # 5

    pos = rest_pos.copy()
    canopy_rest = rest_pos[:n_canopy].reshape(n_rings, n_per_ring, 3)

    r_rest = np.hypot(canopy_rest[:, :, 0], canopy_rest[:, :, 2]).mean(axis=1)
    y_rest = canopy_rest[:, :, 1].mean(axis=1)
    ds_meridian = np.hypot(np.diff(r_rest), np.diff(y_rest))

    L_gore = np.zeros(n_rings)
    for i in range(n_rings):
        ring_next = np.roll(canopy_rest[i], -1, axis=0)
        edge_lens = np.linalg.norm(ring_next - canopy_rest[i], axis=1)
        L_gore[i] = edge_lens.sum() / n_gores

    dtheta = 2.0 * math.pi / n_gores
    local_u = np.array([0.0, 0.22, 0.42, 0.58, 0.78])
    rad_frac = np.array([1.0, 0.5, 0.0, 0.0, 0.5])

    r_in_min = (n_gores * d_clear) / (2.0 * math.pi)
    r_in = np.zeros(n_rings)
    r_out = np.zeros(n_rings)
    y_folded = np.zeros(n_rings)

    if not z_fold:
        for i in range(n_rings):
            ri = min(r_in_min, r_rest[i])
            r_in[i] = ri
            r_out[i] = _pleat_outer_radius(L_gore[i], ri, dtheta, local_u, rad_frac)

        y_folded[-1] = skirt_y
        for i in range(n_rings - 2, -1, -1):
            r_avg_curr = 0.5 * (r_in[i] + r_out[i])
            r_avg_prev = 0.5 * (r_in[i + 1] + r_out[i + 1])
            dr_mer = abs(r_avg_curr - r_avg_prev)
            dy = math.sqrt(max(ds_meridian[i] ** 2 - dr_mer ** 2, 0.0))
            y_folded[i] = y_folded[i + 1] + dy
    else:
        # Compact in-phase nested 3-layer Z-fold (~0.69 m diameter, ~15 mm 2D wall clearance)
        a0, a1 = 5, 7
        b0, b1 = 12, 14

        for i in range(0, a0 + 1):
            ri = min(r_in_min, r_rest[i])
            r_in[i] = ri
            r_out[i] = _pleat_outer_radius(L_gore[i], ri, dtheta, local_u, rad_frac)

        ri_mid = r_in_min + 0.055
        for i in range(a1, b0 + 1):
            ri = min(ri_mid, r_rest[i])
            r_in[i] = ri
            r_out[i] = _pleat_outer_radius(L_gore[i], ri, dtheta, local_u, rad_frac)

        ri_out = ri_mid + 0.068
        for i in range(b1, n_rings):
            ri = min(ri_out, r_rest[i])
            r_in[i] = ri
            r_out[i] = _pleat_outer_radius(L_gore[i], ri, dtheta, local_u, rad_frac)

        for i in range(a0 + 1, a1):
            t = (i - a0) / (a1 - a0)
            ri = (1.0 - t) * r_in[a0] + t * r_in[a1]
            r_in[i] = min(ri, r_rest[i])
            r_out[i] = _pleat_outer_radius(L_gore[i], r_in[i], dtheta, local_u, rad_frac)

        for i in range(b0 + 1, b1):
            t = (i - b0) / (b1 - b0)
            ri = (1.0 - t) * r_in[b0] + t * r_in[b1]
            r_in[i] = min(ri, r_rest[i])
            r_out[i] = _pleat_outer_radius(L_gore[i], r_in[i], dtheta, local_u, rad_frac)

        y_folded[-1] = skirt_y
        for i in range(n_rings - 2, -1, -1):
            r_avg_curr = 0.5 * (r_in[i] + r_out[i])
            r_avg_prev = 0.5 * (r_in[i + 1] + r_out[i + 1])
            dr_mer = abs(r_avg_curr - r_avg_prev)
            dy = math.sqrt(max(ds_meridian[i] ** 2 - dr_mer ** 2, 0.0))
            if a0 + 1 <= i <= b0:
                y_folded[i] = y_folded[i + 1] - dy
            else:
                y_folded[i] = y_folded[i + 1] + dy

    canopy_folded = np.zeros_like(canopy_rest)
    theta0 = math.atan2(canopy_rest[-1, 0, 2], canopy_rest[-1, 0, 0])

    for i in range(n_rings):
        for g in range(n_gores):
            base_theta = theta0 + g * dtheta
            for k in range(verts_per_gore):
                idx = g * verts_per_gore + k
                th = base_theta + local_u[k] * dtheta
                r = r_in[i] + rad_frac[k] * (r_out[i] - r_in[i])
                canopy_folded[i, idx, 0] = r * math.cos(th)
                canopy_folded[i, idx, 1] = y_folded[i]
                canopy_folded[i, idx, 2] = r * math.sin(th)

    pos[:n_canopy] = canopy_folded.reshape(n_canopy, 3)

    if len(lines) > 0:
        canopy_mask = np.zeros(len(pos), dtype=bool)
        canopy_mask[:n_canopy] = True
        fixed = canopy_mask.copy()
        fixed[pinned_indices] = True
        adj = [[] for _ in range(len(pos))]
        for u, v in lines:
            adj[u].append(v)
            adj[v].append(u)
        free_nodes = [i for i in range(len(pos)) if not fixed[i] and len(adj[i]) > 0]
        for _ in range(100):
            for i in free_nodes:
                pos[i] = np.mean(pos[adj[i]], axis=0)

    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    l0 = np.linalg.norm(rest_pos[edges[:, 0]] - rest_pos[edges[:, 1]], axis=1)
    l1 = np.linalg.norm(pos[edges[:, 0]] - pos[edges[:, 1]], axis=1)
    strain = np.abs(l1 - l0) / np.maximum(l0, 1e-8)
    min_pleat_pitch = 2.0 * math.pi * r_in_min / n_gores
    max_outer_diam = 2.0 * float(r_out.max())
    print(
        f"[Fold 24Spheroid] z_fold={z_fold} | outer_diam={max_outer_diam:.2f}m, "
        f"height={y_folded.max()-y_folded.min():.2f}m | "
        f"pleat_pitch={min_pleat_pitch*1000:.1f}mm | "
        f"mean_strain={strain.mean()*100:.2f}%, p95_strain={np.percentile(strain, 95)*100:.2f}%"
    )
    return pos


def make_sheet_bundled_positions(rest_pos: np.ndarray, pinned_indices: np.ndarray):
    """Gentle pleated configuration for the flat SqSheet."""
    pos = rest_pos.copy()
    pin_mask = np.zeros(len(pos), dtype=bool)
    pin_mask[pinned_indices] = True
    free = ~pin_mask
    cx = float(np.mean(pos[:, 0]))
    cz = float(np.mean(pos[:, 2]))
    dx = pos[:, 0] - cx
    dz = pos[:, 2] - cz
    r = np.hypot(dx, dz)
    theta = np.arctan2(dz, dx)
    scale = 0.55 + 0.10 * np.sin(6.0 * theta)
    pos[free, 0] = cx + dx[free] * scale[free]
    pos[free, 2] = cz + dz[free] * scale[free]
    pos[free, 1] = pos[free, 1] + 0.12 * np.cos(4.0 * theta[free]) * r[free]
    return pos


class MeshSim:
    def __init__(self, cfg: dict, dt: float, cube_center: tuple, cube_half: float):
        self.name = cfg["name"]
        self.color = cfg["color"]
        self.dt = dt
        # Half-frame UI tick (1/120 s with 8 substeps -> identical h = 1/960 s, 2x GUI polling)
        self.frame_dt = dt * 2

        verts, tris, lines = parse_obj_with_lines(cfg["file"])
        self.has_strings = len(lines) > 0
        is_fine = "Spheroid" in self.name

        if not self.has_strings:
            verts[:, 1] += 1.6
            corners = [
                np.argmin(verts[:, 0] + verts[:, 2]),
                np.argmin(-verts[:, 0] + verts[:, 2]),
                np.argmin(verts[:, 0] - verts[:, 2]),
                np.argmin(-verts[:, 0] - verts[:, 2]),
            ]
            pins = np.array(corners, dtype=np.int64)
            seam_verts = None
        else:
            used = np.zeros(len(verts), dtype=bool)
            used[tris.ravel()] = True
            extra_idx = np.where(~used)[0]
            lowest_4 = extra_idx[np.argsort(verts[extra_idx, 1])[:4]]
            pins = lowest_4.astype(np.int64)
            seam_verts = np.array(
                [r * 120 + g * 5 for r in range(21) for g in range(24)],
                dtype=np.int64,
            )

        masses = compute_vertex_masses(verts, tris)
        self.open_pos = verts.copy()

        thickness = 0.008 if is_fine else 0.025
        if is_fine:
            self.bundled_pos = fold_24spheroid_isometric(
                verts, tris, lines, pins, d_clear=0.030, skirt_y=1.65, z_fold=False
            )
            self.zfold_pos = fold_24spheroid_isometric(
                verts, tris, lines, pins, d_clear=0.024, skirt_y=1.65, z_fold=True
            )
        else:
            self.bundled_pos = make_sheet_bundled_positions(verts, pins)
            self.zfold_pos = self.bundled_pos

        self.mode = "open"
        self.solver = XPBDCloth(
            rest_positions=verts,
            initial_positions=self.open_pos,
            triangles=tris,
            masses=masses,
            pinned_indices=pins,
            extra_edges=lines if self.has_strings else None,
            seam_vertices=seam_verts,
            seam_stiffness_mult=4.0,
            substeps=8 if is_fine else 4,
            iterations=2,
            bending_compliance=1.0 if is_fine else 10.0,
            damping=0.45,
            backface_drag_ratio=0.35 if is_fine else 1.0,
            max_velocity=12.0,
            thickness=thickness,
            friction=0.10,
            ground_y=0.0,
            cube_center=cube_center,
            cube_half_extent=cube_half,
            self_collision_interval=1,
        )

        self.indices_ti = ti.field(ti.i32, shape=tris.size)
        self.indices_ti.from_numpy(tris.ravel().astype(np.int32))
        self.pins_ti = ti.Vector.field(3, ti.f32, shape=len(pins))
        self.pins_ti.from_numpy(verts[pins].astype(np.float32))

        if self.has_strings:
            self.num_lines = len(lines)
            self.line_edges_ti = ti.Vector.field(2, ti.i32, shape=self.num_lines)
            self.line_edges_ti.from_numpy(lines.astype(np.int32))
            self.line_verts_ti = ti.Vector.field(3, ti.f32, shape=self.num_lines * 2)
        else:
            self.num_lines = 0
            self.line_edges_ti = None
            self.line_verts_ti = None

    def reset(self, mode: str = None):
        if mode is not None:
            self.mode = mode
        if self.mode == "bundled":
            init_p = self.bundled_pos
        elif self.mode == "zfold":
            init_p = self.zfold_pos
        else:
            init_p = self.open_pos
        self.solver.reset(init_p)


def main():
    parser = argparse.ArgumentParser(description="Standalone GPU XPBD V3.0-Fast Collision Sandbox")
    parser.add_argument("--backend", choices=["vulkan", "cuda", "cpu"], default="vulkan")
    parser.add_argument("--dt", type=float, default=1 / 240)
    args = parser.parse_args()

    ti.init(arch=getattr(ti, args.backend))

    @ti.kernel
    def update_line_verts(pos: ti.template(), edges: ti.template(), out_verts: ti.template(), n_lines: ti.i32):
        for e in range(n_lines):
            out_verts[2 * e] = pos[edges[e][0]]
            out_verts[2 * e + 1] = pos[edges[e][1]]

    cube_y = 0.85
    cube_half = 0.32
    obs_verts_np, obs_tris_np = make_cube_mesh(center=(0.0, cube_y, 0.0), half_extent=cube_half)
    obs_verts_ti = ti.Vector.field(3, ti.f32, shape=len(obs_verts_np))
    obs_tris_ti = ti.field(ti.i32, shape=obs_tris_np.size)
    obs_verts_ti.from_numpy(obs_verts_np)
    obs_tris_ti.from_numpy(obs_tris_np.ravel())

    g_verts = ti.Vector.field(3, ti.f32, shape=4)
    g_tris = ti.field(ti.i32, shape=6)
    g_verts.from_numpy(np.array([[-4, 0, -4], [4, 0, -4], [4, 0, 4], [-4, 0, 4]], dtype=np.float32))
    g_tris.from_numpy(np.array([0, 2, 1, 0, 3, 2], dtype=np.int32))

    sims = {cfg["name"]: MeshSim(cfg, args.dt, (0.0, cube_y, 0.0), cube_half) for cfg in MESH_CONFIGS}
    active_name = MESH_CONFIGS[1]["name"]
    cur = sims[active_name]

    window = ti.ui.Window("XPBD V3.0-Fast GPU - Robust Parachute Deployment", (1280, 800), vsync=False)
    canvas = window.get_canvas()
    scene = window.get_scene()
    camera = ti.ui.Camera()

    def reset_camera():
        camera.position(3, 3, 3)
        camera.lookat(0.0, 2, 0.0)
        camera.up(0, 1, 0)

    reset_camera()

    updraft = 6.0
    gust = 0.5
    gust_freq = 0.25
    wind_ramp_s = 0.35
    paused = False
    wireframe = False
    show_cube = False

    while window.running:
        for ev in window.get_events(ti.ui.PRESS):
            if ev.key == ti.ui.ESCAPE:
                window.running = False
            elif ev.key == ti.ui.SPACE:
                paused = not paused
            elif ev.key == "r":
                cur.reset()
            elif ev.key == "c":
                show_cube = not show_cube
            elif ev.key == "1":
                active_name = MESH_CONFIGS[0]["name"]
                cur = sims[active_name]
            elif ev.key == "2":
                active_name = MESH_CONFIGS[1]["name"]
                cur = sims[active_name]

        cur.solver.enable_obstacle = show_cube
        if not paused:
            ramp = 1.0 if wind_ramp_s <= 1e-4 else min(1.0, cur.solver.time / wind_ramp_s)
            wx = ramp * gust * math.sin(2.0 * math.pi * gust_freq * cur.solver.time)
            wy = ramp * updraft
            cur.solver.step(cur.frame_dt, (wx, wy, 0.0))

        with window.GUI.sub_window("XPBD V3.0-Fast Controls", 0.02, 0.02, 0.31, 0.90) as gui:
            gui.text("=== SHAPE ===")
            for cfg in MESH_CONFIGS:
                lbl = f"[{cfg['key']}] {cfg['name']}"
                if active_name == cfg["name"]:
                    lbl = f"--> {lbl} <--"
                if gui.button(lbl):
                    active_name = cfg["name"]
                    cur = sims[active_name]

            gui.text("--------------------------------")
            gui.text(f"Mode: {cur.mode.upper()} | t = {cur.solver.time:.2f} s")
            if gui.button("Reset: Open"):
                cur.reset("open")
            if gui.button("Reset: Bundled (Accordion)"):
                cur.reset("bundled")
            if gui.button("Reset: Bundled (Z-Fold)"):
                cur.reset("zfold")

            gui.text("--------------------------------")
            gui.text("=== COLLISION & UNTANGLING ===")
            cur.solver.enable_self_collision = gui.checkbox("Swept VT CCD + Contact", cur.solver.enable_self_collision)
            cur.solver.enable_ee_collision = gui.checkbox("Edge-Edge (EE) Contact", cur.solver.enable_ee_collision)
            cur.solver.enable_untangling = gui.checkbox("Zero-Energy Untangling", cur.solver.enable_untangling)
            show_cube = gui.checkbox("Mesh Cube Obstacle (C)", show_cube)
            cur.solver.thickness = gui.slider_float("Thickness (m)", cur.solver.thickness, 0.003, 0.04)
            cur.solver.friction = gui.slider_float("Contact Friction", cur.solver.friction, 0.0, 0.8)
            cur.solver.bending_compliance = gui.slider_float("Bend Compliance", cur.solver.bending_compliance, 1.0, 150.0)

            new_cube_y = gui.slider_float("Cube Height (m)", cube_y, 0.35, 2.5)
            if abs(new_cube_y - cube_y) > 1e-4:
                cube_y = new_cube_y
                obs_verts_np, _ = make_cube_mesh(center=(0.0, cube_y, 0.0), half_extent=cube_half)
                obs_verts_ti.from_numpy(obs_verts_np)
                for s in sims.values():
                    s.solver.cube_center = (0.0, cube_y, 0.0)

            gui.text("--------------------------------")
            gui.text("=== WIND ===")
            updraft = gui.slider_float("Updraft (m/s)", updraft, 0.0, 12.0)
            gust = gui.slider_float("Gust (m/s)", gust, 0.0, 8.0)
            gust_freq = gui.slider_float("Gust Freq (Hz)", gust_freq, 0.0, 2.0)
            wind_ramp_s = gui.slider_float("Wind Ramp (s)", wind_ramp_s, 0.0, 1.5)

            gui.text("--------------------------------")
            if gui.button("Resume" if paused else "Pause (Space)"):
                paused = not paused
            if gui.button("Reset Camera"):
                reset_camera()
            wireframe = gui.checkbox("Wireframe", wireframe)
            cur.color = gui.color_edit_3("Canopy Color", cur.color)

        camera.track_user_inputs(window, movement_speed=0.04, hold_key=ti.ui.RMB)
        scene.set_camera(camera)
        scene.ambient_light((0.5, 0.5, 0.5))
        scene.point_light(pos=(3.0, 6.0, 4.0), color=(1.0, 1.0, 1.0))

        scene.mesh(g_verts, indices=g_tris, color=(0.14, 0.16, 0.20), two_sided=True)
        if show_cube:
            scene.mesh(obs_verts_ti, indices=obs_tris_ti, color=(0.55, 0.58, 0.65), two_sided=False)

        scene.mesh(cur.solver.pos_ti, indices=cur.indices_ti, color=cur.color, two_sided=True, show_wireframe=wireframe)
        if cur.num_lines > 0:
            update_line_verts(cur.solver.pos_ti, cur.line_edges_ti, cur.line_verts_ti, cur.num_lines)
            scene.lines(cur.line_verts_ti, width=1.5, color=(0.9, 0.9, 0.9))
        scene.particles(cur.pins_ti, radius=0.035, color=(1.0, 0.25, 0.1))

        canvas.set_background_color((0.1, 0.1, 0.1))
        canvas.scene(scene)
        window.show()

    window.destroy()


if __name__ == "__main__":
    main()
