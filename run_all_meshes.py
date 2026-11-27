r"""
Single-Command Test & Viewer Runner for All 3 Parachute Shapes (Flat, Spheroid, Geoid)
ETH Zurich - Physically-Based Simulation (Group O)
XPBD Canopy Implementation — Zero-Sync GPU GGUI + Automatic Suspension-Line Support

Usage:
  ..\PhySim\python.exe run_all_meshes.py
  ..\PhySim\python.exe run_all_meshes.py --backend cuda
  ..\PhySim\python.exe run_all_meshes.py --headless --seconds 2.0
"""

import argparse
import os
import tempfile
import time
import numpy as np

from canopy import Wind, make_scene
from canopy.metrics import measure
from canopy.scene import Scene
from canopy.xpbd import XPBDCanopy


MESH_CONFIGS = [
    {
        "key": "1",
        "name": "Flat (SqSheet)",
        "file": "meshes/SqSheet.obj",
        "desc": "Pre-meshed 2m square parachute sheet (441 verts, 800 tris)",
    },
    {
        "key": "2",
        "name": "Spheroid (Dome)",
        "file": "meshes/24Spheroid.obj",
        "desc": "Hemispherical / Spheroid canopy (2520 verts, 4800 tris + lines)",
    },
    {
        "key": "3",
        "name": "Geoid",
        "file": "meshes/Geoid.obj",
        "desc": "Geodesic dome parachute canopy (480 verts, 900 tris + lines)",
    },
]


class _AugmentedScene(Scene):
    """Wraps a repo Scene to append suspension-line vertices without mutating read-only properties."""
    def __init__(
        self,
        base: Scene,
        extra_rest: np.ndarray,
        extra_init: np.ndarray,
        extra_masses: np.ndarray,
        pin_ids: np.ndarray,
    ):
        self._base = base
        self._n_canopy = len(base.rest_positions)
        self._rest_positions = np.vstack([base.rest_positions, extra_rest])
        self._initial_positions = np.vstack([base.initial_positions, extra_init])
        self._masses = np.concatenate([np.asarray(base.masses, dtype=np.float64), extra_masses])
        self._extra_masses = extra_masses
        self._pinned_indices = pin_ids.astype(np.int64)
        self._pin_positions = self._initial_positions[self._pinned_indices].copy()

    def __getattr__(self, name):
        return getattr(self._base, name)

    @property
    def rest_positions(self):
        return self._rest_positions

    @property
    def initial_positions(self):
        return self._initial_positions

    @property
    def masses(self):
        return self._masses

    @property
    def pinned_indices(self):
        return self._pinned_indices

    @property
    def pins(self):
        return self._pinned_indices

    @property
    def pin_positions(self):
        return self._pin_positions

    def external_forces(self, positions, velocities, time):
        n_c = self._n_canopy
        f_canopy = np.asarray(
            self._base.external_forces(positions[:n_c], velocities[:n_c], time),
            dtype=np.float64,
        )
        g = np.asarray(self._base.gravity, dtype=np.float64)
        f_extra = self._extra_masses[:, None] * g[None, :]
        return np.vstack([f_canopy, f_extra])


def _parse_obj_with_lines(filepath: str):
    """Parse vertices, triangular faces, and explicit 'l' suspension lines from an OBJ."""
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
                idx = []
                for tok in parts[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else n_v + i)
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[k], idx[k + 1]])
            elif tag == "l" and len(parts) >= 3:
                n_v = len(verts)
                idx = []
                for tok in parts[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else n_v + i)
                for k in range(len(idx) - 1):
                    lines.append([idx[k], idx[k + 1]])
    return (
        np.asarray(verts, dtype=np.float64),
        np.asarray(faces, dtype=np.int32).reshape(-1, 3),
        np.asarray(lines, dtype=np.int32).reshape(-1, 2),
    )


def build_scene_with_optional_strings(mesh_path: str, wind: Wind):
    """
    Build a standard repo Scene. If the OBJ includes 'l' suspension lines and
    extra riser/terminal vertices, wrap the Scene cleanly and pin the 4 bottom terminals.
    """
    verts, faces, lines = _parse_obj_with_lines(mesh_path)
    if len(lines) == 0:
        return make_scene("open", mesh_path=mesh_path, wind=wind), None

    used_mask = np.zeros(len(verts), dtype=bool)
    used_mask[faces.ravel()] = True
    canopy_idx = np.where(used_mask)[0]
    extra_idx = np.where(~used_mask)[0]

    old_to_new = np.empty(len(verts), dtype=np.int32)
    old_to_new[canopy_idx] = np.arange(len(canopy_idx), dtype=np.int32)
    old_to_new[extra_idx] = np.arange(len(canopy_idx), len(verts), dtype=np.int32)

    canopy_verts = verts[canopy_idx]
    canopy_faces = old_to_new[faces]
    remapped_lines = old_to_new[lines]

    fd, tmp_path = tempfile.mkstemp(suffix=".npz")
    os.close(fd)
    try:
        np.savez(tmp_path, vertices=canopy_verts, triangles=canopy_faces)
        base_scene = make_scene("open", mesh_path=tmp_path, wind=wind)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if len(extra_idx) > 0:
        extra_rest = verts[extra_idx]
        offset = np.mean(base_scene.initial_positions - base_scene.rest_positions, axis=0)
        extra_init = extra_rest + offset
        extra_masses = np.full(len(extra_idx), 0.005, dtype=np.float64)

        n_canopy = len(canopy_idx)
        lowest_4 = np.argsort(extra_rest[:, 1])[:4]
        pin_ids = (n_canopy + lowest_4).astype(np.int64)
        scene = _AugmentedScene(base_scene, extra_rest, extra_init, extra_masses, pin_ids)
    else:
        scene = base_scene

    return scene, remapped_lines


class MeshSim:
    """Encapsulates a single shape simulation and its zero-copy Taichi rendering buffers."""
    def __init__(self, name: str, mesh_path: str, ti_module, dt: float, steps_per_frame: int = 4):
        self.name = name
        self.path = mesh_path
        self.ti = ti_module
        self.dt = dt
        self.frame_dt = dt * steps_per_frame

        # Default colors (Red for 24-gore Spheroid)
        if "Flat" in name:
            self.color = (0.25, 0.65, 0.95)
        elif "Spheroid" in name:
            self.color = (0.85, 0.18, 0.18)
        else:
            self.color = (0.45, 0.85, 0.45)

        self._build_initial(Wind(5.0, 2.0, 0.35))

    def _build_initial(self, wind: Wind):
        self.scene, self.lines_np = build_scene_with_optional_strings(self.path, wind)
        is_fine = "Spheroid" in self.name
        self.canopy = XPBDCanopy(
            self.scene,
            substeps=16 if is_fine else 6,
            iterations=4,
            bending_mode="dihedral",
            bending_compliance=5.0e-3 if is_fine else 1.0e-2,
            projection="hybrid",
            extra_edges=self.lines_np,
            extra_edge_compliance=1.0e-5,
            extra_edges_tension_only=True,
        )
        self.num_verts = len(self.canopy.positions)
        self.num_tris = len(self.scene.triangles)

        self.canopy.pos_ti.from_numpy(self.canopy.positions.astype(np.float32))
        self.canopy.vel_ti.from_numpy(self.canopy.velocities.astype(np.float32))
        self.canopy._gpu_dirty = False

        self.indices_ti = self.ti.field(self.ti.i32, shape=self.scene.triangles.size)
        self.indices_ti.from_numpy(self.scene.triangles.ravel().astype(np.int32))
        self.pins_ti = self.ti.Vector.field(3, self.ti.f32, shape=len(self.scene.pin_positions))
        self.pins_ti.from_numpy(self.scene.pin_positions.astype(np.float32))

        # Dedicated unindexed line vertex buffer for GGUI suspension-line rendering
        if self.lines_np is not None and len(self.lines_np) > 0:
            self.num_lines = len(self.lines_np)
            self.line_edges_ti = self.ti.Vector.field(2, self.ti.i32, shape=self.num_lines)
            self.line_edges_ti.from_numpy(self.lines_np.astype(np.int32))
            self.line_verts_ti = self.ti.Vector.field(3, self.ti.f32, shape=self.num_lines * 2)
        else:
            self.num_lines = 0
            self.line_edges_ti = None
            self.line_verts_ti = None

        self.cached_metrics = measure(self.canopy)

    def reset(self, wind=None):
        """Instant in-place reset — reuses compiled GPU kernels and fields."""
        if wind is not None:
            self.scene.wind = wind
        self.canopy.positions[:] = self.scene.initial_positions
        self.canopy.velocities[:] = 0.0
        self.canopy.time = 0.0
        init_f32 = self.scene.initial_positions.astype(np.float32)
        zero_f32 = np.zeros_like(init_f32)
        self.canopy.pos_ti.from_numpy(init_f32)
        self.canopy.prev_ti.from_numpy(init_f32)
        self.canopy.vel_ti.from_numpy(zero_f32)
        self.canopy.edge_lambda.fill(0.0)
        self.canopy.hinge_lambda.fill(0.0)
        self.canopy._gpu_dirty = False
        self.cached_metrics = measure(self.canopy)

    def step_frame(self, sync_cpu: bool):
        self.canopy.sync_cpu = sync_cpu
        self.canopy.step(self.frame_dt)


def compute_detailed_errors(canopy: XPBDCanopy, lines_np=None) -> dict:
    """Compute structural, bending, area, cable, pin, and load-parity errors."""
    m = measure(canopy)
    p = canopy.positions
    rp = canopy.rest_positions
    F = canopy.triangles

    # 1. Surface area drift relative to rest mesh
    rt = rp[F]
    rest_area = float(0.5 * np.linalg.norm(np.cross(rt[:, 1] - rt[:, 0], rt[:, 2] - rt[:, 0]), axis=1).sum())
    area_err_pct = 100.0 * (m["surface_area_m2"] - rest_area) / max(rest_area, 1e-12)

    # 2. Dihedral bending error (degrees)
    mean_bend_deg, max_bend_deg = 0.0, 0.0
    if canopy.num_hinges > 0:
        h = canopy.hinges.to_numpy()[: canopy.num_hinges]
        p1, p2, p3, p4 = p[h[:, 0]], p[h[:, 1]], p[h[:, 2]], p[h[:, 3]]
        e = p2 - p1
        n1 = np.cross(e, p3 - p1)
        n2 = np.cross(e, p4 - p1)
        L1 = np.linalg.norm(n1, axis=1)
        L2 = np.linalg.norm(n2, axis=1)
        valid = (L1 > 1e-12) & (L2 > 1e-12)
        if np.any(valid):
            d = np.einsum("ij,ij->i", n1[valid] / L1[valid, None], n2[valid] / L2[valid, None])
            phi = np.arccos(np.clip(d, -1.0, 1.0))
            phi0 = canopy.hinge_phi.to_numpy()[: canopy.num_hinges][valid]
            bend_err = np.degrees(np.abs(phi - phi0))
            mean_bend_deg = float(bend_err.mean())
            max_bend_deg = float(bend_err.max())

    # 3. Tension-only suspension-line stretch error (%)
    cable_err_str = "N/A"
    if lines_np is not None and len(lines_np) > 0:
        L0 = np.linalg.norm(rp[lines_np[:, 1]] - rp[lines_np[:, 0]], axis=1)
        L = np.linalg.norm(p[lines_np[:, 1]] - p[lines_np[:, 0]], axis=1)
        cable_strain = 100.0 * np.maximum(0.0, L / np.maximum(L0, 1e-12) - 1.0)
        cable_err_str = f"{float(cable_strain.max()):.2f}%"

    # 4. Load calibration parity error
    parity = canopy.calibration.get("load_parity_relative_error", float("nan"))

    return {
        "mean_strain_pct": 100.0 * m["mean_abs_edge_strain"],
        "max_strain_pct": 100.0 * m["max_abs_edge_strain"],
        "area_err_pct": area_err_pct,
        "mean_bend_deg": mean_bend_deg,
        "max_bend_deg": max_bend_deg,
        "cable_err_str": cable_err_str,
        "pin_err_m": m["pin_error_m"],
        "load_parity": parity,
        "mean_height_m": m["mean_height_m"],
        "max_speed_m_s": m["max_speed_m_s"],
        "surface_area_m2": m["surface_area_m2"],
    }


def run_interactive(backend: str, dt: float = 1 / 240):
    import taichi as ti
    ti.init(arch=getattr(ti, backend))

    @ti.kernel
    def update_line_verts(pos: ti.template(), edges: ti.template(), out_verts: ti.template(), n_lines: ti.i32):
        for e in range(n_lines):
            out_verts[2 * e] = pos[edges[e][0]]
            out_verts[2 * e + 1] = pos[edges[e][1]]

    print("=================================================================")
    print("Loading all 3 parachute shapes (Flat, Spheroid, Geoid)...")
    sims = {}
    for cfg in MESH_CONFIGS:
        print(f" -> Loading {cfg['name']} ({cfg['file']})...")
        sims[cfg["name"]] = MeshSim(cfg["name"], cfg["file"], ti, dt, steps_per_frame=4)
    print("All shapes loaded successfully!")
    print("=================================================================")

    active_name = MESH_CONFIGS[0]["name"]
    cur_sim = sims[active_name]

    window = ti.ui.Window("ETH PBS Group O - Parachute Shapes (XPBD)", (1280, 800), vsync=False)
    canvas = window.get_canvas()
    render_scene = window.get_scene()
    camera = ti.ui.Camera()

    def reset_camera(sim: MeshSim):
        center = (sim.canopy.positions.min(axis=0) + sim.canopy.positions.max(axis=0)) / 2.0
        span = max(float(np.ptp(sim.canopy.positions, axis=0).max()), 1.0)
        camera.position(*(center + span * np.array([1.6, 0.8, 2.0])))
        camera.lookat(*center)
        camera.up(0, 1, 0)

    reset_camera(cur_sim)

    grid = ti.Vector.field(3, ti.f32, shape=44)
    grid_pts = []
    for x in np.linspace(-3.0, 3.0, 11):
        grid_pts.extend([[x, 0, -3.0], [x, 0, 3.0], [-3.0, 0, x], [3.0, 0, x]])
    grid.from_numpy(np.array(grid_pts, dtype=np.float32))
    wind_lines = ti.Vector.field(3, ti.f32, shape=6)

    @ti.kernel
    def update_wind_arrow(wx: ti.f32, wy: ti.f32, wz: ti.f32):
        orig = ti.Vector([-1.5, 0.5, 0.0])
        tip = orig + 0.12 * ti.Vector([wx, wy, wz])
        d = tip - orig
        L = d.norm()
        if L > 1e-6:
            u = d / L
            side = u.cross(ti.Vector([0.0, 0.0, 1.0]))
            sl = side.norm()
            if sl > 1e-6:
                side /= sl
            wing = ti.min(0.12, L * 0.25)
            wind_lines[0] = orig
            wind_lines[1] = tip
            wind_lines[2] = tip
            wind_lines[3] = tip - wing * u + wing * side
            wind_lines[4] = tip
            wind_lines[5] = tip - wing * u - wing * side
        else:
            for k in range(6):
                wind_lines[k] = orig

    paused = False
    wireframe = False
    frame_idx = 0
    origin = np.zeros((1, 3), dtype=np.float64)

    while window.running:
        for event in window.get_events(ti.ui.PRESS):
            if event.key == ti.ui.ESCAPE:
                window.running = False
            elif event.key == ti.ui.SPACE:
                paused = not paused
            elif event.key == "r":
                cur_sim.reset(cur_sim.scene.wind)
            elif event.key == "1":
                active_name = MESH_CONFIGS[0]["name"]
                cur_sim = sims[active_name]
                reset_camera(cur_sim)
            elif event.key == "2":
                active_name = MESH_CONFIGS[1]["name"]
                cur_sim = sims[active_name]
                reset_camera(cur_sim)
            elif event.key == "3":
                active_name = MESH_CONFIGS[2]["name"]
                cur_sim = sims[active_name]
                reset_camera(cur_sim)

        if not paused:
            do_metrics = (frame_idx % 15 == 0)
            cur_sim.step_frame(sync_cpu=do_metrics)
            if do_metrics:
                cur_sim.cached_metrics = measure(cur_sim.canopy)

        metrics = cur_sim.cached_metrics

        with window.GUI.sub_window("Parachute Shapes & Controls", 0.02, 0.02, 0.32, 0.78) as gui:
            gui.text("=== SHAPE SELECTOR ===")
            for cfg in MESH_CONFIGS:
                label = f"[{cfg['key']}] {cfg['name']}"
                if active_name == cfg["name"]:
                    label = f"--> {label} <--"
                if gui.button(label):
                    active_name = cfg["name"]
                    cur_sim = sims[active_name]
                    reset_camera(cur_sim)

            gui.text("-----------------------------------")
            gui.text(f"Active Shape: {cur_sim.name}")
            gui.text(f"Vertices: {cur_sim.num_verts} | Triangles: {cur_sim.num_tris}")
            if cur_sim.num_lines > 0:
                gui.text(f"Suspension Lines: {cur_sim.num_lines}")
            gui.text(f"Sim Time: {cur_sim.canopy.time:.2f} s")
            gui.text(f"Mean Height: {metrics['mean_height_m']:.2f} m")
            gui.text(f"Max Speed:   {metrics['max_speed_m_s']:.2f} m/s")
            gui.text(f"Max Strain:  {100.0 * metrics['max_abs_edge_strain']:.1f}%")
            gui.text(f"Area:        {metrics['surface_area_m2']:.2f} m2")

            gui.text("-----------------------------------")
            gui.text("=== WIND CONTROLS ===")
            cur_sim.scene.wind.up = gui.slider_float("Updraft (m/s)", cur_sim.scene.wind.up, 0.0, 12.0)
            cur_sim.scene.wind.gust = gui.slider_float("Gust (m/s)", cur_sim.scene.wind.gust, 0.0, 8.0)
            cur_sim.scene.wind.frequency = gui.slider_float("Gust Freq (Hz)", cur_sim.scene.wind.frequency, 0.0, 2.0)

            gui.text("-----------------------------------")
            if gui.button("Resume" if paused else "Pause (Space)"):
                paused = not paused
            if gui.button("Reset Shape (R)"):
                cur_sim.reset(cur_sim.scene.wind)
            if gui.button("Reset Camera"):
                reset_camera(cur_sim)
            wireframe = gui.checkbox("Wireframe", wireframe)
            cur_sim.color = gui.color_edit_3("Canopy Color", cur_sim.color)

        w = cur_sim.scene.wind.velocity(origin, cur_sim.canopy.time)[0]
        update_wind_arrow(float(w[0]), float(w[1]), float(w[2]))

        camera.track_user_inputs(window, movement_speed=0.035, hold_key=ti.ui.RMB)
        render_scene.set_camera(camera)
        render_scene.ambient_light((0.55, 0.55, 0.55))
        render_scene.point_light(pos=(2.0, 5.0, 3.0), color=(1.0, 1.0, 1.0))

        render_scene.mesh(
            cur_sim.canopy.pos_ti,
            indices=cur_sim.indices_ti,
            color=cur_sim.color,
            two_sided=True,
            show_wireframe=wireframe,
        )
        if cur_sim.num_lines > 0:
            update_line_verts(cur_sim.canopy.pos_ti, cur_sim.line_edges_ti, cur_sim.line_verts_ti, cur_sim.num_lines)
            render_scene.lines(cur_sim.line_verts_ti, width=1.5, color=(0.88, 0.90, 0.94))

        render_scene.particles(cur_sim.pins_ti, radius=0.035, color=(1.0, 0.2, 0.1))
        render_scene.lines(grid, width=1, color=(0.3, 0.35, 0.4))
        render_scene.lines(wind_lines, width=4, color=(0.4, 1.0, 0.6))

        canvas.set_background_color((0.08, 0.1, 0.14))
        canvas.scene(render_scene)
        window.show()
        frame_idx += 1

    window.destroy()


def run_headless_tests(backend: str, duration: float = 2.0, dt: float = 1 / 240):
    import taichi as ti
    ti.init(arch=getattr(ti, backend))

    steps = int(round(duration / dt))
    print("=" * 110)
    print("ETH PBS GROUP O - XPBD ERROR & STABILITY ANALYSIS ACROSS ALL 3 SHAPES")
    print(f"Duration: {duration:.1f}s ({steps} steps at dt={dt:g}s) | Backend: {backend.upper()}")
    print("=" * 110)

    results = []
    for cfg in MESH_CONFIGS:
        print(f"\n[Testing Shape: {cfg['name']}] ({cfg['file']}) ...")
        scene, lines_np = build_scene_with_optional_strings(cfg["file"], Wind(5.0, 2.0, 0.35))
        is_fine = "Spheroid" in cfg["name"]
        canopy = XPBDCanopy(
            scene,
            bending_mode="dihedral",
            bending_compliance=5.0e-3 if is_fine else 1.0e-2,
            projection="hybrid",
            extra_edges=lines_np,
            extra_edge_compliance=1.0e-5,
            extra_edges_tension_only=True,
        )
        # Warm-up 1 step to exclude JIT compilation from timing
        canopy.sync_cpu = False
        canopy.step(dt)

        t0 = time.perf_counter()
        for s in range(steps - 1):
            if s == steps - 2:
                canopy.sync_cpu = True
            canopy.step(dt)
        elapsed = time.perf_counter() - t0

        err = compute_detailed_errors(canopy, lines_np)
        results.append({
            "Shape": cfg["name"],
            "MeanStr": f"{err['mean_strain_pct']:.2f}%",
            "MaxStr": f"{err['max_strain_pct']:.2f}%",
            "AreaErr": f"{err['area_err_pct']:+.2f}%",
            "BendAvg": f"{err['mean_bend_deg']:.2f}deg",
            "BendMax": f"{err['max_bend_deg']:.1f}deg",
            "CableMax": err["cable_err_str"],
            "PinErr": f"{err['pin_err_m']:.1e}m",
            "Parity": f"{err['load_parity']:.1e}",
            "Time": f"{elapsed:.2f}s",
        })

    print("\n" + "=" * 110)
    header = (
        f"{'Shape':<16} | {'MeanStr':<8} | {'MaxStr':<8} | {'AreaErr':<8} | "
        f"{'BendAvg':<9} | {'BendMax':<8} | {'CableMax':<8} | {'PinErr':<9} | {'Parity':<8} | {'Time'}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['Shape']:<16} | {r['MeanStr']:<8} | {r['MaxStr']:<8} | {r['AreaErr']:<8} | "
            f"{r['BendAvg']:<9} | {r['BendMax']:<8} | {r['CableMax']:<8} | {r['PinErr']:<9} | "
            f"{r['Parity']:<8} | {r['Time']}"
        )
    print("=" * 110)


def main():
    parser = argparse.ArgumentParser(description="Run all 3 parachute shapes with a single command.")
    parser.add_argument("--headless", action="store_true", help="Run batch tests and print summary table instead of 3D viewer.")
    parser.add_argument("--seconds", type=float, default=2.0, help="Simulation duration for headless test.")
    parser.add_argument("--backend", choices=["cpu", "cuda", "vulkan"], default="vulkan", help="Taichi backend.")
    parser.add_argument("--dt", type=float, default=1 / 240, help="Timestep size in seconds.")
    args = parser.parse_args()

    if args.headless:
        run_headless_tests(args.backend, duration=args.seconds, dt=args.dt)
    else:
        run_interactive(args.backend, dt=args.dt)


if __name__ == "__main__":
    main()
