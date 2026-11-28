"""Solver-independent mesh, initial configurations, pins, and external loads."""
from dataclasses import dataclass, field
import numpy as np
from .mesh import choose_pins, check_anchored_components, load_mesh, validate_mesh


@dataclass
class Material:
    surface_density: float = 0.15  # kg/m², measured on the rest mesh
    air_density: float = 1.225    # kg/m³
    drag_coefficient: float = 1.0
    damping: float = 0.3         # velocity decay rate, 1/s


@dataclass
class Wind:
    up: float = 5.0             # m/s
    gust: float = 2.0           # peak horizontal speed, m/s
    frequency: float = 0.35     # Hz

    def velocity(self, positions, time):
        """Uniform updraft and deterministic, smoothly alternating X/Z gusts."""
        phase = 2 * np.pi * self.frequency * time
        return np.broadcast_to(
            [self.gust * np.sin(phase), self.up,
             0.5 * self.gust * np.sin(2 * phase)], positions.shape
        ).copy()


@dataclass
class Scene:
    name: str
    rest_positions: np.ndarray
    triangles: np.ndarray
    initial_positions: np.ndarray
    pinned_indices: np.ndarray
    pin_positions: np.ndarray
    material: Material = field(default_factory=Material)
    wind: Wind = field(default_factory=Wind)
    gravity: np.ndarray = field(default_factory=lambda: np.array([0., -9.81, 0.]))

    @property
    def edges(self):
        t = self.triangles
        return np.unique(np.sort(np.concatenate(
            [t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1), axis=0)

    @property
    def masses(self):
        p = self.rest_positions[self.triangles]
        areas = 0.5 * np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)
        masses = np.zeros(len(self.rest_positions))
        for k in range(3):
            np.add.at(masses, self.triangles[:, k], areas * self.material.surface_density / 3)
        return masses

    def external_forces(self, positions, velocities, time, *, pressure_difference=0.):
        """Gravity and two-sided normal pressure drag, returned in newtons.

        Evaluate on current triangles using air velocity relative to cloth.
        This deliberately omits lift, occlusion, and fluid coupling.
        An optional signed inside/outside pressure difference (Pa) acts along
        each triangle normal. Degenerate triangles contribute zero force.
        """
        p = positions[self.triangles]
        cross = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
        twice_area = np.linalg.norm(cross, axis=1)
        normals = cross / np.maximum(twice_area[:, None], 1e-12)
        relative = self.wind.velocity(p.mean(axis=1), time) - velocities[self.triangles].mean(axis=1)
        normal_speed = np.sum(relative * normals, axis=1)
        pressure = (0.5 * self.material.air_density * self.material.drag_coefficient
                    * 0.5 * twice_area * normal_speed * np.abs(normal_speed))
        if pressure_difference:
            pressure += pressure_difference * 0.5 * twice_area
        triangle_forces = pressure[:, None] * normals
        forces = self.masses[:, None] * self.gravity
        for k in range(3):
            np.add.at(forces, self.triangles[:, k], triangle_forces / 3)
        return forces


def make_scene(name="open", resolution=21, size=2.0, wind=None, *,
               mesh_path=None, pins=None, mesh_scale=1.0, up_axis="y", initial_mesh=None):
    """Build a shared experiment from a generated grid or an imported rest mesh.

    Imported vertex ordering is preserved. An optional initial mesh overrides
    procedural placement but must have identical vertex ordering/connectivity.
    Both mesh files use the same explicit scale and up-axis conversion.
    """
    if name not in ("open", "bundled"):
        raise ValueError("Scene must be 'open' or 'bundled'")
    if mesh_path is None:
        if initial_mesh is not None:
            raise ValueError("--initial-mesh requires --mesh")
        if resolution < 3 or not np.isfinite(size) or size <= 0:
            raise ValueError("resolution must be >= 3 and size must be finite and positive")
        u, v = np.meshgrid(np.linspace(-1, 1, resolution), np.linspace(-1, 1, resolution))
        rest = np.column_stack([u.ravel()*size/2, np.zeros(u.size), v.ravel()*size/2])
        triangles = []
        for row in range(resolution-1):
            for col in range(resolution-1):
                a = row*resolution+col
                triangles.extend([[a, a+resolution, a+1], [a+1, a+resolution, a+resolution+1]])
        rest, triangles = validate_mesh(rest, np.asarray(triangles, dtype=np.int32))
    else:
        rest, triangles = load_mesh(mesh_path, mesh_scale, up_axis)

    pins = choose_pins(rest, triangles, pins)
    check_anchored_components(triangles, pins, len(rest))
    if initial_mesh is not None:
        positions, initial_triangles = load_mesh(initial_mesh, mesh_scale, up_axis)
        # Face ordering/winding may differ, but vertex IDs must stay unchanged.
        def topology(t):
            t = np.sort(t, axis=1)
            return t[np.lexsort(t.T[::-1])]
        if positions.shape != rest.shape or not np.array_equal(topology(triangles), topology(initial_triangles)):
            raise ValueError("Initial mesh must have the same vertex count and connectivity as the rest mesh")
    else:
        low, high = rest.min(axis=0), rest.max(axis=0)
        extent = high-low
        if np.any(extent[[0, 2]] <= max(float(extent.max()), 1e-30)*1e-10):
            raise ValueError("Procedural scenes need a mesh spanning X and Z; set --up-axis or supply --initial-mesh")
        center = (low+high)/2
        u = 2*(rest[:, 0]-center[0])/extent[0]
        v = 2*(rest[:, 2]-center[2])/extent[2]
        positions = rest.copy()
        # Center the footprint for the viewer, retaining imported rest curvature.
        factor = 0.9 if name == "open" else 0.25
        positions[:, [0, 2]] = (rest[:, [0, 2]]-center[[0, 2]])*factor
        positions[:, 1] = rest[:, 1]-low[1]+1.5
        if name == "open":
            positions[:, 1] += 0.08*(1-u*u)*(1-v*v)
        else:
            positions[:, 1] += 0.22*np.sin(3*np.pi*(u+1))*(1-v*v)
    return Scene(name, rest, triangles, positions, pins, positions[pins].copy(),
                 wind=wind if wind is not None else Wind())
