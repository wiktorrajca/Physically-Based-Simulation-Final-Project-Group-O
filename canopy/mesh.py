"""Small, vertex-order-preserving import layer for simulation surface meshes.

OBJ must be triangulated before export. NPZ contains vertices and triangles.
No welding, remeshing, normalization, or implicit unit conversion is performed.
"""
from pathlib import Path
import numpy as np


def validate_mesh(vertices, triangles):
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4:
        raise ValueError("Mesh vertices must have shape (N, 3), with at least four vertices")
    if not np.isfinite(vertices).all():
        raise ValueError("Mesh contains non-finite coordinates")
    if triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles):
        raise ValueError("Mesh triangles must have shape (T, 3)")
    if not np.issubdtype(triangles.dtype, np.integer):
        raise ValueError("Triangle indices must be integers")
    if triangles.min() < 0 or triangles.max() >= len(vertices):
        raise ValueError("Triangle index outside the vertex array")
    triangles = triangles.astype(np.int32)
    if len(np.unique(triangles)) != len(vertices):
        raise ValueError("Mesh contains unused vertices; remove loose vertices before export")
    if len(np.unique(np.sort(triangles, axis=1), axis=0)) != len(triangles):
        raise ValueError("Mesh contains duplicate triangles")
    p = vertices[triangles]
    twice_area = np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)
    tolerance = max(float(np.ptp(vertices, axis=0).max())**2 * 1e-14, np.finfo(float).tiny)
    if np.any(twice_area <= tolerance):
        raise ValueError("Mesh contains zero-area or nearly degenerate rest triangles")
    _, counts = edge_counts(triangles)
    if np.any(counts > 2):
        raise ValueError("Mesh has non-manifold edges shared by more than two triangles")
    return vertices.copy(), triangles.copy()


def edge_counts(triangles):
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    return np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)


def load_mesh(path, scale=1.0, up_axis="y"):
    """Load an OBJ or NPZ and explicitly rotate its up axis into simulation Y."""
    path = Path(path)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Mesh scale must be finite and positive")
    if up_axis not in ("x", "y", "z"):
        raise ValueError("Up axis must be x, y, or z")
    if path.suffix.lower() == ".obj":
        vertices, triangles = [], []
        for number, line in enumerate(path.read_text().splitlines(), 1):
            tokens = line.partition("#")[0].split()
            if not tokens:
                continue
            try:
                if tokens[0] == "v":
                    if len(tokens) < 4:
                        raise ValueError("vertex needs X, Y, Z")
                    vertices.append([float(value) for value in tokens[1:4]])
                elif tokens[0] == "f":
                    if len(tokens) != 4:
                        raise ValueError("faces must be triangles; triangulate the mesh before export")
                    face = []
                    for token in tokens[1:]:
                        index = int(token.split("/")[0])
                        if index == 0:
                            raise ValueError("OBJ indices cannot be zero")
                        index = index-1 if index > 0 else len(vertices)+index
                        if index < 0 or index >= len(vertices):
                            raise ValueError("face references a vertex not yet defined")
                        face.append(index)
                    triangles.append(face)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
        vertices, triangles = validate_mesh(vertices, np.asarray(triangles, dtype=np.int64))
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if not {"vertices", "triangles"}.issubset(data.files):
                raise ValueError("NPZ must contain 'vertices' and 'triangles' arrays")
            vertices, triangles = validate_mesh(data["vertices"], data["triangles"])
    else:
        raise ValueError("Supported mesh formats: .obj (triangulated) and .npz")
    if up_axis == "z":
        vertices = vertices[:, [0, 2, 1]] * [1, 1, -1]
    elif up_axis == "x":
        vertices = vertices[:, [1, 0, 2]] * [-1, 1, 1]
    vertices *= scale
    return validate_mesh(vertices, triangles)


def choose_pins(vertices, triangles, pins=None):
    """Four distinct boundary vertices near the X/Z bounding-box corners."""
    if pins is not None:
        pins = np.asarray(pins)
        if (pins.shape != (4,) or not np.issubdtype(pins.dtype, np.integer)
                or len(np.unique(pins)) != 4 or pins.min() < 0 or pins.max() >= len(vertices)):
            raise ValueError("Specify exactly four distinct, zero-based vertex indices in range")
        return pins.astype(np.int32)
    edges, counts = edge_counts(triangles)
    boundary = np.unique(edges[counts == 1])
    if len(boundary) < 4:
        raise ValueError("Automatic pins need four boundary vertices; provide --pins for this mesh")
    xz = vertices[:, [0, 2]]
    low, high = xz.min(axis=0), xz.max(axis=0)
    chosen = []
    for target in ([low[0], low[1]], [high[0], low[1]], [low[0], high[1]], [high[0], high[1]]):
        candidates = boundary[~np.isin(boundary, chosen)]
        chosen.append(int(candidates[np.argmin(np.linalg.norm(xz[candidates]-target, axis=1))]))
    return np.asarray(chosen, dtype=np.int32)


def check_anchored_components(triangles, pins, vertex_count):
    """Reject disconnected pieces that have no fixed vertex."""
    neighbours = [[] for _ in range(vertex_count)]
    for a, b, c in triangles:
        neighbours[a].extend((b, c))
        neighbours[b].extend((a, c))
        neighbours[c].extend((a, b))
    visited = set()
    for pin in pins:
        stack = [int(pin)]
        while stack:
            vertex = stack.pop()
            if vertex not in visited:
                visited.add(vertex)
                stack.extend(neighbours[vertex])
    if len(visited) != vertex_count:
        raise ValueError("Mesh contains a disconnected component without a pin; weld seams or select pins on every component")
