"""Live shell preview with native normal impulses and swept collision checks."""

import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np

from .shell_contact import ContactShellCanopy, ipctk


@lru_cache(maxsize=1)
def _load_native_contact():
    path = Path(__file__).with_name("_preview_contact.so")
    try:
        library = ctypes.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError("Build the preview contact library using the README command.") from exc

    real = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    index = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    topology = [ctypes.c_int, index, ctypes.c_int, index, ctypes.c_int]
    library.canopy_project_velocities.argtypes = [
        real, real, real, *topology, ctypes.c_double, ctypes.c_double, ctypes.c_int,
    ]
    library.canopy_project_velocities.restype = None
    library.canopy_limit_motion.argtypes = [real, real, *topology, real]
    library.canopy_limit_motion.restype = None
    return library


class PreviewContactShellCanopy(ContactShellCanopy):
    """Frictionless contact tuned for a coarse mesh and live preview."""

    def __init__(self, scene, *, max_substep=1/720, **options):
        self._native = _load_native_contact()
        super().__init__(scene, max_substep=max_substep, **options)
        edges = np.ascontiguousarray(self.edges, dtype=np.int32)
        faces = np.ascontiguousarray(self.triangles, dtype=np.int32)
        self._topology = (len(self.positions), edges, len(edges), faces, len(faces))
        self._scales = np.empty(len(self.positions))

    def _advance(self, dt):
        positions = np.ascontiguousarray(self.positions)
        velocities = np.array(self.velocities, order="C", copy=True)
        self._native.canopy_project_velocities(
            positions, velocities, self.inverse_masses, *self._topology,
            4 * self.contact.clearance, dt, 12,
        )
        displacement = dt * velocities
        proposed = positions + displacement
        fraction = ipctk.compute_collision_free_stepsize(
            self.contact.mesh, positions, proposed, narrow_phase_ccd=self.contact.ccd,
        )
        if fraction < 1 or self.contact.has_intersections(proposed):
            # Use local separating planes so one impact does not shorten the
            # whole mesh's motion. The filter edits displacement in place.
            self._native.canopy_limit_motion(
                positions, displacement, *self._topology, self._scales,
            )
            displacement *= self._scales[:, None]
            proposed = positions + displacement
            if self.contact.has_intersections(proposed):
                self.velocities.fill(0)
                return

        self.positions[:] = proposed
        self.velocities[:] = displacement / dt
