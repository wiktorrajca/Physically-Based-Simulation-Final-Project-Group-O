"""Optional native fast path for the shell's linearized contact problem."""
import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=2)
def _kernel(seeded=True):
    try:
        library = ctypes.CDLL(str(Path(__file__).with_name("_contact_sweeps.so")))
    except OSError:
        return None
    # Older builds assume a zero initial force. Rebuild to enable seeded sweeps.
    symbol = "canopy_contact_sweeps_seeded" if seeded else "canopy_contact_sweeps"
    kernel = getattr(library, symbol, None)
    if kernel is None:
        return None
    index = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    real = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    kernel.argtypes = [ctypes.c_int, ctypes.c_int, index, index, real, real,
                       ctypes.c_double, ctypes.c_double, ctypes.c_int, real]
    kernel.restype = ctypes.c_int
    return kernel


class ContactForceCache:
    """Match the four ordered vertex IDs even when IPC reorders its contact rows."""

    def __init__(self):
        self.saved = None

    @classmethod
    def for_native_solver(cls):
        return cls() if _kernel() is not None else None

    @staticmethod
    def keys(identifiers, vertex_count):
        if vertex_count <= 65535:
            # Adding one maps IPC's padding (-1) to zero. Four IDs fit in 64 bits.
            ids = np.ascontiguousarray(identifiers + 1, dtype=np.uint16)
            return ids.view(np.uint64).ravel()
        ids = np.ascontiguousarray(identifiers)
        return ids.view(np.dtype((np.void, 4 * ids.itemsize))).ravel()

    def remember(self, keys, forces, diagonal, tolerance):
        loaded = forces * diagonal > 0.01 * tolerance
        indices = np.flatnonzero(loaded)
        indices = indices[np.argsort(keys[indices])]
        self.saved = (keys[indices], forces[indices]) if indices.size else None

    def seed(self, keys, forces):
        if self.saved is None:
            return False
        previous, values = self.saved
        indices = np.searchsorted(previous, keys).clip(max=len(previous) - 1)
        matched = previous[indices] == keys
        forces[matched] = values[indices[matched]]
        return bool(matched.any())


def predict_active_contacts(jacobian, inverse_mass_sqrt, gap, alpha, tolerance, active,
                            *, cache=None, keys=None):
    if np.count_nonzero(active) < 128:
        return active
    kernel = _kernel() or _kernel(seeded=False)
    if kernel is None:
        return active
    matrix = jacobian.multiply(inverse_mass_sqrt).tocsr()
    matrix.sum_duplicates()
    if matrix.indices.dtype != np.int32 or matrix.indptr.dtype != np.int32:
        return active
    multipliers = np.zeros(matrix.shape[0])
    warm = cache is not None and cache.seed(keys, multipliers)
    kernel(*matrix.shape, matrix.indptr, matrix.indices, matrix.data,
           np.ascontiguousarray(gap), alpha, tolerance, 4 if warm else 12, multipliers)
    residual = gap + matrix @ (matrix.T @ multipliers) + alpha * multipliers
    # Only propose which rows to solve first. The caller checks every row
    # against the final correction and adds any missed contacts.
    return (multipliers > 0) | (residual < tolerance)
