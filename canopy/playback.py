"""Record and read exact simulation poses for playback at simulation speed."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .mesh import validate_mesh
from .scene import Scene, Wind


class TrajectoryCapture:
    def __init__(self):
        self.wind_history = []
        self.times = []
        self.suspension_anchor = None
        self.positions = []
        self.velocities = []

    def sample(self, canopy):
        if not self.times:
            self.suspension_anchor = getattr(canopy, "suspension_anchor", None)
        wind = canopy.scene.wind
        self.wind_history.append((wind.up, wind.gust, wind.frequency))
        self.times.append(canopy.time)
        self.positions.append(canopy.positions.copy())
        self.velocities.append(canopy.velocities.copy())

    def save(self, path, scene, implementation):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as file:
                temporary = Path(file.name)
                np.savez_compressed(
                    file, times=self.times, positions=self.positions, velocities=self.velocities,
                    rest=scene.rest_positions, triangles=scene.triangles, pins=scene.pinned_indices,
                    pin_positions=scene.pin_positions, scene=scene.name, implementation=implementation,
                    wind=self.wind_history[0], wind_history=self.wind_history,
                    **({"suspension_anchor": self.suspension_anchor} if self.suspension_anchor is not None else {}),
                )
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


class Playback:
    """Read-only simulation snapshots with the state interface the viewer draws."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.times = data["times"]
            self.frames = data["positions"]
            self.frame_velocities = data["velocities"]
            self.implementation = str(data["implementation"].item())
            rest, triangles = validate_mesh(data["rest"], data["triangles"])
            pins, pin_positions = data["pins"], data["pin_positions"]
            wind = data["wind"]
            self.wind_history = data["wind_history"] if "wind_history" in data else None
            name = str(data["scene"].item())
            if "suspension_anchor" in data:
                self.suspension_anchor = data["suspension_anchor"]
                if self.suspension_anchor.shape != (3,) or not np.isfinite(self.suspension_anchor).all():
                    raise ValueError("Invalid suspension anchor")
        if (self.times.ndim != 1 or len(self.times) == 0
                or self.times[0] != 0 or not np.isfinite(self.times).all()
                or np.any(np.diff(self.times) <= 0)):
            raise ValueError("Invalid trajectory timestamps")
        if (self.frames.shape != (len(self.times), *rest.shape)
                or self.frame_velocities.shape != self.frames.shape
                or not np.isfinite(self.frames).all()
                or not np.isfinite(self.frame_velocities).all()):
            raise ValueError("Invalid trajectory poses")
        if (pins.ndim != 1 or len(pins) < 4 or (len(pins) != 4 and not hasattr(self, "suspension_anchor"))
                or np.unique(pins).size != len(pins) or not np.issubdtype(pins.dtype, np.integer)
                or pins.min() < 0 or pins.max() >= len(rest)
                or pin_positions.shape != (len(pins), 3) or not np.isfinite(pin_positions).all()):
            raise ValueError("Invalid trajectory pins")
        if wind.shape != (3,) or not np.isfinite(wind).all():
            raise ValueError("Invalid trajectory wind settings")
        if self.wind_history is not None and (self.wind_history.shape != (len(self.times), 3)
                                               or not np.isfinite(self.wind_history).all()):
            raise ValueError("Invalid trajectory wind history")
        self.scene = Scene(name, rest, triangles, self.frames[0], pins,
                           pin_positions, wind=Wind(*wind))
        self.seek(0.)

    def _show(self, index):
        if self.wind_history is not None:
            self.scene.wind.up, self.scene.wind.gust, self.scene.wind.frequency = self.wind_history[index]
        self.index = index
        self.time = float(self.times[index])
        self.positions = self.frames[index]
        self.velocities = self.frame_velocities[index]

    def seek(self, time):
        # Display a simulated pose. Interpolation could introduce a crossing
        # if intervening substeps moved along a curved or piecewise-linear path.
        index = int(np.searchsorted(self.times, time, side="right") - 1)
        self._show(max(index, 0))

    def next_frame(self):
        self._show(min(self.index + 1, len(self.times) - 1))
