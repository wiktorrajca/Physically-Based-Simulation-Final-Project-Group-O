"""Smoke-test headless recording and exact pose playback through the CLI."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from canopy.playback import Playback


class PlaybackTests(unittest.TestCase):
    def test_recording_and_seek_preserve_full_poses(self):
        runner = Path(__file__).resolve().parents[1] / "run_test.py"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.npz"
            subprocess.run([
                sys.executable, str(runner), "--headless", "--resolution", "5",
                "--dt", "0.005", "--steps-per-frame", "2", "--seconds", "0.025",
                "--upwind", "6", "--record-trajectory", str(path),
            ], check=True, capture_output=True)
            replay = Playback(path)

        np.testing.assert_allclose(replay.times, [0., 0.01, 0.02, 0.025])
        self.assertEqual(replay.scene.wind.up, 6)
        self.assertEqual(replay.scene.triangles.shape, (32, 3))
        replay.seek(0.019)
        self.assertEqual(replay.index, 1)
        np.testing.assert_array_equal(replay.positions, replay.frames[1])
        replay.next_frame()
        np.testing.assert_array_equal(replay.positions, replay.frames[2])
        replay.seek(10.)
        self.assertAlmostEqual(replay.time, 0.025)
        np.testing.assert_array_equal(
            replay.positions[replay.scene.pinned_indices], replay.scene.pin_positions,
        )
