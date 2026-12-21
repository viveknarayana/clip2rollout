import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mujoco
import numpy as np

from compose import ROOT, SCENE, generate, replay
from drawer_geometry import fit_drawer_geometry
from rollout import load_workcell


def synthetic_observations():
    def project(points):
        x, y = np.asarray(points).T
        scale = 1 + 0.3 * x + 0.5 * y
        return np.stack(((1100 * x + 230 * y - 330) / scale,
                         (90 * x + 1400 * y + 180) / scale), axis=1).tolist()

    closed = np.array([0.583, 0.292])
    yaw = np.deg2rad(5)
    axis = np.array([-np.cos(yaw), np.sin(yaw)])
    reference = [[0.34, 0.21], [0.66, 0.21], [0.66, 0.41], [0.34, 0.41]]
    pixels = project(closed + np.array([0, 0.060, 0.125, 0.182])[:, None] * axis)
    return {
        "clip_id": "synthetic-calibration",
        "calibration": {"workcell_xy_m": reference, "image_xy_px": project(reference)},
        "handle_track": [{"time_s": index, "xy_px": xy} for index, xy in enumerate(pixels)],
    }, closed, axis


class DrawerGeometryTests(unittest.TestCase):
    def test_recovers_pose_and_travel_from_perspective_landmarks(self):
        observations, closed, axis = synthetic_observations()
        geometry = fit_drawer_geometry(observations)
        np.testing.assert_allclose(geometry.closed_handle_xy_m, closed, atol=1e-8)
        np.testing.assert_allclose(geometry.opening_axis_xy, axis, atol=1e-8)
        self.assertAlmostEqual(geometry.travel_m, 0.182)

    def test_rejects_degenerate_reference_and_off_axis_motion(self):
        observations, _, _ = synthetic_observations()
        observations["calibration"]["image_xy_px"] = [[100 * index, 20 * index] for index in range(4)]
        with self.assertRaisesRegex(ValueError, "Calibration points"):
            fit_drawer_geometry(observations)

        observations, _, _ = synthetic_observations()
        observations["handle_track"][1]["xy_px"][1] += 45
        with self.assertRaisesRegex(ValueError, "straight opening"):
            fit_drawer_geometry(observations)

    def test_calibrated_fixture_composes_and_replays_with_observed_travel(self):
        observations, closed, axis = synthetic_observations()
        sources = ROOT / "examples/video_skills"
        records = [json.loads((sources / f"{name}.json").read_text()) for name in ("open", "place", "close")]
        records[0]["provenance"]["clip_id"] = observations["clip_id"]
        records[0]["parameters"]["opening_fraction"] = None
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory) / "grounded.npz"
            self.assertEqual(generate("drawer", records, output, False, observations), 0)
            self.assertEqual(replay(output), 0)
            with np.load(output) as archive:
                metadata = json.loads(archive["metadata"].item())
            self.assertEqual(metadata["drawer_observations"], observations)
            opening = metadata["segments"][0]
            self.assertAlmostEqual(opening["bindings"]["opening_target_m"], 0.182)
            self.assertAlmostEqual(opening["verification"]["travel_m"], 0.182, delta=0.007)
            self.assertEqual(metadata["segments"][-1]["after"], {"block": "drawer", "drawer": "closed"})

        model = load_workcell(SCENE, drawer_geometry=fit_drawer_geometry(observations))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.geom("drawer_handle").xpos[:2], closed, atol=1e-8)
        np.testing.assert_allclose(data.joint("drawer_slide").xaxis[:2], axis, atol=1e-8)
