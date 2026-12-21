import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from compose import DEFAULT_SKILLS, State, compose, generate, replay, validate_record


def sample_records():
    return [json.loads(path.read_text()) for path in DEFAULT_SKILLS]


class CompositionTests(unittest.TestCase):
    def test_goal_binds_the_same_placement_record_to_different_destinations(self):
        records = sample_records()
        state = State("table", "closed")
        drawer = compose(state, "drawer", records, 0.195)
        tray = compose(state, "tray", records, 0.195)
        self.assertEqual([action.kind for action in drawer], ["open_drawer", "pick_and_place", "close_drawer"])
        self.assertEqual([action.kind for action in tray], ["pick_and_place"])
        self.assertIs(drawer[1].record, tray[0].record)
        self.assertEqual(drawer[1].bindings["destination"], "drawer")
        self.assertEqual(tray[0].bindings["destination"], "tray")

        records[0]["parameters"]["opening_fraction"] = 0.5
        with self.assertRaisesRegex(ValueError, "No valid sequence"):
            compose(state, "drawer", records, 0.195)

    def test_continuous_rollout_replays_and_preserves_source_metadata(self):
        records = sample_records()
        # The first video-derived target is just above the insertion threshold.
        records[0]["parameters"]["opening_fraction"] = 0.85
        for index, record in enumerate(records):
            record["provenance"] = {
                "kind": "video", "clip_id": f"test-clip-{index}", "start_s": 0.2, "end_s": 4.7,
                "events_s": {"contact": 1.0},
            }
            validate_record(record)
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory) / "episode.npz"
            self.assertEqual(generate("drawer", records, output, obstructed=False), 0)
            self.assertEqual(replay(output), 0)
            with np.load(output) as archive:
                metadata = json.loads(archive["metadata"].item())
                opening, placement, closing = metadata["segments"]
                self.assertEqual(opening["after"], placement["before"])
                self.assertEqual(placement["after"], closing["before"])
                self.assertEqual(opening["end_step_exclusive"], placement["start_step"])
                self.assertEqual(placement["end_step_exclusive"], closing["start_step"])
                self.assertEqual(closing["end_step_exclusive"], len(archive["controls"]))
                self.assertEqual(closing["after"], {"drawer": "closed", "block": "drawer"})
                self.assertEqual([segment["skill"]["provenance"] for segment in metadata["segments"]],
                                 [record["provenance"] for record in records])

    def test_obstruction_rejects_episode_before_placement(self):
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()) as captured:
            output = Path(directory) / "blocked.npz"
            self.assertEqual(generate("drawer", sample_records(), output, obstructed=True), 1)
            self.assertFalse(output.exists())
            report = json.loads(captured.getvalue())
            self.assertEqual(report["failed_skill"], "open_drawer")
            self.assertEqual(len(report["segments"]), 1)
            self.assertFalse(report["segments"][0]["verification"]["checks"]["drawer_at_target"])

    def test_opening_fraction_changes_physical_travel(self):
        records = sample_records()
        records[0]["parameters"]["opening_fraction"] = 0.5
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()) as captured:
            output = Path(directory) / "partial.npz"
            self.assertEqual(generate("open", records, output, obstructed=False), 0)
            report = json.JSONDecoder().raw_decode(captured.getvalue())[0]
            self.assertAlmostEqual(report["final"]["drawer_travel_m"], 0.0975, delta=0.007)


if __name__ == "__main__":
    unittest.main()
