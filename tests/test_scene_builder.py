import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as ET

import numpy as np

from compose import ROOT, generate, replay
from rollout import load_workcell
from scene_builder import build_scene


def video_sources():
    folder = ROOT / "examples/video_skills"
    return [json.loads((folder / filename).read_text()) for filename in ("open.json", "place.json", "close.json")]


class SceneBuilderTests(unittest.TestCase):
    def test_builds_scene_from_the_source_roles(self):
        records = video_sources()
        root = ET.fromstring(build_scene(records))
        metadata = json.loads(root.find("./custom/text[@name='scene_provenance']").get("data"))
        self.assertEqual(metadata["source_clip_ids"], [record["provenance"]["clip_id"] for record in records])
        self.assertIn("countertop", metadata["observed_roles"]["support"])
        self.assertEqual(metadata["value_sources"]["furniture_geometry"], "template_default")
        self.assertIsNone(root.find("./worldbody/body[@name='tray']"))
        self.assertIsNotNone(root.find("./worldbody/body[@name='drawer']/joint[@name='drawer_slide']"))

        records[1]["roles"]["destination"] = "Blue tray"
        tray_scene = ET.fromstring(build_scene(records))
        self.assertIsNotNone(tray_scene.find("./worldbody/body[@name='tray']"))

    def test_generated_scene_accepts_a_box_estimate_and_replays(self):
        records = video_sources()
        estimate = {"block_size_m": [0.036, 0.028, 0.028], "block_start_xy_m": [0.49, -0.13]}
        xml = build_scene(records, estimate)
        model = load_workcell(scene_xml=xml)
        np.testing.assert_allclose(model.geom("block_geom").size * 2, estimate["block_size_m"])
        np.testing.assert_allclose(model.body("block").pos[:2], estimate["block_start_xy_m"])
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory) / "episode.npz"
            self.assertEqual(generate("drawer", records, output, False, scene_xml=xml), 0)
            self.assertEqual(replay(output), 0)
            with np.load(output) as archive:
                metadata = json.loads(archive["metadata"].item())
            self.assertEqual(metadata["scene_xml"], xml)
            self.assertEqual(metadata["segments"][-1]["after"], {"block": "drawer", "drawer": "closed"})
