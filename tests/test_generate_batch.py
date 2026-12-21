import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from compose import run_episode
from generate_batch import CLUTTER_STYLES, DEFAULT_SOURCES, add_clutter, generate_batch, sample_layouts
from rollout import load_workcell, obstacle_geoms
from scene_builder import build_scene


class BatchTests(unittest.TestCase):
    def test_seeded_layouts_are_repeatable_and_vary_every_axis(self):
        layouts = list(sample_layouts(42, 10))
        self.assertEqual(layouts, list(sample_layouts(42, 10)))
        self.assertNotEqual(layouts, list(sample_layouts(43, 10)))
        columns = [
            [*layout["drawer_handle_xy_m"], layout["drawer_yaw_deg"], *layout["block_start_xy_m"]]
            for layout in layouts
        ]
        self.assertTrue(all(len(set(axis)) == len(layouts) for axis in zip(*columns, strict=True)))

    def test_batch_exports_only_passes_and_counts_unreachable_scene(self):
        records = [json.loads(path.read_text()) for path in DEFAULT_SOURCES]
        baseline = {"drawer_handle_xy_m": [0.588, 0.286], "drawer_yaw_deg": 0, "block_start_xy_m": [0.48, -0.15]}
        unreachable = {**baseline, "drawer_handle_xy_m": [1.2, 0.286]}
        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            output = Path(temporary) / "batch"
            with patch("generate_batch.sample_layouts", return_value=iter([baseline, unreachable])):
                manifest = generate_batch(records, output, count=2, seed=42)
            self.assertEqual(manifest["source_clip_ids"], ["IMG_0576.MOV", "IMG_0578.MOV", "IMG_0577.MOV"])
            self.assertEqual(manifest["passed"], 1)
            self.assertEqual(manifest["rejected"], 1)
            self.assertEqual(manifest["pass_rate"], 0.5)
            self.assertIn("IK could not reach", manifest["attempts"][1]["error"])
            self.assertEqual(sorted(path.name for path in output.glob("*.npz")), ["episode_001.npz"])
            self.assertEqual(json.loads((output / "manifest.json").read_text()), manifest)
            with np.load(output / "episode_001.npz") as episode:
                self.assertEqual(len(episode["positions"]), len(episode["controls"]))
                self.assertEqual(episode["initial_qpos"].shape, episode["positions"][0].shape)
                self.assertEqual(episode["initial_qvel"].shape, episode["velocities"][0].shape)

    def test_transfer_increases_clearance_when_a_physical_obstacle_is_in_its_path(self):
        records = [json.loads(path.read_text()) for path in DEFAULT_SOURCES]
        layout = next(sample_layouts(42, 30))
        cluttered = add_clutter(layout, np.random.default_rng([42, 1]))
        with TemporaryDirectory() as temporary:
            clearance = {}
            for name, scene in (("clean", layout), ("cluttered", cluttered)):
                episode_path = Path(temporary) / f"{name}.npz"
                scene_xml = build_scene(records, scene)
                report = run_episode("drawer", records, episode_path, False, scene_xml=scene_xml)
                self.assertTrue(report["passed"], report)
                placement = report["segments"][1]
                frames = slice(placement["start_step"], placement["end_step_exclusive"])
                transfer = placement["phase_names"].index("transfer")
                model = load_workcell(scene_xml=scene_xml)
                z_address = model.joint("block_motion").qposadr[0] + 2
                with np.load(episode_path) as episode:
                    clearance[name] = episode["positions"][frames][episode["phases"][frames] == transfer,
                                                                    z_address].min()
            self.assertGreater(clearance["cluttered"], clearance["clean"] + 0.025)
            self.assertGreater(clearance["cluttered"] - model.geom("block_geom").size[2],
                               cluttered["obstacles"][0]["size_m"][2])

    def test_clutter_styles_compile_to_distinct_collision_geometry(self):
        records = [json.loads(path.read_text()) for path in DEFAULT_SOURCES]
        layout = next(sample_layouts(42, 30))
        shapes = []
        for style in CLUTTER_STYLES:
            variant = add_clutter(layout, np.random.default_rng(42), style)
            model = load_workcell(scene_xml=build_scene(records, variant))
            shapes.append([int(model.geom(geom).type[0]) for geom in obstacle_geoms(model)])
        box = int(mujoco.mjtGeom.mjGEOM_BOX)
        cylinder = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
        self.assertEqual(shapes, [[box], [cylinder], [box, box]])
