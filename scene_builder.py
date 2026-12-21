"""Build a MuJoCo scene from the saved semantic observations in video skill records."""

import argparse
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from drawer_geometry import planar_rotation, yaw_quaternion
from rollout import MODEL, ROOT

DRAWER_TEMPLATE = MODEL.with_name("drawer_workcell.xml")
ESTIMATE_FIELDS = {"block_size_m", "block_start_xy_m", "drawer_handle_xy_m", "drawer_yaw_deg", "obstacles"}


def _vector(value, length, label):
    if (not isinstance(value, list) or len(value) != length
            or not all(type(item) in (int, float) and np.isfinite(item) for item in value)):
        raise ValueError(f"{label} must have {length} finite numbers.")
    return np.asarray(value, dtype=float)


def _mj_values(values):
    return " ".join(f"{value:.10g}" for value in values)


def _place_drawer(world, estimate):
    drawer = world.find("body[@name='drawer']")
    handle = drawer.find("body[@name='handle']")
    origin = np.fromstring(drawer.attrib["pos"], sep=" ")[:2] + np.fromstring(handle.attrib["pos"], sep=" ")[:2]
    xy = _vector(estimate["drawer_handle_xy_m"], 2, "drawer_handle_xy_m") if "drawer_handle_xy_m" in estimate else origin
    yaw_deg = estimate.get("drawer_yaw_deg", 0)
    if type(yaw_deg) not in (int, float) or not math.isfinite(yaw_deg):
        raise ValueError("drawer_yaw_deg must be a finite angle in degrees.")
    if "drawer_handle_xy_m" in estimate or "drawer_yaw_deg" in estimate:
        yaw = math.radians(yaw_deg)
        rotation = planar_rotation(yaw)
        quaternion = _mj_values(yaw_quaternion(yaw))
        furniture = [drawer, *(world.find(f"geom[@name='{name}']") for name in (
            "cabinet_top", "cabinet_back", "drawer_obstruction",
        ))]
        for element in furniture:
            position = np.fromstring(element.attrib["pos"], sep=" ")
            position[:2] = xy + rotation @ (position[:2] - origin)
            element.set("pos", _mj_values(position))
            element.set("quat", quaternion)
    return xy.tolist(), yaw_deg


def _add_obstacles(world, obstacles):
    if not isinstance(obstacles, list):
        raise ValueError("obstacles must be a list of tabletop props.")
    colors = ("0.57 0.26 0.70 1", "0.14 0.56 0.52 1")
    for index, obstacle in enumerate(obstacles):
        if (not isinstance(obstacle, dict) or not {"xy_m", "size_m"} <= set(obstacle)
                or set(obstacle) - {"xy_m", "size_m", "shape", "rgba"}):
            raise ValueError("Each obstacle needs xy_m and size_m, with optional shape and rgba.")
        xy = _vector(obstacle["xy_m"], 2, "obstacle.xy_m")
        half_size = _vector(obstacle["size_m"], 3, "obstacle.size_m") / 2
        if np.any(half_size <= 0) or np.any(np.abs(xy - [0.54, 0]) + half_size[:2] > [0.35, 0.4]):
            raise ValueError("Obstacles must have positive dimensions and fit on the work surface.")
        shape = obstacle.get("shape", "box")
        if shape not in ("box", "cylinder"):
            raise ValueError("Obstacle shape must be box or cylinder.")
        if shape == "cylinder" and half_size[0] != half_size[1]:
            raise ValueError("A cylinder needs the same width and depth.")
        mj_size = half_size if shape == "box" else half_size[[0, 2]]
        color = colors[index % len(colors)]
        if "rgba" in obstacle:
            rgba = _vector(obstacle["rgba"], 4, "obstacle.rgba")
            if np.any((rgba < 0) | (rgba > 1)):
                raise ValueError("Obstacle rgba channels must be between zero and one.")
            color = _mj_values(rgba)
        ET.SubElement(world, "geom", {
            "name": f"obstacle_{index + 1}", "type": shape, "pos": _mj_values([*xy, half_size[2]]),
            "size": _mj_values(mj_size), "rgba": color,
        })


def build_scene(records, estimate=None):
    """Select scene components from clip roles and size the payload with a box proxy."""
    if estimate is None:
        estimate = {}
    if not isinstance(estimate, dict) or set(estimate) - ESTIMATE_FIELDS:
        raise ValueError(f"Scene estimates support {', '.join(sorted(ESTIMATE_FIELDS))}.")
    if not records or not all(isinstance(record, dict) for record in records):
        raise ValueError("Provide video skill JSON records.")
    placements = [record for record in records if record.get("skill") == "pick_and_place"]
    slides = [record for record in records if record.get("skill") in ("open_drawer", "close_drawer")]
    if len(placements) != 1 or not slides:
        raise ValueError("This scene builder needs one placement record and at least one drawer record.")
    placement = placements[0]
    descriptions = {}
    for role, record, field in (
        ("block", placement, "object"),
        ("support", placement, "destination"),
        ("drawer", slides[0], "mechanism"),
        ("handle", slides[0], "contact"),
    ):
        roles = record.get("roles")
        description = roles.get(field) if isinstance(roles, dict) else None
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"The source record is missing a description for {field}.")
        descriptions[role] = description
    source_ids = []
    for record in records:
        provenance = record.get("provenance")
        clip = provenance.get("clip_id") if isinstance(provenance, dict) else None
        if not isinstance(clip, str) or not clip.strip() or provenance.get("kind") != "video":
            raise ValueError("Each scene source must have video provenance with a clip ID.")
        source_ids.append(clip)

    tabletop = ET.parse(MODEL).getroot()
    furniture = ET.parse(DRAWER_TEMPLATE).getroot()
    root = ET.Element("mujoco", {"model": "video-derived tabletop"})
    root.append(tabletop.find("include"))
    root.append(tabletop.find("option"))
    world = ET.SubElement(root, "worldbody")
    for name in ("floor", "table"):
        world.append(tabletop.find(f"./worldbody/geom[@name='{name}']"))
    has_tray = "tray" in descriptions["support"].lower()
    if has_tray:
        world.append(tabletop.find("./worldbody/body[@name='tray']"))
    block = tabletop.find("./worldbody/body[@name='block']")
    payload = block.find("geom")
    half_size = np.fromstring(payload.get("size"), sep=" ")
    start = np.fromstring(block.get("pos"), sep=" ")
    if "block_size_m" in estimate:
        half_size = _vector(estimate["block_size_m"], 3, "block_size_m") / 2
        # The current Panda grasp and the drawer opening constrain the supported box proxy.
        if np.any(half_size <= 0) or np.any(half_size > [0.035, 0.033, 0.030]):
            raise ValueError("Block estimates must fit the Panda gripper and the current drawer template.")
    if "block_start_xy_m" in estimate:
        start[:2] = _vector(estimate["block_start_xy_m"], 2, "block_start_xy_m")
    start[2] = half_size[2] + 0.001
    if np.any(np.abs(start[:2] - [0.54, 0]) + half_size[:2] > [0.35, 0.4]):
        raise ValueError("Block start must be supported by the work surface.")
    payload.set("size", _mj_values(half_size))
    block.set("pos", _mj_values(start))
    world.append(block)
    world.extend(furniture.find("worldbody"))
    drawer_xy, drawer_yaw = _place_drawer(world, estimate)
    obstacles = estimate.get("obstacles", [])
    _add_obstacles(world, obstacles)

    metadata = {
        "source_clip_ids": source_ids,
        "observed_roles": descriptions,
        "templates": ["panda", "table", "sliding_drawer", "box_proxy"] + (["tray"] if has_tray else []),
        "block_size_m": (2 * half_size).tolist(),
        "block_start_xy_m": start[:2].tolist(),
        "drawer_handle_xy_m": drawer_xy,
        "drawer_yaw_deg": drawer_yaw,
        "obstacles": obstacles,
        "value_sources": {
            "block_size_m": "supplied_estimate" if "block_size_m" in estimate else "template_default",
            "block_start_xy_m": "supplied_estimate" if "block_start_xy_m" in estimate else "template_default",
            "drawer_handle_xy_m": "supplied_estimate" if "drawer_handle_xy_m" in estimate else "template_default",
            "drawer_yaw_deg": "supplied_estimate" if "drawer_yaw_deg" in estimate else "template_default",
            "furniture_geometry": "template_default",
        },
    }
    custom = ET.SubElement(root, "custom")
    ET.SubElement(custom, "text", {"name": "scene_provenance", "data": json.dumps(metadata)})
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", type=Path, action="append", required=True)
    parser.add_argument("--estimate", type=Path, help="Optional box dimensions, box position, and drawer pose")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/video_scene.xml")
    args = parser.parse_args()
    try:
        records = [json.loads(path.read_text()) for path in args.skill]
        estimate = json.loads(args.estimate.read_text()) if args.estimate else None
        xml = build_scene(records, estimate)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(xml)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Built {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
