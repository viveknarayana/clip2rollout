"""Sample tabletop layouts and export only MuJoCo-verified drawer episodes."""

import argparse
import json
from pathlib import Path

import numpy as np

from compose import ROOT, run_episode, validate_record
from drawer_geometry import planar_rotation
from scene_builder import build_scene

VIDEO_SKILL_DIR = ROOT / "examples/video_skills"
DEFAULT_SOURCES = tuple(VIDEO_SKILL_DIR / f"{skill}.json" for skill in ("open", "place", "close"))
CLUTTER_STYLES = ("wall", "drum", "pillars")
LAYOUT_RANGES = {
    "drawer_handle_xy_m": [[0.54, 0.64], [0.18, 0.34]],
    "drawer_yaw_deg": [-18, 18],
    "block_start_xy_m": [[0.35, 0.64], [-0.23, -0.06]],
}


def sample_layouts(seed, count):
    """Draw one value per stratum on each axis, then shuffle the pairings."""
    random = np.random.default_rng(seed)
    samples = []
    for lower, upper in (*LAYOUT_RANGES["drawer_handle_xy_m"], LAYOUT_RANGES["drawer_yaw_deg"],
                         *LAYOUT_RANGES["block_start_xy_m"]):
        fractions = (random.permutation(count) + random.random(count)) / count
        samples.append(lower + fractions * (upper - lower))
    for handle_x, handle_y, yaw, block_x, block_y in zip(*samples, strict=True):
        yield {
            "drawer_handle_xy_m": [float(handle_x), float(handle_y)],
            "drawer_yaw_deg": float(yaw),
            "block_start_xy_m": [float(block_x), float(block_y)],
        }


def run_layout(records, layout, episode_path):
    try:
        scene_xml = build_scene(records, layout)
        summary = run_episode("drawer", records, episode_path, obstructed=False, scene_xml=scene_xml)
    except (RuntimeError, ValueError) as error:
        return {"passed": False, "error": str(error)}

    if summary["passed"]:
        return {
            "passed": True,
            "episode": episode_path.name,
            "steps": summary["segments"][-1]["end_step_exclusive"],
            "drawer_opened_m": summary["segments"][0]["verification"]["travel_m"],
            "drawer_closed_m": summary["final"]["drawer_travel_m"],
        }

    failed_skill = summary.get("failed_skill")
    verification = summary["segments"][-1]["verification"] if failed_skill else summary["final"]
    return {
        "passed": False,
        "failed_stage": failed_skill or "final_goal",
        "failed_checks": [name for name, passed in verification["checks"].items() if not passed],
        "verification": verification,
    }


def add_clutter(layout, random, style="drum"):
    """Place a wall, cylindrical drum, or a pair of posts in the transfer corridor."""
    handle = np.asarray(layout["drawer_handle_xy_m"])
    source = np.asarray(layout["block_start_xy_m"])
    yaw = np.deg2rad(layout["drawer_yaw_deg"])
    approximate_destination = handle + planar_rotation(yaw) @ [-0.064, 0]
    transfer = approximate_destination - source
    tangent = transfer / np.linalg.norm(transfer)
    normal = tangent[::-1] * [-1, 1]
    midpoint = source + float(random.uniform(0.45, 0.55)) * transfer
    if style == "wall":
        props = [{"xy_m": midpoint.tolist(), "size_m": [0.165, 0.031, 0.145],
                  "rgba": [0.12, 0.53, 0.67, 1]}]
    elif style == "drum":
        props = [{"shape": "cylinder", "xy_m": midpoint.tolist(),
                  "size_m": [0.097, 0.097, float(random.uniform(0.183, 0.217))],
                  "rgba": [0.84, 0.57, 0.15, 1]}]
    elif style == "pillars":
        props = [
            {"xy_m": (midpoint + 0.048 * normal - 0.026 * tangent).tolist(),
             "size_m": [0.044, 0.047, 0.198], "rgba": [0.59, 0.25, 0.70, 1]},
            {"xy_m": (midpoint - 0.053 * normal + 0.026 * tangent).tolist(),
             "size_m": [0.047, 0.048, 0.134], "rgba": [0.47, 0.23, 0.63, 1]},
        ]
    else:
        raise ValueError(f"Unsupported obstacle layout: {style}")
    return {**layout, "obstacles": props}


def generate_batch(records, directory, count, seed, *, clutter=False):
    if count < 1 or seed < 0:
        raise ValueError("Attempt count must be positive and the seed must be nonnegative.")
    for record in records:
        validate_record(record)
    build_scene(records)  # Reject invalid sources before creating the batch directory.
    if sorted(record["skill"] for record in records) != ["close_drawer", "open_drawer", "pick_and_place"]:
        raise ValueError("The batch needs one opening, placement, and closing skill.")
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {
        "goal": "block inside drawer, drawer closed",
        "seed": seed,
        "source_clip_ids": [record["provenance"]["clip_id"] for record in records],
        "layout_ranges": LAYOUT_RANGES,
        "clutter": clutter,
        "planned_attempts": count,
        "attempted": 0,
        "passed": 0,
        "rejected": 0,
        "pass_rate": 0.0,
        "attempts": [],
    }
    report = directory / "manifest.json"
    checkpoint = report.with_suffix(".tmp")
    obstacle_random = np.random.default_rng([seed, 1])
    for number, layout in enumerate(sample_layouts(seed, count), start=1):
        attempt = {"id": f"episode_{number:03d}"}
        if clutter:
            style = CLUTTER_STYLES[(number - 1) % len(CLUTTER_STYLES)]
            layout = add_clutter(layout, obstacle_random, style)
            attempt["obstacle_layout"] = style
        result = run_layout(records, layout, directory / (attempt["id"] + ".npz"))
        manifest["attempts"].append({**attempt, "layout": layout, **result})
        manifest["attempted"] = number
        manifest["passed"] += int(result["passed"])
        manifest["rejected"] = number - manifest["passed"]
        manifest["pass_rate"] = manifest["passed"] / number
        checkpoint.write_text(json.dumps(manifest, indent=2) + "\n")
        checkpoint.replace(report)
        status = "pass" if result["passed"] else result.get("failed_stage", result.get("error", "rejected"))
        print(f"{number:3d}/{count}: {status}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skill", action="append", type=Path, help="Override the bundled clip records")
    parser.add_argument("--clutter", action="store_true", help="Vary wall, drum, and two-pillar obstacles")
    parser.add_argument("--output", type=Path, help="New directory for verified episodes and the manifest")
    args = parser.parse_args()
    directory = args.output or ROOT / "outputs" / f"batch_{args.seed}"
    try:
        records = [json.loads(path.read_text()) for path in args.skill or DEFAULT_SOURCES]
        manifest = generate_batch(records, directory, args.attempts, args.seed, clutter=args.clutter)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{manifest['passed']}/{manifest['attempted']} passed ({manifest['pass_rate']:.1%}).")
    print(f"Saved {directory / 'manifest.json'}")
    return int(manifest["passed"] == 0)


if __name__ == "__main__":
    raise SystemExit(main())
