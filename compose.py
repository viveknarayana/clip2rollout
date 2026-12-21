"""Compose and verify continuous Panda episodes from reusable skill records."""

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import mujoco
import numpy as np

from drawer import DRAWER_TOLERANCE_M, SLIDE_PHASES, drawer_travel, plan_drawer, verify_drawer
from drawer_geometry import DrawerGeometry, fit_drawer_geometry
from rollout import PHASES, ROOT, STATE, load_workcell, obstacle_geoms, placement_outcome, plan_placement, simulate
from rollout import verify_placement, workcell_digest

SCENE = ROOT / "assets/drawer_workcell.xml"
DEFAULT_SKILLS = (ROOT / "examples/skills/open.json", ROOT / "examples/place.json",
                  ROOT / "examples/skills/close.json")
INSERTION_CLEARANCE_M = 0.165


@dataclass(frozen=True)
class State:
    block: str
    drawer: str


@dataclass(frozen=True)
class Action:
    record: dict
    bindings: dict
    before: State
    after: State

    @property
    def kind(self):
        return self.record["skill"]


def validate_record(record, drawer_geometry=None):
    if not isinstance(record, dict):
        raise ValueError("A skill record must be a JSON object.")
    kind = record.get("skill")
    if kind not in ("open_drawer", "close_drawer", "pick_and_place"):
        raise ValueError(f"Unsupported skill: {kind!r}")
    roles = record.get("roles")
    expected = {"object", "destination"} if kind == "pick_and_place" else {"mechanism", "contact"}
    if not isinstance(roles, dict) or set(roles) != expected or not all(
        isinstance(role, str) and role.strip() for role in roles.values()
    ):
        raise ValueError(f"{kind} requires nonempty role descriptions for {', '.join(sorted(expected))}.")
    provenance = record.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("kind") not in ("hand_authored", "video"):
        raise ValueError("provenance.kind must be hand_authored or video.")
    if provenance["kind"] == "video":
        clip_id = provenance.get("clip_id")
        start, end = provenance.get("start_s"), provenance.get("end_s")
        timestamps = provenance.get("events_s")
        if not isinstance(clip_id, str) or not clip_id.strip() or not (
            valid_time(start) and valid_time(end) and start < end
        ) or not isinstance(timestamps, dict) or not timestamps or not all(
            event and valid_time(time) and start <= time <= end for event, time in timestamps.items()
        ):
            raise ValueError("Video provenance needs a clip ID and event timestamps within the source interval.")
    if kind == "open_drawer":
        parameters = record.get("parameters")
        fraction = parameters.get("opening_fraction") if isinstance(parameters, dict) else None
        if fraction is None and uses_drawer_geometry(record, drawer_geometry):
            return
        if type(fraction) not in (float, int) or not 0 < fraction <= 1:
            raise ValueError("opening_fraction must be greater than zero and at most one.")


def uses_drawer_geometry(record, geometry):
    return (geometry is not None and record["skill"] == "open_drawer"
            and record["provenance"]["kind"] == "video"
            and record["provenance"].get("clip_id") == geometry.clip_id)


def valid_time(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def opening_state(goal_travel):
    if goal_travel <= DRAWER_TOLERANCE_M:
        return "closed"
    if goal_travel >= INSERTION_CLEARANCE_M:
        return "open"
    return "ajar"


def scene_destinations(model):
    return tuple(name for name in ("tray", "drawer")
                 if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name + "_floor") >= 0)


def observe(model, data):
    drawer = opening_state(drawer_travel(data))
    for location in scene_destinations(model):
        checks = placement_outcome(model, data, location)
        if checks["block_inside_destination"] and checks["block_supported_by_destination"]:
            return State(location, drawer)
    table = model.geom("table")
    block = data.geom("block_geom").xpos - data.geom(table.id).xpos
    table_gap = block[2] - table.size[2] - model.geom("block_geom").size[2]
    location = "table" if np.all(np.abs(block[:2]) < table.size[:2]) and abs(table_gap) < 0.004 else "unknown"
    return State(location, drawer)


def available_actions(state, records, maximum_travel, drawer_geometry, destinations):
    for record in records:
        kind = record["skill"]
        if kind == "open_drawer":
            bindings = {"mechanism": "drawer", "contact": "drawer_handle"}
            if uses_drawer_geometry(record, drawer_geometry):
                target = drawer_geometry.travel_m
                bindings["opening_target_m"] = target
            else:
                target = record["parameters"]["opening_fraction"] * maximum_travel
            opening = opening_state(target)
            if state.drawer == "closed" or (state.drawer == "ajar" and opening == "open"):
                yield Action(record, bindings, state, State(state.block, opening))
        elif kind == "close_drawer" and state.drawer in ("open", "ajar"):
            yield Action(record, {"mechanism": "drawer", "contact": "drawer_handle"},
                         state, State(state.block, "closed"))
        elif kind == "pick_and_place" and state.block == "table":
            for destination in destinations:
                if destination != "drawer" or state.drawer == "open":
                    yield Action(record, {"object": "block", "destination": destination},
                                 state, State(destination, state.drawer))


def goal_reached(state, goal):
    if goal == "open":
        return state.drawer in ("open", "ajar")
    return state.block == goal and (goal == "tray" or state.drawer == "closed")


def compose(initial, goal, records, maximum_travel, drawer_geometry=None, destinations=("tray", "drawer")):
    pending = deque([(initial, ())])
    visited = {initial}
    while pending:
        state, history = pending.popleft()
        if goal_reached(state, goal):
            return history
        for action in available_actions(state, records, maximum_travel, drawer_geometry, destinations):
            if action.after not in visited:
                visited.add(action.after)
                pending.append((action.after, (*history, action)))
    raise ValueError(f"No valid sequence reaches the {goal!r} goal with the supplied skills.")


def execute_segment(model, data, record, bindings, controls=None, phases=None):
    start_qpos = data.qpos.copy()
    block = model.geom("block_geom").id
    obstruction = model.geom("drawer_obstruction").id
    drawer = model.body("drawer")
    drawer_geoms = range(int(drawer.geomadr[0]), int(drawer.geomadr[0] + drawer.geomnum[0]))
    obstacles = (obstruction, *obstacle_geoms(model))
    handle = model.geom(bindings.get("contact", "drawer_handle")).id
    forbidden_pairs = {tuple(sorted((obstacle, geom)))
                       for obstacle in obstacles for geom in (*drawer_geoms, block, handle)}
    forbidden_pairs.update(tuple(sorted((block, model.geom(name).id)))
                           for name in ("cabinet_top", "cabinet_back"))
    if record["skill"] == "pick_and_place":
        destination = bindings["destination"]
        if controls is None:
            controls, phases = plan_placement(model, data, bindings)
        positions, velocities, contacts, forbidden = simulate(model, data, controls,
                                                               forbidden_scene_pairs=forbidden_pairs)
        report = verify_placement(model, data, phases, positions, contacts, forbidden, destination, start_qpos)
        phase_names = PHASES
    else:
        opening = 0.0
        if "opening_target_m" in bindings:
            opening = float(bindings["opening_target_m"] / model.joint("drawer_slide").range[1])
        elif record["skill"] == "open_drawer":
            opening = record["parameters"]["opening_fraction"]
        if controls is None:
            controls, phases = plan_drawer(model, data, opening)
        positions, velocities, contacts, forbidden = simulate(model, data, controls, bindings["contact"],
                                                               forbidden_pairs)
        report = verify_drawer(model, data, opening, phases, contacts, forbidden)
        phase_names = SLIDE_PHASES
    return {"controls": controls, "phases": phases, "positions": positions,
            "velocities": velocities, "contacts": contacts}, phase_names, report


def verify_goal(model, data, goal):
    checks = {"goal_reached": goal_reached(observe(model, data), goal)}
    if goal != "open":
        checks.update(placement_outcome(model, data, goal))
    return {"passed": all(checks.values()), "checks": checks, "drawer_travel_m": drawer_travel(data)}


def run_episode(goal, records, output, obstructed, drawer_observations=None, scene_xml=None):
    geometry = fit_drawer_geometry(drawer_observations) if drawer_observations is not None else None
    for record in records:
        validate_record(record, geometry)
    if geometry is not None and not any(uses_drawer_geometry(record, geometry) for record in records):
        raise ValueError("Drawer observations must match the source clip ID of a supplied opening skill.")
    model = load_workcell(SCENE, obstructed=obstructed, drawer_geometry=geometry, scene_xml=scene_xml)
    maximum_travel = float(model.joint("drawer_slide").range[1])
    if geometry is not None and geometry.travel_m > maximum_travel:
        raise ValueError(f"Observed travel of {geometry.travel_m:.3f} m exceeds the template rail limit "
                         f"of {maximum_travel:.3f} m.")
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    initial_state = np.empty(mujoco.mj_stateSize(model, STATE))
    mujoco.mj_getState(model, data, initial_state, STATE)
    initial_qpos = data.qpos.copy()
    initial_qvel = data.qvel.copy()

    actions = compose(observe(model, data), goal, records, maximum_travel, geometry, scene_destinations(model))
    if not actions:
        raise ValueError("The workcell already satisfies the goal.")
    logs, segments = [], []
    frame = 0
    for action in actions:
        before = observe(model, data)
        if before != action.before:
            raise RuntimeError(f"Observed state {before} fails the precondition for {action.kind}.")
        log, phases, report = execute_segment(model, data, action.record, action.bindings)
        after = observe(model, data)
        report["checks"]["handoff_state_matches"] = after == action.after
        report["passed"] = all(report["checks"].values())
        end = frame + len(log["controls"])
        segments.append({"skill": action.record, "bindings": action.bindings, "phase_names": phases,
                         "start_step": frame, "end_step_exclusive": end, "before": asdict(before),
                         "after": asdict(after), "verification": report})
        if not report["passed"]:
            return {"passed": False, "failed_skill": action.kind, "segments": segments}
        logs.append(log)
        frame = end

    final = verify_goal(model, data, goal)
    summary = {"passed": final["passed"], "segments": segments, "final": final}
    if not final["passed"]:
        return summary
    metadata = {"goal": goal, "mujoco_version": mujoco.__version__,
                "workcell_sha256": workcell_digest(SCENE, scene_xml=scene_xml),
                "timestep_s": model.opt.timestep, "obstructed": obstructed, **summary}
    if scene_xml is not None:
        metadata["scene_xml"] = scene_xml
    if geometry is not None:
        metadata.update(drawer_geometry=asdict(geometry), drawer_observations=drawer_observations)
    arrays = {name: np.concatenate([log[name] for log in logs]) for name in logs[0]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete_on_close=False) as file:
        np.savez_compressed(file, initial_state=initial_state, initial_qpos=initial_qpos,
                            initial_qvel=initial_qvel, metadata=json.dumps(metadata), **arrays)
        file.close()
        Path(file.name).replace(output)
    return summary


def generate(goal, records, output, obstructed, drawer_observations=None, scene_xml=None):
    summary = run_episode(goal, records, output, obstructed, drawer_observations, scene_xml)
    print(json.dumps(summary, indent=2))
    if summary["passed"]:
        print(f"Saved {output}")
    return int(not summary["passed"])


def replay(path):
    with np.load(path) as episode:
        metadata = json.loads(episode["metadata"].item())
        scene_xml = metadata.get("scene_xml")
        if (metadata["mujoco_version"] != mujoco.__version__
                or metadata["workcell_sha256"] != workcell_digest(SCENE, scene_xml=scene_xml)):
            raise ValueError("Replay requires the original MuJoCo version and workcell.")
        geometry = DrawerGeometry(**metadata["drawer_geometry"]) if "drawer_geometry" in metadata else None
        model = load_workcell(SCENE, obstructed=metadata["obstructed"], drawer_geometry=geometry, scene_xml=scene_xml)
        data = mujoco.MjData(model)
        mujoco.mj_setState(model, data, episode["initial_state"], STATE)
        mujoco.mj_forward(model, data)
        for segment in metadata["segments"]:
            if asdict(observe(model, data)) != segment["before"]:
                raise RuntimeError("Replay did not reproduce the saved start state of a skill.")
            frames = slice(segment["start_step"], segment["end_step_exclusive"])
            log, _, report = execute_segment(model, data, segment["skill"], segment["bindings"],
                                             episode["controls"][frames], episode["phases"][frames])
            for name in ("positions", "velocities"):
                np.testing.assert_allclose(log[name], episode[name][frames], rtol=0, atol=1e-9)
            np.testing.assert_array_equal(log["contacts"], episode["contacts"][frames])
            if not report["passed"] or asdict(observe(model, data)) != segment["after"]:
                raise RuntimeError(f"Replay failed verification: {segment['skill']['skill']}.")
        final = verify_goal(model, data, metadata["goal"])
        if not final["passed"]:
            raise RuntimeError("Replay failed final goal verification.")
    print(json.dumps({"replayed": str(path), "final": final}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal", choices=("drawer", "tray", "open"), default="drawer")
    parser.add_argument("--skill", type=Path, action="append", help="Supply one JSON file per skill record")
    parser.add_argument("--drawer-observations", type=Path, help="Calibrated handle landmarks from a source clip")
    parser.add_argument("--scene", type=Path, help="Generated tabletop MJCF from scene_builder.py")
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--obstructed", action="store_true", help="Add a physical obstruction to the drawer path")
    mode.add_argument("--replay", type=Path)
    args = parser.parse_args()
    try:
        if args.replay:
            return replay(args.replay)
        paths = args.skill or DEFAULT_SKILLS
        records = [json.loads(path.read_text()) for path in paths]
        observations = json.loads(args.drawer_observations.read_text()) if args.drawer_observations else None
        if args.drawer_observations and observations is None:
            raise ValueError("Drawer observations must be a JSON object.")
        output = args.output or ROOT / "outputs" / f"composed_{args.goal}.npz"
        scene_xml = args.scene.read_text() if args.scene else None
        return generate(args.goal, records, output, args.obstructed, observations, scene_xml)
    except (OSError, RuntimeError, ValueError, AssertionError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
