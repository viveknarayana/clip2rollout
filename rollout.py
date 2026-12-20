"""Run or replay an actuator-driven Panda placement in the tabletop workcell."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "assets/workcell.xml"
STATE = mujoco.mjtState.mjSTATE_INTEGRATION
ARM = slice(0, 7)
DOWN = np.diag([1.0, -1.0, -1.0])
PAD_CENTER = np.array([0.0, 0.0, 0.103])
OPEN = 255.0
GRASP = 0.0
PHASES = ("approach", "descend", "grasp", "lift", "transfer", "lower", "release", "retreat", "settle")
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def load_workcell(scene=MODEL, *, obstructed=False):
    spec = mujoco.MjSpec.from_file(str(scene))
    # The Menagerie XML uses an asset path relative to its own directory.
    for mesh in spec.meshes:
        mesh.file = str(MODEL.parent / "panda/assets" / Path(mesh.file).name)
    if obstructed:
        spec.geom("drawer_obstruction").pos = [0.505, 0.327, 0.039]
    return spec.compile()


def workcell_digest(scene=MODEL):
    robot = MODEL.parent / "panda"
    digest = hashlib.sha256(MODEL.read_bytes())
    if scene != MODEL:
        digest.update(scene.read_bytes())
    for path in [robot / "panda.xml", *sorted((robot / "assets").iterdir())]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def solve_ik(model, scratch, target, seed):
    """Find a downward-facing joint target for the center of the gripper pads."""
    hand = model.body("hand").id
    scratch.qpos[ARM] = seed
    position_jacobian = np.empty((3, model.nv))
    rotation_jacobian = np.empty((3, model.nv))
    limits = model.jnt_range[ARM]

    for _ in range(200):
        mujoco.mj_forward(model, scratch)
        rotation = scratch.xmat[hand].reshape(3, 3)
        center = scratch.xpos[hand] + rotation @ PAD_CENTER
        position_error = target - center
        rotation_error = np.cross(rotation.T, DOWN.T).sum(axis=0) / 2
        if np.linalg.norm(position_error) < 0.0003 and np.linalg.norm(rotation - DOWN) < 0.002:
            return scratch.qpos[ARM].copy()

        mujoco.mj_jac(model, scratch, position_jacobian, rotation_jacobian, center, hand)
        jacobian = np.vstack((position_jacobian[:, ARM], rotation_jacobian[:, ARM]))
        error = np.concatenate((position_error, rotation_error))
        update = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 0.001 * np.eye(6), error)
        scratch.qpos[ARM] = np.clip(scratch.qpos[ARM] + np.clip(update, -0.12, 0.12), *limits.T)

    raise RuntimeError(f"IK could not reach {target.tolist()}")


def plan_placement(model, data, roles):
    """Use the supplied scene bindings to generate a fresh placement motion."""
    source = data.body(roles["object"]).xpos.copy()
    floor_name = roles["destination"] + "_floor"
    destination = model.body(roles["destination"])
    support = model.geom(floor_name)
    floor = data.geom(floor_name).xpos.copy()
    underside = model.geom("block_geom").size[2]
    support_top = floor[2] + support.size[2]
    # Leave room for the open fingers above the rim during release.
    geoms = range(int(destination.geomadr[0]), int(destination.geomadr[0] + destination.geomnum[0]))
    rim_top = max(data.geom(geom).xpos[2] + model.geom(geom).size[2] for geom in geoms)
    release_height = max(support_top + 0.016, rim_top + 0.008)
    release = np.array([*floor[:2], release_height + underside])
    clearance = max(source[2], release[2]) + 0.14
    above_source = np.array([*source[:2], clearance])
    above_target = np.array([*release[:2], clearance])
    waypoints = (above_source, source, source, above_source, above_target, release, release, above_target, above_target)
    durations = (1.5, 1.0, 0.6, 0.9, 1.4, 1.0, 0.6, 0.9, 0.7)
    gripper = (OPEN, OPEN, GRASP, GRASP, GRASP, GRASP, OPEN, OPEN, OPEN)
    return plan_waypoints(model, data, waypoints, durations, gripper)


def plan_waypoints(model, data, waypoints, durations, gripper, cartesian_phases=()):
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    previous = data.qpos[ARM].copy()
    controls, phases = [], []
    for index, (waypoint, duration, grip) in enumerate(zip(waypoints, durations, gripper, strict=True)):
        fraction = np.linspace(0, 1, round(duration / model.opt.timestep))
        blend = fraction**2 * (3 - 2 * fraction)
        if index in cartesian_phases:
            # Follow the slide axis between contact poses, including between waypoints.
            samples = np.linspace(0, 1, 24)
            start = np.asarray(waypoints[index - 1])
            joint_path = [previous]
            for progress in samples[1:]:
                joint_path.append(solve_ik(model, scratch, start + progress * (waypoint - start), joint_path[-1]))
            arm = np.column_stack([np.interp(blend, samples, joint) for joint in np.asarray(joint_path).T])
        else:
            target = solve_ik(model, scratch, waypoint, previous)
            arm = previous + blend[:, None] * (target - previous)
        controls.extend(np.column_stack((arm, np.full(fraction.size, grip))))
        phases.extend([index] * fraction.size)
        previous = arm[-1]
    return np.asarray(controls), np.asarray(phases)


def simulate(model, data, controls, contact_target="block_geom", forbidden_scene_pairs=()):
    target = model.geom(contact_target).id
    finger_bodies = [model.body(name).id for name in ("left_finger", "right_finger")]
    robot_bodies = set(range(model.body("link0").id, finger_bodies[-1] + 1))
    positions, velocities, contacts, forbidden = [], [], [], set()
    for control in controls:
        data.ctrl[:] = control
        mujoco.mj_step(model, data)
        # Refresh poses and contacts at the recorded post-step state.
        mujoco.mj_forward(model, data)
        touch = [False, False]
        for contact in data.contact:
            first, second = (int(geom) for geom in contact.geom)
            if (min(first, second), max(first, second)) in forbidden_scene_pairs:
                forbidden.add(tuple(sorted((model.geom(first).name, model.geom(second).name))))
            first_body, second_body = int(model.geom_bodyid[first]), int(model.geom_bodyid[second])
            if (first_body in robot_bodies) == (second_body in robot_bodies):
                continue
            robot_body, other_geom = (first_body, second) if first_body in robot_bodies else (second_body, first)
            if other_geom == target and robot_body in finger_bodies:
                touch[finger_bodies.index(robot_body)] = True
            else:
                forbidden.add((model.body(robot_body).name, model.geom(other_geom).name))
        positions.append(data.qpos.copy())
        velocities.append(data.qvel.copy())
        contacts.append(touch)
    return np.asarray(positions), np.asarray(velocities), np.asarray(contacts), sorted(forbidden)


def verify(model, data, phases, positions, contacts, forbidden):
    report = verify_placement(model, data, phases, positions, contacts, forbidden, "tray", model.qpos0)
    checks = report["checks"]
    checks["block_inside_tray"] = checks.pop("block_inside_destination")
    checks["block_supported_by_tray"] = checks.pop("block_supported_by_destination")
    released = checks.pop("block_released")
    checks["block_settled_and_released"] = checks.pop("block_settled") and released
    checks["no_forbidden_robot_scene_contacts"] = checks.pop("no_forbidden_contacts")
    return report


def verify_placement(model, data, phases, positions, contacts, forbidden, destination, start_qpos):
    block_address = model.jnt_qposadr[model.joint("block_motion").id]
    transport = phases == PHASES.index("transfer")
    lift_height = float(positions[transport, block_address + 2].min() - start_qpos[block_address + 2])
    held_fraction = float(contacts[transport].all(axis=1).mean())
    checks = {
        "lifted_at_least_8cm": lift_height >= 0.08,
        "bilateral_contact_during_transfer": held_fraction >= 0.95,
        **placement_outcome(model, data, destination),
        "block_released": not contacts[-1].any(),
        "no_forbidden_contacts": not forbidden,
    }
    return {"passed": all(checks.values()), "checks": checks, "lift_m": lift_height,
            "bilateral_contact_fraction": held_fraction, "forbidden_contacts": forbidden,
            "final_block_xyz_m": data.geom("block_geom").xpos.tolist()}


def placement_outcome(model, data, destination):
    block_dof = model.jnt_dofadr[model.joint("block_motion").id]
    geom = data.geom("block_geom")
    block_size = model.geom("block_geom").size
    corners = (CORNERS * block_size) @ geom.xmat.reshape(3, 3).T
    floor = model.geom(destination + "_floor")
    relative = (geom.xpos + corners - data.geom(floor.id).xpos) @ data.geom(floor.id).xmat.reshape(3, 3)
    support_pair = {floor.id, model.geom("block_geom").id}
    supported = any(set(contact.geom) == support_pair for contact in data.contact)
    return {
        "block_inside_destination": bool(np.all(np.abs(relative[:, :2]) <= floor.size[:2] - 0.006)),
        "block_supported_by_destination": supported and abs(float(relative[:, 2].min() - floor.size[2])) <= 0.002,
        "block_settled": bool(
            np.linalg.norm(data.qvel[block_dof:block_dof + 3]) <= 0.005
            and np.linalg.norm(data.qvel[block_dof + 3:block_dof + 6]) <= 0.05
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", type=Path, default=ROOT / "examples/place.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/place.npz")
    parser.add_argument("--replay", type=Path, help="Replay a previously exported rollout")
    args = parser.parse_args()

    model = load_workcell()
    data = mujoco.MjData(model)
    if args.replay:
        with np.load(args.replay) as episode:
            metadata = json.loads(episode["metadata"].item())
            if metadata["mujoco_version"] != mujoco.__version__:
                raise SystemExit("Replay requires the MuJoCo version used to record the episode.")
            if metadata["workcell_sha256"] != workcell_digest():
                raise SystemExit("Replay requires the workcell and robot model used to record the episode.")
            mujoco.mj_setState(model, data, episode["initial_state"], STATE)
            positions, velocities, contacts, forbidden = simulate(model, data, episode["controls"])
            np.testing.assert_allclose(positions, episode["positions"], rtol=0, atol=1e-9)
            np.testing.assert_allclose(velocities, episode["velocities"], rtol=0, atol=1e-9)
            np.testing.assert_array_equal(contacts, episode["contacts"])
            report = verify(model, data, episode["phases"], positions, contacts, forbidden)
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1

    skill = json.loads(args.skill.read_text())
    if skill.get("skill") != "pick_and_place" or skill.get("roles") != {"object": "block", "destination": "tray"}:
        raise SystemExit("This workcell supports pick_and_place with block and tray bindings.")
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    controls, phases = plan_placement(model, data, skill["roles"])
    initial_state = np.empty(mujoco.mj_stateSize(model, STATE))
    mujoco.mj_getState(model, data, initial_state, STATE)
    positions, velocities, contacts, forbidden = simulate(model, data, controls)
    report = verify(model, data, phases, positions, contacts, forbidden)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        return 1

    metadata = {"skill": skill, "mujoco_version": mujoco.__version__, "workcell_sha256": workcell_digest(),
                "timestep_s": model.opt.timestep,
                "phase_names": PHASES, "verification": report}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output:
        np.savez_compressed(output, initial_state=initial_state, controls=controls, phases=phases,
                            positions=positions, velocities=velocities, contacts=contacts,
                            metadata=json.dumps(metadata))
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
