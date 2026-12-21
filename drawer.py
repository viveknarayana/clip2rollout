"""Motion generation for the Panda's grasp-and-slide skill."""

import numpy as np

from rollout import DOWN, GRASP, OPEN, plan_waypoints

SLIDE_PHASES = ("approach", "descend", "grasp", "slide", "hold", "release", "retreat", "settle")
DRAWER_TOLERANCE_M = 0.007
SLIDE_TRACKING_ALLOWANCE_M = 0.005


def drawer_travel(data):
    return float(data.joint("drawer_slide").qpos[0])


def drawer_target(model, opening_fraction):
    closed, opened = model.joint("drawer_slide").range
    return float(closed + opening_fraction * (opened - closed))


def plan_drawer(model, data, opening_fraction):
    """Generate a grasp, slide along the measured joint axis, release, and retreat."""
    start = data.geom("drawer_handle").xpos.copy()
    direction = data.joint("drawer_slide").xaxis
    # Grip the exposed side of the handle, clear of the mounting bracket.
    start += 0.006 * direction
    travel = drawer_travel(data)
    target = drawer_target(model, opening_fraction)
    limits = model.joint("drawer_slide").range
    # The grasp lags the commanded tool position under rail friction.
    command = np.clip(target + np.sign(target - travel) * SLIDE_TRACKING_ALLOWANCE_M, *limits)
    end = start + direction * (command - travel)
    clearance = np.array([0, 0, 0.15])
    waypoints = (start + clearance, start, start, end, end, end, end + clearance, end + clearance)
    durations = (1.7, 1.25, 0.6, 2.2, 0.4, 0.6, 1.2, 0.7)
    gripper = (OPEN, OPEN, GRASP, GRASP, GRASP, OPEN, OPEN, OPEN)
    cartesian = tuple(SLIDE_PHASES.index(phase) for phase in ("descend", "slide", "retreat"))
    orientation = data.body("drawer").xmat.reshape(3, 3) @ DOWN
    return plan_waypoints(model, data, waypoints, durations, gripper, cartesian, orientation)


def verify_drawer(model, data, opening_fraction, phases, contacts, forbidden):
    slide = phases == SLIDE_PHASES.index("slide")
    grip_fraction = float(contacts[slide].all(axis=1).mean())
    travel = drawer_travel(data)
    target = drawer_target(model, opening_fraction)
    checks = {
        "drawer_at_target": abs(travel - target) <= DRAWER_TOLERANCE_M,
        "bilateral_handle_contact_during_slide": grip_fraction >= 0.9,
        "drawer_stopped_and_handle_released": abs(float(data.joint("drawer_slide").qvel[0])) <= 0.005
        and not contacts[-1].any(),
        "no_forbidden_contacts": not forbidden,
    }
    return {"passed": all(checks.values()), "checks": checks, "travel_m": travel,
            "target_m": target, "bilateral_contact_fraction": grip_fraction, "forbidden_contacts": forbidden}
