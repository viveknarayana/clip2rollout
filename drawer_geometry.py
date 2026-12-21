"""Recover the planar geometry of a sliding drawer from calibrated video landmarks."""

from dataclasses import dataclass
import math

import numpy as np


def planar_rotation(yaw):
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return np.array([[cosine, -sine], [sine, cosine]])


def yaw_quaternion(yaw):
    return [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]


@dataclass(frozen=True)
class DrawerGeometry:
    clip_id: str
    closed_handle_xy_m: tuple[float, float]
    opening_axis_xy: tuple[float, float]
    travel_m: float
    fit_error_m: float

    def place_in(self, spec):
        """Position the collision template and its cabinet in the calibrated workcell."""
        drawer = spec.body("drawer")
        handle = spec.body("handle")
        previous_yaw = 2 * math.atan2(drawer.quat[3], drawer.quat[0])
        template_handle = drawer.pos[:2] + planar_rotation(previous_yaw) @ handle.pos[:2]
        axis_x, axis_y = self.opening_axis_xy
        yaw = math.atan2(-axis_y, -axis_x)
        rotation = planar_rotation(yaw - previous_yaw)
        quaternion = yaw_quaternion(yaw)
        for element in (drawer, spec.geom("cabinet_top"), spec.geom("cabinet_back"), spec.geom("drawer_obstruction")):
            xy = self.closed_handle_xy_m + rotation @ (element.pos[:2] - template_handle)
            element.pos = [*xy, element.pos[2]]
            element.quat = quaternion


def _points(values, field):
    try:
        points = np.asarray(values, dtype=float)
        valid = points.ndim == 2 and points.shape[1] == 2 and np.isfinite(points).all()
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError(f"{field} must contain finite [x, y] pairs.")
    return points


def _plane_mapping(image, world):
    if len(image) != len(world) or len(image) < 4:
        raise ValueError("Calibration needs at least four matching image and workcell points.")
    center = image.mean(axis=0)
    scale = np.linalg.norm(image - center, axis=1).mean()
    if scale == 0 or np.linalg.matrix_rank(world - world.mean(axis=0)) < 2:
        raise ValueError("Calibration points must span a plane.")
    u, v = ((image - center) / scale).T
    x, y = world.T
    ones = np.ones(len(image))
    zeros = np.zeros(len(image))
    equations = np.stack((
        np.column_stack((u, v, ones, zeros, zeros, zeros, -x * u, -x * v)),
        np.column_stack((zeros, zeros, zeros, u, v, ones, -y * u, -y * v)),
    ), axis=1).reshape(-1, 8)
    coefficients, _, rank, _ = np.linalg.lstsq(equations, world.ravel(), rcond=None)
    if rank != 8:
        raise ValueError("Calibration points must span a plane without degenerate correspondences.")
    matrix = np.append(coefficients, 1.0).reshape(3, 3)

    def project(pixels):
        normalized = (pixels - center) / scale
        mapped = np.column_stack((normalized, np.ones(len(pixels)))) @ matrix.T
        if np.any(np.abs(mapped[:, 2]) < 1e-8):
            raise ValueError("A landmark is outside the usable calibration plane.")
        return mapped[:, :2] / mapped[:, 2, None]

    if np.linalg.norm(project(image) - world, axis=1).max() > 0.006:
        raise ValueError("Calibration landmarks disagree by more than 6 mm.")
    return project


def fit_drawer_geometry(observations):
    """Project handle pixels onto the horizontal handle-height plane and fit the slide."""
    if not isinstance(observations, dict):
        raise ValueError("Drawer observations must be a JSON object.")
    clip_id = observations.get("clip_id")
    calibration = observations.get("calibration")
    track = observations.get("handle_track")
    if not isinstance(clip_id, str) or not clip_id.strip() or not isinstance(calibration, dict):
        raise ValueError("Drawer geometry needs a source clip ID and planar calibration.")
    if not isinstance(track, list) or len(track) < 3 or not all(isinstance(sample, dict) for sample in track):
        raise ValueError("Provide at least three handle samples from closed through open.")
    times = [sample.get("time_s") for sample in track]
    if not all(type(t) in (float, int) and math.isfinite(t) and t >= 0 for t in times) or any(
        current <= previous for previous, current in zip(times, times[1:])
    ):
        raise ValueError("Handle sample times must be finite and strictly increasing.")
    image = _points(calibration.get("image_xy_px"), "calibration.image_xy_px")
    world = _points(calibration.get("workcell_xy_m"), "calibration.workcell_xy_m")
    pixels = _points([sample.get("xy_px") for sample in track], "handle_track")
    coordinates = _plane_mapping(image, world)(pixels)

    # Keep the closed observation as the joint origin and fit the opening direction.
    offsets = coordinates - coordinates[0]
    _, _, axes = np.linalg.svd(offsets, full_matrices=False)
    axis = axes[0]
    if axis @ offsets[-1] < 0:
        axis = -axis
    distances = offsets @ axis
    travel = float(distances[-1])
    error = float(np.linalg.norm(offsets - distances[:, None] * axis, axis=1).max())
    if travel < 0.01 or error > 0.008 or np.any(np.diff(distances) < -0.008):
        raise ValueError("Handle landmarks must show a straight opening of at least 10 mm without reversal.")
    return DrawerGeometry(clip_id, tuple(coordinates[0].tolist()), tuple(axis.tolist()), travel, error)
