"""Waypoint interpolation for gripper tools, building on protocol pose math."""

from __future__ import annotations

import math

import numpy as np

from evoab.envs.protocol.pose import (
    quaternion,
    quaternion_distance,
    quaternion_multiply,
    quaternion_to_rpy,
    rotation_matrix,
    rpy_to_quaternion,
    scalar,
    vector,
)


def orientation_waypoint(current, target, max_angle: float = 0.6) -> np.ndarray:
    start, goal = quaternion(current), quaternion(target)
    dot = float(np.dot(start, goal))
    if dot < 0:
        goal, dot = -goal, -dot
    half_angle = math.acos(float(np.clip(dot, 0, 1)))
    if half_angle < 1e-12:
        return goal
    fraction = min(1.0, max_angle / (2 * half_angle))
    return quaternion(
        (math.sin((1 - fraction) * half_angle) * start
         + math.sin(fraction * half_angle) * goal) / math.sin(half_angle)
    )


def pose_waypoint(
    current, target_xyz, target_quat, *, max_step_m: float,
    rotation_radius_m: float,
    max_rotation_rad: float = 0.6,
) -> np.ndarray:
    """Bound site translation plus rotational displacement within a declared radius."""
    radius = scalar(rotation_radius_m, "rotation_radius_m", 0, math.inf)
    angle_limit = max_rotation_rad
    if radius > 1e-12:
        angle_limit = min(angle_limit, 2 * math.asin(min(1.0, max_step_m / (4 * radius))))
    next_quat = orientation_waypoint(current[3:], target_quat, angle_limit)
    # Rotation uses at most half the displacement budget, leaving room for translation.
    rotation_motion = 2 * radius * math.sin(quaternion_distance(next_quat, current[3:]) / 2)
    translation_budget = max(0.0, max_step_m - rotation_motion)
    origin = np.asarray(current[:3], dtype=float)
    delta = np.asarray(target_xyz, dtype=float) - origin
    fraction = min(1.0, translation_budget / max(float(np.linalg.norm(delta)), 1e-12))
    next_xyz = origin + fraction * delta
    return np.concatenate((next_xyz, next_quat))


__all__ = [
    "orientation_waypoint",
    "pose_waypoint",
    "quaternion",
    "quaternion_distance",
    "quaternion_multiply",
    "quaternion_to_rpy",
    "rotation_matrix",
    "rpy_to_quaternion",
    "scalar",
    "vector",
]
