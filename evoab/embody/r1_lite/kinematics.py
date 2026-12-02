"""Fixed-base serial arm kinematics for R1 Lite pose-path checks."""

from __future__ import annotations

from collections.abc import Collection, Mapping
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from evoab.envs.protocol.contracts import FiniteFloat, Pose, PosePathFailure, RequestRejected
from evoab.tools.gripper.pose import quaternion_multiply, rpy_to_quaternion

from .collision import SelfCollisionModel, load_self_collision_model
from .interface import ARMS, arm_joints, same_pose


class IKGuards(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_joint_delta_rad: float = Field(default=0.35, gt=0, allow_inf_nan=False)
    min_jacobian_ratio: float = Field(default=0.01, gt=0, lt=1, allow_inf_nan=False)
    controller_joint_limits_rad: dict[str, tuple[FiniteFloat, FiniteFloat]] = Field(default_factory=dict)
    collision_step_rad: float = Field(default=0.05, ge=0.005, le=0.5, allow_inf_nan=False)
    collision_margin_m: float = Field(default=0.0, ge=0.0, le=0.05, allow_inf_nan=False)

    @field_validator("controller_joint_limits_rad")
    @classmethod
    def ordered_limits(cls, limits: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
        for name, (lower, upper) in limits.items():
            if lower >= upper:
                raise ValueError(f"Invalid controller joint limits for {name}")
        return limits


class KinematicsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    urdf: Path
    srdf: Path | None = None
    base_link: str = Field(min_length=1)
    tip_links: dict[Literal["left", "right"], str]
    guards: IKGuards = Field(default_factory=IKGuards)

    @model_validator(mode="after")
    def check_links(self) -> KinematicsConfig:
        if set(self.tip_links) != set(ARMS) or len({self.base_link, *self.tip_links.values()}) != 3:
            raise ValueError("Configure a distinct SDK tip link for each arm and a common base link")
        return self


def resolve_kinematics_path(path: Path, config_path: Path) -> Path:
    """Resolve a URDF/SRDF path with ~ expansion and relative paths anchored to the hardware TOML."""
    expanded = path.expanduser()
    return expanded if expanded.is_absolute() else (config_path.parent / expanded)


@dataclass(frozen=True)
class FingerJoints:
    qpos: np.ndarray
    closed: np.ndarray
    open: np.ndarray

    def positions(self, opening: float) -> np.ndarray:
        clamped = min(1.0, max(0.0, float(opening)))
        return self.closed + clamped * (self.open - self.closed)


def _rotation_matrix(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
        [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
    ])


@dataclass(frozen=True)
class KinematicArm:
    qpos: np.ndarray
    limits: np.ndarray
    # Successive base-to-joint and joint-to-tip offsets, all in the zero-pose base frame.
    offsets: np.ndarray
    axes: np.ndarray
    tip_quaternion: np.ndarray

    @classmethod
    def from_reference(
        cls, qpos: ArrayLike, limits: ArrayLike, anchors: ArrayLike, axes: ArrayLike,
        tip_position: ArrayLike, tip_quaternion: ArrayLike,
    ) -> KinematicArm:
        points = np.vstack((np.zeros(3), anchors, tip_position))
        return cls(np.asarray(qpos, dtype=int), np.asarray(limits, dtype=float), np.diff(points, axis=0),
                   np.asarray(axes, dtype=float), np.asarray(tip_quaternion, dtype=float))

    def forward(self, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        position = np.zeros(3)
        orientation = np.array([1., 0., 0., 0.])
        axes = np.empty_like(self.axes)
        anchors = np.empty_like(self.axes)
        for i, (axis, angle) in enumerate(zip(self.axes, joints, strict=True)):
            rotation = _rotation_matrix(orientation)
            position += rotation @ self.offsets[i]
            anchors[i] = position
            axes[i] = rotation @ axis
            half = angle / 2
            orientation = quaternion_multiply(orientation, np.r_[math.cos(half), math.sin(half) * axis])
        position += _rotation_matrix(orientation) @ self.offsets[-1]
        return position, quaternion_multiply(orientation, self.tip_quaternion), anchors, axes


class PosePathIK:
    def __init__(
        self,
        reference: np.ndarray,
        arms: dict[str, KinematicArm],
        guards: IKGuards | None = None,
        *,
        collision: SelfCollisionModel | None = None,
        finger_joints: Mapping[str, FingerJoints] | None = None,
    ):
        self.reference = reference.copy()
        self.arms = arms
        self.guards = guards or IKGuards()
        self.collision = collision
        self.finger_joints = dict(finger_joints or {})
        self.limits = {side: arm.limits.copy() for side, arm in arms.items()}
        self.controller_limits = {side: np.tile([-np.inf, np.inf], (len(arm.qpos), 1))
                                  for side, arm in arms.items()}
        joint_indices = {name: (side, i) for side in arms for i, name in enumerate(arm_joints(side))}
        for name, (lower, upper) in self.guards.controller_joint_limits_rad.items():
            if name not in joint_indices:
                raise ValueError(f"Unknown R1 Lite controller joint {name}")
            side, i = joint_indices[name]
            lo, hi = self.limits[side][i]
            if max(lo, lower) >= min(hi, upper):
                raise ValueError(f"Controller and URDF joint limits do not overlap for {name}")
            self.controller_limits[side][i] = (lower, upper)
            self.limits[side][i] = (max(lo, lower), min(hi, upper))

    def seed_from_joints(
        self,
        joints: dict[str, list[float]],
        *,
        grippers: Mapping[str, float] | None = None,
    ) -> np.ndarray:
        seed = self.reference.copy()
        for side, arm in self.arms.items():
            seed[arm.qpos] = joints[side]
            if grippers is not None and side in grippers and side in self.finger_joints:
                fingers = self.finger_joints[side]
                seed[fingers.qpos] = fingers.positions(grippers[side])
        return seed

    def poses(self, seed: np.ndarray) -> dict[str, Pose]:
        poses = {}
        for side, arm in self.arms.items():
            position, orientation, _, _ = arm.forward(seed[arm.qpos])
            poses[side] = Pose(position=position, quaternion=orientation)
        return poses

    def _joint_jump(
        self, side: str, index: int, measured: np.ndarray, candidate: np.ndarray,
    ) -> PosePathFailure | None:
        delta = np.abs(candidate - measured)
        exceeded = delta > self.guards.max_joint_delta_rad
        if not np.any(exceeded):
            return None
        return PosePathFailure(
            arm=side, waypoint_index=index, reason="joint_jump_rejected", max_joint_delta_rad=float(delta.max()),
            joint_delta_limit_rad=self.guards.max_joint_delta_rad, exceeded_joint_indices=np.flatnonzero(exceeded).tolist(),
        )

    def solve(
        self, side: str, pose: Pose | None, *, seed: np.ndarray, waypoint_index: int = 0,
    ) -> np.ndarray | PosePathFailure:
        """Validate one arm transition from measured joints or the last accepted waypoint."""
        arm = self.arms[side]
        measured = seed[arm.qpos]
        lower, upper = self.limits[side].T
        controller_lower, controller_upper = self.controller_limits[side].T
        blocked = (measured < controller_lower) | (measured > controller_upper)
        if np.any(blocked):
            return PosePathFailure(arm=side, waypoint_index=waypoint_index, reason="joint_limits",
                                   exceeded_joint_indices=np.flatnonzero(blocked).tolist())
        joints = np.clip(measured, lower, upper)
        if pose is None:
            jump = self._joint_jump(side, waypoint_index, measured, joints)
            return joints if jump is None else jump
        controller_at_lower = controller_lower >= arm.limits[:, 0]
        controller_at_upper = controller_upper <= arm.limits[:, 1]
        start_sign = 0.0
        for iteration in range(100):
            position, orientation, anchors, axes = arm.forward(joints)
            translation = pose.position - position
            delta = quaternion_multiply(pose.quaternion, orientation * [1, -1, -1, -1])
            if delta[0] < 0:
                delta = -delta
            sine = np.linalg.norm(delta[1:])
            angle = 2 * math.atan2(sine, delta[0])
            position_error = np.linalg.norm(translation)
            reached = position_error < 0.001 and angle < 0.01
            jac = np.vstack((np.cross(axes, position - anchors).T, 0.2 * axes.T))
            if reached:
                jump = self._joint_jump(side, waypoint_index, measured, joints)
                if jump is not None:
                    return jump
            if iteration == 0 or reached:
                singular_values = np.linalg.svd(jac, compute_uv=False)
                ratio = float(singular_values[-1] / singular_values[0])
                sign = np.linalg.slogdet(jac)[0]
                if iteration == 0:
                    start_sign = sign
                elif sign != start_sign:
                    # A continuous joint segment joining opposite determinant signs crosses a singularity.
                    ratio = 0.0
                if ratio < self.guards.min_jacobian_ratio:
                    return PosePathFailure(arm=side, waypoint_index=waypoint_index, reason="singular_configuration",
                                           jacobian_ratio=ratio, min_jacobian_ratio=self.guards.min_jacobian_ratio)
            if reached:
                return joints
            rotation = delta[1:] * (angle / sine if sine else 2.0)
            error = np.r_[translation, 0.2 * rotation]
            step = jac.T @ np.linalg.solve(jac @ jac.T + 0.0001 * np.eye(6), error)
            proposed = joints + np.clip(step, -0.15, 0.15)
            blocked = ((proposed < lower) & controller_at_lower) | ((proposed > upper) & controller_at_upper)
            joints = np.clip(proposed, lower, upper)
        if np.any(blocked):
            return PosePathFailure(arm=side, waypoint_index=waypoint_index, reason="joint_limits",
                                   exceeded_joint_indices=np.flatnonzero(blocked).tolist())
        return PosePathFailure(arm=side, waypoint_index=waypoint_index, reason="ik_no_solution")

    def check_segment(
        self,
        start_seed: np.ndarray,
        end_seed: np.ndarray,
        *,
        waypoint_index: int = 0,
        moving_arms: Collection[str],
    ) -> PosePathFailure | None:
        """Check interpolated joint motion along one segment for URDF self-collision."""
        if not moving_arms:
            return None
        if self.collision is None:
            raise RequestRejected("Self-collision geometry is missing; cannot verify arm path safety")
        hit = self.collision.first_collision(
            start_seed,
            end_seed,
            moving_arms=moving_arms,
            step_rad=self.guards.collision_step_rad,
            margin_m=self.guards.collision_margin_m,
        )
        if hit is None:
            return None
        fraction, links, arm = hit
        return PosePathFailure(
            arm=arm,
            waypoint_index=waypoint_index,
            reason="self_collision",
            colliding_links=links,
            segment_fraction=fraction,
        )

    def solve_waypoint(
        self,
        waypoint: dict[str, Pose],
        seed: np.ndarray,
        previous: dict[str, Pose],
        *,
        waypoint_index: int = 0,
        target_grippers: Mapping[str, float] | None = None,
    ) -> np.ndarray | PosePathFailure:
        if waypoint.keys() != self.arms.keys():
            raise RequestRejected("Each pose waypoint must include both arms")
        next_seed = seed.copy()
        moving_arms: list[str] = []
        for side, arm in self.arms.items():
            target = None if same_pose(waypoint[side], previous[side]) else waypoint[side]
            joints = self.solve(side, target, seed=seed, waypoint_index=waypoint_index)
            if isinstance(joints, PosePathFailure):
                return joints
            next_seed[arm.qpos] = joints
            finger_moved = False
            if target_grippers is not None and side in target_grippers and side in self.finger_joints:
                fingers = self.finger_joints[side]
                next_fingers = fingers.positions(target_grippers[side])
                finger_moved = bool(np.any(np.abs(next_fingers - seed[fingers.qpos]) > 1e-9))
                next_seed[fingers.qpos] = next_fingers
            arm_moved = bool(np.any(np.abs(joints - seed[arm.qpos]) > 1e-9))
            if target is not None or arm_moved or finger_moved:
                moving_arms.append(side)
        collision_failure = self.check_segment(seed, next_seed, waypoint_index=waypoint_index, moving_arms=moving_arms)
        if collision_failure is not None:
            return collision_failure
        return next_seed

    def check_path(self, waypoints: list[dict[str, Pose]], seed: np.ndarray,
                   start_poses: dict[str, Pose]) -> PosePathFailure | None:
        previous = start_poses
        for index, waypoint in enumerate(waypoints):
            solved = self.solve_waypoint(waypoint, seed, previous, waypoint_index=index)
            if isinstance(solved, PosePathFailure):
                return solved
            seed = solved
            previous = waypoint
        return None


def _vector(element: ET.Element | None, attribute: str, default: str) -> np.ndarray:
    raw = default if element is None else element.get(attribute, default)
    values = np.array([float(item) for item in raw.split()])
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError(f"Expected three finite URDF values for {attribute}, got {raw!r}")
    return values


def load_hardware_kinematics(
    urdf: Path,
    base_link: str,
    tip_links: dict[str, str],
    joint_names: dict[str, list[str]],
    guards: IKGuards | None = None,
    *,
    srdf: Path | None = None,
) -> PosePathIK:
    """Read the rigid mounts, revolute axes and SDK tip frames from an expanded URDF."""
    robot = ET.parse(urdf).getroot()
    links = {link.attrib["name"] for link in robot.findall("link")}
    if base_link not in links or not set(tip_links.values()) <= links:
        raise ValueError("The kinematics URDF must define the configured base and tip links")
    by_child = {joint.find("child").attrib["link"]: joint for joint in robot.findall("joint")}
    arms = {}
    offset = 0
    for side, tip_link in tip_links.items():
        chain = {}
        child = tip_link
        while child != base_link:
            if child in chain or child not in by_child or child not in links:
                raise ValueError(f"The {side} tip must descend from the configured base in the kinematics URDF")
            joint = by_child[child]
            chain[child] = joint
            child = joint.find("parent").attrib["link"]
        active = [joint for joint in reversed(chain.values()) if joint.attrib["type"] != "fixed"]
        if ([joint.attrib["name"] for joint in active] != joint_names[side]
                or any(joint.attrib["type"] != "revolute" or joint.find("mimic") is not None for joint in active)):
            raise ValueError(f"The {side} tip chain must contain the six SDK arm joints in order, with fixed mounts")

        position = np.zeros(3)
        orientation = np.array([1., 0., 0., 0.])
        anchors, axes, limits = [], [], []
        for joint in reversed(chain.values()):
            origin = joint.find("origin")
            position = position + _rotation_matrix(orientation) @ _vector(origin, "xyz", "0 0 0")
            orientation = quaternion_multiply(orientation, rpy_to_quaternion(_vector(origin, "rpy", "0 0 0")))
            if joint.attrib["type"] == "fixed":
                continue
            axis = _vector(joint.find("axis"), "xyz", "1 0 0")
            length = np.linalg.norm(axis)
            if length == 0:
                raise ValueError(f"The {side} joint {joint.attrib['name']} has a zero axis")
            limit = joint.find("limit")
            if limit is None or not {"lower", "upper"} <= limit.attrib.keys():
                raise ValueError(f"The {side} SDK arm joints require finite position limits in the kinematics URDF")
            lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
            if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
                raise ValueError(f"The {side} SDK arm joints require finite position limits in the kinematics URDF")
            anchors.append(position)
            axes.append(_rotation_matrix(orientation) @ (axis / length))
            limits.append((lower, upper))
        qpos = np.arange(offset, offset + len(active))
        arms[side] = KinematicArm.from_reference(qpos, limits, anchors, axes, position, orientation)
        offset += len(active)

    # Bind any prismatic gripper finger joints descending from each arm's tip link for collision checking.
    children_by_parent: dict[str, list[ET.Element]] = {}
    for joint in robot.findall("joint"):
        parent_el = joint.find("parent")
        if parent_el is not None:
            children_by_parent.setdefault(parent_el.attrib["link"], []).append(joint)
    extra_joint_qpos: dict[str, int] = {}
    finger_joints: dict[str, FingerJoints] = {}
    for side, tip_link in tip_links.items():
        q_indices: list[int] = []
        closed_vals: list[float] = []
        open_vals: list[float] = []
        queue = [tip_link]
        seen = {tip_link}
        while queue:
            parent_link = queue.pop(0)
            for joint in children_by_parent.get(parent_link, ()):
                child_el = joint.find("child")
                if child_el is None:
                    continue
                child_link = child_el.attrib["link"]
                if child_link in seen:
                    continue
                seen.add(child_link)
                queue.append(child_link)
                if joint.attrib.get("type") != "prismatic":
                    continue
                limit = joint.find("limit")
                if limit is None or not {"lower", "upper"} <= limit.attrib.keys():
                    raise ValueError(f"Prismatic finger joint {joint.attrib['name']} requires finite limits in {urdf}")
                lo, hi = float(limit.attrib["lower"]), float(limit.attrib["upper"])
                if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                    raise ValueError(f"Prismatic finger joint {joint.attrib['name']} requires finite limits in {urdf}")
                extra_joint_qpos[joint.attrib["name"]] = offset
                q_indices.append(offset)
                if lo <= 0.0 <= hi:
                    closed_vals.append(0.0)
                    open_vals.append(hi if abs(hi) >= abs(lo) else lo)
                else:
                    closed_vals.append(lo)
                    open_vals.append(hi)
                offset += 1
        if q_indices:
            finger_joints[side] = FingerJoints(
                qpos=np.asarray(q_indices, dtype=int),
                closed=np.asarray(closed_vals, dtype=float),
                open=np.asarray(open_vals, dtype=float),
            )

    collision = load_self_collision_model(
        urdf,
        {side: arm.qpos for side, arm in arms.items()},
        joint_names,
        srdf=srdf,
        extra_joint_qpos=extra_joint_qpos,
        required_links=tip_links.values(),
    )
    return PosePathIK(np.zeros(offset), arms, guards, collision=collision, finger_joints=finger_joints)
