"""OpenArm FK, IK, and pose-path validation shared across simulation and hardware."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cached_property
import math
from pathlib import Path

from evoab.embody.convex_hull import CheckConvexHullCollision
from evoab.embody.openarm.self_collision import (
    OPENARM_SIDES,
    make_openarm_collision,
    openarm_collision_arm,
    openarm_joint_state,
    validate_openarm_held_joints,
)
from evoab.envs.protocol.contracts import Pose, PosePathFailure


def pose_matches(actual: Pose, target: Pose, position_tolerance: float, orientation_tolerance: float) -> bool:
    dot = abs(sum(a * b for a, b in zip(actual.quaternion, target.quaternion)))
    return (
        math.dist(actual.position, target.position) <= position_tolerance
        and 2 * math.acos(min(1.0, dot)) <= orientation_tolerance
    )


def _fk_side(side: str, joints: list[float]) -> Pose:
    from robot_runtime.openarm_ik import fk

    if len(joints) != 7 or not all(map(math.isfinite, joints)):
        raise ValueError(f"OpenArm {side} FK requires seven finite arm joints")
    raw = fk(side, joints)
    if len(raw) != 7 or not all(map(math.isfinite, raw)):
        raise ValueError(f"OpenArm {side} FK returned a non-finite pose")
    return Pose(position=tuple(raw[:3]), quaternion=tuple(raw[3:]))


def _solve_side(side: str, joints: list[float], target: Pose) -> list[float]:
    from robot_runtime.openarm_ik import step

    if len(joints) != 7 or not all(map(math.isfinite, joints)):
        raise ValueError(f"OpenArm {side} IK requires seven finite arm joints")
    solution = list(step(side, joints, (*target.position, *target.quaternion)))
    if len(solution) != 7 or not all(map(math.isfinite, solution)):
        raise ValueError(f"OpenArm {side} IK failed to produce seven finite joints")
    return solution


def _check_bimanual_path(
    sides: tuple[str, ...],
    joints: dict[str, list[float]],
    waypoints: list[dict[str, Pose]],
    collision: CheckConvexHullCollision,
    *,
    held_joints: Mapping[str, float],
) -> PosePathFailure | None:
    """Check successive IK solutions and 3D convex-hull self-collision in arm_origin."""
    from robot_runtime.openarm_ik import fk, step

    current: dict[str, list[float]] = {}
    for side in sides:
        q = list(joints[side])
        if len(q) != 7 or not all(map(math.isfinite, q)):
            raise ValueError(f"OpenArm {side} pose-path validation requires seven finite arm joints")
        current[side] = q

    for index, target_map in enumerate(waypoints):
        solved: dict[str, list[float]] = {}
        for side in sides:
            target = target_map[side]
            solution = list(step(side, current[side], (*target.position, *target.quaternion)))
            if len(solution) != 7 or not all(map(math.isfinite, solution)):
                return PosePathFailure(arm=side, waypoint_index=index, reason="ik_no_solution")
            actual = fk(side, solution)
            if len(actual) != 7 or not all(map(math.isfinite, actual)) or not pose_matches(
                Pose(position=actual[:3], quaternion=actual[3:]), target, 0.005, 0.05
            ):
                return PosePathFailure(arm=side, waypoint_index=index, reason="ik_no_solution")
            solved[side] = solution
        start_state = openarm_joint_state(current, held_joints=held_joints)
        end_state = openarm_joint_state(solved, held_joints=held_joints)
        contact = collision.check_segment(start_state, end_state)
        if contact is not None:
            moving = [
                side for side in sides
                if any(abs(a - b) > 1e-9 for a, b in zip(current[side], solved[side], strict=True))
            ]
            culprit = openarm_collision_arm(contact.links, moving or sides)
            if culprit not in sides:
                culprit = sides[0]
            return PosePathFailure(
                arm=culprit,
                waypoint_index=index,
                reason="self_collision",
                collision_links=contact.links,
                collision_clearance_m=contact.clearance_m,
                segment_fraction=contact.segment_fraction,
            )
        current = solved
    return None


class OpenArmKinematics:
    """Single-arm OpenArm kinematics model implementing the shared KinematicsModel protocol."""

    def __init__(
        self,
        side: str,
        *,
        bundle_path: Path | None = None,
        margin_m: float = 0.0,
    ) -> None:
        if side not in OPENARM_SIDES:
            raise ValueError("OpenArm side must be left or right")
        self.side = side
        self._bundle_path = bundle_path
        self._margin_m = margin_m

    @cached_property
    def _collision(self) -> CheckConvexHullCollision:
        return make_openarm_collision(bundle_path=self._bundle_path, margin_m=self._margin_m)

    def fk(self, joints: dict[str, list[float]]) -> dict[str, Pose]:
        if joints.keys() != {self.side}:
            raise ValueError(f"Expected joints for {self.side!r}")
        return {self.side: _fk_side(self.side, joints[self.side])}

    def solve_step(self, joints: dict[str, list[float]], targets: dict[str, Pose]) -> dict[str, list[float]]:
        if not set(targets) <= {self.side}:
            raise ValueError(f"Unknown OpenArm target arm; expected {self.side!r}")
        return {side: _solve_side(side, joints[side], target) for side, target in targets.items()}

    def check_joint_pose_path(
        self,
        joints: dict[str, list[float]],
        waypoints: list[dict[str, Pose]],
        *,
        held_joints: Mapping[str, float] | None = None,
    ) -> PosePathFailure | None:
        if self.side not in joints or not set(joints) <= set(OPENARM_SIDES):
            raise ValueError("Joint state must contain the configured OpenArm arm (and optionally the held arm)")
        if any(point.keys() != {self.side} for point in waypoints):
            raise ValueError("Each waypoint must contain the configured OpenArm arm")
        other_side = "right" if self.side == "left" else "left"
        merged_held = dict(held_joints) if isinstance(held_joints, Mapping) else {}
        if held_joints is not None and not isinstance(held_joints, Mapping):
            raise ValueError("OpenArm held_joints must be a mapping of measured joint positions")
        if other_side in joints:
            other = joints[other_side]
            if len(other) != 7 or not all(map(math.isfinite, other)):
                raise ValueError("Held OpenArm arm requires seven finite joints")
            merged_held.update(openarm_joint_state({other_side: other}))
        validated_held = validate_openarm_held_joints((self.side,), merged_held)
        return _check_bimanual_path(
            (self.side,),
            {self.side: joints[self.side]},
            waypoints,
            self._collision,
            held_joints=validated_held,
        )


class OpenArmDualKinematics:
    """Single- or dual-arm OpenArm kinematics model shared by real hardware and sim."""

    def __init__(
        self,
        sides: Sequence[str] = ("left", "right"),
        *,
        bundle_path: Path | None = None,
        margin_m: float = 0.0,
    ) -> None:
        ordered = tuple(sides)
        if not ordered or len(set(ordered)) != len(ordered) or not set(ordered) <= set(OPENARM_SIDES):
            raise ValueError("OpenArm sides must be a non-empty subset of ('left', 'right')")
        self.sides = ordered
        self._bundle_path = bundle_path
        self._margin_m = margin_m

    @cached_property
    def _collision(self) -> CheckConvexHullCollision:
        return make_openarm_collision(bundle_path=self._bundle_path, margin_m=self._margin_m)

    def fk(self, joints: dict[str, list[float]]) -> dict[str, Pose]:
        if set(joints) != set(self.sides):
            raise ValueError(f"Expected joints for {self.sides}")
        return {side: _fk_side(side, joints[side]) for side in self.sides}

    def solve_step(self, joints: dict[str, list[float]], targets: dict[str, Pose]) -> dict[str, list[float]]:
        if not set(targets) <= set(self.sides):
            raise ValueError(f"Target arms must be a subset of {self.sides}")
        return {side: _solve_side(side, joints[side], target) for side, target in targets.items()}

    def check_joint_pose_path(
        self,
        joints: dict[str, list[float]],
        waypoints: list[dict[str, Pose]],
        *,
        held_joints: Mapping[str, float] | None = None,
    ) -> PosePathFailure | None:
        expected = set(self.sides)
        if set(joints) != expected or any(set(point) != expected for point in waypoints):
            raise ValueError("Joint state and each waypoint must contain every configured OpenArm arm")
        validated_held = validate_openarm_held_joints(self.sides, held_joints)
        return _check_bimanual_path(
            self.sides,
            joints,
            waypoints,
            self._collision,
            held_joints=validated_held,
        )
