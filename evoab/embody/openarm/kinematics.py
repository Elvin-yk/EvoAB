"""OpenArm pose-path validation from explicit state and targets."""

from __future__ import annotations

from collections.abc import Mapping
from functools import cached_property
import math
from pathlib import Path

from evoab.embody.convex_hull import CheckConvexHullCollision
from evoab.embody.openarm.self_collision import (
    OPENARM_SIDES,
    make_openarm_collision,
    openarm_joint_state,
)
from evoab.envs.protocol.contracts import Pose, PosePathFailure


def pose_matches(actual: Pose, target: Pose, position_tolerance: float, orientation_tolerance: float) -> bool:
    dot = abs(sum(a * b for a, b in zip(actual.quaternion, target.quaternion)))
    return (math.dist(actual.position, target.position) <= position_tolerance
            and 2 * math.acos(min(1.0, dot)) <= orientation_tolerance)


def _check_path(
    side: str,
    joints: list[float],
    targets: list[Pose],
    collision: CheckConvexHullCollision,
    *,
    held_joints: Mapping[str, float] | None = None,
) -> PosePathFailure | None:
    """Check successive IK solutions in arm_origin using the execution solver."""
    from robot_runtime.openarm_ik import fk, step

    if len(joints) != 7 or not all(map(math.isfinite, joints)):
        raise ValueError("OpenArm pose-path validation requires seven finite arm joints")
    for index, target in enumerate(targets):
        solution = list(step(side, joints, (*target.position, *target.quaternion)))
        if not all(map(math.isfinite, solution)):
            return PosePathFailure(arm=side, waypoint_index=index, reason="ik_no_solution")
        actual = fk(side, solution)
        if not all(map(math.isfinite, actual)) or not pose_matches(
                Pose(position=actual[:3], quaternion=actual[3:]), target, 0.005, 0.05):
            return PosePathFailure(arm=side, waypoint_index=index, reason="ik_no_solution")
        start_state = openarm_joint_state({side: joints}, held_joints=held_joints)
        end_state = openarm_joint_state({side: solution}, held_joints=held_joints)
        contact = collision.check_segment(start_state, end_state)
        if contact is not None:
            return PosePathFailure(
                arm=side,
                waypoint_index=index,
                reason="self_collision",
                collision_links=contact.links,
                collision_clearance_m=contact.clearance_m,
                segment_fraction=contact.segment_fraction,
            )
        joints = solution
    return None


class OpenArmKinematics:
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
        merged_held = dict(held_joints) if held_joints is not None else {}
        if other_side in joints:
            other = joints[other_side]
            if len(other) != 7 or not all(map(math.isfinite, other)):
                raise ValueError("Held OpenArm arm requires seven finite joints")
            merged_held.update(openarm_joint_state({other_side: other}))
        return _check_path(
            self.side,
            joints[self.side],
            [point[self.side] for point in waypoints],
            self._collision,
            held_joints=merged_held,
        )
