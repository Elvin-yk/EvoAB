"""Shared limits, workspace checks, motion profiles and feedback for native pose commands."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping

from pydantic import BaseModel, ConfigDict, model_validator

from evoab.envs.protocol.contracts import (
    ActionCommand,
    ArmCommand,
    EnvironmentDescription,
    EnvironmentState,
    HoldTarget,
    Pose,
    PoseCommand,
    PosePathFailure,
    RequestRejected,
    StepReceipt,
    Vector3,
)

CONTROL_PERIOD_S = 0.1
MAX_STEP_M = 0.025
MAX_STEP_RAD = 0.15
MAX_LINEAR_SPEED_MPS = MAX_STEP_M / CONTROL_PERIOD_S
MAX_ANGULAR_SPEED_RADPS = MAX_STEP_RAD / CONTROL_PERIOD_S


class Workspace(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    lower_m: Vector3
    upper_m: Vector3

    @model_validator(mode="after")
    def check_bounds(self) -> Workspace:
        if any(lower >= upper for lower, upper in zip(self.lower_m, self.upper_m)):
            raise ValueError("Each lower bound must be below the corresponding upper bound")
        return self

    def contains(self, position: Vector3) -> bool:
        return all(lo <= value <= hi for lo, value, hi in zip(self.lower_m, position, self.upper_m))


def pose_step_limits(
    control_hz: float,
    *,
    max_linear_speed_mps: float = MAX_LINEAR_SPEED_MPS,
    max_angular_speed_radps: float = MAX_ANGULAR_SPEED_RADPS,
) -> tuple[float, float]:
    """Scale per-step translation and rotation limits to keep speed bounded across control rates."""
    if not math.isfinite(control_hz) or control_hz <= 0:
        raise ValueError("control_hz must be a finite positive number")
    return max_linear_speed_mps / control_hz, max_angular_speed_radps / control_hz


def rejected_ik_step(failure: PosePathFailure, state: EnvironmentState) -> StepReceipt:
    arm_evidence = failure.model_dump(exclude={"arm", "waypoint_index", "reason"}, exclude_none=True)
    return StepReceipt(accepted=False, state=state, execution_outcome="none", diagnostics={
        "arm": failure.arm, "reason": failure.reason,
        "arms": {failure.arm: {"ik_status": failure.reason, **arm_evidence}},
    })


def within_pose_step(measured: Pose, target: Pose, max_step_m: float, max_step_rad: float) -> bool:
    dot = abs(sum(x * y for x, y in zip(measured.quaternion, target.quaternion)))
    return (math.dist(measured.position, target.position) <= max_step_m
            and 2 * math.acos(min(1.0, dot)) <= max_step_rad)


def same_pose(first: Pose, second: Pose) -> bool:
    """Allow only numeric roundoff and the equivalent quaternion sign when recognizing a hold."""
    return within_pose_step(first, second, max_step_m=1e-10, max_step_rad=1e-7)


def bounded_motion_profiles(
    max_step_m: float, *, position_tolerances_m: tuple[float, float, float] = (0.015, 0.008, 0.004),
) -> dict[str, dict[str, float]]:
    """Subdivide tool motion within the native pose-step translation bound."""
    return {
        profile: {
            "max_step_m": min(max_step_m * 0.8, increment),
            "position_tolerance_m": position_tolerance,
            "orientation_tolerance_rad": orientation_tolerance,
        }
        for profile, increment, position_tolerance, orientation_tolerance in (
            ("standard", 0.025, position_tolerances_m[0], 0.10),
            ("approach", 0.018, position_tolerances_m[1], 0.08),
            ("precision", 0.006, position_tolerances_m[2], 0.05),
        )
    }


def select_cameras(description: EnvironmentDescription, requested: list[str] | None) -> list[str]:
    available = [camera.name for camera in description.cameras]
    if requested is None:
        return available
    if not requested or len(set(requested)) != len(requested) or not set(requested) <= set(available):
        raise RequestRejected(f"Select distinct cameras from {', '.join(available)}")
    return requested


def validate_pose_commands(
    commands: list[ActionCommand],
    mode: str,
    arm_names: Collection[str],
    *,
    workspace: Mapping[str, Workspace] | None = None,
) -> list[PoseCommand]:
    if mode != "pose":
        raise RequestRejected("Native pose control mode is required")
    expected = set(arm_names)
    validated: list[PoseCommand] = []
    for command in commands:
        if (not isinstance(command, PoseCommand) or command.solver != "native"
                or set(command.arms) != expected):
            raise RequestRejected("Supply exactly one native pose or hold target per arm")
        for side, target in command.arms.items():
            if not isinstance(target, (ArmCommand, HoldTarget)):
                raise RequestRejected("Joint targets are unavailable in native pose control mode")
            if isinstance(target, ArmCommand) and workspace:
                bounds = workspace.get(side)
                if bounds is not None and not bounds.contains(target.pose.position):
                    raise RequestRejected(f"{side} target is outside its configured workspace")
        validated.append(command)
    return validated


def validate_path_start(
    start: EnvironmentState,
    measured: EnvironmentState,
    *,
    position_tolerance_m: float = 0.001,
    orientation_tolerance_rad: float = 0.01,
    joint_tolerance_rad: float = 0.01,
    require_state_version: bool = False,
) -> None:
    if require_state_version and start.state_version != measured.state_version:
        raise RequestRejected("Supply the current measured robot state")
    if start.arms.keys() != measured.arms.keys():
        raise RequestRejected("The pose path start must include measured poses and joints for every arm")
    for side, arm in measured.arms.items():
        before = start.arms[side]
        if len(before.joints) != len(arm.joints):
            raise RequestRejected(f"The {side} pose path start must include all {len(arm.joints)} arm joints")
        if (not within_pose_step(before.control_pose, arm.control_pose, position_tolerance_m, orientation_tolerance_rad)
                or any(abs(x - y) > joint_tolerance_rad for x, y in zip(before.joints, arm.joints))):
            raise RequestRejected(f"The {side} arm moved since the pose path start was measured")
