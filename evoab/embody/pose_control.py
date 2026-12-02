"""Shared limits, motion profiles and feedback for native pose commands."""

import math

from evoab.envs.protocol.contracts import EnvironmentState, Pose, PosePathFailure, StepReceipt

CONTROL_PERIOD_S = 0.1
MAX_STEP_M = 0.025
MAX_STEP_RAD = 0.15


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


def bounded_motion_profiles(max_step_m: float) -> dict[str, dict[str, float]]:
    """Subdivide tool motion within the native pose-step translation bound."""
    return {
        profile: {
            "max_step_m": min(max_step_m * 0.8, increment),
            "position_tolerance_m": position_tolerance,
            "orientation_tolerance_rad": orientation_tolerance,
        }
        for profile, increment, position_tolerance, orientation_tolerance in (
            ("standard", 0.025, 0.02, 0.10),
            ("approach", 0.018, 0.015, 0.08),
            ("precision", 0.006, 0.005, 0.05),
        )
    }
