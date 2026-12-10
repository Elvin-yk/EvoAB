"""Translate the Galaxea SDK's measured state and joint control to environment primitives."""

from __future__ import annotations

import base64
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import math
import re
import threading
from typing import Literal, Protocol
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from evoab.envs.protocol.contracts import (
    ActionCommand,
    ArmState,
    EnvironmentState,
    FiniteFloat,
    GripperPathCheckRequest,
    HoldTarget,
    JointCommand,
    NativeCommand,
    PlanCommand,
    Pose,
    PoseCommand,
    PosePathCheckReply,
    PosePathCheckRequest,
    RequestRejected,
    StateMeasurement,
    StepReceipt,
)
from evoab.envs.protocol.snapshots import CameraFrame, CapturedObservation, sniff_image_media_type

from evoab.embody.kinematics import KinematicsConfig, PosePathIK, load_urdf_kinematics
from evoab.embody.pose_control import (
    CONTROL_PERIOD_S,
    MAX_STEP_M,
    MAX_STEP_RAD,
    Workspace,
    rejected_ik_step,
    same_pose,
    select_cameras,
    validate_path_start,
    validate_pose_commands,
    within_pose_step,
)
from evoab.embody.r1_lite.self_collision import make_r1_collision
from .interface import ARMS, robot_description

_MAX_STORED_PLANS = 32
_PLAN_ID_RE = re.compile(r"^plan-([0-9a-f]{8})-(\d{4})-([0-9a-f]{6})$")


class HardwareConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sdk_version: str = Field(min_length=1)
    frame_id: str = Field(min_length=1, max_length=128)
    # Set to an empty string when the SDK omits the frame ID and the operator has verified its frame.
    feedback_frame_id: str | None = None
    scene_topic: str = "/hdas/camera_head/left_raw/image_raw_color/compressed"
    wrist_topics: dict[Literal["left", "right"], str] = Field(default_factory=dict)
    workspace: dict[Literal["left", "right"], Workspace] = Field(default_factory=dict)
    kinematics: KinematicsConfig | None = None
    max_joint_vel_rad_s: float = Field(default=0.5, gt=0, le=1.5, allow_inf_nan=False)
    plan_start_joint_tolerance_rad: float = Field(default=0.02, gt=0, le=0.2, allow_inf_nan=False)
    joint_tracking_tolerance_rad: float = Field(default=0.10, gt=0, le=0.5, allow_inf_nan=False)
    stop_position_tolerance_rad: float = Field(default=0.01, gt=0, le=0.1, allow_inf_nan=False)
    stop_velocity_tolerance_rad_s: float = Field(default=0.05, gt=0, le=0.5, allow_inf_nan=False)
    control_period_s: float = Field(default=CONTROL_PERIOD_S, ge=0.05, le=1, allow_inf_nan=False)
    feedback_timeout_s: float = Field(default=2.0, ge=0.5, le=15, allow_inf_nan=False)
    feedback_max_age_s: float = Field(default=0.3, gt=0, le=1, allow_inf_nan=False)
    max_step_m: float = Field(default=MAX_STEP_M, gt=0, le=0.05, allow_inf_nan=False)
    max_step_rad: float = Field(default=MAX_STEP_RAD, gt=0, le=0.35, allow_inf_nan=False)
    max_episode_steps: int = Field(default=500, gt=0)

    @model_validator(mode="after")
    def check_setup(self):
        if self.feedback_timeout_s <= self.control_period_s:
            raise ValueError("The feedback timeout must exceed the control period")
        if self.kinematics and set(self.kinematics.tip_links) != set(ARMS):
            raise ValueError("Configure a tip link for each SDK arm")
        topics = list(self.camera_topics.values())
        if len(set(topics)) != len(topics) or any(not t.startswith("/") or not t.endswith("/compressed") for t in topics):
            raise ValueError("Use a distinct absolute ROS CompressedImage topic for each camera")
        return self

    @property
    def camera_topics(self) -> dict[str, str]:
        return {"scene": self.scene_topic, **{f"{side}_wrist": topic for side, topic in self.wrist_topics.items()}}


class RobotState(BaseModel):
    """Fresh measured values returned by the SDK worker, in ROS units."""

    model_config = ConfigDict(extra="forbid")
    pose: Pose
    frame_id: str
    joints: list[FiniteFloat] = Field(min_length=6, max_length=6)
    gripper_mm: FiniteFloat = Field(ge=0, le=100)
    joint_velocities: list[FiniteFloat] | None = Field(default=None, min_length=6, max_length=6)


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    arms: dict[Literal["left", "right"], RobotState]
    captured_at: FiniteFloat = Field(gt=0)
    images: dict[str, str] = Field(default_factory=dict)


class CameraFeedback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    captured_at: FiniteFloat = Field(gt=0)
    images: dict[str, str] = Field(default_factory=dict)


class Transport(Protocol):
    def request(self, operation: str, **payload) -> dict: ...
    def close(self) -> None: ...


class DispatchRefused(RuntimeError):
    """The worker confirmed that it published none of the command."""


@dataclass(frozen=True)
class StoredJointPlan:
    plan_id: str
    episode_id: str
    state_version: int
    start_joints: dict[str, tuple[float, ...]]
    waypoints: tuple[dict[str, tuple[float, ...]], ...]
    grippers: dict[str, float]
    closing_arms: tuple[str, ...]
    held_arms: tuple[str, ...]
    moving_arms: tuple[str, ...]


@dataclass(frozen=True)
class _PlannedTick:
    waypoint_index: int
    sub_step: int
    sub_steps: int
    joints: dict[str, list[float]]


def _joint_deviation(
    measured: dict[str, Sequence[float]],
    expected: dict[str, Sequence[float]],
    tolerance: float,
) -> tuple[str, list[int], float] | None:
    worst_arm: str | None = None
    worst_indices: list[int] = []
    worst_error = 0.0
    for side in ARMS:
        errors = [abs(float(m) - float(e)) for m, e in zip(measured[side], expected[side], strict=True)]
        exceeded = [idx for idx, err in enumerate(errors) if err > tolerance]
        if exceeded:
            arm_max = max(errors[idx] for idx in exceeded)
            if worst_arm is None or arm_max > worst_error:
                worst_arm = side
                worst_indices = exceeded
                worst_error = arm_max
    if worst_arm is None:
        return None
    return worst_arm, worst_indices, worst_error


class R1LiteHardware:
    check_pose_path: Callable[[PosePathCheckRequest], PosePathCheckReply]
    capture_cameras: Callable[[list[str] | None], tuple[float, dict[str, CameraFrame]]]

    def __init__(self, transport: Transport, config: HardwareConfig, *, episode_id: str, task: str,
                 instruction: str, camera_transport: Transport | None = None):
        self.transport = transport
        self.camera_transport = camera_transport
        self.config = config
        self.episode_id, self.task, self.instruction = episode_id, task, instruction
        self.steps = 0
        self.state_version = 0
        self.fault: str | None = None
        self.outcome: dict | None = None
        self.feedback = self._read()
        self.gripper_targets = {side: arm.gripper_mm / 100 for side, arm in self.feedback.arms.items()}
        self._sent_grippers: set[str] = set()
        self._plan_tag = hashlib.sha256(episode_id.encode("utf-8")).hexdigest()[:8]
        self._plan_seq = 0
        self._plans: OrderedDict[str, StoredJointPlan] = OrderedDict()
        self._consumed_plans: set[str] = set()
        self._abort_event = threading.Event()
        self._abort_reason: str | None = None
        self._ik: PosePathIK | None = None
        self.description = robot_description(
            frame=config.frame_id, period_s=config.control_period_s, max_steps=config.max_episode_steps,
            max_step_m=config.max_step_m, max_step_rad=config.max_step_rad, physical_hardware=True,
            cameras=config.camera_topics, joint_tracking_tolerance_rad=config.joint_tracking_tolerance_rad,
        )
        if camera_transport is not None:
            self.capture_cameras = self._capture_cameras
        if config.kinematics is not None:
            model = config.kinematics
            self._ik = load_urdf_kinematics(
                model.urdf, model.base_link, model.tip_links,
                {arm.name: arm.joint_names for arm in self.description.arms}, model.guards,
                capsule_guard_factory=(
                    (lambda side, arm, frames: make_r1_collision(side, arm.offsets[:-1], arm.axes, frames))
                    if model.capsule_self_collision else None
                ),
            )
            self._kinematics_seed(self.feedback)
            self.check_pose_path = self._check_pose_path

    @property
    def ended(self) -> bool:
        return self.fault is not None or self.outcome is not None or self.steps >= self.config.max_episode_steps

    def episode_identity(self):
        return self.instruction, {"task_id": self.task, "sdk_version": self.config.sdk_version}

    def _decode(self, data: dict) -> Feedback:
        feedback = Feedback.model_validate(data)
        frame = self.config.feedback_frame_id
        if frame is None:
            frame = self.config.frame_id
        if set(feedback.arms) != set(ARMS) or any(arm.frame_id != frame for arm in feedback.arms.values()):
            raise ValueError("SDK feedback is missing an arm or uses an unexpected frame")
        return feedback

    def abort_motion(self, reason: str = "cancelled") -> None:
        self._abort_reason = reason
        self._abort_event.set()

    def _read(
        self,
        *,
        cameras: list[str] | None = None,
        fresh: bool = False,
        min_wait_s: float = 0.0,
    ) -> Feedback:
        payload: dict[str, object] = {"cameras": cameras or [], "fresh": fresh}
        if min_wait_s > 0.0:
            payload["min_wait_s"] = float(min_wait_s)
        return self._decode(self.transport.request("read", **payload))

    def _state(self, feedback: Feedback | None = None) -> EnvironmentState:
        return EnvironmentState(
            arms={
                side: ArmState(
                    control_pose=arm.pose,
                    joints=arm.joints,
                    gripper=arm.gripper_mm / 100,
                    gripper_command=self.gripper_targets[side],
                    metadata={"gripper_opening_measured": True},
                )
                for side, arm in (feedback or self.feedback).arms.items()
            },
            state_version=self.state_version,
            native_steps=self.steps,
            ended=self.ended,
            metadata={"motion_fault": self.fault, "feedback_stale": feedback is None} if self.fault else {},
        )

    def read_state(self) -> EnvironmentState:
        # The service reads the measurement paired with a receipt. Capture and
        # command preflight explicitly acquire fresh feedback.
        return self._state()

    def measure_state(self) -> StateMeasurement:
        feedback = self._read()
        return StateMeasurement(state=self._state(feedback), measured_at=feedback.captured_at)

    def _kinematics_seed(self, feedback: Feedback) -> np.ndarray:
        assert self._ik is not None
        seed = self._ik.seed_from_joints({side: arm.joints for side, arm in feedback.arms.items()})
        for side, pose in self._ik.poses(seed).items():
            measured = feedback.arms[side].pose
            if not within_pose_step(pose, measured, 0.005, 0.05):
                raise RequestRejected(f"The {side} URDF tip does not match live SDK pose feedback")
        return seed

    def _check_workspace(self, poses: dict[str, Pose], *, label: str) -> None:
        for side, pose in poses.items():
            workspace = self.config.workspace.get(side)
            if workspace is not None and not workspace.contains(pose.position):
                raise RequestRejected(f"{side} {label} pose is outside its configured workspace")

    def _new_plan_id(self) -> str:
        self._plan_seq += 1
        return f"plan-{self._plan_tag}-{self._plan_seq:04d}-{uuid4().hex[:6]}"

    def _store_plan(self, plan: StoredJointPlan) -> None:
        self._plans[plan.plan_id] = plan
        while len(self._plans) > _MAX_STORED_PLANS:
            self._plans.popitem(last=False)

    def _verify_joint_control_mode(self) -> tuple[bool, dict]:
        try:
            reply = self.transport.request("control_mode")
        except (RuntimeError, ValueError, OSError) as error:
            return False, {"message": f"Could not verify moca_adapter joint control mode: {error}"}
        if not isinstance(reply, dict) or reply.get("joint_control_ready") is not True:
            return False, {
                "control_mode": reply,
                "message": "moca_adapter must be in joint control mode (end_effector_control disabled)",
            }
        return True, reply

    def _refused_plan(self, plan_id: str, reason: str, message: str, **extra) -> StepReceipt:
        return StepReceipt(
            accepted=False,
            state=self._state(),
            execution_outcome="none",
            stop_confirmed=True,
            diagnostics={"plan_id": plan_id, "reason": reason, "message": message, **extra},
        )

    def _interpolate_plan(
        self, start_joints: dict[str, list[float]], plan: StoredJointPlan,
    ) -> list[_PlannedTick]:
        max_tick_delta = self.config.max_joint_vel_rad_s * self.config.control_period_s
        previous = {side: np.asarray(start_joints[side], dtype=float) for side in ARMS}
        ticks: list[_PlannedTick] = []
        for waypoint_index, waypoint in enumerate(plan.waypoints):
            target = {side: np.asarray(waypoint[side], dtype=float) for side in ARMS}
            max_delta = max(float(np.max(np.abs(target[side] - previous[side]))) for side in ARMS)
            sub_steps = max(1, math.ceil(max_delta / max_tick_delta - 1e-12))
            for sub_step in range(1, sub_steps + 1):
                alpha = sub_step / sub_steps
                joints = {
                    side: (
                        list(waypoint[side])
                        if sub_step == sub_steps
                        else (previous[side] + alpha * (target[side] - previous[side])).tolist()
                    )
                    for side in ARMS
                }
                ticks.append(_PlannedTick(
                    waypoint_index=waypoint_index, sub_step=sub_step, sub_steps=sub_steps, joints=joints,
                ))
            previous = target
        return ticks

    def _hold_at_measured(self, reference: Feedback) -> Feedback | None:
        """Publish a joint hold target at measured angles so moca_adapter drops any divergent target."""
        hold_payload = {
            side: {
                "joints": list(reference.arms[side].joints),
                "gripper": self.gripper_targets[side],
                "send_gripper": False,
            }
            for side in ARMS
        }
        try:
            return self._decode(self.transport.request(
                "step", targets=hold_payload, max_joint_vel_rad_s=self.config.max_joint_vel_rad_s,
            ))
        except (DispatchRefused, RuntimeError, ValueError, OSError):
            return None

    def _confirm_stopped(self, reference: Feedback, *, hold: bool = False) -> tuple[bool, Feedback | None]:
        baseline = reference
        hold_accepted = True
        if hold:
            held = self._hold_at_measured(reference)
            if held is None:
                hold_accepted = False
            else:
                baseline = held
        try:
            confirmed = self._read(fresh=True, min_wait_s=self.config.control_period_s)
        except (RuntimeError, ValueError, OSError):
            return False, baseline if hold and baseline is not reference else None
        position_settled = all(
            abs(a - b) <= self.config.stop_position_tolerance_rad
            for side in ARMS
            for a, b in zip(baseline.arms[side].joints, confirmed.arms[side].joints, strict=True)
        )
        velocity_settled = all(
            confirmed.arms[side].joint_velocities is not None
            and all(abs(v) <= self.config.stop_velocity_tolerance_rad_s for v in confirmed.arms[side].joint_velocities)
            for side in ARMS
        )
        return hold_accepted and position_settled and velocity_settled, confirmed

    def _check_pose_path(self, request: PosePathCheckRequest) -> PosePathCheckReply:
        assert self._ik is not None
        try:
            feedback = self._read(fresh=True)
        except (RuntimeError, ValueError, OSError) as error:
            raise RequestRejected(f"Fresh robot state is unavailable: {error}") from error
        validate_path_start(request.start.state, self._state(feedback))
        start_poses = {side: arm.pose for side, arm in feedback.arms.items()}
        self._check_workspace(start_poses, label="measured")
        for waypoint in request.waypoints:
            self._check_workspace(waypoint, label="target")
        seed = self._kinematics_seed(feedback)
        trajectory, failure = self._ik.solve_path(request.waypoints, seed, start_poses)
        if failure is not None:
            return PosePathCheckReply(
                state_version=self.state_version,
                solved_waypoints=failure.waypoint_index,
                failure=failure,
                plan_id=None,
            )
        if not request.reaches_goal:
            return PosePathCheckReply(
                state_version=self.state_version,
                solved_waypoints=len(request.waypoints),
                failure=None,
                plan_id=None,
            )
        held_arms = tuple(
            side for side in ARMS
            if all(same_pose(waypoint[side], start_poses[side]) for waypoint in request.waypoints)
        )
        moving_arms = tuple(side for side in ARMS if side not in held_arms)
        grippers = dict(request.grippers) if isinstance(request, GripperPathCheckRequest) else {}
        closing_arms = tuple(request.closing_arms) if isinstance(request, GripperPathCheckRequest) else ()
        plan_id = self._new_plan_id()
        self._store_plan(StoredJointPlan(
            plan_id=plan_id,
            episode_id=self.episode_id,
            state_version=self.state_version,
            start_joints={side: tuple(feedback.arms[side].joints) for side in ARMS},
            waypoints=tuple({side: tuple(step[side]) for side in ARMS} for step in trajectory),
            grippers=grippers,
            closing_arms=closing_arms,
            held_arms=held_arms,
            moving_arms=moving_arms,
        ))
        return PosePathCheckReply(
            state_version=self.state_version,
            solved_waypoints=len(request.waypoints),
            failure=None,
            plan_id=plan_id,
        )

    def _lookup_plan(self, plan_id: str) -> tuple[StoredJointPlan | None, str | None, str | None]:
        match = _PLAN_ID_RE.match(plan_id)
        if match is not None and match.group(1) != self._plan_tag:
            return None, "plan_episode_mismatch", f"Plan {plan_id!r} belongs to another episode"
        if plan_id in self._consumed_plans:
            return None, "plan_already_executed", f"Plan {plan_id!r} was already executed; re-check before moving again"
        plan = self._plans.get(plan_id)
        if plan is None:
            return None, "invalid_plan", f"Unknown or expired plan {plan_id!r}; run check_move_feasibility first"
        if plan.episode_id != self.episode_id:
            return None, "plan_episode_mismatch", f"Plan {plan_id!r} belongs to another episode"
        return plan, None, None

    def step_plan(self, command: PlanCommand) -> StepReceipt:
        plan_id = command.plan_id
        if self.ended:
            return self._refused_plan(plan_id, "episode_ended", "This hardware episode no longer accepts motion")
        if self._ik is None:
            return self._refused_plan(
                plan_id, "kinematics_uncalibrated",
                "Calibrated kinematics are required for planned joint execution",
            )
        plan, error_reason, error_message = self._lookup_plan(plan_id)
        if plan is None:
            assert error_reason is not None and error_message is not None
            return self._refused_plan(plan_id, error_reason, error_message)
        mode_ok, mode_info = self._verify_joint_control_mode()
        if not mode_ok:
            return self._refused_plan(
                plan_id, "controller_not_in_joint_mode", mode_info["message"],
                **({k: v for k, v in mode_info.items() if k != "message"}),
            )
        try:
            feedback = self._read(fresh=True)
        except (RuntimeError, ValueError, OSError) as error:
            return self._refused_plan(plan_id, "fresh_state_unavailable", f"Fresh robot state is unavailable: {error}")
        self.feedback = feedback
        try:
            # Verify forward kinematics calibration against live SDK poses; performs zero IK calls.
            self._kinematics_seed(feedback)
        except RequestRejected as error:
            return self._refused_plan(plan_id, "kinematics_uncalibrated", str(error))

        measured_start = {side: list(feedback.arms[side].joints) for side in ARMS}
        expected_start = {side: list(plan.start_joints[side]) for side in ARMS}
        start_drift = _joint_deviation(measured_start, expected_start, self.config.plan_start_joint_tolerance_rad)
        if start_drift is not None:
            arm, indices, max_error = start_drift
            return self._refused_plan(
                plan_id, "start_joint_mismatch",
                f"The {arm} arm moved away from the checked start joints; re-check feasibility before moving",
                diverged_arm=arm,
                exceeded_joint_indices=indices,
                max_joint_error_rad=max_error,
                plan_start_joint_tolerance_rad=self.config.plan_start_joint_tolerance_rad,
                expected_joints=expected_start,
                measured_joints=measured_start,
                total_waypoints=len(plan.waypoints),
            )

        ticks = self._interpolate_plan(measured_start, plan)
        if self.steps + len(ticks) > self.config.max_episode_steps:
            return self._refused_plan(
                plan_id, "episode_step_budget_exceeded",
                "Remaining episode step budget is insufficient for this planned trajectory",
                total_waypoints=len(plan.waypoints),
                total_steps=len(ticks),
            )

        self._plans.pop(plan.plan_id, None)
        self._consumed_plans.add(plan.plan_id)

        total_waypoints = len(plan.waypoints)
        total_steps = len(ticks)
        steps_executed = 0
        waypoints_completed = 0

        for tick in ticks:
            if self._abort_event.is_set():
                abort_reason = self._abort_reason or "cancelled"
                if steps_executed == 0:
                    return self._refused_plan(
                        plan.plan_id, "motion_aborted",
                        f"Planned trajectory aborted before dispatch ({abort_reason})",
                        total_waypoints=total_waypoints, total_steps=total_steps,
                    )
                stop_confirmed, confirmed = self._confirm_stopped(self.feedback, hold=True)
                post_stop_joints = None
                if confirmed is not None:
                    self.feedback = confirmed
                    post_stop_joints = {side: list(confirmed.arms[side].joints) for side in ARMS}
                diagnostics = {
                    "plan_id": plan.plan_id,
                    "reason": "motion_aborted",
                    "message": (
                        f"Aborted plan {plan.plan_id} before waypoint {tick.waypoint_index} ({abort_reason})"
                    ),
                    "waypoints_completed": waypoints_completed,
                    "total_waypoints": total_waypoints,
                    "stopped_waypoint_index": tick.waypoint_index,
                    "steps_executed": steps_executed,
                    "total_steps": total_steps,
                    "expected_joints": {side: list(tick.joints[side]) for side in ARMS},
                    "measured_joints": {side: list(self.feedback.arms[side].joints) for side in ARMS},
                    "stop_confirmed": stop_confirmed,
                    "held_arms": list(plan.held_arms),
                    "moving_arms": list(plan.moving_arms),
                    "grippers": dict(plan.grippers),
                    "closing_arms": list(plan.closing_arms),
                    "control_channel": "joint_position",
                    "max_joint_vel_rad_s": self.config.max_joint_vel_rad_s,
                }
                if post_stop_joints is not None:
                    diagnostics["post_stop_joints"] = post_stop_joints
                return StepReceipt(
                    accepted=False,
                    state=self._state(),
                    execution_outcome="partial",
                    stop_confirmed=stop_confirmed,
                    diagnostics=diagnostics,
                )
            payload = {}
            for side in ARMS:
                if side in plan.grippers:
                    gripper = plan.grippers[side]
                    send_gripper = (
                        side not in self._sent_grippers
                        or not math.isclose(gripper, self.gripper_targets[side], abs_tol=1e-9)
                    )
                else:
                    gripper = self.gripper_targets[side]
                    send_gripper = False
                payload[side] = {
                    "joints": list(tick.joints[side]),
                    "gripper": gripper,
                    "send_gripper": send_gripper,
                }
            try:
                feedback = self._decode(self.transport.request(
                    "step", targets=payload, max_joint_vel_rad_s=self.config.max_joint_vel_rad_s,
                ))
            except DispatchRefused as error:
                if steps_executed == 0:
                    return self._refused_plan(
                        plan.plan_id, "dispatch_refused", str(error),
                        total_waypoints=total_waypoints, total_steps=total_steps,
                    )
                stop_confirmed, confirmed = self._confirm_stopped(self.feedback)
                if confirmed is not None:
                    self.feedback = confirmed
                return StepReceipt(
                    accepted=False,
                    state=self._state(),
                    execution_outcome="partial",
                    stop_confirmed=stop_confirmed,
                    diagnostics={
                        "plan_id": plan.plan_id,
                        "reason": "dispatch_refused",
                        "message": str(error),
                        "waypoints_completed": waypoints_completed,
                        "total_waypoints": total_waypoints,
                        "stopped_waypoint_index": tick.waypoint_index,
                        "steps_executed": steps_executed,
                        "total_steps": total_steps,
                        "expected_joints": {side: list(tick.joints[side]) for side in ARMS},
                        "measured_joints": {side: list(self.feedback.arms[side].joints) for side in ARMS},
                        "stop_confirmed": stop_confirmed,
                        "held_arms": list(plan.held_arms),
                        "moving_arms": list(plan.moving_arms),
                        "grippers": dict(plan.grippers),
                        "closing_arms": list(plan.closing_arms),
                    },
                )
            except (RuntimeError, ValueError, OSError) as error:
                self.fault = str(error)
                self.state_version += 1
                return StepReceipt(
                    accepted=False,
                    state=self._state(),
                    execution_outcome="unknown",
                    stop_confirmed=None,
                    requires_operator_recovery=True,
                    diagnostics={
                        "plan_id": plan.plan_id,
                        "reason": "sdk_execution_unconfirmed",
                        "message": self.fault,
                        "waypoints_completed": waypoints_completed,
                        "total_waypoints": total_waypoints,
                        "stopped_waypoint_index": tick.waypoint_index,
                        "steps_executed": steps_executed,
                        "total_steps": total_steps,
                        "expected_joints": {side: list(tick.joints[side]) for side in ARMS},
                        "measured_joints": {side: list(self.feedback.arms[side].joints) for side in ARMS},
                        "held_arms": list(plan.held_arms),
                        "moving_arms": list(plan.moving_arms),
                        "grippers": dict(plan.grippers),
                        "closing_arms": list(plan.closing_arms),
                    },
                )

            self.feedback = feedback
            self.gripper_targets = {side: target["gripper"] for side, target in payload.items()}
            self._sent_grippers.update(side for side, target in payload.items() if target["send_gripper"])
            self.steps += 1
            self.state_version += 1
            steps_executed += 1

            measured_joints = {side: list(feedback.arms[side].joints) for side in ARMS}
            expected_joints = {side: list(tick.joints[side]) for side in ARMS}
            divergence = _joint_deviation(measured_joints, expected_joints, self.config.joint_tracking_tolerance_rad)
            if divergence is not None:
                arm, indices, max_error = divergence
                stop_confirmed, confirmed = self._confirm_stopped(feedback, hold=True)
                post_stop_joints = None
                if confirmed is not None:
                    self.feedback = confirmed
                    post_stop_joints = {side: list(confirmed.arms[side].joints) for side in ARMS}
                diagnostics = {
                    "plan_id": plan.plan_id,
                    "reason": "joint_tracking_diverged",
                    "message": (
                        f"Stopped tracking plan {plan.plan_id} at waypoint {tick.waypoint_index}: "
                        f"{arm} arm deviated by {max_error:.4f} rad "
                        f"(limit {self.config.joint_tracking_tolerance_rad:.4f} rad)"
                    ),
                    "diverged_arm": arm,
                    "exceeded_joint_indices": indices,
                    "max_joint_error_rad": max_error,
                    "joint_tracking_tolerance_rad": self.config.joint_tracking_tolerance_rad,
                    "waypoints_completed": waypoints_completed,
                    "total_waypoints": total_waypoints,
                    "stopped_waypoint_index": tick.waypoint_index,
                    "steps_executed": steps_executed,
                    "total_steps": total_steps,
                    "expected_joints": expected_joints,
                    "measured_joints": measured_joints,
                    "stop_confirmed": stop_confirmed,
                    "held_arms": list(plan.held_arms),
                    "moving_arms": list(plan.moving_arms),
                    "grippers": dict(plan.grippers),
                    "closing_arms": list(plan.closing_arms),
                    "control_channel": "joint_position",
                    "max_joint_vel_rad_s": self.config.max_joint_vel_rad_s,
                }
                if post_stop_joints is not None:
                    diagnostics["post_stop_joints"] = post_stop_joints
                return StepReceipt(
                    accepted=False,
                    state=self._state(),
                    execution_outcome="partial",
                    stop_confirmed=stop_confirmed,
                    diagnostics=diagnostics,
                )

            if tick.sub_step == tick.sub_steps:
                waypoints_completed = tick.waypoint_index + 1

        stop_confirmed, confirmed = self._confirm_stopped(self.feedback)
        if confirmed is not None:
            self.feedback = confirmed
        final_expected = {side: list(plan.waypoints[-1][side]) for side in ARMS}
        final_measured = {side: list(self.feedback.arms[side].joints) for side in ARMS}
        final_drift = _joint_deviation(final_measured, final_expected, self.config.joint_tracking_tolerance_rad)
        if final_drift is not None or not stop_confirmed:
            diagnostics = {
                "plan_id": plan.plan_id,
                "sdk_feedback": "post_dispatch",
                "control_channel": "joint_position",
                "max_joint_vel_rad_s": self.config.max_joint_vel_rad_s,
                "waypoints_completed": waypoints_completed,
                "total_waypoints": total_waypoints,
                "steps_executed": steps_executed,
                "total_steps": total_steps,
                "expected_joints": final_expected,
                "measured_joints": final_measured,
                "stop_confirmed": stop_confirmed,
                "held_arms": list(plan.held_arms),
                "moving_arms": list(plan.moving_arms),
                "grippers": dict(plan.grippers),
                "closing_arms": list(plan.closing_arms),
                "joint_tracking_tolerance_rad": self.config.joint_tracking_tolerance_rad,
            }
            if final_drift is not None:
                arm, indices, max_error = final_drift
                diagnostics.update(
                    reason="joint_tracking_diverged",
                    message=(
                        f"Final joints after plan {plan.plan_id} deviated on {arm} arm by {max_error:.4f} rad "
                        f"(limit {self.config.joint_tracking_tolerance_rad:.4f} rad)"
                    ),
                    diverged_arm=arm,
                    exceeded_joint_indices=indices,
                    max_joint_error_rad=max_error,
                )
            else:
                diagnostics.update(
                    reason="stop_unconfirmed",
                    message=f"Could not confirm arm stop after completing plan {plan.plan_id}",
                )
            return StepReceipt(
                accepted=False,
                state=self._state(),
                execution_outcome="partial",
                stop_confirmed=stop_confirmed,
                diagnostics=diagnostics,
            )
        return StepReceipt(
            accepted=True,
            state=self._state(),
            stop_confirmed=stop_confirmed,
            diagnostics={
                "plan_id": plan.plan_id,
                "sdk_feedback": "post_dispatch",
                "control_channel": "joint_position",
                "max_joint_vel_rad_s": self.config.max_joint_vel_rad_s,
                "waypoints_completed": waypoints_completed,
                "total_waypoints": total_waypoints,
                "steps_executed": steps_executed,
                "total_steps": total_steps,
                "expected_joints": final_expected,
                "measured_joints": final_measured,
                "stop_confirmed": stop_confirmed,
                "held_arms": list(plan.held_arms),
                "moving_arms": list(plan.moving_arms),
                "grippers": dict(plan.grippers),
                "closing_arms": list(plan.closing_arms),
            },
        )

    def validate_commands(self, commands: list[ActionCommand], mode: str) -> None:
        validate_pose_commands(commands, mode, ARMS, workspace=self.config.workspace)

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        if self.ended:
            raise RequestRejected("This hardware episode no longer accepts motion")
        self.validate_commands([command], "pose")
        if self._ik is None:
            return StepReceipt(
                accepted=False,
                state=self._state(),
                execution_outcome="none",
                stop_confirmed=True,
                diagnostics={
                    "reason": "kinematics_uncalibrated",
                    "message": "Calibrated kinematics are required for R1 Lite joint control",
                },
            )
        mode_ok, mode_info = self._verify_joint_control_mode()
        if not mode_ok:
            return StepReceipt(
                accepted=False,
                state=self._state(),
                execution_outcome="none",
                stop_confirmed=True,
                diagnostics={"reason": "controller_not_in_joint_mode", **mode_info},
            )
        try:
            self.feedback = self._read(fresh=True)
        except (RuntimeError, ValueError, OSError) as error:
            raise RequestRejected(f"Fresh robot state is unavailable: {error}") from error
        held_poses = {}
        grippers: dict[str, tuple[float, bool]] = {}
        waypoint: dict[str, Pose] = {}
        for side, target in command.arms.items():
            measured = self.feedback.arms[side].pose
            if isinstance(target, HoldTarget):
                pose = measured
                held_poses[side] = pose.model_dump(mode="json")
                gripper = self.gripper_targets[side] if target.gripper is None else target.gripper
                first_gripper_request = target.gripper is not None and side not in self._sent_grippers
            else:
                pose, gripper = target.pose, target.gripper
                first_gripper_request = False
            workspace = self.config.workspace.get(side)
            if workspace is not None and not workspace.contains(measured.position):
                raise RequestRejected(f"{side} measured pose is outside its configured workspace")
            if not within_pose_step(measured, pose, self.config.max_step_m, self.config.max_step_rad):
                raise RequestRejected(f"{side} measured or requested pose exceeds the control limits")
            waypoint[side] = pose
            grippers[side] = (
                gripper,
                first_gripper_request or not math.isclose(gripper, self.gripper_targets[side], abs_tol=1e-9),
            )

        seed = self._kinematics_seed(self.feedback)
        measured_poses = {side: arm.pose for side, arm in self.feedback.arms.items()}
        trajectory, failure = self._ik.solve_path([waypoint], seed, measured_poses, check_self_collision=False)
        if failure is not None:
            return rejected_ik_step(failure, self._state())

        solved = trajectory[0]
        payload = {
            side: {
                "joints": solved[side],
                "gripper": grippers[side][0],
                "send_gripper": grippers[side][1],
            }
            for side in ARMS
        }
        try:
            feedback = self._decode(self.transport.request(
                "step", targets=payload, max_joint_vel_rad_s=self.config.max_joint_vel_rad_s,
            ))
        except DispatchRefused as error:
            raise RequestRejected(str(error)) from error
        except (RuntimeError, ValueError, OSError) as error:
            self.fault = str(error)
            self.state_version += 1
            return StepReceipt(
                accepted=False,
                state=self._state(),
                diagnostics={"reason": "sdk_execution_unconfirmed", "message": self.fault},
                execution_outcome="unknown",
                requires_operator_recovery=True,
            )
        self.feedback = feedback
        self.gripper_targets = {side: target["gripper"] for side, target in payload.items()}
        self._sent_grippers.update(side for side, target in payload.items() if target["send_gripper"])
        self.steps += 1
        self.state_version += 1
        diagnostics = {
            "sdk_feedback": "post_dispatch",
            "control_channel": "joint_position",
            "max_joint_vel_rad_s": self.config.max_joint_vel_rad_s,
            "expected_joints": solved,
            "measured_joints": {side: list(feedback.arms[side].joints) for side in ARMS},
        }
        if held_poses:
            diagnostics["held_poses_at_dispatch"] = held_poses
        return StepReceipt(accepted=True, state=self._state(), diagnostics=diagnostics)

    step_pose_with_hold = step_pose

    def step_joints(self, command: JointCommand) -> StepReceipt:
        raise RequestRejected("Use check_move_feasibility and move(plan_id=...) or move for hardware arm control")

    def step_native(self, command: NativeCommand) -> StepReceipt:
        raise RequestRejected("Raw native commands are unavailable")

    def preview_joints(self, commands: list[JointCommand]) -> dict:
        raise RequestRejected("Joint previews are unavailable")

    @staticmethod
    def _decode_frames(images: dict[str, str], names: list[str]) -> dict[str, CameraFrame]:
        if set(images) != set(names):
            raise ValueError("SDK feedback did not include the requested camera set")
        frames = {}
        for name in names:
            raw = base64.b64decode(images[name], validate=True)
            frames[name] = CameraFrame(encoded_rgb=raw, media_type=sniff_image_media_type(raw))
        return frames

    def _capture_cameras(self, cameras: list[str] | None = None) -> tuple[float, dict[str, CameraFrame]]:
        assert self.camera_transport is not None
        names = select_cameras(self.description, cameras)
        if self.fault is not None:
            raise RequestRejected("A fresh snapshot requires recovery of the robot feedback path")
        try:
            payload = CameraFeedback.model_validate(self.camera_transport.request("read_cameras", cameras=names))
            frames = self._decode_frames(payload.images, names)
        except (RuntimeError, ValueError, OSError) as error:
            raise RequestRejected(f"Fresh robot scene is unavailable: {error}") from error
        return payload.captured_at, frames

    def capture(self, cameras=None, *, high_resolution=False) -> CapturedObservation:
        names = select_cameras(self.description, cameras)
        if self.fault is not None:
            raise RequestRejected("A fresh snapshot requires recovery of the robot feedback path")
        try:
            if self.camera_transport is not None:
                feedback = self._read()
                captured_at, frames = self._capture_cameras(names)
            else:
                feedback = self._read(cameras=names)
                captured_at = feedback.captured_at
                frames = self._decode_frames(feedback.images, names)
        except (RuntimeError, ValueError, OSError) as error:
            raise RequestRejected(f"Fresh robot scene is unavailable: {error}") from error
        self.feedback = feedback
        return CapturedObservation(
            self.episode_id, self.state_version, captured_at,
            self._state().model_dump(mode="json"), frames,
            truncated=self.steps >= self.config.max_episode_steps,
        )

    def finish(self, reason: str, status: str | None = None) -> dict:
        if self.outcome is None:
            self.outcome = {"task_success": None, "native_steps": self.steps, "reason": reason}
            if self.fault is not None:
                self.outcome.update(motion_fault=self.fault, requires_operator_recovery=True)
        return dict(self.outcome)

    def close(self) -> None:
        self.abort_motion("close")
        try:
            if self.camera_transport is not None:
                self.camera_transport.close()
        finally:
            self.transport.close()
