"""Action-chunk representations and execution for the unified ``move_chunk`` gripper tool.

A representation defines the row layout and decoding into absolute control targets
(one row per environment control step). Decoding and step-limit clamping finish
completely before any physical step runs; a malformed chunk never partially moves
the robot. All representations use the same normalized gripper opening convention
as ``move`` and ``ArmState.gripper``: ``0 = closed, 1 = open``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from evoab.envs.protocol.contracts import (
    ArmCommand,
    CaptureRequest,
    JointCommand,
    JointTarget,
    Pose,
    PoseCommand,
    StepRequest,
)
from evoab.tools.presentation import round_physical, state_for_model
from evoab.tools.scene.perception import snapshot_images, snapshot_metadata
from evoab.tools.toolkit import ActionOutcome, ToolOutput, ToolSpec

ChunkRepresentationName = Literal["abs_eef", "delta_eef", "joint_abs"]
MOVE_CHUNK = "move_chunk"


class OutputError(ValueError):
    """Raised when an action chunk cannot be decoded into valid control steps."""


@dataclass(frozen=True)
class Target:
    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]  # wxyz
    opening: float  # 0 = closed, 1 = open
    clamped: bool = False

    def row(self) -> list[float]:
        return [*self.position, *self.quaternion, self.opening]


@dataclass(frozen=True)
class JointRow:
    """One control step of absolute joint targets for one arm."""

    joints: tuple[float, ...]
    opening: float  # 0 = closed, 1 = open
    clamped: bool = False

    def row(self) -> list[float]:
        return [*self.joints, self.opening]


@dataclass(frozen=True)
class Limits:
    translation_m: float = 0.02
    rotation_rad: float = 0.1
    joint_rad: float = 0.05


@dataclass(frozen=True)
class ChunkConfig:
    """Configuration for the ``move_chunk`` tool."""

    representation: ChunkRepresentationName = "abs_eef"
    min_horizon: int = 3
    max_horizon: int = 15
    translation_limit_m: float = 0.02
    rotation_limit_rad: float = 0.1
    joint_step_limit_rad: float = 0.05

    @property
    def horizon(self) -> tuple[int, int]:
        return (self.min_horizon, self.max_horizon)

    @property
    def limits(self) -> Limits:
        return Limits(self.translation_limit_m, self.rotation_limit_rad, self.joint_step_limit_rad)


def _quat_wxyz(rotation) -> tuple[float, float, float, float]:
    x, y, z, w = rotation.as_quat()
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    return (float(w), float(x), float(y), float(z))


def _rotation(wxyz):
    from scipy.spatial.transform import Rotation

    w, x, y, z = wxyz
    return Rotation.from_quat([x, y, z, w])


def _limit_pose(previous: Target, position, rotation, opening: float, limits: Limits) -> Target:
    """Clamp one pose step to per-step translation/rotation bounds; keep gripper opening intact."""
    from scipy.spatial.transform import Rotation, Slerp

    start = np.asarray(previous.position, dtype=float)
    step = np.asarray(position, dtype=float) - start
    distance = float(np.linalg.norm(step))
    clamped = False
    if distance > limits.translation_m:
        step *= limits.translation_m / distance
        clamped = True
    begin = _rotation(previous.quaternion)
    angle = float((begin.inv() * rotation).magnitude())
    if angle > limits.rotation_rad:
        rotation = Slerp([0, 1], Rotation.concatenate([begin, rotation]))(limits.rotation_rad / angle)
        clamped = True
    return Target(tuple(float(v) for v in start + step), _quat_wxyz(rotation), opening, clamped)


def _action_rows(arguments: dict[str, Any], horizon: tuple[int, int]) -> list[Any]:
    if not isinstance(arguments, dict):
        raise OutputError("arguments must be a JSON object")
    extra = set(arguments) - {"actions", "note"}
    if extra:
        raise OutputError(f"unexpected fields: {sorted(extra)}")
    if "note" in arguments and arguments["note"] is not None and not isinstance(arguments["note"], str):
        raise OutputError("note must be a string")
    rows = arguments.get("actions")
    if not isinstance(rows, list):
        raise OutputError("actions must be an array of rows")
    low, high = horizon
    if not low <= len(rows) <= high:
        raise OutputError(f"actions must contain {low} to {high} rows, got {len(rows)}")
    return rows


def _numeric_rows(arguments: dict[str, Any], width: int, horizon: tuple[int, int]) -> list[list[float]]:
    rows = _action_rows(arguments, horizon)
    for index, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != width:
            raise OutputError(f"row {index + 1} must have exactly {width} numbers")
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise OutputError(f"row {index + 1} contains a non-finite or non-numeric value")
        if not 0 <= row[-1] <= 1:
            raise OutputError(f"row {index + 1} gripper must be between 0 (closed) and 1 (open)")
    return rows


class Representation:
    name: str
    label: str
    width: int
    columns: tuple[str, ...]
    space: str = "pose"
    summary: str = ""

    def bind(self, description) -> "Representation":
        return self

    def input_schema(self, horizon: tuple[int, int], arms: tuple[str, ...] = ()) -> dict[str, Any]:
        row: dict[str, Any] = {
            "type": "array",
            "items": {"type": "number"},
            "minItems": self.width,
            "maxItems": self.width,
        }
        if len(arms) > 1:
            row = {
                "type": "object",
                "properties": {name: row for name in arms},
                "required": list(arms),
                "additionalProperties": False,
            }
        return {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "minItems": horizon[0],
                    "maxItems": horizon[1],
                    "items": row,
                },
                "note": {
                    "type": "string",
                    "description": "Brief intent for this action chunk and what to inspect afterwards.",
                },
            },
            "required": ["actions"],
            "additionalProperties": False,
        }

    def tool_spec(self, horizon: tuple[int, int], arms: tuple[str, ...], limits: Limits, control_hz: float) -> ToolSpec:
        limit_note = (
            f"Max change per row: {limits.joint_rad:g} rad/joint."
            if self.space == "joint"
            else f"Max change per row: {limits.translation_m:g} m translation, {limits.rotation_rad:g} rad rotation."
        )
        arm_note = (
            f" Multi-arm object keys per row: {', '.join(arms)}."
            if len(arms) > 1
            else ""
        )
        description = (
            f"Execute a direct action chunk of {horizon[0]}-{horizon[1]} consecutive control-step targets "
            f"({self.label}, {control_hz:g} Hz; 1 row = {1 / control_hz:.4g} s). {self.summary} "
            f"{limit_note}{arm_note} The full chunk is validated before any motion; rows run sequentially without "
            "interpolation and return the final measured state and fresh camera RGB images."
        )
        return ToolSpec(MOVE_CHUNK, description, self.input_schema(horizon, arms))

    def decode_chunk(
        self,
        arguments: dict[str, Any],
        measured: dict[str, Target | JointRow],
        horizon: tuple[int, int],
        limits: Limits,
    ) -> list[dict[str, Target | JointRow]]:
        if len(measured) == 1:
            name, start = next(iter(measured.items()))
            return [{name: target} for target in self.decode(arguments, start, horizon, limits)]
        rows = _action_rows(arguments, horizon)
        for index, row in enumerate(rows, 1):
            if not isinstance(row, dict) or row.keys() != measured.keys():
                raise OutputError(f"row {index} must provide exactly the arms {list(measured)}")
        tracks = {}
        for name, start in measured.items():
            try:
                tracks[name] = self.decode({"actions": [row[name] for row in rows]}, start, horizon, limits)
            except OutputError as error:
                raise OutputError(f"{name}: {error}") from error
        return [{name: track[i] for name, track in tracks.items()} for i in range(len(rows))]

    def decode(self, arguments: dict[str, Any], measured: Any, horizon: tuple[int, int], limits: Limits) -> list[Any]:
        raise NotImplementedError

    def guidance(self, horizon: tuple[int, int], limits: Limits, control_hz: float) -> str:
        raise NotImplementedError


class AbsoluteEEF(Representation):
    name, label, width = "abs_eef", "abs_eef", 8
    columns = ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")
    summary = "Each row is [x, y, z, qw, qx, qy, qz, gripper] in world metres, unit wxyz quaternion, gripper 0=closed..1=open."

    def decode(self, arguments, measured: Target, horizon, limits):
        targets: list[Target] = []
        previous = measured
        for row in _numeric_rows(arguments, self.width, horizon):
            quaternion = np.asarray(row[3:7], dtype=float)
            norm = float(np.linalg.norm(quaternion))
            if norm < 1e-9:
                raise OutputError("quaternion cannot be zero")
            rotation = _rotation(quaternion / norm)
            previous = _limit_pose(previous, row[:3], rotation, float(row[7]), limits)
            targets.append(previous)
        return targets

    def guidance(self, horizon, limits, control_hz):
        return (
            f"move_chunk (abs_eef, {control_hz:g} Hz, {horizon[0]}-{horizon[1]} rows): "
            "each row is [x, y, z, qw, qx, qy, qz, gripper] (world metres, unit wxyz quaternion at the grasp site, "
            f"gripper 0=closed..1=open); per-row clamp {limits.translation_m:g} m / {limits.rotation_rad:g} rad; "
            "no interpolation between rows."
        )


class DeltaEEF(Representation):
    name, label, width = "delta_eef", "delta_eef", 7
    columns = ("dx", "dy", "dz", "drx", "dry", "drz", "gripper")
    summary = (
        "Each row is [dx, dy, dz, drx, dry, drz, gripper]: stepwise world-frame metres and rotation-vector radians "
        "from the previous row (row 1 from current pose), with absolute gripper 0=closed..1=open."
    )

    def decode(self, arguments, measured: Target, horizon, limits):
        from scipy.spatial.transform import Rotation

        targets: list[Target] = []
        previous = measured
        for row in _numeric_rows(arguments, self.width, horizon):
            position = np.asarray(previous.position, dtype=float) + np.asarray(row[:3], dtype=float)
            rotation = Rotation.from_rotvec(row[3:6]) * _rotation(previous.quaternion)
            previous = _limit_pose(previous, position, rotation, float(row[6]), limits)
            targets.append(previous)
        return targets

    def guidance(self, horizon, limits, control_hz):
        return (
            f"move_chunk (delta_eef, {control_hz:g} Hz, {horizon[0]}-{horizon[1]} rows): "
            "each row is [dx, dy, dz, drx, dry, drz, gripper] (stepwise world-frame delta metres / rotvec rad, "
            f"absolute gripper 0=closed..1=open); per-row clamp {limits.translation_m:g} m / {limits.rotation_rad:g} rad."
        )


class AbsoluteJoints(Representation):
    name, label = "joint_abs", "joint_abs"
    space = "joint"
    width = 0
    columns: tuple[str, ...] = ()
    summary = "Each row is [j1, ..., jN, gripper] in declared joint order (radians) plus gripper 0=closed..1=open."

    def __init__(self, joint_names: dict[str, tuple[str, ...]] | None = None):
        self.joint_names = dict(joint_names or {})

    def bind(self, description) -> "AbsoluteJoints":
        names: dict[str, tuple[str, ...]] = {}
        for arm in description.arms:
            control = arm.control
            if control is not None and "joints" not in control.commands:
                raise ValueError(f"arm {arm.name!r} does not accept joint commands; use a pose representation")
            if not arm.joint_names:
                raise ValueError(f"arm {arm.name!r} declares no joint_names; joint control is unavailable")
            names[arm.name] = tuple(arm.joint_names)
        return AbsoluteJoints(names)

    def _width(self, arm: str) -> int:
        return len(self.joint_names[arm]) + 1

    def input_schema(self, horizon: tuple[int, int], arms: tuple[str, ...] = ()) -> dict[str, Any]:
        arms = tuple(arms) or tuple(self.joint_names)

        def row_schema(arm: str) -> dict[str, Any]:
            w = self._width(arm)
            return {"type": "array", "items": {"type": "number"}, "minItems": w, "maxItems": w}

        items: dict[str, Any] = (
            row_schema(arms[0])
            if len(arms) == 1
            else {
                "type": "object",
                "properties": {arm: row_schema(arm) for arm in arms},
                "required": list(arms),
                "additionalProperties": False,
            }
        )
        return {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "minItems": horizon[0],
                    "maxItems": horizon[1],
                    "items": items,
                },
                "note": {
                    "type": "string",
                    "description": "Brief intent for this joint chunk and what to inspect afterwards.",
                },
            },
            "required": ["actions"],
            "additionalProperties": False,
        }

    def decode_chunk(self, arguments, measured, horizon, limits):
        rows = _action_rows(arguments, horizon)
        arms = list(measured)
        if len(arms) == 1:
            rows = [{arms[0]: row} for row in rows]
        result: list[dict[str, JointRow]] = []
        previous = dict(measured)
        for index, row in enumerate(rows, 1):
            if not isinstance(row, dict) or set(row) != set(arms):
                raise OutputError(f"row {index} must provide exactly the arms {arms}")
            step: dict[str, JointRow] = {}
            for arm in arms:
                values = _numeric_rows({"actions": [row[arm]]}, self._width(arm), (1, 1))[0]
                start = np.asarray(previous[arm].joints, dtype=float)
                delta = np.asarray(values[:-1], dtype=float) - start
                clamped = bool(np.any(np.abs(delta) > limits.joint_rad))
                joints = tuple(float(v) for v in start + np.clip(delta, -limits.joint_rad, limits.joint_rad))
                step[arm] = JointRow(joints, float(values[-1]), clamped)
            previous = step
            result.append(step)
        return result

    def guidance(self, horizon, limits, control_hz):
        layout = "; ".join(f"{arm}: [{', '.join(names)}, gripper]" for arm, names in self.joint_names.items())
        return (
            f"move_chunk (joint_abs, {control_hz:g} Hz, {horizon[0]}-{horizon[1]} rows): "
            f"absolute joint targets ({layout}, gripper 0=closed..1=open); "
            f"per-row clamp {limits.joint_rad:g} rad/joint; bypasses IK."
        )


REPRESENTATIONS: dict[str, Representation] = {
    rep.name: rep for rep in (AbsoluteEEF(), DeltaEEF(), AbsoluteJoints())
}


def _measured_targets(episode, representation: Representation) -> dict[str, Target | JointRow]:
    state = episode.state
    joint_space = representation.space == "joint"
    targets: dict[str, Target | JointRow] = {}
    for arm_desc in episode.description.environment.arms:
        arm = state.arms[arm_desc.name]
        opening = float(arm.gripper_command if arm.gripper_command is not None else arm.gripper)
        if joint_space:
            targets[arm_desc.name] = JointRow(tuple(float(v) for v in arm.joints), opening)
        else:
            targets[arm_desc.name] = Target(
                tuple(float(v) for v in arm.control_pose.position),
                tuple(float(v) for v in arm.control_pose.quaternion),
                opening,
            )
    return targets


def execute_chunk(
    episode,
    representation: Representation,
    config: ChunkConfig,
    arguments: dict[str, Any],
    *,
    stopped_fn,
    cancel_event=None,
) -> ToolOutput:
    """Validate, step-limit and run one action chunk row by row through the environment."""
    episode.require_active()
    if cancel_event is not None and cancel_event.is_set():
        return ToolOutput(
            success=False,
            error="chunk cancelled before execution",
            extra={"no_execution": True, "cancelled": True},
            action=ActionOutcome(complete=False, executed="none"),
        )
    measured = _measured_targets(episode, representation)
    try:
        targets = representation.decode_chunk(arguments, measured, config.horizon, config.limits)
    except OutputError as error:
        return ToolOutput(
            success=False,
            error=f"chunk rejected, nothing moved: {error}",
            extra={"no_execution": True},
            action=ActionOutcome(complete=False, executed="none"),
        )

    joint_space = representation.space == "joint"
    arm_names = tuple(arm.name for arm in episode.description.environment.arms)
    clamped_rows = [any(t.clamped for t in row.values()) for row in targets]
    executed_rows = 0
    executed_trace: list[dict[str, Any]] = []
    partial_motion = False
    cancelled = False
    failure: str | None = None
    last_reply = None

    for row_idx, row_targets in enumerate(targets):
        if episode.state.ended:
            break
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            failure = "cancelled"
            break
        if joint_space:
            command = JointCommand(
                arms={
                    name: JointTarget(joints=list(target.joints), gripper=float(target.opening))
                    for name, target in row_targets.items()
                }
            )
        else:
            command = PoseCommand(
                solver="native",
                arms={
                    name: ArmCommand(
                        pose=Pose(position=list(target.position), quaternion=list(target.quaternion)),
                        gripper=float(target.opening),
                    )
                    for name, target in row_targets.items()
                },
            )
        try:
            reply = episode.env.step(
                StepRequest(command=command, expected_state_version=episode.state.state_version)
            )
        except Exception as error:  # noqa: BLE001 - report partial execution cleanly.
            failure = f"{type(error).__name__}: {error}"
            break
        episode.accept_primitive(reply)
        last_reply = reply
        if reply.execution_status in ("completed", "partial"):
            row_arms: dict[str, Any] = {}
            for name, target in row_targets.items():
                arm_state = episode.state.arms[name]
                actual_pos = list(arm_state.control_pose.position)
                actual_joints = list(arm_state.joints)
                entry: dict[str, Any] = {
                    "actual_position": round_physical(actual_pos),
                    "actual_joints": round_physical(actual_joints),
                    "target_gripper": round_physical(float(target.opening)),
                    "actual_gripper": round_physical(arm_state.gripper),
                }
                if joint_space:
                    tgt_joints = list(target.joints)
                    entry["target_joints"] = round_physical(tgt_joints)
                    if len(tgt_joints) == len(actual_joints) and tgt_joints:
                        entry["joint_error_rad"] = round_physical(
                            float(max(abs(a - b) for a, b in zip(tgt_joints, actual_joints)))
                        )
                else:
                    tgt_pos = list(target.position)
                    entry["target_position"] = round_physical(tgt_pos)
                    entry["position_error_m"] = round_physical(
                        float(np.linalg.norm(np.asarray(tgt_pos, dtype=float) - np.asarray(actual_pos, dtype=float)))
                    )
                row_arms[name] = entry
            executed_trace.append({
                "row": row_idx,
                "step": episode.state.native_steps,
                "clamped": clamped_rows[row_idx],
                "arms": row_arms,
            })
        if reply.execution_status == "partial":
            partial_motion = True
        if reply.execution_status != "completed":
            failure = f"Control step {reply.execution_status}: {reply.feedback.get('diagnostics')}"
            break
        executed_rows += 1

    cameras = [cam.name for cam in episode.description.environment.cameras]
    image_error = None
    image_metadata: dict[str, Any] = {}
    images = []
    snapshot = episode.latest_snapshot
    try:
        if cameras:
            snapshot = episode.observation(cameras)
            images = snapshot_images(episode.env, snapshot, cameras, mirror=episode.artifact_mirror)
            if images:
                static_cameras = {
                    cam.name for cam in episode.description.environment.cameras
                    if cam.role != "wrist"
                }
                image_metadata = snapshot_metadata(
                    snapshot,
                    [image.name for image in images],
                    mirror=episode.artifact_mirror,
                    omit_intrinsics=True,
                    omit_static_extrinsics=static_cameras,
                )
    except Exception as error:  # noqa: BLE001 - image fetch failure never undoes acknowledged motion.
        image_error = f"{type(error).__name__}: {error}"

    final_row_arms = executed_trace[-1]["arms"] if executed_trace else {}
    feedback = {
        "representation": representation.name,
        "requested_rows": len(targets),
        "executed_rows": executed_rows,
        "steps_executed": executed_rows,
        "safety_clamped": any(clamped_rows),
        "stop_reason": (
            "cancelled"
            if cancelled
            else (
                "execution_error"
                if failure
                else ("native_end" if episode.state.ended else "chunk_completed")
            )
        ),
        "arms": {
            name: {
                "actual_position": round_physical(episode.state.arms[name].control_pose.position),
                "actual_joints": round_physical(list(episode.state.arms[name].joints)),
                "gripper": round_physical(episode.state.arms[name].gripper),
                **{
                    k: v
                    for k, v in (final_row_arms.get(name) or {}).items()
                    if k in ("target_position", "position_error_m", "target_joints", "joint_error_rad", "target_gripper")
                },
            }
            for name in arm_names
        },
        "rows": executed_trace,
    }
    if last_reply is not None:
        episode.latest_feedback = feedback
        episode.recent_observations.append({
            "step_id": episode.state.native_steps,
            "state": episode.state.model_dump(mode="json"),
            "feedback": feedback,
            "snapshot_id": None if snapshot is None else snapshot["snapshot_id"],
        })
        episode.recent_observations = episode.recent_observations[-6:]

    facts: dict[str, Any] = {}
    if last_reply is not None and isinstance(last_reply.feedback, dict):
        for key in ("execution_outcome", "stop_confirmed", "requires_operator_recovery"):
            if key in last_reply.feedback:
                facts[key] = last_reply.feedback[key]

    uncertain = episode.env.uncertain or facts.get("execution_outcome") == "unknown"
    moved = bool(executed_rows or partial_motion or facts.get("execution_outcome") == "partial")
    executed_flag = "unknown" if uncertain else ("some" if moved else "none")
    operator_required = bool(facts.get("requires_operator_recovery"))
    state_payload = state_for_model(episode.state.model_dump(mode="json"))
    for arm_state in (state_payload.get("arms") or {}).values():
        meta = arm_state.get("metadata")
        if isinstance(meta, dict):
            meta.pop("T_world_from_root", None)
            if not meta:
                arm_state.pop("metadata", None)
    extra: dict[str, Any] = {
        "representation": representation.name,
        "requested_rows": len(targets),
        "executed_rows": executed_rows,
        "safety_clamped": any(clamped_rows),
        "state": state_payload,
        "feedback": round_physical(feedback),
        "snapshot_id": None if snapshot is None else snapshot["snapshot_id"],
        **image_metadata,
        "image_cameras": [image.name for image in images],
    }
    if cancelled:
        extra["cancelled"] = True
    if arguments.get("note"):
        extra["note"] = arguments["note"]
    if image_error:
        extra["artifact_error"] = image_error

    def _chunk_model_view(payload: dict[str, Any]) -> dict[str, Any]:
        fb = payload.get("feedback")
        if isinstance(fb, dict) and "rows" in fb:
            return {**payload, "feedback": {k: v for k, v in fb.items() if k != "rows"}}
        return payload

    return ToolOutput(
        success=failure is None and not uncertain and not operator_required,
        error=failure,
        extra=extra,
        images=images,
        model_view=_chunk_model_view,
        action=ActionOutcome(
            complete=failure is None and not uncertain and not operator_required and executed_rows == len(targets),
            executed=executed_flag,
            stopped=None if uncertain else stopped_fn(executed_flag, facts),
            operator_required=operator_required,
        ),
    )
