"""Select the transcript visible to a tool-calling role on each model request."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from nanobot.agent.context_governance import ContextGovernor, ModelRequestState
from nanobot.providers.base import ProviderCallContext

Message = dict[str, Any]

_MAINTAINED_SLOT_KEYS = frozenset({"robot_state", "located_objects", "working_memory"})
_EPHEMERAL_TOOLS = frozenset({
    "view_env_state",
    "capture_scene",
    "locate",
    "get_robot_status",
    "move",
    "move_chunk",
    "actor_act",
    "finish",
    "capture_observation",
    "get_latest_observation",
    "get_observation",
    "list_observations",
    "get_latest_insight",
    "read_insight_updates",
})
_BULKY_NOTE_KEYS = frozenset({
    "state",
    "camera_calibration",
    "observation",
    "overlays",
    "overlay",
    "robot_resources",
    "robot_calibration_path",
    "robot_calibration_sha256",
    "robot_manual",
})

_MAX_SKILLS = 6
_MAX_SKILL_CHARS = 4_000
_MAX_CODE_FILES = 8
_MAX_CODE_PREVIEW_CHARS = 1_500
_MAX_RUN_FIELD_CHARS = 1_200
_MAX_DELEGATIONS = 6
_MAX_DELEGATION_REPORT_CHARS = 1_500
_MAX_INSTRUCTION_CHARS = 300
_MAX_NOTES = 6
_MAX_NOTE_CHARS = 800
_MAX_LOCATED_OBJECTS = 24


def arm_control_frames(environment: Any) -> dict[str, str]:
    """Map each declared arm name to its registered control frame."""
    arms = getattr(environment, "arms", None) or ()
    return {arm.name: arm.control_frame for arm in arms if getattr(arm, "name", None) and getattr(arm, "control_frame", None)}


def _strict_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _strict_float(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _clip_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit < 80:
        return text[: max(1, limit - 1)] + "…"
    head = (limit * 2) // 3
    tail = max(16, limit - head - 36)
    omitted = len(text) - head - tail
    if omitted <= 0:
        return text[: limit - 1] + "…"
    return f"{text[:head]}\n… ({omitted} chars omitted) …\n{text[-tail:]}"


def _decode_json_object(content: Any) -> dict[str, Any] | None:
    """Decode the leading JSON object from a tool message, regardless of call_ok."""
    if not isinstance(content, str):
        return None
    text = content.lstrip()
    if not text.startswith("{"):
        return None
    try:
        payload, _ = json.JSONDecoder().raw_decode(text)
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _decode_tool_payload(content: Any) -> dict[str, Any] | None:
    """Decode the leading JSON object from a successful tool message."""
    payload = _decode_json_object(content)
    if payload is None or payload.get("call_ok") is not True or payload.get("error"):
        return None
    return payload


def _format_arm_state(
    arm_data: Mapping[str, Any],
    *,
    control_frame: str | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {}
    frame = arm_data.get("control_frame") or control_frame
    if isinstance(frame, str) and frame:
        entry["control_frame"] = frame
    control_pose = arm_data.get("control_pose")
    if isinstance(control_pose, Mapping) and "position" in control_pose and "quaternion" in control_pose:
        entry["pose"] = {
            "position_m": control_pose["position"],
            "quaternion_wxyz": control_pose["quaternion"],
        }
    else:
        compact_pose = arm_data.get("pose")
        if (
            isinstance(compact_pose, (list, tuple))
            and len(compact_pose) == 6
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in compact_pose)
        ):
            entry["pose"] = {
                "position_m": list(compact_pose[:3]),
                "rpy_rad": list(compact_pose[3:]),
            }
    joints = arm_data.get("joints")
    if isinstance(joints, list) and joints:
        entry["joints_rad"] = joints
    else:
        joint_angles = arm_data.get("joint_angles_rad")
        if isinstance(joint_angles, Mapping) and joint_angles:
            entry["joints_rad"] = list(joint_angles.values())
    gripper: dict[str, Any] = {}
    if arm_data.get("gripper") is not None:
        gripper["opening"] = arm_data["gripper"]
    elif arm_data.get("gripper_opening") is not None:
        gripper["opening"] = arm_data["gripper_opening"]
    if arm_data.get("gripper_command") is not None:
        gripper["command"] = arm_data["gripper_command"]
    if arm_data.get("gripper_opening_m") is not None:
        gripper["opening_m"] = arm_data["gripper_opening_m"]
    else:
        metadata = arm_data.get("metadata")
        if isinstance(metadata, Mapping) and metadata.get("gripper_opening_m") is not None:
            gripper["opening_m"] = metadata["gripper_opening_m"]
    if gripper:
        entry["gripper"] = gripper
    return entry


def _extract_state_entry(
    payload: Mapping[str, Any],
    *,
    source: str,
    frames: Mapping[str, str],
) -> tuple[int | None, float | None, dict[str, Any]] | None:
    """Normalize a state-bearing tool payload into the embodiment-adaptive robot_state schema."""
    state = payload.get("state")
    if isinstance(state, Mapping) and isinstance(state.get("arms"), Mapping) and state["arms"]:
        arms = {
            name: _format_arm_state(data, control_frame=frames.get(name))
            for name, data in state["arms"].items()
            if isinstance(data, Mapping)
        }
        if not arms:
            return None
        step = _strict_int(state.get("native_steps"))
        observation = payload.get("observation")
        obs_version = _strict_int(observation.get("state_version")) if isinstance(observation, Mapping) else None
        state_version = (
            _strict_int(state.get("state_version"))
            if _strict_int(state.get("state_version")) is not None
            else _strict_int(payload.get("state_version"))
            if _strict_int(payload.get("state_version")) is not None
            else obs_version
        )
        record: dict[str, Any] = {}
        if step is not None:
            record["step"] = step
        if state_version is not None:
            record["state_version"] = state_version
        record["source"] = source
        record["arms"] = arms
        if isinstance(state.get("base"), Mapping):
            record["base"] = dict(state["base"])
        if isinstance(state.get("torso"), Mapping):
            record["torso"] = dict(state["torso"])
        return state_version, None, record

    raw_arms = payload.get("arms")
    measured_at = _strict_float(payload.get("measured_at"))
    if isinstance(raw_arms, Mapping) and raw_arms and measured_at is not None:
        arms = {
            name: _format_arm_state(data, control_frame=frames.get(name))
            for name, data in raw_arms.items()
            if isinstance(data, Mapping)
        }
        if not arms:
            return None
        state_version = _strict_int(payload.get("state_version"))
        step = _strict_int(payload.get("step"))
        record = {}
        if step is not None:
            record["step"] = step
        if state_version is not None:
            record["state_version"] = state_version
        record["measured_at"] = payload["measured_at"]
        record["source"] = source
        record["arms"] = arms
        if isinstance(payload.get("base"), Mapping):
            record["base"] = dict(payload["base"])
        if isinstance(payload.get("torso"), Mapping):
            record["torso"] = dict(payload["torso"])
        return state_version, measured_at, record

    return None


def _iter_maintained_blocks(messages: list[Message]):
    """Yield previously projected maintained state blocks carried forward by the runner."""
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        texts = (
            [content] if isinstance(content, str)
            else [block.get("text") for block in content if isinstance(block, Mapping) and block.get("type") == "text"]
            if isinstance(content, list) else []
        )
        for text in texts:
            if not isinstance(text, str):
                continue
            stripped = text.strip()
            if not stripped.startswith("{") or not stripped.endswith("}"):
                continue
            try:
                parsed = json.loads(stripped)
            except ValueError:
                continue
            if isinstance(parsed, dict) and parsed and set(parsed) <= _MAINTAINED_SLOT_KEYS:
                yield parsed


def format_robot_state_snapshot(
    state: Mapping[str, Any] | None,
    *,
    arm_control_frames: Mapping[str, str] | None = None,
    source: str = "initial",
) -> dict[str, Any] | None:
    """Normalize a raw EnvironmentState mapping into a robot_state pose snapshot."""
    if not isinstance(state, Mapping):
        return None
    extracted = _extract_state_entry({"state": state}, source=source, frames=arm_control_frames or {})
    return extracted[2] if extracted is not None else None


def _is_pose_snapshot(value: Any) -> bool:
    return isinstance(value, Mapping) and isinstance(value.get("arms"), Mapping) and bool(value["arms"])


def _snapshot_keys(snapshot: Mapping[str, Any]) -> tuple[int | None, float | None]:
    return _strict_int(snapshot.get("state_version")), _strict_float(snapshot.get("measured_at"))


def latest_robot_state(
    messages: list[Message],
    *,
    arm_control_frames: Mapping[str, str] | None = None,
    initial_state: Mapping[str, Any] | None = None,
    current_state: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Maintain required ``initial_pose`` and monotonic ``now_pose`` robot_state snapshots.

    ``initial_pose`` captures the episode's Step-0 starting state (pinned when
    ``initial_state`` is supplied or carried forward from a maintained slot)
    and never rolls forward on subsequent moves. ``now_pose`` starts from
    ``current_state`` / ``initial_state`` and advances monotonically by
    ``(state_version, measured_at)`` across state-bearing tool receipts so
    historical lookups or failed calls never roll it back.
    """
    frames = arm_control_frames or {}
    pinned_initial: dict[str, Any] | None = dict(initial_state) if _is_pose_snapshot(initial_state) else None
    inferred_initial: dict[str, Any] | None = None
    inferred_initial_version: int | None = None
    max_version: int | None = None
    max_measured_at: float | None = None
    latest: dict[str, Any] | None = None

    def _record_initial(version: int | None, record: dict[str, Any]) -> None:
        nonlocal inferred_initial, inferred_initial_version
        if pinned_initial is not None:
            return
        if inferred_initial is None:
            inferred_initial = dict(record)
            inferred_initial_version = version
        elif version == 0 and inferred_initial_version != 0:
            inferred_initial = dict(record)
            inferred_initial_version = 0

    def _merge(version: int | None, measured_at: float | None, record: dict[str, Any]) -> None:
        nonlocal max_version, max_measured_at, latest
        if version is not None:
            if max_version is not None:
                if version < max_version:
                    return
                if version == max_version:
                    if max_measured_at is not None and (measured_at is None or measured_at < max_measured_at):
                        return
                    if measured_at is not None:
                        max_measured_at = measured_at
                    latest = record
                    return
            elif version == 0 and max_measured_at is not None and record.get("source") == "view_env_state":
                # Do not let a historical step-0 lookup roll back an unversioned live measurement.
                return
            max_version = version
            max_measured_at = measured_at
            latest = record
        elif measured_at is not None:
            if max_measured_at is not None and measured_at < max_measured_at:
                return
            max_measured_at = measured_at
            latest = record
        elif latest is None:
            latest = record

    if pinned_initial is not None:
        _merge(*_snapshot_keys(pinned_initial), dict(pinned_initial))
    if _is_pose_snapshot(current_state):
        current_copy = dict(current_state)
        _merge(*_snapshot_keys(current_copy), current_copy)

    for block in _iter_maintained_blocks(messages):
        prior = block.get("robot_state")
        if not isinstance(prior, Mapping):
            continue
        prior_initial = prior.get("initial_pose")
        if pinned_initial is None and _is_pose_snapshot(prior_initial):
            pinned_initial = dict(prior_initial)
        prior_now = prior.get("now_pose")
        if _is_pose_snapshot(prior_now):
            now_copy = dict(prior_now)
            _record_initial(_strict_int(now_copy.get("state_version")), now_copy)
            _merge(*_snapshot_keys(now_copy), now_copy)
        elif _is_pose_snapshot(prior):
            legacy = dict(prior)
            _record_initial(_strict_int(legacy.get("state_version")), legacy)
            _merge(*_snapshot_keys(legacy), legacy)

    for message in messages:
        if message.get("role") != "tool":
            continue
        payload = _decode_tool_payload(message.get("content"))
        if payload is None:
            continue
        source = str(message.get("name") or "tool")
        extracted = _extract_state_entry(payload, source=source, frames=frames)
        if extracted is None:
            continue
        version, measured_at, record = extracted
        _record_initial(version, record)
        _merge(version, measured_at, record)

    initial_pose = pinned_initial if pinned_initial is not None else inferred_initial
    if initial_pose is None and latest is None:
        return None
    resolved_initial = dict(initial_pose if initial_pose is not None else latest)
    resolved_now = dict(latest if latest is not None else initial_pose)
    return {
        "initial_pose": resolved_initial,
        "now_pose": resolved_now,
    }


def _normalize_target_key(name: Any) -> str | None:
    if not isinstance(name, str):
        return None
    normalized = " ".join(name.strip().lower().split())
    return normalized or None


def _extract_locate_entry(payload: Mapping[str, Any]) -> tuple[str, int | None, dict[str, Any]] | None:
    """Normalize a successful locate payload into one maintained located_objects entry."""
    method = payload.get("method")
    if method not in ("pixels", "segment", "triangulate"):
        return None
    key = _normalize_target_key(payload.get("target") or (payload.get("prompt") if method == "segment" else None))
    if key is None:
        return None
    state_version = _strict_int(payload.get("state_version"))
    snapshot_id = payload.get("snapshot_id")
    base: dict[str, Any] = {"method": method}
    if isinstance(payload.get("camera"), str) and payload["camera"]:
        base["camera"] = payload["camera"]
    if state_version is not None:
        base["state_version"] = state_version
    if isinstance(snapshot_id, str) and snapshot_id:
        base["snapshot_id"] = snapshot_id

    if method == "pixels":
        geometry = payload.get("geometry")
        if not isinstance(geometry, Mapping):
            return None
        valid_count = geometry.get("valid_count")
        median = geometry.get("median_xyz")
        if not isinstance(valid_count, int) or valid_count <= 0 or median is None:
            return None
        entry = {"frame": "world", **base, "position_m": median}
        if isinstance(geometry.get("bounds_xyz"), Mapping):
            entry["bounds_m"] = dict(geometry["bounds_xyz"])
        if isinstance(geometry.get("z_percentiles"), Mapping):
            entry["z_m"] = dict(geometry["z_percentiles"])
        if isinstance(geometry.get("points_xyz"), list) and geometry["points_xyz"]:
            entry["points_m"] = geometry["points_xyz"]
        return key, state_version, entry

    if method == "segment":
        if payload.get("found") is not True:
            return None
        geometry = payload.get("geometry")
        has_3d = (
            isinstance(geometry, Mapping)
            and geometry.get("median_xyz") is not None
            and payload.get("geometry_valid") is not False
        )
        if has_3d:
            entry = {"frame": "world", **base, "position_m": geometry["median_xyz"]}
            if isinstance(geometry.get("bounds_xyz"), Mapping):
                entry["bounds_m"] = dict(geometry["bounds_xyz"])
            if isinstance(geometry.get("z_percentiles"), Mapping):
                entry["z_m"] = dict(geometry["z_percentiles"])
        elif isinstance(payload.get("box"), list) and len(payload["box"]) == 4:
            entry = {"frame": "image", **base}
        else:
            return None
        if isinstance(payload.get("box"), list) and len(payload["box"]) == 4:
            entry["box_xyxy"] = payload["box"]
        if isinstance(payload.get("score"), (int, float)) and not isinstance(payload.get("score"), bool):
            entry["score"] = payload["score"]
        return key, state_version, entry

    # method == "triangulate"
    geometry = payload.get("geometry")
    if isinstance(geometry, Mapping):
        if geometry.get("valid") is not True or geometry.get("point_xyz") is None:
            return None
        observations = payload.get("observations")
        cameras = [
            item["camera"] for item in observations
            if isinstance(item, Mapping) and isinstance(item.get("camera"), str)
        ] if isinstance(observations, list) else []
        entry = {"frame": "world", **base}
        if cameras:
            entry["cameras"] = cameras
        entry["position_m"] = geometry["point_xyz"]
        return key, state_version, entry

    batch = payload.get("points")
    if isinstance(batch, list) and batch:
        valid_points = [
            item["geometry"]["point_xyz"]
            for item in batch
            if isinstance(item, Mapping)
            and isinstance(item.get("geometry"), Mapping)
            and item["geometry"].get("valid") is True
            and item["geometry"].get("point_xyz") is not None
        ]
        if not valid_points:
            return None
        entry = {"frame": "world", **base, "points_m": valid_points}
        if isinstance(payload.get("table_plane"), Mapping):
            entry["table_plane"] = dict(payload["table_plane"])
        return key, state_version, entry

    return None


def latest_located_objects(messages: list[Message]) -> dict[str, dict[str, Any]]:
    """Maintain per-object locate results across compacted turns without rolling back."""
    objects: dict[str, dict[str, Any]] = {}
    versions: dict[str, int] = {}

    def _merge(key: str, version: int | None, entry: dict[str, Any]) -> None:
        prev = versions.get(key)
        if version is not None:
            if prev is not None and version < prev:
                return
            versions[key] = version
        elif prev is not None:
            return
        objects.pop(key, None)
        objects[key] = entry
        while len(objects) > _MAX_LOCATED_OBJECTS:
            oldest = next(iter(objects))
            objects.pop(oldest, None)
            versions.pop(oldest, None)

    for block in _iter_maintained_blocks(messages):
        prior = block.get("located_objects")
        if not isinstance(prior, Mapping):
            continue
        for raw_key, value in prior.items():
            key = _normalize_target_key(raw_key)
            if key is None or not isinstance(value, Mapping):
                continue
            version = _strict_int(value.get("state_version"))
            _merge(key, version, dict(value))

    for message in messages:
        if message.get("role") != "tool" or message.get("name") != "locate":
            continue
        payload = _decode_tool_payload(message.get("content"))
        if payload is None:
            continue
        extracted = _extract_locate_entry(payload)
        if extracted is None:
            continue
        _merge(*extracted)
    return objects


def _tool_call_index(messages: list[Message]) -> dict[str, dict[str, Any]]:
    """Index assistant tool_calls by call_id for recovering tool names and arguments."""
    index: dict[str, dict[str, Any]] = {}
    for message in messages:
        if message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls")
        if not isinstance(calls, list):
            continue
        for call in calls:
            if not isinstance(call, Mapping):
                continue
            call_id = call.get("id") or call.get("call_id")
            if not isinstance(call_id, str) or not call_id:
                continue
            fn = call.get("function") if isinstance(call.get("function"), Mapping) else call
            name = fn.get("name")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, Mapping):
                args = dict(raw_args)
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    parsed = json.loads(raw_args)
                    args = parsed if isinstance(parsed, dict) else {}
                except ValueError:
                    args = {}
            else:
                args = {}
            index[call_id] = {"name": name if isinstance(name, str) else "", "arguments": args}
    return index


def _lru_set(store: dict[str, Any], key: str, value: Any, *, max_items: int) -> None:
    store.pop(key, None)
    store[key] = value
    while len(store) > max_items:
        store.pop(next(iter(store)))


def _upsert_bounded(items: list[dict[str, Any]], entry: dict[str, Any], *, max_items: int) -> None:
    call_id = entry.get("call_id")
    if isinstance(call_id, str) and call_id:
        for idx, existing in enumerate(items):
            if existing.get("call_id") == call_id:
                items[idx] = entry
                return
    elif items and items[-1] == entry:
        return
    items.append(entry)
    if len(items) > max_items:
        del items[:-max_items]


def _compact_delegation_report(report: Any) -> Any:
    if isinstance(report, Mapping):
        compact: dict[str, Any] = {}
        for key in ("success", "stop_reason", "turns", "turns_used", "tool_calls", "steps", "steps_used", "error"):
            if key in report and report[key] is not None:
                value = report[key]
                compact[key] = _clip_text(value, 400) if isinstance(value, str) else value
        text_msg = report.get("message") or report.get("final_content") or report.get("summary")
        if isinstance(text_msg, str) and text_msg.strip():
            compact["message"] = _clip_text(text_msg.strip(), _MAX_DELEGATION_REPORT_CHARS)
        if compact:
            return compact
        return _clip_text(json.dumps(report, ensure_ascii=False, default=str), _MAX_DELEGATION_REPORT_CHARS)
    if isinstance(report, str):
        return _clip_text(report.strip(), _MAX_DELEGATION_REPORT_CHARS)
    return _clip_text(json.dumps(report, ensure_ascii=False, default=str), _MAX_DELEGATION_REPORT_CHARS)


def _compact_note_summary(payload: Mapping[str, Any] | None, raw_text: str) -> str | None:
    if payload is not None:
        trimmed = {
            k: v for k, v in payload.items()
            if k not in _BULKY_NOTE_KEYS and k not in ("call_ok", "error")
        }
        if not trimmed:
            return None
        return _clip_text(json.dumps(trimmed, ensure_ascii=False, default=str), _MAX_NOTE_CHARS)
    cleaned = raw_text.strip()
    return _clip_text(cleaned, _MAX_NOTE_CHARS) if cleaned else None


def latest_working_memory(messages: list[Message]) -> dict[str, Any]:
    """Maintain bounded non-observation working state across compacted turns.

    Preserves text-only state from skills, continuous code authoring/runs,
    delegation reports, move-feasibility/failure diagnostics, and custom
    non-ephemeral tools without re-attaching historical images. Returns an
    empty dict when none of those tools have run.
    """
    skills: dict[str, Any] = {}
    code_files: dict[str, dict[str, Any]] = {}
    workspace_files: list[str] = []
    last_code_run: dict[str, Any] | None = None
    delegations: list[dict[str, Any]] = []
    recent_notes: list[dict[str, Any]] = []

    for block in _iter_maintained_blocks(messages):
        prior = block.get("working_memory")
        if not isinstance(prior, Mapping):
            continue
        if isinstance(prior.get("skills"), Mapping):
            for key, value in prior["skills"].items():
                if isinstance(key, str) and key:
                    _lru_set(skills, key, value, max_items=_MAX_SKILLS)
        code_ws = prior.get("code_workspace")
        if isinstance(code_ws, Mapping):
            if isinstance(code_ws.get("files"), Mapping):
                for path, meta in code_ws["files"].items():
                    if isinstance(path, str) and isinstance(meta, Mapping):
                        _lru_set(code_files, path, dict(meta), max_items=_MAX_CODE_FILES)
            if isinstance(code_ws.get("workspace_files"), list):
                workspace_files = [str(p) for p in code_ws["workspace_files"] if isinstance(p, str)]
            if isinstance(code_ws.get("last_run"), Mapping):
                last_code_run = dict(code_ws["last_run"])
        if isinstance(prior.get("delegations"), list):
            for item in prior["delegations"]:
                if isinstance(item, Mapping):
                    _upsert_bounded(delegations, dict(item), max_items=_MAX_DELEGATIONS)
        if isinstance(prior.get("recent_notes"), list):
            for item in prior["recent_notes"]:
                if isinstance(item, Mapping):
                    _upsert_bounded(recent_notes, dict(item), max_items=_MAX_NOTES)

    call_index = _tool_call_index(messages)

    for message in messages:
        if message.get("role") != "tool":
            continue
        call_id = message.get("tool_call_id")
        call_info = call_index.get(call_id, {}) if isinstance(call_id, str) else {}
        call_args = call_info.get("arguments") if isinstance(call_info.get("arguments"), Mapping) else {}
        tool_name = str(message.get("name") or call_info.get("name") or "")
        raw_content = message.get("content")
        raw_text = raw_content if isinstance(raw_content, str) else ""
        payload = _decode_json_object(raw_content)

        if payload is not None:
            ok = payload.get("call_ok") is not False and not payload.get("error")
            error = payload.get("error") if isinstance(payload.get("error"), str) else None
        else:
            stripped = raw_text.lstrip()
            ok = not stripped.startswith("Error:")
            error = stripped if not ok else None

        if tool_name == "write_code":
            if ok and payload is not None and isinstance(payload.get("path"), str):
                entry: dict[str, Any] = {"path": payload["path"]}
                for field in ("mode", "version", "total_lines"):
                    if payload.get(field) is not None:
                        entry[field] = payload[field]
                if isinstance(payload.get("preview"), str) and payload["preview"]:
                    entry["preview"] = _clip_text(payload["preview"], _MAX_CODE_PREVIEW_CHARS)
                _lru_set(code_files, payload["path"], entry, max_items=_MAX_CODE_FILES)
                if isinstance(payload.get("files"), list):
                    workspace_files = [str(p) for p in payload["files"] if isinstance(p, str)]
                continue
            # Failed write_code falls through to recent_notes so syntax/edit errors stay visible.

        elif tool_name == "run_code":
            run_entry: dict[str, Any] = {"ok": ok}
            if isinstance(call_id, str) and call_id:
                run_entry["call_id"] = call_id
            if payload is not None:
                for field in ("path", "entry", "exit_code", "defined_names", "images",
                              "cancelled", "no_execution", "execution_uncertain"):
                    if payload.get(field) not in (None, [], False):
                        run_entry[field] = payload[field]
                for field in ("stdout", "stderr", "traceback", "error"):
                    val = payload.get(field)
                    if isinstance(val, str) and val.strip():
                        run_entry[field] = _clip_text(val.strip(), _MAX_RUN_FIELD_CHARS)
                if isinstance(payload.get("workspace_files"), list):
                    workspace_files = [str(p) for p in payload["workspace_files"] if isinstance(p, str)]
            elif raw_text.strip():
                run_entry["error" if not ok else "output"] = _clip_text(raw_text.strip(), _MAX_RUN_FIELD_CHARS)
            last_code_run = run_entry
            continue

        elif tool_name.startswith("delegate_"):
            role = (
                payload.get("role")
                if payload is not None and isinstance(payload.get("role"), str) and payload["role"]
                else tool_name.removeprefix("delegate_")
            )
            deleg_entry: dict[str, Any] = {"role": role, "ok": ok}
            if isinstance(call_id, str) and call_id:
                deleg_entry["call_id"] = call_id
            instruction = call_args.get("instruction")
            if isinstance(instruction, str) and instruction.strip():
                deleg_entry["instruction"] = _clip_text(instruction.strip(), _MAX_INSTRUCTION_CHARS)
            if error:
                deleg_entry["error"] = _clip_text(error, 400)
            if payload is not None and "report" in payload:
                deleg_entry["report"] = _compact_delegation_report(payload["report"])
            elif raw_text.strip():
                deleg_entry["report"] = _clip_text(raw_text.strip(), _MAX_DELEGATION_REPORT_CHARS)
            _upsert_bounded(delegations, deleg_entry, max_items=_MAX_DELEGATIONS)
            continue

        elif tool_name in ("read_skill", "list_skills") or tool_name.endswith(("_skill", "_skills")):
            if ok:
                skill_key = None
                for source_map in (payload or {}, call_args):
                    for candidate in ("name", "skill", "id", "path"):
                        val = source_map.get(candidate)
                        if isinstance(val, str) and val.strip():
                            skill_key = val.strip()
                            break
                    if skill_key:
                        break
                skill_key = skill_key or tool_name
                if payload is not None:
                    text_body = next(
                        (payload[k] for k in ("content", "body", "text", "instructions", "guide")
                         if isinstance(payload.get(k), str) and payload[k].strip()),
                        None,
                    )
                    if text_body is not None:
                        skill_val: Any = _clip_text(text_body.strip(), _MAX_SKILL_CHARS)
                    else:
                        trimmed = {k: v for k, v in payload.items() if k not in ("call_ok", "error")}
                        skill_val = (
                            trimmed if len(json.dumps(trimmed, ensure_ascii=False, default=str)) <= _MAX_SKILL_CHARS
                            else _clip_text(json.dumps(trimmed, ensure_ascii=False, default=str), _MAX_SKILL_CHARS)
                        )
                else:
                    skill_val = _clip_text(raw_text.strip(), _MAX_SKILL_CHARS)
                _lru_set(skills, skill_key, skill_val, max_items=_MAX_SKILLS)
                continue

        elif tool_name == "check_move_feasibility":
            note: dict[str, Any] = {"tool": tool_name, "ok": ok}
            if isinstance(call_id, str) and call_id:
                note["call_id"] = call_id
            if payload is not None:
                for field in ("state_version", "kinematically_feasible", "solved_waypoints", "failure"):
                    if payload.get(field) is not None:
                        note[field] = payload[field]
            if error:
                note["error"] = _clip_text(error, 400)
            _upsert_bounded(recent_notes, note, max_items=_MAX_NOTES)
            continue

        if tool_name in _EPHEMERAL_TOOLS and ok:
            continue

        note = {"tool": tool_name or "tool", "ok": ok}
        if isinstance(call_id, str) and call_id:
            note["call_id"] = call_id
        if error:
            note["error"] = _clip_text(error, 400)
        summary = _compact_note_summary(payload, raw_text)
        if summary:
            note["summary"] = summary
        _upsert_bounded(recent_notes, note, max_items=_MAX_NOTES)

    memory: dict[str, Any] = {}
    if skills:
        memory["skills"] = skills
    if code_files or workspace_files or last_code_run is not None:
        code_ws_out: dict[str, Any] = {}
        if workspace_files:
            code_ws_out["workspace_files"] = workspace_files
        if code_files:
            code_ws_out["files"] = code_files
        if last_code_run is not None:
            code_ws_out["last_run"] = last_code_run
        memory["code_workspace"] = code_ws_out
    if delegations:
        memory["delegations"] = delegations
    if recent_notes:
        memory["recent_notes"] = recent_notes
    return memory


def maintained_state_message(
    robot_state: Mapping[str, Any] | None,
    located_objects: Mapping[str, Mapping[str, Any]] | None = None,
    working_memory: Mapping[str, Any] | None = None,
) -> Message | None:
    """Encode maintained robot_state, located_objects, and working_memory slots into one user message."""
    payload: dict[str, Any] = {}
    if robot_state is not None:
        payload["robot_state"] = dict(robot_state)
    if located_objects:
        payload["located_objects"] = {key: dict(value) for key, value in located_objects.items()}
    if working_memory:
        payload["working_memory"] = dict(working_memory)
    if not payload:
        return None
    return {
        "role": "user",
        "content": json.dumps(payload, ensure_ascii=False),
    }


def latest_tool_turn(
    initial: list[Message],
    messages: list[Message],
    *,
    arm_control_frames: Mapping[str, str] | None = None,
    initial_robot_state: Mapping[str, Any] | None = None,
    current_robot_state: Mapping[str, Any] | None = None,
) -> list[Message]:
    """Keep the fixed prompt, maintained state slots, and newest tool-call batch."""
    state = latest_robot_state(
        messages,
        arm_control_frames=arm_control_frames,
        initial_state=initial_robot_state,
        current_state=current_robot_state,
    )
    objects = latest_located_objects(messages)
    memory = latest_working_memory(messages)
    slot = maintained_state_message(state, objects, memory)
    prefix = [*initial, slot] if slot is not None else list(initial)
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") == "assistant" and message.get("tool_calls"):
            return [*prefix, *messages[index:]]
    return [*prefix, *messages[len(initial):]] if slot is not None else messages


async def no_history_summary(history: list[Message], previous_summary: str | None) -> None:
    """The SDK reports a context limit if the fixed prompt and one turn cannot fit."""
    return None


class ToolTurnContext(ContextGovernor):
    """Project each request before SDK normalization, budget checks and retries."""

    def __init__(
        self,
        initial: list[Message],
        *,
        arm_control_frames: Mapping[str, str] | None = None,
        initial_robot_state: Mapping[str, Any] | None = None,
        current_robot_state: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.initial_messages = initial
        self.arm_control_frames = dict(arm_control_frames or {})
        self.initial_robot_state = dict(initial_robot_state) if _is_pose_snapshot(initial_robot_state) else None
        self.current_robot_state = dict(current_robot_state) if _is_pose_snapshot(current_robot_state) else None

    async def prepare_request(
        self, state: ModelRequestState, messages: list[Message], *,
        tool_definitions: list[Message] | None, transcript: list[Message] | None = None,
    ) -> tuple[list[Message], ProviderCallContext | None]:
        window = latest_tool_turn(
            self.initial_messages,
            messages,
            arm_control_frames=self.arm_control_frames,
            initial_robot_state=self.initial_robot_state,
            current_robot_state=self.current_robot_state,
        )
        # A provider continuation could bring older turns back into the request.
        return await super().prepare_request(state, window, tool_definitions=tool_definitions, transcript=None)
