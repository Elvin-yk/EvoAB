"""Reconstruct a run as a causal, replayable sequence of steps.

A run directory records three independent streams:

* ``codex_responses/exchange_NNNN``: every model request the agent made, with
  the agent-side request (``request.codex.json.gz``), the request actually sent
  to the provider, the response stream, timing, retries and token usage;
* ``agent/rounds.jsonl``: native Agent iterations, tool calls, results and usage;
* ``trajectory.jsonl``: agent and tool events, including EvoAB robot tool
  executions (queue, start, result, finish);
* ``monitor_frames.jsonl`` plus ``telemetry/trace.jsonl``: published camera
  snapshots with robot state, and spans for service calls.

This module joins them into one timeline. Fixed harness stages (deployment,
initial observation, prompt assembly) come first. Each model request becomes a
*round*: why it was sent (the input items that were new since the previous
request), what it cost, and what it returned. Each tool call the model made is
linked to its execution and to the later round whose input contains its result,
so every output can be followed to where it was used.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evoab.records.artifacts.discovery import recording_only
from evoab.records.artifacts.trajectory import read_run_records
from evoab.records.artifacts.usage import LLM_CALLS_FILE, collect_run_accounting, normalize_usage, read_run_calls, sum_usages

EXCHANGES = "codex_responses"
#: Tool namespace under which EvoAB registers its robot tools with Codex.
ROBOT_NAMESPACE = "mcp__evoab"
#: Characters of text kept per item in the timeline payload (full text via the round detail).
EXCERPT = 1200
_WALL_TIME = re.compile(r"Wall time:? ([0-9.]+) seconds")
#: Marker Codex puts in the request that asks the model for a handoff summary.
COMPACTION_PROMPT = "CONTEXT CHECKPOINT COMPACTION"


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_gz_json(path: Path) -> Any:
    try:
        return json.loads(gzip.open(path).read())
    except (OSError, ValueError, EOFError):
        return None


def _jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return records
    for line in lines:
        try:
            records.append(json.loads(line))
        except ValueError:
            continue  # the last line of a live run may be partial
    return records


_BASE64 = re.compile(r"[A-Za-z0-9+/]{400,}={0,2}")


def _scrub(text: str) -> str:
    """Replace inline base64 payloads (e.g. images inside script output) with a size marker."""
    return _BASE64.sub(lambda m: f"‹base64 数据 {len(m.group(0)) * 3 // 4 // 1024} KB›", text)


def _clip(text: str, limit: int = EXCERPT) -> tuple[str, bool]:
    return (text, False) if len(text) <= limit else (text[:limit], True)


# -- items --------------------------------------------------------------------


def _image_ref(part: dict[str, Any]) -> str | None:
    url = part.get("image_url")
    if isinstance(url, dict):
        return url.get("$evoab_image")
    return None


def _content_parts(content: Any) -> tuple[str, list[str], int]:
    """Text, run-relative image paths and inline image count of a content value."""
    if isinstance(content, str):
        return content, [], 0
    texts, images, inline = [], [], 0
    for part in content or []:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in ("input_text", "output_text", "text", "summary_text"):
            texts.append(str(part.get("text", "")))
        elif kind in ("input_image", "image_url", "image"):
            ref = _image_ref(part)
            if ref:
                images.append(ref)
            else:
                inline += 1
    return "\n".join(texts), images, inline


def _tool_names(tools: list[dict[str, Any]], prefix: str = "") -> list[str]:
    names = []
    for tool in tools:
        if tool.get("tools"):
            names += _tool_names(tool["tools"], f"{tool.get('name')}." if tool.get("name") not in ("functions", None) else "")
        else:
            names.append(prefix + str(tool.get("name")))
    return names


def item_key(item: dict[str, Any]) -> str:
    """Stable identity of a conversation item across requests."""
    if item.get("id"):
        return str(item["id"])
    if item.get("call_id"):
        return f"{item.get('type')}:{item['call_id']}"
    return "h:" + str(hash(json.dumps(item, sort_keys=True, ensure_ascii=False)))


def describe_item(item: dict[str, Any], full: bool = False) -> dict[str, Any]:
    """A display form of one Responses item: who produced it and what it carries."""
    kind = item.get("type", "message")
    out: dict[str, Any] = {"key": item_key(item), "type": kind}
    text, images, inline = "", [], 0
    if kind == "message":
        out["role"] = item.get("role")
        text, images, inline = _content_parts(item.get("content"))
    elif kind == "reasoning":
        text, _, _ = _content_parts(item.get("summary"))
        out["encrypted"] = bool(item.get("encrypted_content"))
    elif kind in ("function_call", "custom_tool_call"):
        out.update(call_id=item.get("call_id"), name=item.get("name"), namespace=item.get("namespace"))
        text = str(item.get("arguments") or item.get("input") or "")
    elif kind == "additional_tools":
        out["role"] = item.get("role")
        names = _tool_names(item.get("tools") or [])
        text = "工具清单（" + str(len(names)) + "）：" + ", ".join(names)
    elif kind in ("function_call_output", "custom_tool_call_output"):
        out["call_id"] = item.get("call_id")
        text, images, inline = _content_parts(item.get("output"))
    else:
        text = json.dumps(item, ensure_ascii=False)[:EXCERPT * 4]
    text = _scrub(text)
    out["chars"] = len(text)
    if full:
        out["text"] = text
    else:
        out["text"], out["truncated"] = _clip(text)
    out["images"] = images
    out["inline_images"] = inline
    return out


# -- exchanges ----------------------------------------------------------------


def _response_output(directory: Path) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Output items and usage of a recorded response stream (Responses SSE)."""
    try:
        raw = gzip.open(directory / "response.codex.body.gz").read().decode("utf-8", errors="replace")
    except (OSError, EOFError):
        return [], None
    done: list[dict[str, Any]] = []
    for line in raw.splitlines():
        if not line.startswith("data:"):
            continue
        try:
            event = json.loads(line[5:])
        except ValueError:
            continue
        if event.get("type") == "response.completed":
            response = event.get("response") or {}
            return list(response.get("output") or []), response.get("usage")
        if event.get("type") == "response.output_item.done" and isinstance(event.get("item"), dict):
            done.append(event["item"])
    return done, None


@dataclass
class Exchange:
    """What one model request needs for the timeline, without its full payload.

    Requests repeat the whole conversation, so keeping them would grow with the
    square of the run length. Items are described once per run in ``RunItems``
    and an exchange keeps only their keys.
    """

    name: str
    meta: dict[str, Any]
    model: str | None
    effort: str | None
    instructions_chars: int
    tool_count: int
    item_keys: list[str]
    output: list[dict[str, Any]]


@dataclass
class RunItems:
    """Per-run cache: parsed exchanges and every distinct conversation item."""

    exchanges: dict[str, tuple[float, Exchange]]
    items: dict[str, dict[str, Any]]


_runs: dict[str, RunItems] = {}


def _cache_for(run_dir: Path) -> RunItems:
    key = str(run_dir.resolve())
    if key not in _runs:
        if len(_runs) > 16:
            _runs.pop(next(iter(_runs)))
        _runs[key] = RunItems({}, {})
    return _runs[key]


def load_exchange(directory: Path, cache: RunItems) -> Exchange | None:
    """Parse one exchange once (re-read only while its meta.json is changing)."""
    meta_path = directory / "meta.json"
    try:
        stamp = meta_path.stat().st_mtime
    except OSError:
        return None
    cached = cache.exchanges.get(directory.name)
    if cached and cached[0] == stamp:
        return cached[1]
    meta = _read_json(meta_path) or {}
    request = _read_gz_json(directory / "request.codex.json.gz") or {}
    output, usage = _response_output(directory)
    if usage and not meta.get("usage"):
        meta["usage"] = usage
    meta.pop("response_headers", None)
    keys = []
    tool_count = len(request.get("tools") or [])
    for item in request.get("input") or []:
        key = item_key(item)
        keys.append(key)
        if key not in cache.items:
            cache.items[key] = describe_item(item)
        if item.get("type") == "additional_tools":
            tool_count += len(_tool_names(item.get("tools") or []))
    exchange = Exchange(directory.name, meta, request.get("model"), (request.get("reasoning") or {}).get("effort"),
                        len(request.get("instructions") or ""), tool_count, keys, output)
    cache.exchanges[directory.name] = (stamp, exchange)
    return exchange


def load_exchanges(run_dir: Path) -> tuple[list[Exchange], dict[str, dict[str, Any]]]:
    cache = _cache_for(run_dir)
    exchanges = []
    for directory in sorted((run_dir / EXCHANGES).glob("exchange_*")):
        exchange = load_exchange(directory, cache)
        if exchange is not None:
            exchanges.append(exchange)
    return exchanges, cache.items


def _usage(meta: dict[str, Any]) -> dict[str, int]:
    normalized = normalize_usage(meta.get("usage"), requests=0)
    return {
        "input": normalized["input_tokens"],
        "cached": normalized["cached_input_tokens"],
        "cache_write": normalized["cache_write_tokens"],
        "uncached": normalized["uncached_input_tokens"],
        "output": normalized["output_tokens"],
        "reasoning": normalized["reasoning_tokens"],
        "estimated": normalized["estimated_tokens"],
        "total": normalized["total_tokens"],
    }


# -- tool executions ----------------------------------------------------------


def _robot_executions(events: list[dict[str, Any]], *, native: bool = False) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """EvoAB tool executions by their transport id, and agent call id → transport id."""
    executions: dict[str, dict[str, Any]] = {}
    links: dict[str, str] = {}
    for event in events:
        kind = event.get("type")
        if kind == "AgentActivity" and event.get("transport_call_id") and event.get("item_id"):
            links[str(event["item_id"])] = str(event["transport_call_id"])
        call_id = event.get("call_id") or (event.get("execution_id") if native else None)
        if not call_id or kind not in ("ToolCall", "ToolExecution", "ToolResult"):
            continue
        record = executions.setdefault(str(call_id), {"transport_id": call_id, "name": event.get("tool_name")})
        if kind == "ToolCall":
            record["called_at"] = event.get("timestamp")
        elif kind == "ToolExecution":
            record[f"{event.get('phase')}_at"] = event.get("timestamp")
            if "arguments" in event:
                record["arguments"] = event["arguments"]
            record["resource"] = event.get("resource")
            if event.get("phase") == "finished":
                record["success"] = event.get("success")
        elif kind == "ToolResult":
            record["arguments"] = event.get("arguments") or record.get("arguments")
            record["output"] = event.get("output")
            record["success"] = event.get("success", record.get("success"))
            record["result_at"] = event.get("timestamp")
    return executions, links


def _agent_activity(events: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Start/finish times the agent runtime reported for each of its call ids."""
    times: dict[str, dict[str, float]] = {}
    for event in events:
        if event.get("type") == "AgentActivity" and event.get("item_id"):
            phase = event.get("kind", "")
            if phase in ("tool_started", "tool_completed", "tool_failed"):
                times.setdefault(str(event["item_id"]), {})[phase] = event.get("timestamp")
    return times


def _spans(run_dir: Path) -> list[dict[str, Any]]:
    spans = []
    for span in _jsonl(run_dir / "telemetry" / "trace.jsonl"):
        if span.get("kind") != "span" or span.get("start_wall_ns") is None:
            continue
        start = span["start_wall_ns"] / 1e9
        attrs = span.get("attributes") or {}
        target = attrs.get("url") or attrs.get("path") or ""
        spans.append({"name": span.get("name"), "start": start, "end": start + (span.get("duration_ns") or 0) / 1e9,
                      "method": attrs.get("method"), "target": re.sub(r"^https?://[^/]+", "", str(target))})
    return spans


def _service_calls(spans: list[dict[str, Any]], start: float | None, end: float | None) -> dict[str, Any]:
    """Environment service requests made while one robot tool executed."""
    if start is None or end is None:
        return {}
    counts: dict[str, dict[str, float]] = {}
    for span in spans:
        if span["name"] != "rpc.client" or span["start"] < start - 0.01 or span["end"] > end + 0.01:
            continue
        if "/chat/completions" in span["target"] or "/responses" in span["target"]:
            continue
        key = f"{span['method']} {re.sub(r'/[0-9a-f]{16,}', '/<id>', span['target'])}"
        entry = counts.setdefault(key, {"count": 0, "seconds": 0.0})
        entry["count"] += 1
        entry["seconds"] = round(entry["seconds"] + span["end"] - span["start"], 3)
    return counts


def _robot_summary(output: Any) -> dict[str, Any]:
    """The robot facts a reader looks for first in an EvoAB tool result."""
    if not isinstance(output, dict):
        return {}
    state = output.get("state") or {}
    feedback = output.get("feedback") or {}
    arms = {}
    for name, arm in ((state.get("arms") or {}).items()):
        pose = (arm.get("control_pose") or {}).get("position")
        quat = (arm.get("control_pose") or {}).get("quaternion")
        joints = arm.get("joints")
        arms[name] = {
            "position": pose,
            "quaternion": quat,
            "joints": list(joints) if isinstance(joints, list) else None,
            "gripper": arm.get("gripper"),
        }
    errors = {}
    for name, arm in ((feedback.get("arms") or {}).items()):
        errors[name] = {
            k: arm.get(k)
            for k in (
                "position_error_m",
                "orientation_error_rad",
                "pose_reached",
                "target_position",
                "actual_position",
                "target_joints",
                "actual_joints",
                "joint_error_rad",
                "target_gripper",
                "opening_status",
            )
        }
    return {
        "native_steps": state.get("native_steps"),
        "ended": state.get("ended"),
        "remaining_steps": output.get("remaining_steps"),
        "steps_executed": feedback.get("steps_executed"),
        "representation": feedback.get("representation") or output.get("representation"),
        "requested_rows": feedback["requested_rows"] if "requested_rows" in feedback else output.get("requested_rows"),
        "executed_rows": feedback["executed_rows"] if "executed_rows" in feedback else output.get("executed_rows"),
        "safety_clamped": feedback.get("safety_clamped") if "safety_clamped" in feedback else output.get("safety_clamped"),
        "stop_reason": feedback.get("stop_reason"),
        "pose_reached": feedback.get("pose_reached"),
        "arms": arms,
        "arm_feedback": errors,
        "rows": feedback.get("rows") if isinstance(feedback.get("rows"), list) else None,
        "snapshot_id": output.get("snapshot_id"),
        "cameras": output.get("image_cameras"),
        "error": output.get("error"),
    }


# -- frames -------------------------------------------------------------------


def _frame_arms(state: dict[str, Any] | None) -> dict[str, Any]:
    """Per-arm end-effector pose, joint angles, and gripper reading from a snapshot state."""
    arms = {}
    for name, arm in ((state or {}).get("arms") or {}).items():
        if not isinstance(arm, dict):
            continue
        control_pose = arm.get("control_pose") or {}
        pose = control_pose.get("position")
        quat = control_pose.get("quaternion")
        joints = arm.get("joints")
        arms[name] = {
            "position": list(pose) if isinstance(pose, list) else None,
            "quaternion": list(quat) if isinstance(quat, list) else None,
            "joints": [float(v) for v in joints] if isinstance(joints, list) else None,
            "gripper": arm.get("gripper"),
            "gripper_command": arm.get("gripper_command"),
        }
    return arms


def _arm_joint_names(
    result: dict[str, Any] | None,
    deployment: dict[str, Any],
    events: list[dict[str, Any]],
) -> dict[str, list[str]]:
    """Resolve per-arm joint names from episode identity, deployment, or SessionOpened event."""
    sources = [
        ((result or {}).get("episode_identity") or {}).get("environment"),
        (deployment.get("environment") if isinstance(deployment, dict) else None),
        ((deployment.get("episode_identity") or {}).get("environment") if isinstance(deployment, dict) else None),
    ]
    for ev in events:
        if ev.get("type") == "SessionOpened":
            desc = ev.get("description") or {}
            sources.append(desc.get("environment") if isinstance(desc, dict) else None)
            sources.append(ev.get("environment"))
            break
    joint_names: dict[str, list[str]] = {}
    for env in sources:
        if not isinstance(env, dict):
            continue
        for arm in env.get("arms") or []:
            if not isinstance(arm, dict) or not arm.get("name"):
                continue
            names = arm.get("joint_names")
            if isinstance(names, list) and names and arm["name"] not in joint_names:
                joint_names[str(arm["name"])] = [str(n) for n in names]
    return joint_names


def _finite_floats(values: Any) -> list[float] | None:
    """Return a list of finite floats when ``values`` is a non-empty numeric list, else None."""
    if not isinstance(values, list) or not values:
        return None
    out: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return None
        out.append(float(v))
    return out


def _latest_measured_position(
    samples_by_key: dict[tuple[int, int], dict[str, Any]],
    arm_name: str,
    max_step: int | None,
) -> list[float] | None:
    """Find the most recent measured 3D position for ``arm_name`` at or before ``max_step``."""
    best_step = -1
    best_pos: list[float] | None = None
    for sample in samples_by_key.values():
        s_step = sample["step"]
        if max_step is not None and s_step > max_step:
            continue
        pos = ((sample.get("arms") or {}).get(arm_name) or {}).get("position")
        if isinstance(pos, list) and len(pos) >= 3 and s_step >= best_step:
            best_step = s_step
            best_pos = [float(v) for v in pos[:3]]
    return best_pos


def _legacy_chunk_targets(
    *,
    actions: list[Any],
    representation: str | None,
    arm_st: dict[str, Any],
    arm_order: list[str],
    samples_by_key: dict[tuple[int, int], dict[str, Any]],
    call_id: str,
    round_idx: int | None,
    end_step: int,
    steps_exec: int | None,
    t_fin: Any,
    clamped: bool,
    stop_reason: Any,
    note_arm: Callable[[str], None],
) -> list[dict[str, Any]]:
    """Recover per-row targets from legacy ``move_chunk`` ``arguments.actions``.

    Older runs pre-date ``feedback.rows``. When ``safety_clamped`` is False,
    the requested rows match what was dispatched; when ``safety_clamped`` is
    True, the post-clamp pose/joint targets cannot be reconstructed from
    arguments alone, so pre-clamp values are recorded under ``requested_*``
    while leaving dispatched ``target_position`` / ``target_joints`` and error
    metrics unset (gripper openings are never clamped by pose/joint limits).
    """
    rep = str(representation or "").strip()
    if rep not in ("abs_eef", "delta_eef", "joint_abs"):
        return []
    n_exec = len(actions) if steps_exec is None else max(0, steps_exec)
    exec_actions = actions[:n_exec]
    if not exec_actions:
        return []

    default_arm = next(iter(arm_st.keys()), None) or (arm_order[0] if arm_order else "arm")
    start_step = max(0, end_step - len(exec_actions))

    # Index measured samples by step for exact-step actual lookups.
    measured_by_step: dict[int, dict[str, Any]] = {}
    for sample in samples_by_key.values():
        measured_by_step[sample["step"]] = sample.get("arms") or {}

    delta_cursor: dict[str, list[float] | None] = {}
    parsed: list[dict[str, Any]] = []
    for idx, raw_row in enumerate(exec_actions):
        rstep = start_step + idx + 1
        if isinstance(raw_row, dict):
            row_map = {str(k): v for k, v in raw_row.items() if isinstance(v, list)}
        elif isinstance(raw_row, list):
            row_map = {default_arm: raw_row}
        else:
            continue

        is_final = idx == len(exec_actions) - 1
        step_measured = measured_by_step.get(rstep) or {}
        for arm_name, vec in row_map.items():
            nums = _finite_floats(vec)
            if not nums:
                continue
            note_arm(arm_name)

            req_pos: list[float] | None = None
            req_joints: list[float] | None = None
            req_grip: float | None = None
            if rep == "abs_eef":
                if len(nums) < 8:
                    continue
                req_pos = nums[:3]
                req_grip = nums[7]
            elif rep == "delta_eef":
                if len(nums) < 7:
                    continue
                if arm_name not in delta_cursor:
                    delta_cursor[arm_name] = _latest_measured_position(samples_by_key, arm_name, start_step)
                base_pos = delta_cursor[arm_name]
                if base_pos is not None:
                    req_pos = [round(base_pos[j] + nums[j], 5) for j in range(3)]
                    delta_cursor[arm_name] = req_pos
                req_grip = nums[6]
            elif rep == "joint_abs":
                if len(nums) < 2:
                    continue
                req_joints = nums[:-1]
                req_grip = nums[-1]

            act_src = (arm_st.get(arm_name) or {}) if is_final else (step_measured.get(arm_name) or {})
            act_pos = act_src.get("position")
            act_joints = act_src.get("joints")
            act_grip = act_src.get("gripper")

            tgt_pos = None if clamped else req_pos
            tgt_joints = None if clamped else req_joints
            pos_err = None
            if tgt_pos is not None and isinstance(act_pos, list) and len(act_pos) >= 3:
                pos_err = round(
                    sum((float(a) - float(b)) ** 2 for a, b in zip(tgt_pos[:3], act_pos[:3])) ** 0.5,
                    5,
                )
            j_err = None
            if tgt_joints is not None and isinstance(act_joints, list) and len(tgt_joints) == len(act_joints) and tgt_joints:
                j_err = round(max(abs(float(a) - float(b)) for a, b in zip(tgt_joints, act_joints)), 5)

            parsed.append({
                "call_id": call_id,
                "round": round_idx,
                "name": "move_chunk",
                "representation": rep,
                "step": rstep,
                "start_step": max(0, rstep - 1),
                "t": t_fin,
                "arm": arm_name,
                "target_source": "requested",
                "target_position": tgt_pos,
                "requested_position": req_pos if clamped else None,
                "actual_position": [float(v) for v in act_pos[:3]] if isinstance(act_pos, list) and len(act_pos) >= 3 else None,
                "position_error_m": pos_err,
                "target_joints": tgt_joints,
                "requested_joints": req_joints if clamped else None,
                "actual_joints": [float(v) for v in act_joints] if isinstance(act_joints, list) and act_joints else None,
                "joint_error_rad": j_err,
                "target_gripper": req_grip,
                "actual_gripper": float(act_grip) if act_grip is not None else None,
                "clamped": clamped,
                "pose_reached": None,
                "stop_reason": stop_reason,
            })
    return parsed


def _motion_series(
    run_dir: Path,
    frames: list[dict[str, Any]],
    calls: list[dict[str, Any]],
    events: list[dict[str, Any]],
    result: dict[str, Any] | None,
    deployment: dict[str, Any],
) -> dict[str, Any]:
    """Build synchronized actual-vs-target pose, joint-angle, and gripper series for Studio."""
    joint_names = _arm_joint_names(result, deployment, events)
    arm_order: list[str] = list(joint_names.keys())

    def _note_arm(name: str) -> None:
        if name and name not in arm_order:
            arm_order.append(name)

    # 1. Actual measured samples from frames (and Step 0 initial_observation.json when needed).
    samples_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    for idx, frame in enumerate(frames):
        arms_data = frame.get("arms") or {}
        if not arms_data:
            continue
        step = frame.get("steps")
        if step is None:
            continue
        step_int = int(step)
        clean_arms: dict[str, Any] = {}
        for name, arm in arms_data.items():
            if not isinstance(arm, dict):
                continue
            pos = arm.get("position")
            joints = arm.get("joints")
            if not (isinstance(pos, list) and len(pos) >= 3) and not (isinstance(joints, list) and joints):
                continue
            _note_arm(name)
            clean_arms[name] = {
                "position": [float(v) for v in pos[:3]] if isinstance(pos, list) and len(pos) >= 3 else None,
                "joints": [float(v) for v in joints] if isinstance(joints, list) and joints else None,
                "gripper": float(arm["gripper"]) if arm.get("gripper") is not None else None,
            }
        if not clean_arms:
            continue
        t_val = frame.get("t")
        key = (step_int, idx)
        samples_by_key[key] = {
            "step": step_int,
            "t": t_val,
            "frame_idx": idx,
            "arms": clean_arms,
        }

    # Include Step 0 initial_observation.json if frames don't already cover step 0.
    has_step_zero = any(s["step"] == 0 for s in samples_by_key.values())
    if not has_step_zero:
        init_obs = _read_contained_json(run_dir, "initial_observation.json")
        if isinstance(init_obs, dict) and isinstance(init_obs.get("state"), dict):
            init_arms = _frame_arms(init_obs["state"])
            clean_init = {}
            for name, arm in init_arms.items():
                pos = arm.get("position")
                joints = arm.get("joints")
                if not (isinstance(pos, list) and len(pos) >= 3) and not (isinstance(joints, list) and joints):
                    continue
                _note_arm(name)
                clean_init[name] = {
                    "position": [float(v) for v in pos[:3]] if isinstance(pos, list) and len(pos) >= 3 else None,
                    "joints": [float(v) for v in joints] if isinstance(joints, list) and joints else None,
                    "gripper": float(arm["gripper"]) if arm.get("gripper") is not None else None,
                }
            if clean_init:
                step0 = int((init_obs.get("state") or {}).get("native_steps") or 0)
                samples_by_key[(step0, -1)] = {
                    "step": step0,
                    "t": init_obs.get("captured_at"),
                    "frame_idx": 0 if (frames and frames[0].get("steps") == step0) else None,
                    "arms": clean_init,
                }

    # 2. Commanded targets vs actual outcomes from every move / move_chunk call (including run_code nested calls).
    flat_calls: list[tuple[dict[str, Any], int | None]] = []
    for call in calls:
        flat_calls.append((call, call.get("round")))
        for nested in call.get("nested") or []:
            if isinstance(nested, dict):
                flat_calls.append((nested, call.get("round")))

    targets: list[dict[str, Any]] = []
    seen_steps = {s["step"] for s in samples_by_key.values()}
    synth_idx = 1_000_000

    for call, round_idx in flat_calls:
        cname = call.get("name")
        if cname not in ("move", "move_chunk"):
            continue
        robot = call.get("robot") or {}
        args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
        end_step = robot.get("native_steps")
        steps_exec = robot.get("steps_executed") or robot.get("executed_rows") or 0
        start_step = max(0, int(end_step) - int(steps_exec)) if end_step is not None else None
        t_fin = call.get("finished_at") or call.get("started_at")
        call_id = call.get("call_id") or call.get("transport_id") or ""

        # Prefer per-step row trace for move_chunk when available.
        rows = robot.get("rows")
        if cname == "move_chunk" and isinstance(rows, list) and rows:
            for row in rows:
                if not isinstance(row, dict):
                    continue
                rstep = row.get("step")
                if rstep is None:
                    continue
                rstep_int = int(rstep)
                row_arms = row.get("arms") or {}
                sample_arms: dict[str, Any] = {}
                for arm_name, ainfo in row_arms.items():
                    if not isinstance(ainfo, dict):
                        continue
                    _note_arm(arm_name)
                    act_pos = ainfo.get("actual_position")
                    act_j = ainfo.get("actual_joints")
                    if (isinstance(act_pos, list) and len(act_pos) >= 3) or (isinstance(act_j, list) and act_j):
                        sample_arms[arm_name] = {
                            "position": [float(v) for v in act_pos[:3]] if isinstance(act_pos, list) and len(act_pos) >= 3 else None,
                            "joints": [float(v) for v in act_j] if isinstance(act_j, list) and act_j else None,
                            "gripper": float(ainfo["actual_gripper"]) if ainfo.get("actual_gripper") is not None else None,
                        }
                    targets.append({
                        "call_id": call_id,
                        "round": round_idx,
                        "name": cname,
                        "representation": robot.get("representation"),
                        "step": rstep_int,
                        "start_step": max(0, rstep_int - 1),
                        "t": t_fin,
                        "arm": arm_name,
                        "target_source": "dispatched",
                        "target_position": ainfo.get("target_position"),
                        "actual_position": act_pos,
                        "position_error_m": ainfo.get("position_error_m"),
                        "target_joints": ainfo.get("target_joints"),
                        "actual_joints": act_j,
                        "joint_error_rad": ainfo.get("joint_error_rad"),
                        "target_gripper": ainfo.get("target_gripper"),
                        "actual_gripper": ainfo.get("actual_gripper"),
                        "clamped": bool(row.get("clamped")),
                        "pose_reached": None,
                        "stop_reason": robot.get("stop_reason"),
                    })
                if sample_arms and rstep_int not in seen_steps:
                    seen_steps.add(rstep_int)
                    synth_idx += 1
                    samples_by_key[(rstep_int, synth_idx)] = {
                        "step": rstep_int,
                        "t": t_fin,
                        "frame_idx": None,
                        "arms": sample_arms,
                    }
            continue

        # Legacy move_chunk without per-row feedback or feedback target fields: parse arguments.actions.
        arm_fb = robot.get("arm_feedback") or {}
        arm_st = robot.get("arms") or {}
        has_fb_targets = any(
            isinstance(fb, dict) and (
                fb.get("target_position") is not None
                or fb.get("target_joints") is not None
                or fb.get("target_gripper") is not None
            )
            for fb in arm_fb.values()
        )
        raw_actions = args.get("actions")
        if cname == "move_chunk" and not has_fb_targets and isinstance(raw_actions, list) and raw_actions and end_step is not None:
            end_step_int = int(end_step)
            raw_exec_count = robot.get("executed_rows")
            if raw_exec_count is None:
                raw_exec_count = robot.get("steps_executed")
            legacy_targets = _legacy_chunk_targets(
                actions=raw_actions,
                representation=robot.get("representation"),
                arm_st=arm_st,
                arm_order=arm_order,
                samples_by_key=samples_by_key,
                call_id=call_id,
                round_idx=round_idx,
                end_step=end_step_int,
                steps_exec=int(raw_exec_count) if raw_exec_count is not None else None,
                t_fin=t_fin,
                clamped=bool(robot.get("safety_clamped")),
                stop_reason=robot.get("stop_reason"),
                note_arm=_note_arm,
            )
            targets.extend(legacy_targets)
            sample_arms = {}
            for arm_name, st_a in arm_st.items():
                if not isinstance(st_a, dict):
                    continue
                act_pos = st_a.get("position")
                act_joints = st_a.get("joints")
                act_grip = st_a.get("gripper")
                if (isinstance(act_pos, list) and len(act_pos) >= 3) or (isinstance(act_joints, list) and act_joints):
                    _note_arm(arm_name)
                    sample_arms[arm_name] = {
                        "position": [float(v) for v in act_pos[:3]] if isinstance(act_pos, list) and len(act_pos) >= 3 else None,
                        "joints": [float(v) for v in act_joints] if isinstance(act_joints, list) and act_joints else None,
                        "gripper": float(act_grip) if act_grip is not None else None,
                    }
            if sample_arms and end_step_int not in seen_steps:
                seen_steps.add(end_step_int)
                synth_idx += 1
                samples_by_key[(end_step_int, synth_idx)] = {
                    "step": end_step_int,
                    "t": t_fin,
                    "frame_idx": None,
                    "arms": sample_arms,
                }
            continue

        # Standard move (or move_chunk with final feedback target fields): extract per-arm target vs actual.
        arg_targets: dict[str, dict[str, Any]] = {}
        raw_arg_targets = args.get("targets")
        if isinstance(raw_arg_targets, list):
            for entry in raw_arg_targets:
                if isinstance(entry, dict):
                    aname = str(entry.get("arm") or (arm_order[0] if arm_order else "arm"))
                    arg_targets[aname] = entry
        elif isinstance(raw_arg_targets, dict):
            for aname, entry in raw_arg_targets.items():
                if isinstance(entry, dict):
                    arg_targets[str(aname)] = entry

        arm_keys = list(dict.fromkeys([*arm_fb.keys(), *arg_targets.keys(), *arm_st.keys()]))
        if not arm_keys or end_step is None:
            continue
        end_step_int = int(end_step)
        sample_arms = {}
        for arm_name in arm_keys:
            fb_a = arm_fb.get(arm_name) or {}
            st_a = arm_st.get(arm_name) or {}
            arg_a = arg_targets.get(arm_name) or {}
            tgt_pos = fb_a.get("target_position")
            if tgt_pos is None:
                raw_pose = arg_a.get("pose")
                if isinstance(raw_pose, list) and len(raw_pose) >= 3:
                    tgt_pos = [float(v) for v in raw_pose[:3]]
                elif isinstance(raw_pose, dict) and isinstance(raw_pose.get("position"), list) and len(raw_pose["position"]) >= 3:
                    tgt_pos = [float(v) for v in raw_pose["position"][:3]]
                elif isinstance(arg_a.get("position"), list) and len(arg_a["position"]) >= 3:
                    tgt_pos = [float(v) for v in arg_a["position"][:3]]
            tgt_joints = fb_a.get("target_joints")
            if tgt_joints is None and isinstance(arg_a.get("joints"), list) and arg_a["joints"]:
                tgt_joints = [float(v) for v in arg_a["joints"]]
            tgt_grip = fb_a.get("target_gripper")
            if tgt_grip is None and arg_a.get("gripper") is not None:
                raw_g = arg_a.get("gripper")
                if isinstance(raw_g, str):
                    g_key = raw_g.strip().lower()
                    tgt_grip = 1.0 if g_key == "open" else (0.0 if g_key in ("close", "closed") else None)
                else:
                    tgt_grip = raw_g
            act_pos = fb_a.get("actual_position") or st_a.get("position")
            act_joints = fb_a.get("actual_joints") or st_a.get("joints")
            act_grip = st_a.get("gripper")
            pos_err = fb_a.get("position_error_m")
            if pos_err is None and isinstance(tgt_pos, list) and isinstance(act_pos, list) and len(tgt_pos) >= 3 and len(act_pos) >= 3:
                pos_err = round(
                    sum((float(a) - float(b)) ** 2 for a, b in zip(tgt_pos[:3], act_pos[:3])) ** 0.5,
                    5,
                )
            j_err = fb_a.get("joint_error_rad")
            if j_err is None and isinstance(tgt_joints, list) and isinstance(act_joints, list) and len(tgt_joints) == len(act_joints) and tgt_joints:
                j_err = round(max(abs(float(a) - float(b)) for a, b in zip(tgt_joints, act_joints)), 5)
            _note_arm(arm_name)
            if (isinstance(act_pos, list) and len(act_pos) >= 3) or (isinstance(act_joints, list) and act_joints):
                sample_arms[arm_name] = {
                    "position": [float(v) for v in act_pos[:3]] if isinstance(act_pos, list) and len(act_pos) >= 3 else None,
                    "joints": [float(v) for v in act_joints] if isinstance(act_joints, list) and act_joints else None,
                    "gripper": float(act_grip) if act_grip is not None else None,
                }
            if tgt_pos is not None or tgt_joints is not None or tgt_grip is not None:
                from_fb = (
                    fb_a.get("target_position") is not None
                    or fb_a.get("target_joints") is not None
                    or fb_a.get("target_gripper") is not None
                )
                targets.append({
                    "call_id": call_id,
                    "round": round_idx,
                    "name": cname,
                    "representation": robot.get("representation"),
                    "step": end_step_int,
                    "start_step": start_step,
                    "t": t_fin,
                    "arm": arm_name,
                    "target_source": "dispatched" if from_fb else "requested",
                    "target_position": [float(v) for v in tgt_pos[:3]] if isinstance(tgt_pos, list) and len(tgt_pos) >= 3 else None,
                    "actual_position": [float(v) for v in act_pos[:3]] if isinstance(act_pos, list) and len(act_pos) >= 3 else None,
                    "position_error_m": float(pos_err) if pos_err is not None else None,
                    "target_joints": [float(v) for v in tgt_joints] if isinstance(tgt_joints, list) and tgt_joints else None,
                    "actual_joints": [float(v) for v in act_joints] if isinstance(act_joints, list) and act_joints else None,
                    "joint_error_rad": float(j_err) if j_err is not None else None,
                    "target_gripper": float(tgt_grip) if not isinstance(tgt_grip, bool) and isinstance(tgt_grip, (int, float)) else None,
                    "actual_gripper": float(act_grip) if act_grip is not None else None,
                    "clamped": bool(robot.get("safety_clamped")),
                    "pose_reached": fb_a.get("pose_reached") if "pose_reached" in fb_a else robot.get("pose_reached"),
                    "stop_reason": robot.get("stop_reason"),
                })
        if sample_arms and end_step_int not in seen_steps:
            seen_steps.add(end_step_int)
            synth_idx += 1
            samples_by_key[(end_step_int, synth_idx)] = {
                "step": end_step_int,
                "t": t_fin,
                "frame_idx": None,
                "arms": sample_arms,
            }

    samples = [samples_by_key[k] for k in sorted(samples_by_key)]
    # Fill missing joint_names with generic J1..Jn when samples have joints.
    for arm_name in arm_order:
        if arm_name not in joint_names:
            first_j = next(
                (s["arms"][arm_name]["joints"] for s in samples
                 if arm_name in s["arms"] and s["arms"][arm_name].get("joints")),
                None,
            )
            if first_j:
                joint_names[arm_name] = [f"J{i + 1}" for i in range(len(first_j))]

    targets.sort(key=lambda item: (item["step"], item["t"] or 0.0))
    return {
        "arms": arm_order,
        "joint_names": joint_names,
        "samples": samples,
        "targets": targets,
    }


def _safe_run_relpath(run_dir: Path, candidate: str) -> str | None:
    """Resolve a run-local path (relative or absolute inside run_dir) to a safe run-relative POSIX path."""
    if not isinstance(candidate, str) or not candidate:
        return None
    root = run_dir.resolve()
    raw = Path(candidate)
    if not raw.is_absolute() and ".." in raw.parts:
        return None
    path = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        if raw.is_absolute() and "environment" in raw.parts:
            idx = raw.parts.index("environment")
            relocated = (root / Path(*raw.parts[idx:])).resolve()
            if relocated.is_relative_to(root) and relocated.is_file():
                return relocated.relative_to(root).as_posix()
        return None
    return path.relative_to(root).as_posix()


def sampled_image_map(run_dir: Path, events: list[dict[str, Any]] | None = None) -> dict[int, dict[str, str]]:
    """Map sampled native_step -> verified run-relative camera paths from trajectory.jsonl."""
    rows = _jsonl(run_dir / "trajectory.jsonl") if events is None else events
    by_step: dict[int, dict[str, str]] = {}
    for event in rows:
        if event.get("type") != "observation_sampled":
            continue
        step = event.get("native_step")
        raw = event.get("image_paths")
        if step is None or not isinstance(raw, dict):
            continue
        cameras = {}
        for name, item in raw.items():
            rel = _safe_run_relpath(run_dir, item)
            if rel is not None:
                cameras[name] = rel
        if cameras:
            by_step[int(step)] = cameras
    return by_step


def _sampled_frames(run_dir: Path, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frames = []
    for event in events:
        if event.get("type") != "observation_sampled":
            continue
        raw = event.get("image_paths")
        if not isinstance(raw, dict):
            continue
        cameras = {}
        for name, item in raw.items():
            rel = _safe_run_relpath(run_dir, item)
            if rel is not None:
                cameras[name] = rel
        if not cameras:
            continue
        captured_at = event.get("captured_at") or event.get("timestamp")
        if captured_at is None:
            continue
        arms = {}
        snap_ref = event.get("snapshot_ref")
        snap_rel = _safe_run_relpath(run_dir, snap_ref) if isinstance(snap_ref, str) else None
        if snap_rel is not None:
            snap = _read_json(run_dir / snap_rel)
            if isinstance(snap, dict):
                arms = _frame_arms(snap.get("state"))
        frames.append({
            "t": captured_at,
            "cameras": cameras,
            "steps": event.get("native_step"),
            "event_seq": event.get("event_seq"),
            "state_version": None,
            "snapshot_id": None,
            "arms": arms,
        })
    frames.sort(key=lambda f: f["t"])
    return frames


def _frames(run_dir: Path, events: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Published snapshots: one entry per capture with every camera image."""
    frames = []
    for record in _jsonl(run_dir / "monitor_frames.jsonl"):
        cameras = {name: image.get("path") for name, image in (record.get("cameras") or {}).items()
                   if isinstance(image, dict) and image.get("path")}
        if not cameras or record.get("captured_at") is None:
            continue
        state = record.get("state") or {}
        frames.append({"t": record["captured_at"], "cameras": cameras, "steps": state.get("native_steps"),
                       "state_version": record.get("state_version"), "snapshot_id": record.get("snapshot_id"),
                       "arms": _frame_arms(state)})
    frames.sort(key=lambda f: f["t"])
    if not frames:
        rows = _jsonl(run_dir / "trajectory.jsonl") if events is None else events
        frames = _sampled_frames(run_dir, rows)
    return frames


# -- fixed stages -------------------------------------------------------------


def _contained_file(run_dir: Path, relative: str) -> Path | None:
    """Resolve ``relative`` inside ``run_dir``; refuse symlinks or paths escaping ``run_dir``."""
    if not relative or ".." in Path(relative).parts:
        return None
    try:
        root = run_dir.resolve()
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            return None
        return path
    except OSError:
        return None


def _read_contained_json(run_dir: Path, relative: str) -> Any:
    """Read a JSON artifact only when its resolved target stays inside ``run_dir``."""
    path = _contained_file(run_dir, relative)
    return _read_json(path) if path is not None else None


def _is_live(run_dir: Path, result: dict[str, Any] | None, monitor: dict[str, Any]) -> bool:
    """True while a run has neither finalized nor recorded a terminal supervisor/monitor state."""
    if result is not None or recording_only(run_dir, result):
        return False
    if monitor.get("finished_at") is not None:
        return False
    supervisor = _read_json(run_dir / "supervisor.json") or {}
    if supervisor.get("state") in (
        "finished", "cancelled", "deployment_failed", "environment_failed",
        "episode_timeout", "evaluator_failed",
    ):
        return False
    return True


def _resolve_live(
    run_dir: Path,
    result: dict[str, Any] | None,
    monitor: dict[str, Any],
    live: bool | Callable[[], bool] | None = None,
) -> bool:
    """Combine on-disk terminal markers with an optional lazy process-liveness check."""
    if not _is_live(run_dir, result, monitor):
        return False
    if live is None:
        return True
    if callable(live):
        try:
            return bool(live())
        except OSError:
            return False
    return bool(live)


def _tail_text(path: Path | None, *, lines: int = 14, max_chars: int = 2000) -> str:
    """Read the last lines of a UTF-8 log file without loading huge logs into memory."""
    if path is None:
        return ""
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > 65_536:
                handle.seek(size - 65_536)
            raw = handle.read()
    except OSError:
        return ""
    if size > 65_536 and b"\n" in raw:
        raw = raw.split(b"\n", 1)[1]
    text = raw.decode("utf-8", errors="replace")
    kept = [line for line in text.splitlines() if line.strip()][-lines:]
    joined = "\n".join(kept)
    return joined[-max_chars:] if len(joined) > max_chars else joined


def _prompt_preview(text: str, limit: int = 360) -> str:
    """Compact readable opening excerpt of an assembled prompt markdown file."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text.strip())
    if len(cleaned) <= limit:
        return cleaned
    cut = cleaned[:limit].rsplit(" ", 1)[0] if " " in cleaned[:limit] else cleaned[:limit]
    return cut.rstrip() + "…"


def _prompt_metadata(
    run_dir: Path,
    *,
    prompt_file: str = "effective_prompt.md",
    tools_file: str | None = "tools.json",
) -> dict[str, Any]:
    """Summarize assembled 3-layer prompt sections, size/excerpt and registered tool names on disk."""
    prompt_path = _contained_file(run_dir, prompt_file)
    exists = prompt_path is not None
    chars: int | None = None
    lines: int | None = None
    preview: str | None = None
    if prompt_path is not None:
        try:
            text = prompt_path.read_text(encoding="utf-8", errors="replace")
            chars = len(text)
            lines = text.count("\n") + 1
            preview = _prompt_preview(text)
        except OSError:
            exists = False
    sections_path = _contained_file(run_dir, "prompt_sections.json")
    raw_sections = _read_json(sections_path) if sections_path else None
    sections: list[dict[str, Any]] = []
    assembled_at: float | None = None
    if isinstance(raw_sections, dict):
        if isinstance(raw_sections.get("assembled_at"), (int, float)):
            assembled_at = float(raw_sections["assembled_at"])
        for entry in raw_sections.get("sections") or []:
            if not isinstance(entry, dict) or not entry.get("id"):
                continue
            sections.append({
                "id": str(entry["id"]),
                "title": str(entry.get("title") or entry["id"]),
                "chars": int(entry.get("chars") or len(str(entry.get("text") or ""))),
                "preview": _prompt_preview(str(entry.get("text") or ""), limit=220),
            })
    tools_path = _contained_file(run_dir, tools_file) if tools_file is not None else None
    raw_tools = _read_json(tools_path) if tools_path else None
    tool_names: list[str] = []
    if isinstance(raw_tools, list):
        for item in raw_tools:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or (item.get("function") or {}).get("name")
            if isinstance(name, str) and name:
                tool_names.append(name)
    initial_obs_path = _contained_file(run_dir, "initial_observation.json")
    initial_obs = _read_json(initial_obs_path) if initial_obs_path else None
    initial_cameras = list(initial_obs.get("image_cameras") or []) if isinstance(initial_obs, dict) else []
    return {
        "prompt_file": prompt_file if exists else None,
        "prompt_chars": chars,
        "prompt_lines": lines,
        "prompt_preview": preview,
        "assembled_at": assembled_at,
        "sections": sections,
        "tool_names": tool_names,
        "tool_count": len(tool_names),
        "initial_cameras": initial_cameras,
    }


def _deployment_summary(deployment: dict[str, Any]) -> dict[str, Any] | None:
    if not deployment:
        return None
    return {
        "image": deployment.get("image"),
        "runtime": deployment.get("runtime"),
        "container": deployment.get("container"),
        "state": deployment.get("state"),
        "url": deployment.get("url"),
        "started_at": deployment.get("started_at"),
        "container_started_at": deployment.get("container_started_at"),
        "ready_at": deployment.get("ready_at"),
        "failed_at": deployment.get("failed_at"),
        "error": deployment.get("error"),
    }


def _stages(run_dir: Path, events: list[dict[str, Any]], spans: list[dict[str, Any]],
            frames: list[dict[str, Any]], first_request: float | None,
            result: dict[str, Any] | None, *, live: bool = False) -> list[dict[str, Any]]:
    """Harness stages before the agent's first model request: deploy -> prompt -> Step 0 observe -> agent."""
    monitor = _read_json(run_dir / "monitor.json") or {}
    deployment = _read_json(run_dir / "deployment.json") or {}
    started = monitor.get("started_at") or deployment.get("started_at")
    service_up = next((s["start"] for s in spans if s["name"] == "rpc.client" and s["target"].endswith("/info")), None)
    opened = next((e.get("timestamp") for e in events if e.get("type") == "SessionOpened"), None)
    session = next((e.get("timestamp") for e in events if e.get("type") == "SessionStart"), None)
    initial = frames[0] if frames else None
    candidates = ("effective_prompt.md", "prompt_sections.json", "tools.json", "initial_observation.json")
    files = [name for name in candidates if _contained_file(run_dir, name) is not None]
    identity = deployment.get("identity") or {}
    deploy_state = deployment.get("state")
    deploy_start = deployment.get("started_at") or started
    deploy_end = deployment.get("ready_at") or service_up or opened
    if deploy_state == "failed":
        deploy_status = "failed"
    elif deploy_state == "ready" or deploy_end is not None or opened is not None or first_request is not None:
        deploy_status = "done"
    elif live:
        deploy_status = "running"
    elif deploy_state in ("preparing", "starting"):
        deploy_status = "interrupted"
    else:
        deploy_status = "pending"

    service_log_path = _contained_file(run_dir, "service.log")
    has_service_log = service_log_path is not None
    service_log_tail = (
        _tail_text(service_log_path)
        if has_service_log and deploy_status in ("running", "failed", "interrupted")
        else ""
    )
    runtime_name = deployment.get("runtime") or monitor.get("integration") or "环境"
    image_name = deployment.get("image")
    if image_name:
        if deploy_status == "running":
            deploy_summary = f"正在启动 {runtime_name} Docker 容器（{image_name}），等待环境服务就绪…"
        elif deploy_status == "failed":
            deploy_summary = f"{runtime_name} 容器启动失败：{deployment.get('error') or '请查看容器日志'}"
        elif deploy_status == "interrupted":
            deploy_summary = f"{runtime_name} 容器在启动完成前已中断（{image_name}）。"
        else:
            deploy_summary = f"Docker 容器启动 {runtime_name} 服务（{deployment.get('url') or '—'}），镜像 {image_name}。"
    else:
        deploy_summary = (
            f"在本机启动 {runtime_name} 服务（{deployment.get('url') or '—'}），"
            "校验回合身份（套件、任务、种子、初始状态）。"
        )

    prompt_meta = _prompt_metadata(run_dir, prompt_file="effective_prompt.md", tools_file="tools.json")
    prompt_ready = bool(prompt_meta["prompt_file"] or prompt_meta["tool_count"] or opened or first_request)
    prompt_status = "done" if prompt_ready else ("running" if live and deploy_status == "done" else "pending")
    prompt_at = prompt_meta.get("assembled_at") or opened
    if prompt_at is None and prompt_meta["prompt_file"]:
        prompt_path = _contained_file(run_dir, prompt_meta["prompt_file"])
        if prompt_path is not None:
            try:
                prompt_at = prompt_path.stat().st_mtime
            except OSError:
                prompt_at = None

    initial_obs_path = _contained_file(run_dir, "initial_observation.json")
    initial_obs_json = _read_json(initial_obs_path) if initial_obs_path else None
    observe_at = (
        float(initial_obs_json["captured_at"])
        if isinstance(initial_obs_json, dict) and isinstance(initial_obs_json.get("captured_at"), (int, float))
        else (initial["t"] if initial else None)
    )
    observe_done = bool(initial or isinstance(initial_obs_json, dict))
    observe_status = "done" if observe_done else ("running" if live and prompt_status == "done" else "pending")
    initial_cams = list(((initial or {}).get("cameras") or (initial or {}).get("images") or {}).keys())
    if not initial_cams and isinstance(initial_obs_json, dict):
        initial_cams = list(initial_obs_json.get("image_cameras") or [])
    observe_summary = (
        f"环境复位至 Step {(initial or {}).get('steps') if (initial or {}).get('steps') is not None else (initial or {}).get('step', 0)}，"
        f"采集 {len(initial_cams)} 路相机图像（{', '.join(initial_cams)}）与机械臂初始状态。"
        if observe_done else
        "组装完提示词与工具后，采集环境 Step 0 初始观测（多视角图像与机械臂位姿）。"
    )

    agent_at = session or first_request
    agent_status = "done" if agent_at is not None else ("running" if live and observe_status == "done" else "pending")

    stages = [
        {"id": "launch", "title": "启动运行", "origin": "code", "status": "done" if started else "pending", "at": started,
         "summary": "命令行解析配置，创建运行目录，开始记录。",
         "detail": {"config": (result or {}).get("config")}},
        {"id": "deploy", "title": "启动环境容器" if image_name else "启动环境服务", "origin": "code",
         "status": deploy_status, "at": deploy_start, "end": deploy_end,
         "summary": deploy_summary,
         "detail": {
             "url": deployment.get("url"),
             "runtime": deployment.get("runtime"),
             "image": image_name,
             "container": deployment.get("container"),
             "state": deploy_state,
             "error": deployment.get("error"),
             "expected": deployment.get("expected"),
             "protocol": identity.get("protocol_version"),
             "tool_schema": identity.get("tool_schema_version"),
             "has_service_log": has_service_log,
             "service_log_tail": service_log_tail or None,
         }},
        {"id": "prompt", "title": "组装提示词与工具", "origin": "code",
         "status": prompt_status, "at": prompt_at,
         "summary": "按 Benchmark / 本体 / 传感器三层结构组装系统提示词，并载入本次启用的工具清单。",
         "detail": prompt_meta,
         "files": [name for name in files if name != "initial_observation.json"]},
        {"id": "observe", "title": "采集 Step 0 初始观测", "origin": "code",
         "status": observe_status, "at": observe_at,
         "summary": observe_summary,
         "frame": initial,
         "detail": {"cameras": initial_cams, "arms": (initial or {}).get("arms")},
         "file": "initial_observation.json" if "initial_observation.json" in files else None},
        {"id": "agent", "title": "启动 Agent 会话", "origin": "runtime",
         "status": agent_status, "at": agent_at, "end": first_request,
         "summary": "Agent 载入三层系统提示词、用户指令与工具清单，开始模型调用。"},
    ]
    return stages


# -- the trace ----------------------------------------------------------------


def _identity(run_dir: Path, result: dict, monitor: dict) -> tuple[str | None, str | None]:
    manifest = _read_json(run_dir / "telemetry/run_manifest.json") or {}
    agent = manifest.get("agent_backend") or result.get("agent_backend")
    if not agent:
        if (
            (run_dir / "agent/rounds.jsonl").is_file()
            or (run_dir / "agent/live_state.json").is_file()
            or (run_dir / "agent").is_dir()
            or ((run_dir / "recipe.json").is_file() and not (run_dir / EXCHANGES).is_dir())
        ):
            agent = "native"
        elif (run_dir / EXCHANGES).is_dir():
            agent = "codex"
    return agent, result.get("model") or manifest.get("model") or monitor.get("model")


def _native_items(row: dict, *, full: bool = False) -> tuple[list[dict], list[dict]]:
    # The hook runs after tool dispatch. The assistant reply and following tool
    # messages were produced in this iteration, not sent to its model request.
    messages = row.get("input") or []
    split = next((i for i in reversed(range(len(messages))) if messages[i].get("role") == "assistant"),
                 len(messages))
    incoming = [describe_item(msg, full) for msg in messages[:split]]
    output = []
    if row.get("reasoning"):
        output.append({"type": "reasoning", "summary": row["reasoning"]})
    if row.get("content"):
        output.append({"role": "assistant", "content": row["content"]})
    for call in row.get("tool_calls") or []:
        output.append({"type": "function_call", "call_id": call.get("id"), "name": call.get("name"),
                       "arguments": json.dumps(call.get("arguments"), ensure_ascii=False)})
    return incoming, [describe_item(item, full) for item in output]


def _native_model_calls(run_dir: Path) -> tuple[list[dict], bool]:
    calls, intact = read_run_calls(run_dir, check_measurements=False)
    primary = [c for c in calls if not c.get("role_run") and c["phase"] in ("agent", "compaction", "unattributed")]
    anchored = [c for c in primary if c.get("started_at") is not None and c["phase"] != "unattributed"]
    return anchored, intact and len(primary) == len(anchored) and (run_dir / LLM_CALLS_FILE).is_file()


def _round_calls(ledger: tuple[list[dict], bool], prior_end: float | None, end: float) -> tuple[list[dict], bool]:
    calls, intact = ledger
    selected = [c for c in calls if (prior_end is None or prior_end < c["started_at"]) and c["started_at"] <= end]
    return selected, intact and bool(selected) and all(c.get("accounting_complete") is not False for c in selected)


def _elapsed(start: float | None, end: float | None) -> float | None:
    return round(max(0.0, end - start), 4) if start is not None and end is not None else None


def _match_execution(
    pending: dict[str, dict[str, Any]],
    *,
    provider_id: str | None,
    execution_id: str | None,
    name: str,
    arguments: dict[str, Any],
    start: float | None,
    end: float | None,
) -> tuple[str | None, dict[str, Any]]:
    match = provider_id if provider_id in pending else (execution_id if execution_id in pending else None)
    if match is None:
        match = next(
            (
                eid for eid, e in pending.items()
                if e.get("name") == name
                and (start is None or (e.get("queued_at") or e.get("started_at") or 0) >= start - 0.5)
                and (end is None or (e.get("queued_at") or e.get("started_at") or 0) <= end + 0.5)
                and (e.get("arguments") or {}) == arguments
            ),
            None,
        )
    return match, pending.pop(match) if match is not None else {}


def _live_call_status(tool: dict[str, Any], execution: dict[str, Any]) -> str:
    """Merge terminal evidence from both ``trajectory.jsonl`` and ``live_state.json`` before falling back to active states."""
    exec_done = bool(execution) and (
        execution.get("finished_at") is not None or execution.get("result_at") is not None
    )
    tool_status = str(tool.get("status") or "")
    tool_done = tool_status in ("completed", "failed") or tool.get("finished_at") is not None
    if exec_done or tool_done:
        if (execution and execution.get("success") is False) or tool_status == "failed" or tool.get("error"):
            return "failed"
        return "completed"
    if (execution and execution.get("started_at") is not None) or tool_status == "running" or tool.get("started_at") is not None:
        return "running"
    if (execution and execution.get("queued_at") is not None) or tool_status == "queued":
        return "queued"
    return tool_status or "pending"


def _native_timeline(
    run_dir: Path,
    model: str | None,
    executions: dict,
    spans: list[dict],
    *,
    live: bool = False,
) -> tuple[list[dict], list[dict]]:
    # Read live_state.json BEFORE rounds.jsonl (writer appends rounds.jsonl first, then
    # updates live_state.json to between_rounds) so a concurrent round transition never
    # drops the newly completed round.
    live_state = _read_contained_json(run_dir, "agent/live_state.json") if live else None
    rows = _jsonl(run_dir / "agent/rounds.jsonl")
    llm_calls = _native_model_calls(run_dir)
    registered = {tool["name"] for tool in (_read_json(run_dir / "tools.json") or [])}
    pending = dict(executions)
    rounds, calls = [], []
    prev_end = None
    for index, row in enumerate(rows):
        start, end = row["started_at"], row["finished_at"]
        incoming, output = _native_items(row)
        ids = []
        events = list(row.get("tool_events") or [])
        for ordinal, tool in enumerate(row.get("tool_calls") or []):
            name = tool["name"]
            arguments = tool.get("arguments") or {}
            key = f"{index}/{ordinal}"
            ids.append(key)
            # Provider call IDs and executor IDs differ. Match each execution
            # once within its iteration, including repeated calls.
            match, execution = _match_execution(
                pending,
                provider_id=tool.get("id"),
                execution_id=tool.get("execution_id"),
                name=name,
                arguments=arguments,
                start=start,
                end=end,
            )
            event = next((e for e in events if e.get("name") == name), {})
            if event:
                events.remove(event)
            began = execution.get("started_at") if execution else tool.get("started_at")
            finished = execution.get("finished_at", tool.get("finished_at"))
            duration = _elapsed(began, finished)
            if duration is None and not execution:
                duration = tool.get("duration_s")
            queued_at = execution.get("queued_at")
            queue_wait = _elapsed(queued_at, began)
            result = execution.get("output")
            detail = json.dumps(result, ensure_ascii=False) if result is not None else event.get("detail")
            robot = bool(execution) or name in registered
            exec_success = execution.get("success")
            event_success = (event["status"] == "ok") if event.get("status") else None
            if exec_success is False or event_success is False:
                call_success: bool | None = False
            elif exec_success is not None:
                call_success = exec_success
            else:
                call_success = event_success
            calls.append({"call_id": key, "provider_call_id": tool.get("id"), "transport_id": match,
                          "round": index, "name": name, "arguments": arguments, "executor": "robot" if robot else "agent",
                          "status": "failed" if call_success is False else "completed",
                          "issued_at": queued_at if queued_at is not None else began, "queued_at": queued_at,
                          "started_at": began, "finished_at": finished,
                          "duration_s": round(duration, 4) if duration is not None else None,
                          "queue_wait_s": queue_wait,
                          "success": call_success,
                          "result": describe_item({"type": "function_call_output", "call_id": key, "output": detail}) if detail else None,
                          "robot": _robot_summary(result) if result else None, "nested": [],
                          "service_calls": _service_calls(spans, began, finished), "used_in_round": None})

        round_llm, usage_complete = _round_calls(llm_calls, prev_end, end)
        attempts = [
            {
                "attempt": i + 1,
                "phase": c.get("phase") or "agent",
                "status": c.get("error_status_code") or c.get("finish_reason") or "ok",
                "elapsed_s": c.get("latency_s"),
            }
            for i, c in enumerate(round_llm)
        ]
        compacted = any(c.get("phase") == "compaction" for c in round_llm)
        trigger = (
            {"kind": "initial", "text": "原生 Agent 根据任务和观测请求模型。"}
            if index == 0
            else (
                {"kind": "compacted", "text": "原生 Agent 先对过长对话执行了上下文压缩摘要，随后发起本轮模型请求。"}
                if compacted
                else {"kind": "continuation", "text": "原生 Agent 继续本轮推理。"}
            )
        )
        rounds.append({"index": index, "model": model, "started_at": start, "finished_at": end,
                       "duration_s": end - start,
                       "timing": row.get("timing") if isinstance(row.get("timing"), dict) else None,
                       "complete": True, "error": row.get("error"),
                       "usage": _usage({"usage": sum_usages(c["usage"] for c in round_llm)}), "usage_complete": usage_complete,
                       "context": {"tools": len(registered)}, "attempts": attempts,
                       "retries": max(0, sum(1 for c in round_llm if c.get("phase") != "compaction") - 1),
                       "trigger": trigger,
                       "new_input": incoming, "output": output, "calls": ids})
        prev_end = end

    # Synthesize the active in-progress round (from agent/live_state.json or live trajectory executions).
    live_round: dict[str, Any] | None = None
    if (
        isinstance(live_state, dict)
        and live_state.get("phase") not in (None, "idle", "between_rounds")
        and isinstance(live_state.get("iteration"), int)
        and live_state["iteration"] >= len(rows)
    ):
        live_idx = live_state["iteration"]
        live_start = live_state.get("started_at") or live_state.get("updated_at")
        live_ids: list[str] = []
        live_output: list[dict[str, Any]] = []
        stream_reasoning = str(live_state.get("streaming_reasoning") or "")
        stream_content = str(live_state.get("streaming_content") or "")
        if stream_reasoning.strip():
            live_output.append(describe_item({"type": "reasoning", "summary": stream_reasoning}))
        if stream_content.strip():
            live_output.append(describe_item({"role": "assistant", "content": stream_content}))
        for ordinal, tool in enumerate(live_state.get("tool_calls") or []):
            name = str(tool.get("name") or "")
            arguments = tool.get("arguments") or {}
            key = f"{live_idx}/{ordinal}"
            live_ids.append(key)
            match, execution = _match_execution(
                pending,
                provider_id=tool.get("id"),
                execution_id=tool.get("execution_id"),
                name=name,
                arguments=arguments if isinstance(arguments, dict) else {},
                start=live_start,
                end=None,
            )
            status = _live_call_status(tool, execution)
            queued_at = execution.get("queued_at")
            began = execution.get("started_at") if execution.get("started_at") is not None else tool.get("started_at")
            finished = execution.get("finished_at") if execution.get("finished_at") is not None else tool.get("finished_at")
            duration = _elapsed(began, finished) if finished is not None else tool.get("duration_s")
            queue_wait = _elapsed(queued_at, began)
            result = execution.get("output")
            detail = (
                json.dumps(result, ensure_ascii=False)
                if result is not None
                else tool.get("result_preview") or tool.get("error")
            )
            robot = bool(execution) or name in registered
            success = execution.get("success")
            if success is None and status in ("completed", "failed"):
                success = status == "completed"
            calls.append({
                "call_id": key,
                "provider_call_id": tool.get("id"),
                "transport_id": match,
                "round": live_idx,
                "name": name,
                "arguments": arguments,
                "executor": "robot" if robot else "agent",
                "status": status,
                "live": status in ("pending", "queued", "running"),
                "issued_at": queued_at if queued_at is not None else (began or live_state.get("tools_started_at") or live_start),
                "queued_at": queued_at,
                "started_at": began,
                "finished_at": finished,
                "duration_s": round(duration, 4) if duration is not None else None,
                "queue_wait_s": queue_wait,
                "success": success,
                "error": tool.get("error"),
                "result": describe_item({"type": "function_call_output", "call_id": key, "output": detail}) if detail else None,
                "robot": _robot_summary(result) if result else None,
                "nested": [],
                "service_calls": _service_calls(spans, began, finished),
                "used_in_round": None,
            })
        phase = str(live_state.get("phase") or "thinking")
        live_round = {
            "index": live_idx,
            "model": live_state.get("model") or model,
            "reasoning_effort": live_state.get("reasoning_effort"),
            "started_at": live_start,
            "model_started_at": live_state.get("model_started_at"),
            "tools_started_at": live_state.get("tools_started_at"),
            "updated_at": live_state.get("updated_at"),
            "finished_at": None,
            "duration_s": None,
            "timing": None,
            "complete": False,
            "live": True,
            "phase": phase,
            "retry": live_state.get("retry"),
            "input_summary": live_state.get("input_summary"),
            "streaming_reasoning": stream_reasoning,
            "streaming_reasoning_chars": int(live_state.get("streaming_reasoning_chars") or len(stream_reasoning)),
            "streaming_content": stream_content,
            "streaming_content_chars": int(live_state.get("streaming_content_chars") or len(stream_content)),
            "error": None,
            "usage": _usage({}),
            "usage_complete": False,
            "context": {"tools": len(registered)},
            "attempts": [],
            "retries": 0,
            "trigger": {
                "kind": "initial" if live_idx == 0 else "continuation",
                "text": "原生 Agent 正在进行本轮推理与工具执行。",
            },
            "new_input": [],
            "output": live_output,
            "calls": live_ids,
        }
        rounds.append(live_round)

    # Attach nested robot calls made from inside run_code,
    # and preserve in-flight executions from trajectory.jsonl during live runs.
    by_id = {c["call_id"]: c for c in calls}
    fallback_live: list[tuple[str, dict[str, Any], float]] = []
    for transport, execution in list(pending.items()):
        at = next((execution[k] for k in ("called_at", "started_at", "queued_at") if execution.get(k) is not None), None)
        if at is None:
            continue
        owner = next(
            (
                r for r in rounds
                if r.get("started_at") is not None
                and r["started_at"] <= at
                and (r["finished_at"] is None or at <= r["finished_at"])
            ),
            None,
        )
        if owner is None:
            if live and (prev_end is None or at > prev_end):
                fallback_live.append((transport, execution, at))
            continue
        candidates = [by_id[cid] for cid in owner["calls"] if cid in by_id]
        parents = [
            c for c in candidates
            if c["name"] == "run_code"
            and c.get("started_at") is not None
            and c["started_at"] <= at
            and (c.get("finished_at") is None or at <= c["finished_at"])
        ]
        begin, fin = execution.get("started_at"), execution.get("finished_at")
        status = _live_call_status({}, execution)
        item = {
            "transport_id": transport,
            "name": execution.get("name") or "",
            "arguments": execution.get("arguments"),
            "status": status,
            "live": status in ("queued", "running"),
            "queued_at": execution.get("queued_at"),
            "started_at": begin,
            "finished_at": fin,
            "duration_s": _elapsed(begin, fin),
            "queue_wait_s": _elapsed(execution.get("queued_at"), begin),
            "success": execution.get("success"),
            "robot": _robot_summary(execution.get("output")),
            "service_calls": _service_calls(spans, begin, fin),
        }
        if len(parents) == 1:
            parents[0]["nested"].append(item)
        else:
            # Preserve an execution with ambiguous parentage as a separate call.
            key = f"{owner['index']}/execution/{transport}"
            owner["calls"].append(key)
            call_entry = {
                **item,
                "call_id": key,
                "round": owner["index"],
                "executor": "robot",
                "issued_at": at,
                "nested": [],
                "result": (
                    describe_item({"type": "function_call_output", "call_id": key,
                                   "output": json.dumps(execution["output"], ensure_ascii=False)})
                    if execution.get("output") is not None else None
                ),
                "used_in_round": None,
            }
            calls.append(call_entry)
            by_id[key] = call_entry

    if fallback_live:
        fallback_live.sort(key=lambda entry: entry[2])
        live_idx = len(rows)
        live_ids = []
        for transport, execution, at in fallback_live:
            begin, fin = execution.get("started_at"), execution.get("finished_at")
            status = _live_call_status({}, execution)
            key = f"{live_idx}/execution/{transport}"
            live_ids.append(key)
            calls.append({
                "call_id": key,
                "transport_id": transport,
                "round": live_idx,
                "name": execution.get("name") or "",
                "arguments": execution.get("arguments") or {},
                "executor": "robot",
                "status": status,
                "live": status in ("queued", "running"),
                "issued_at": at,
                "queued_at": execution.get("queued_at"),
                "started_at": begin,
                "finished_at": fin,
                "duration_s": _elapsed(begin, fin),
                "queue_wait_s": _elapsed(execution.get("queued_at"), begin),
                "success": execution.get("success"),
                "robot": _robot_summary(execution.get("output")),
                "result": (
                    describe_item({"type": "function_call_output", "call_id": key,
                                   "output": json.dumps(execution["output"], ensure_ascii=False)})
                    if execution.get("output") is not None else None
                ),
                "nested": [],
                "service_calls": _service_calls(spans, begin, fin),
                "used_in_round": None,
            })
        rounds.append({
            "index": live_idx,
            "model": model,
            "started_at": fallback_live[0][2],
            "finished_at": None,
            "duration_s": None,
            "timing": None,
            "complete": False,
            "live": True,
            "phase": "executing_tools",
            "error": None,
            "usage": _usage({}),
            "usage_complete": False,
            "context": {"tools": len(registered)},
            "attempts": [],
            "retries": 0,
            "trigger": {"kind": "initial" if live_idx == 0 else "continuation", "text": "原生 Agent 正在执行工具调用。"},
            "new_input": [],
            "output": [],
            "calls": live_ids,
        })

    for call in calls:
        call["nested"].sort(key=lambda n: n.get("started_at") or 0)
        if call["nested"] and call["executor"] == "agent":
            call["executor"] = "script"
    return rounds, calls


def enrich_verification(verification: dict[str, Any] | None, events: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Attach trajectory event metadata (native_step, tool_name) to verifier evidence citations."""
    if not isinstance(verification, dict):
        return None
    by_seq = {e["event_seq"]: e for e in events if isinstance(e, dict) and type(e.get("event_seq")) is int}
    raw_evidence = verification.get("evidence")
    evidence = []
    if isinstance(raw_evidence, list):
        for item in raw_evidence:
            if not isinstance(item, dict):
                continue
            entry = dict(item)
            seq = item.get("event_seq")
            ev = by_seq.get(seq) if type(seq) is int else None
            if ev is not None:
                entry["event_type"] = ev.get("type")
                if ev.get("type") == "observation_sampled" and ev.get("native_step") is not None:
                    entry["native_step"] = ev["native_step"]
                elif ev.get("tool_name"):
                    entry["tool_name"] = ev["tool_name"]
            evidence.append(entry)
    return {**verification, "evidence": evidence}


def verification_chain_line(verdict: bool | None, verification: dict[str, Any] | None) -> str:
    """Plain-language verdict line combining environment and VLM verifier outcomes."""
    if verdict is True:
        return "环境验证器判定：任务成功。"
    if verdict is False:
        return "环境验证器判定：任务未完成。"
    if isinstance(verification, dict):
        status = verification.get("status")
        if status == "completed" and verification.get("backend") == "vlm":
            res = verification.get("result")
            if res == "success":
                return "VLM 视觉验证器判定：任务成功。"
            if res == "failure":
                return "VLM 视觉验证器判定：任务未完成。"
            return "VLM 视觉验证器判定：证据不足，无法确认。"
        if status == "failed":
            return f"VLM 视觉验证失败：{verification.get('failure_reason') or '未知原因'}。"
        if status == "pending":
            return "等待 VLM 视觉验证判定。"
    return "环境验证器判定：无判定。"


def build_trace(run_dir: Path, *, live: bool | Callable[[], bool] | None = None) -> dict[str, Any]:
    events = _jsonl(run_dir / "trajectory.jsonl")
    spans = _spans(run_dir)
    frames = _frames(run_dir, events=events)
    run = read_run_records(run_dir, events=events)
    result = run.result
    monitor = _read_json(run_dir / "monitor.json") or {}
    deployment = _read_json(run_dir / "deployment.json") or {}
    identity = (result or {}).get("episode_identity") or {}
    try:
        accounting = collect_run_accounting(run_dir)
    except OSError:
        accounting = {}

    is_live = _resolve_live(run_dir, result, monitor, live)
    agent, model = _identity(run_dir, result or {}, monitor)
    executions, links = _robot_executions(events, native=agent == "native")
    if agent == "native":
        rounds, calls = _native_timeline(run_dir, model, executions, spans, live=is_live)
    else:
        rounds, calls = _exchange_timeline(run_dir, executions, links, _agent_activity(events), spans)
    t0 = monitor.get("started_at") or deployment.get("started_at") or (rounds[0]["started_at"] if rounds else None)
    end_at = monitor.get("finished_at") or next((e.get("timestamp") for e in reversed(events)
                                                  if e.get("type") == "SessionClosed"), None)
    ending = _ending(run_dir, result, run.native_outcome or {}, rounds, calls, monitor.get("max_episode_steps"), events)
    return {
        "agent": agent, "model": model,
        "t0": t0,
        "t_end": end_at,
        "server_now": time.time(),
        "live": is_live,
        "instruction": (result or {}).get("instruction") or monitor.get("instruction"),
        "default_instruction": (
            (identity.get("metadata") or {}).get("instruction")
            or identity.get("task")
            or monitor.get("default_instruction")
        ),
        "max_steps": monitor.get("max_episode_steps") or ((result or {}).get("config") or {}).get("max_steps"),
        "control_hz": (identity.get("environment") or {}).get("control_frequency_hz"),
        "deployment": _deployment_summary(deployment),
        "usage_by_phase": accounting.get("usage_by_phase"),
        "stages": _stages(run_dir, events, spans, frames, rounds[0]["started_at"] if rounds else None, result, live=is_live),
        "rounds": rounds,
        "calls": calls,
        "frames": frames,
        "motion": _motion_series(run_dir, frames, calls, events, result, deployment),
        "ending": ending,
    }


def _exchange_timeline(run_dir: Path, executions: dict, links: dict, activity: dict, spans: list[dict]) -> tuple[list[dict], list[dict]]:
    exchanges, store = load_exchanges(run_dir)
    # Where each call's output first appears as input: that round consumed it.
    consumed_in: dict[str, tuple[int, str]] = {}
    for index, exchange in enumerate(exchanges):
        for key in exchange.item_keys:
            item = store[key]
            if item["type"].endswith("_output") and item.get("call_id"):
                consumed_in.setdefault(str(item["call_id"]), (index, key))

    rounds: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    previous_keys: set[str] = set()
    produced_keys: set[str] = set()
    for index, exchange in enumerate(exchanges):
        meta = exchange.meta
        items = exchange.item_keys
        new_keys = [key for key in items if key not in previous_keys]
        fresh = [store[key] for key in new_keys if key not in produced_keys]
        echoed = [key for key in new_keys if key in produced_keys]
        previous_keys = set(items)
        output = [describe_item(item) for item in exchange.output]
        produced_keys |= {item_key(item) for item in exchange.output}
        last_text = (fresh[-1].get("text") or "") if fresh else ""
        if index == 0:
            trigger = {"kind": "initial", "text": "运行开始：Codex 把系统指令、AGENTS 规则和任务提示词作为首个输入发给模型。"}
        elif COMPACTION_PROMPT in last_text:
            before = rounds[-1]["usage"]["input"] if rounds else None
            trigger = {"kind": "compaction_request",
                       "text": f"上下文已累计到约 {before or '—'} tokens，Codex 自动追加一条压缩指令，"
                               "要求模型写出交接摘要（固定逻辑：Codex 自动上下文压缩，非模型决定）。"}
        elif rounds and len(items) < rounds[-1]["context"]["items"]:
            trigger = {"kind": "compacted",
                       "text": f"Codex 用上一轮的交接摘要替换了此前 {rounds[-1]['context']['items']} 项对话历史，"
                               f"以 {len(items)} 项重新开始（固定逻辑：上下文压缩后的新会话）。"}
        else:
            outputs = [i for i in fresh if i["type"].endswith("_output")]
            others = [i for i in fresh if not i["type"].endswith("_output")]
            if outputs and not others:
                names = ", ".join(c["name"] for c in calls if c["call_id"] in {o["call_id"] for o in outputs})
                trigger = {"kind": "tool_results",
                           "text": f"上一轮的 {len(outputs)} 个工具结果已返回（{names}）。"
                                   "Codex 运行时把结果追加到对话，自动发起下一次请求（固定逻辑，非模型决定）。"}
            elif others:
                trigger = {"kind": "message", "text": "对话中加入了新消息（见新增输入），Codex 据此发起请求。"}
            else:
                trigger = {"kind": "continuation", "text": "上一轮输出后没有新的工具结果，Codex 继续请求模型。"}
        policy = meta.get("context_policy") or {}
        attempts = meta.get("provider_attempts") or []
        started, finished = meta.get("started_at"), meta.get("finished_at")
        round_calls = []
        for item in exchange.output:
            if item.get("type") not in ("function_call", "custom_tool_call"):
                continue
            call_id = str(item.get("call_id"))
            namespace = item.get("namespace")
            robot = (namespace == ROBOT_NAMESPACE and item.get("type") == "function_call") or call_id in links
            execution = executions.get(links.get(call_id, ""), {}) if robot else {}
            times = activity.get(call_id, {})
            try:
                arguments = json.loads(item.get("arguments") or "{}") if item.get("type") == "function_call" \
                    else {"script": item.get("input")}
            except ValueError:
                arguments = item.get("arguments")
            consumer, output_key = consumed_in.get(call_id, (None, None))
            output_item = store.get(output_key) if output_key else None
            begin = execution.get("started_at") or times.get("tool_started") or finished
            end = execution.get("finished_at") or times.get("tool_completed") or times.get("tool_failed")
            duration = (end - begin) if begin and end else None
            if not robot and output_item:
                match = _WALL_TIME.search(output_item.get("text") or "")
                if match:
                    duration = float(match.group(1))
            call = {
                "call_id": call_id,
                "name": item.get("name"),
                "namespace": namespace,
                "executor": "robot" if robot else "agent",
                "round": index,
                "arguments": arguments,
                "issued_at": finished,
                "queued_at": execution.get("queued_at"),
                "started_at": begin,
                "finished_at": end,
                "duration_s": round(duration, 3) if duration is not None else None,
                "success": execution.get("success") if robot else (times.get("tool_failed") is None),
                "robot": _robot_summary(execution.get("output")) if robot else None,
                "service_calls": _service_calls(spans, begin, end) if robot else None,
                "result": output_item,
                "used_in_round": consumer,
                "nested": [],
            }
            calls.append(call)
            round_calls.append(call_id)
        rounds.append({
            "index": index,
            "exchange": exchange.name,
            "started_at": started,
            "finished_at": finished,
            "duration_s": round(finished - started, 3) if started and finished else None,
            "status": meta.get("http_status") or meta.get("status"),
            "complete": bool(meta.get("complete")),
            "error": meta.get("error") or meta.get("response_error") or meta.get("delivery_error"),
            "attempts": [{"attempt": a.get("attempt"), "status": a.get("status"), "elapsed_s": a.get("elapsed_s")}
                         for a in attempts],
            "retries": meta.get("provider_retry_count") or 0,
            "model": exchange.model,
            "endpoint": meta.get("request_url"),
            "wire_profile": meta.get("wire_profile"),
            "reasoning": exchange.effort,
            "usage": _usage(meta),
            "context": {
                "items": len(items),
                "instructions_chars": exchange.instructions_chars,
                "tools": exchange.tool_count,
                "estimated_tokens": policy.get("estimated_tokens_after"),
                "truncated": bool(policy.get("truncated")),
                "dropped": len(policy.get("dropped_item_ids") or []),
                "policy": policy.get("name"),
            },
            "trigger": trigger,
            "new_input": fresh,
            "echoed": len(echoed),
            "output": output,
            "calls": round_calls,
        })

    direct = {links[c["call_id"]] for c in calls if c["call_id"] in links}
    _attach_nested(rounds, calls, executions, direct, spans)
    return rounds, calls


def _attach_nested(rounds: list[dict[str, Any]], calls: list[dict[str, Any]],
                   executions: dict[str, dict[str, Any]], linked: set[str], spans: list[dict[str, Any]]) -> None:
    """Attach robot executions that no model call made directly.

    In Codex code mode the model writes a script for its ``exec`` tool and the
    script calls robot tools. Those executions happen after the round that
    issued the script and before the next request, so they belong to that
    round's script (the one naming the tool, else the round's first call).
    """
    by_id = {c["call_id"]: c for c in calls}
    for transport, execution in executions.items():
        if transport in linked:
            continue
        at = execution.get("called_at") or execution.get("started_at")
        if at is None:
            continue
        owner = None
        for index, current in enumerate(rounds):
            nxt = rounds[index + 1]["started_at"] if index + 1 < len(rounds) else float("inf")
            if (current["finished_at"] or 0) <= at < (nxt or float("inf")) and current["calls"]:
                owner = current
                break
        if owner is None:
            continue
        name = execution.get("name") or ""
        candidates = [by_id[c] for c in owner["calls"] if c in by_id]
        parent = next((c for c in candidates if name and name in json.dumps(c["arguments"])), candidates[0])
        begin, end = execution.get("started_at"), execution.get("finished_at")
        parent["nested"].append({
            "transport_id": transport,
            "name": name,
            "arguments": execution.get("arguments"),
            "queued_at": execution.get("queued_at"),
            "started_at": begin,
            "finished_at": end,
            "duration_s": round(end - begin, 3) if begin and end else None,
            "success": execution.get("success"),
            "robot": _robot_summary(execution.get("output")),
            "service_calls": _service_calls(spans, begin, end),
        })
    for call in calls:
        call["nested"].sort(key=lambda n: n.get("started_at") or 0)
        if call["nested"] and call["executor"] == "agent":
            call["executor"] = "script"


def _ending(run_dir: Path, result: dict[str, Any] | None, native: dict, rounds: list[dict[str, Any]],
            calls: list[dict[str, Any]], step_limit: int | None,
            events: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """Why the run ended and what decided the outcome, in plain terms."""
    if result is None:
        return None
    finish = _read_json(run_dir / "finish_request.json") or {}
    finish_call = next((c for c in reversed(calls) if c["name"] == "finish"
                        or any(n["name"] == "finish" for n in c["nested"])), None)
    last = rounds[-1] if rounds else None
    last_calls = last["calls"] if last else []
    steps = next(
        (v for v in (native.get("native_steps"), native.get("steps"), result.get("steps")) if v is not None),
        None,
    )
    budget = native.get("step_limit") or step_limit
    chain = []
    if result.get("error"):
        chain.append(f"运行出错或被中断：{result['error']}")
    exhausted = None
    for call in calls:
        for entry in [call, *call["nested"]]:
            facts = entry.get("robot") or {}
            if exhausted is None and (facts.get("ended") or facts.get("remaining_steps") == 0):
                exhausted = (call["round"], entry["name"], facts.get("native_steps"))
    if exhausted:
        chain.append(f"第 {exhausted[0] + 1} 轮的 {exhausted[1]} 执行后环境回合结束"
                     f"（{exhausted[2]} / {budget or '—'} 步）；之后的动作不再改变环境。")
    elif budget and steps is not None and steps >= budget:
        chain.append(f"环境步数用尽：{steps} / {budget} 步。")
    if finish_call:
        actual_finish = (
            finish_call
            if finish_call.get("name") == "finish"
            else next(
                (n for n in reversed(finish_call.get("nested") or []) if n.get("name") == "finish"),
                finish_call,
            )
        )
        args = actual_finish.get("arguments")
        if isinstance(args, dict):
            st = args.get("status")
            st_cn = {"success": "成功", "failure": "未完成", "impossible": "无法完成"}.get(str(st or ""), str(st) if st else None)
            summary_txt = str(args.get("summary") or args.get("message") or "").strip()
            head = f"模型在第 {finish_call['round'] + 1} 轮调用了 finish"
            if summary_txt:
                if len(summary_txt) > 220:
                    summary_txt = summary_txt[:219] + "…"
                chain.append(f"{head}（{st_cn}）：{summary_txt}" if st_cn else f"{head}：{summary_txt}")
            else:
                chain.append(f"{head}（{st_cn or '已结束'}）。")
        else:
            chain.append(f"模型在第 {finish_call['round'] + 1} 轮调用了 finish（{str(args)[:200]}）。")
    elif last and not last_calls and last["complete"] and not result.get("error"):
        chain.append(f"第 {last['index'] + 1} 轮模型只回复了文字、没有调用任何工具，会话结束，未调用 finish。")
    category = result.get("failure_category")
    if category:
        chain.append(f"失败类别：{category}。")
    verdict = result.get("task_success")
    verification = enrich_verification(result.get("verification"), events or [])
    chain.append(verification_chain_line(verdict, verification))
    return {
        "task_success": verdict,
        "failure_category": category,
        "stop_reason": result.get("stop_reason"),
        "agent_finished": result.get("agent_finished"),
        "finish_request": finish,
        "native_outcome": native,
        "verification": verification,
        "steps": steps,
        "step_limit": budget,
        "chain": chain,
        "agent_message": result.get("agent_message"),
    }


def round_detail(
    run_dir: Path,
    index: int,
    *,
    live: bool | Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Everything sent and received in one round, untruncated."""
    result_record = read_run_records(run_dir).result
    monitor = _read_json(run_dir / "monitor.json") or {}
    agent, model = _identity(run_dir, result_record or {}, monitor)
    if agent == "native":
        if index < 0:
            raise IndexError(index)
        rows = _jsonl(run_dir / "agent/rounds.jsonl")
        if index >= len(rows):
            if index == len(rows) and _resolve_live(run_dir, result_record, monitor, live):
                # Read live_state.json BEFORE re-reading rounds.jsonl to stay consistent with writer order.
                live_state = _read_contained_json(run_dir, "agent/live_state.json")
                rows = _jsonl(run_dir / "agent/rounds.jsonl")
                if index == len(rows):
                    incoming: list[dict[str, Any]] = []
                    prompt_path = _contained_file(run_dir, "effective_prompt.md") if index == 0 else None
                    if prompt_path is not None:
                        prompt_text = prompt_path.read_text(encoding="utf-8", errors="replace")
                        incoming.append(describe_item({"role": "system", "content": prompt_text}, full=True))
                    if (
                        isinstance(live_state, dict)
                        and live_state.get("iteration") == index
                        and live_state.get("phase") not in (None, "idle", "between_rounds")
                    ):
                        output: list[dict[str, Any]] = []
                        if live_state.get("streaming_reasoning"):
                            output.append(describe_item({"type": "reasoning", "summary": live_state["streaming_reasoning"]}, full=True))
                        if live_state.get("streaming_content"):
                            output.append(describe_item({"role": "assistant", "content": live_state["streaming_content"]}, full=True))
                        for call in live_state.get("tool_calls") or []:
                            output.append(describe_item({
                                "type": "function_call",
                                "call_id": call.get("id"),
                                "name": call.get("name"),
                                "arguments": json.dumps(call.get("arguments"), ensure_ascii=False),
                            }, full=True))
                        return {
                            "kind": "native",
                            "live": True,
                            "index": index,
                            "input": incoming,
                            "output": output,
                            "tools": _read_json(run_dir / "tools.json") or [],
                            "meta": {
                                "live": True,
                                "phase": live_state.get("phase"),
                                "iteration": index,
                                "model": live_state.get("model"),
                                "started_at": live_state.get("started_at"),
                                "model_started_at": live_state.get("model_started_at"),
                                "tools_started_at": live_state.get("tools_started_at"),
                                "updated_at": live_state.get("updated_at"),
                                "retry": live_state.get("retry"),
                            },
                        }
                    # Reuse _native_timeline() when live_state.json is absent/between_rounds so a
                    # fallback round synthesized from trajectory.jsonl ToolExecution stays inspectable.
                    events = _jsonl(run_dir / "trajectory.jsonl")
                    executions, _ = _robot_executions(events, native=True)
                    tl_rounds, tl_calls = _native_timeline(run_dir, model, executions, _spans(run_dir), live=True)
                    synth = next(
                        (r for r in tl_rounds if r.get("index") == index and r.get("complete") is False),
                        None,
                    )
                    if synth is not None:
                        calls_by_id = {c["call_id"]: c for c in tl_calls}
                        output = []
                        for cid in synth.get("calls") or []:
                            call = calls_by_id.get(cid)
                            if call is None:
                                continue
                            output.append(describe_item({
                                "type": "function_call",
                                "call_id": call.get("provider_call_id") or call.get("transport_id") or cid,
                                "name": call.get("name"),
                                "arguments": json.dumps(call.get("arguments") or {}, ensure_ascii=False),
                            }, full=True))
                            exec_rec = executions.get(call.get("transport_id")) or {}
                            if exec_rec.get("output") is not None:
                                output.append(describe_item({
                                    "type": "function_call_output",
                                    "call_id": call.get("provider_call_id") or call.get("transport_id") or cid,
                                    "output": json.dumps(exec_rec["output"], ensure_ascii=False),
                                }, full=True))
                        return {
                            "kind": "native",
                            "live": True,
                            "index": index,
                            "input": incoming,
                            "output": output,
                            "tools": _read_json(run_dir / "tools.json") or [],
                            "meta": {
                                "live": True,
                                "phase": synth.get("phase"),
                                "iteration": index,
                                "model": synth.get("model"),
                                "started_at": synth.get("started_at"),
                                "model_started_at": synth.get("model_started_at"),
                                "tools_started_at": synth.get("tools_started_at"),
                                "updated_at": synth.get("updated_at"),
                                "retry": synth.get("retry"),
                            },
                        }
                    rows = _jsonl(run_dir / "agent/rounds.jsonl")
            if not 0 <= index < len(rows):
                raise IndexError(index)
        row = rows[index]
        incoming, output = _native_items(row, full=True)
        previous = rows[index - 1].get("finished_at") if index else None
        physical, complete = _round_calls(_native_model_calls(run_dir), previous, row["finished_at"])
        return {"kind": "native", "index": index, "input": incoming, "output": output,
                "tools": _read_json(run_dir / "tools.json") or [],
                "meta": {"usage": sum_usages(c["usage"] for c in physical), "usage_complete": complete,
                         **{k: row.get(k) for k in ("iteration", "started_at", "finished_at", "timing",
                                                  "finish_reason", "stop_reason", "error", "tool_events")}}}
    directories = sorted((run_dir / EXCHANGES).glob("exchange_*"))
    if not 0 <= index < len(directories):
        raise IndexError(index)
    directory = directories[index]
    request = _read_gz_json(directory / "request.codex.json.gz") or {}
    meta = _read_json(directory / "meta.json") or {}
    output, _ = _response_output(directory)
    provider = _read_gz_json(directory / "request.provider.json.gz") or {}
    declared = list(request.get("tools") or [])
    for item in request.get("input") or []:
        if item.get("type") == "additional_tools":
            declared += item.get("tools") or []
    tools = []
    for tool in declared:
        entry = {"name": tool.get("name"), "type": tool.get("type"), "description": tool.get("description") or ""}
        if tool.get("tools"):
            entry["tools"] = [{"name": t.get("name"), "description": t.get("description") or "",
                               "parameters": t.get("parameters") or t.get("format")} for t in tool["tools"]]
        else:
            entry["parameters"] = tool.get("parameters")
        tools.append(entry)
    return {
        "index": index,
        "exchange": directory.name,
        "instructions": request.get("instructions") or "",
        "input": [describe_item(item, full=True) for item in request.get("input") or []
                  if item.get("type") != "additional_tools"],
        "output": [describe_item(item, full=True) for item in output],
        "tools": tools,
        "request_settings": {k: request.get(k) for k in ("model", "reasoning", "tool_choice",
                                                         "parallel_tool_calls", "store", "stream")},
        "provider_request": {
            "endpoint": meta.get("request_url"),
            "wire_profile": meta.get("wire_profile"),
            "settings": {k: v for k, v in provider.items() if k not in ("messages", "tools")},
            "messages": [_provider_message(m) for m in provider.get("messages") or []],
            "tool_count": len(provider.get("tools") or []),
        },
        "meta": {k: meta.get(k) for k in ("started_at", "finished_at", "provider_attempts", "usage",
                                          "context_policy", "error")},
    }


def _provider_message(message: dict[str, Any]) -> dict[str, Any]:
    """A Chat Completions message as sent upstream, with inline images summarized."""
    content = message.get("content")
    texts, images = [], 0
    if isinstance(content, str):
        texts.append(content)
    for part in content if isinstance(content, list) else []:
        if part.get("type") == "text":
            texts.append(str(part.get("text", "")))
        elif part.get("type") == "image_url":
            images += 1
    calls = [{"name": (c.get("function") or {}).get("name"), "arguments": (c.get("function") or {}).get("arguments")}
             for c in message.get("tool_calls") or []]
    return {"role": message.get("role"), "text": "\n".join(texts), "images": images,
            "tool_calls": calls, "tool_call_id": message.get("tool_call_id")}


#: Files a reader may open from a run directory (relative paths, no traversal).
READABLE = re.compile(
    r"^(?:images|monitor_media|environment/(?:artifacts/)?images)/[\w.\-/]+\.(png|jpe?g|webp)$"
    r"|^[\w.\-]+\.(md|json)$"
    r"|^scratch/[\w.\-/]+\.py$"
    r"|^service\.log$"
)


def run_file(run_dir: Path, relative: str) -> Path:
    if not READABLE.match(relative) or ".." in relative:
        raise PermissionError(relative)
    path = (run_dir / relative).resolve()
    if not path.is_relative_to(run_dir.resolve()) or not path.is_file():
        raise FileNotFoundError(relative)
    return path
