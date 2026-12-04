"""EvoAB robot tools for the agent runtime, and a hook that records every model round."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from contextvars import ContextVar
import io
import json
import threading
import time
from pathlib import Path
from typing import Any

from nanobot.agent.hook import AgentHook
from nanobot.agent.tools.base import Tool, ToolResult
from nanobot.utils.helpers import build_image_content_blocks

from evoab.runtime import ToolExecutor
from evoab.runtime.correlation import call_context
from evoab.records.artifacts.run import write_json_atomic
from evoab.records.artifacts.usage import interval_duration

#: Cap live streamed reasoning/content persisted per active iteration to keep atomic snapshots compact.
_LIVE_TEXT_LIMIT = 16_000
_LIVE_TEXT_HEAD = 2_000
_LIVE_FLUSH_INTERVAL_S = 0.35
#: Batch-pruned visual context window: keep latest N image turns, prune only when > threshold to preserve KV prefix cache.
_KEEP_RECENT_IMAGE_TURNS = 2
_PRUNE_IMAGE_THRESHOLD = 4
_MODEL_IMAGE_JPEG_QUALITY = 85
_OMITTED_IMAGE_NOTE = "[Earlier observation image omitted to save tokens; rely on the latest images and tool feedback JSON for current state.]"


def encode_model_image(
    data: bytes,
    mime_type: str = "image/png",
    *,
    quality: int = _MODEL_IMAGE_JPEG_QUALITY,
) -> tuple[bytes, str]:
    """Compress opaque RGB PNG bytes to same-resolution JPEG for model transport.

    Keeping the exact original pixel grid preserves pixel-to-calibration alignment
    for ``locate`` while reducing inline base64 payloads ~5-8x so transport
    budgets never trigger lossy dynamic downscaling.
    """
    if mime_type != "image/png" or not data:
        return data, mime_type
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            if getattr(img, "is_animated", False) is True:
                return data, mime_type
            if "A" in img.getbands() or "transparency" in img.info:
                return data, mime_type
            rgb = img.convert("RGB") if img.mode != "RGB" else img
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            encoded = buf.getvalue()
            if len(encoded) < len(data):
                return encoded, "image/jpeg"
    except Exception:  # noqa: BLE001 - fall back to original bytes on any decode issue.
        pass
    return data, mime_type


def _message_has_image(message: dict[str, Any]) -> bool:
    content = message.get("content")
    if not isinstance(content, list):
        return False
    return any(isinstance(part, dict) and part.get("type") in ("image_url", "image") for part in content)


def _stripped_image_content(content: list[Any]) -> tuple[list[Any], int]:
    kept: list[Any] = []
    removed = 0
    for part in content:
        if isinstance(part, dict) and part.get("type") in ("image_url", "image"):
            removed += 1
        else:
            kept.append(part)
    if removed:
        kept.append({"type": "text", "text": f"{_OMITTED_IMAGE_NOTE} ({removed} image(s) omitted)"})
    return kept, removed


def _strip_message_images(message: dict[str, Any]) -> bool:
    content = message.get("content")
    if not isinstance(content, list):
        return False
    kept, removed = _stripped_image_content(content)
    if not removed:
        return False
    message["content"] = kept
    return True


class WatermarkedImagePruner:
    """Batch-prune stale historical images with a monotonic watermark for wire requests.

    Unlike in-place mutation of raw transcripts (which nanobot's
    ``ContextCompactionState.accepted_messages`` ignores below its accepted
    boundary), applying this non-destructive pruner on provider wire messages
    guarantees bounded image count while keeping the pruned prefix byte-identical
    across turns between batch advances so KV prefix caching stays warm.
    """

    def __init__(
        self,
        *,
        keep_recent: int = _KEEP_RECENT_IMAGE_TURNS,
        prune_threshold: int = _PRUNE_IMAGE_THRESHOLD,
    ) -> None:
        if keep_recent < 1 or prune_threshold < keep_recent:
            raise ValueError("prune_threshold must be >= keep_recent >= 1")
        self.keep_recent = keep_recent
        self.prune_threshold = prune_threshold
        self._watermark = 0
        self._lock = threading.Lock()

    def prune(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        image_indices = [i for i, msg in enumerate(messages) if _message_has_image(msg)]
        count = len(image_indices)
        with self._lock:
            if count < self._watermark:
                # Compaction or a fresh prompt shortened the conversation; reset watermark.
                self._watermark = 0
            if count - self._watermark > self.prune_threshold:
                self._watermark = count - self.keep_recent
            cut = self._watermark
        if cut <= 0:
            return messages
        prune_set = set(image_indices[:cut])
        out: list[dict[str, Any]] = []
        for idx, msg in enumerate(messages):
            if idx in prune_set and isinstance(msg.get("content"), list):
                kept, removed = _stripped_image_content(msg["content"])
                out.append({**msg, "content": kept} if removed else msg)
            else:
                out.append(msg)
        return out


def prune_stale_images(
    messages: list[dict[str, Any]],
    *,
    keep_recent: int = _KEEP_RECENT_IMAGE_TURNS,
    prune_threshold: int = _PRUNE_IMAGE_THRESHOLD,
) -> int:
    """Batch-prune stale observation images in-place while preserving KV prefix cache between prunes.

    Only mutates ``messages`` once image-bearing messages exceed ``prune_threshold``,
    replacing image blocks in all but the ``keep_recent`` newest image-bearing messages
    while preserving all text, instructions, and tool feedback JSON intact.
    """
    if keep_recent < 1 or prune_threshold < keep_recent:
        raise ValueError("prune_threshold must be >= keep_recent >= 1")
    image_indices = [i for i, msg in enumerate(messages) if _message_has_image(msg)]
    if len(image_indices) <= prune_threshold:
        return 0
    pruned = 0
    for idx in image_indices[:-keep_recent]:
        if _strip_message_images(messages[idx]):
            pruned += 1
    return pruned


def _bound_live_text(text: str, limit: int = _LIVE_TEXT_LIMIT) -> str:
    """Keep the opening and active tail when live streamed text grows past ``limit``."""
    if len(text) <= limit:
        return text
    tail_len = max(0, limit - _LIVE_TEXT_HEAD - 16)
    return f"{text[:_LIVE_TEXT_HEAD]}\n…\n{text[-tail_len:]}"


def _json_safe(value: Any) -> Any:
    """Coerce arbitrary tool arguments into JSON-serializable primitives for live snapshots."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _preview_tool_result(result: Any, limit: int = 240) -> str | None:
    if result is None:
        return None
    text = getattr(result, "content", result)
    if not isinstance(text, str):
        try:
            text = json.dumps(text, ensure_ascii=False, default=str)
        except TypeError:
            text = str(text)
    cleaned = " ".join(text.split())
    if not cleaned:
        return None
    return cleaned if len(cleaned) <= limit else cleaned[:limit - 1] + "…"


def _summarize_input_messages(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Compact summary of new messages fed into the current iteration."""
    roles: dict[str, int] = {}
    images = 0
    tool_results = 0
    for msg in messages:
        role = str(msg.get("role") or "unknown")
        roles[role] = roles.get(role, 0) + 1
        if role == "tool":
            tool_results += 1
        content = msg.get("content")
        if isinstance(content, list):
            images += sum(
                1 for part in content
                if isinstance(part, dict) and part.get("type") in ("image_url", "image")
            )
    return {"messages": len(messages), "roles": roles, "images": images, "tool_results": tool_results}


class ImageInbox:
    """Images returned by tools, delivered as one user message before the next model request.

    Chat Completions tool messages are text-only; gateways flatten image parts in
    them to base64 text, which the model cannot see and which costs ~100k tokens.
    """

    def __init__(self):
        self.pending: list[dict[str, Any]] = []

    def add(self, call: str, images) -> str:
        for image in images:
            data, mime = encode_model_image(image.data, image.mime_type)
            self.pending += build_image_content_blocks(
                data, mime, image.name or "image", f"(from {call}: {image.name or 'camera'})"
            )
        return f"{len(images)} image(s) from this call are attached in the next user message."

    async def drain(self):
        if not self.pending:
            return None
        blocks, self.pending = self.pending, []
        return [{"role": "user", "content": [{"type": "text", "text": "Images returned by the previous tool calls:"}, *blocks]}]


class RobotTool(Tool):
    """One EvoAB tool; calls go through the session executor (scheduling, resources, events)."""

    def __init__(self, spec: dict[str, Any], executor: ToolExecutor, inbox: ImageInbox,
                 hook: "RecordingHook | None" = None):
        self._spec, self._executor, self._inbox, self._hook = spec, executor, inbox, hook

    @property
    def name(self) -> str:
        return self._spec["name"]

    @property
    def description(self) -> str:
        return self._spec.get("description") or ""

    @property
    def parameters(self) -> dict[str, Any]:
        return self._spec.get("input_schema") or self._spec.get("parameters") or {"type": "object", "properties": {}}

    async def execute(self, **kwargs: Any) -> Any:
        started_at = time.time()
        clock = time.perf_counter()
        result = None
        try:
            provider_id = self._hook.call_id if self._hook is not None else None
            with call_context(provider_id) if provider_id else nullcontext():
                result = await asyncio.to_thread(self._executor.call, self.name, kwargs)
        finally:
            finished_at = time.time()
            duration_s = round(max(0.0, time.perf_counter() - clock), 4)
            if self._hook is not None:
                self._hook.record_tool_timing(
                    started_at=started_at,
                    finished_at=finished_at,
                    duration_s=duration_s,
                    background_job=result.job_id if result is not None and result.output is None else None,
                )
        output = result.output
        if output is None:
            return json.dumps(result.to_dict(), ensure_ascii=False)
        text = output.model_json()
        if output.images:
            text += "\n" + self._inbox.add(self.name, output.images)
        return text if output.success and not output.error else ToolResult.error(text)


def robot_tools(executor, inbox: ImageInbox, hook: "RecordingHook | None" = None) -> list[RobotTool]:
    return [RobotTool(spec, executor, inbox, hook=hook) for spec in executor.get_tool_schemas()]


def _scrub(content: Any) -> Any:
    if isinstance(content, list):
        return [{"type": "image", "omitted": True} if isinstance(b, dict) and b.get("type") in ("image_url", "image")
                else b for b in content]
    return content


class _LoopAborted(asyncio.CancelledError):
    """Internal cancellation carrying whether abort came from cancellation or episode deadline."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class RecordingHook(AgentHook):
    """Append one record per model round to ``rounds.jsonl`` and mirror active progress to ``live_state.json``."""

    def __init__(
        self,
        root: Path,
        *,
        role: str = "main",
        role_run: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        should_stop=None,
        is_cancelled=None,
        is_expired=None,
    ):
        super().__init__()
        self.root = root
        self.role = role
        self.role_run = role_run or ""
        self.model = model
        self.reasoning_effort = reasoning_effort
        self._should_stop = should_stop
        self._is_cancelled = is_cancelled
        self._is_expired = is_expired
        self._spec = None
        self.stopped_by_episode = False
        self.completed_rounds = 0
        self.completed_tool_calls = 0
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "rounds.jsonl"
        self.live_path = root / "live_state.json"
        self.started = 0.0
        self.seen = 0
        self._iter_clock = 0.0
        self._model_clock: float | None = None
        self._tools_clock: float | None = None
        self._lock = threading.Lock()
        self._live_write_lock = threading.Lock()
        self._call_id: ContextVar[str | None] = ContextVar("agent_tool_call_id", default=None)
        self._tool_timings: dict[str, dict[str, Any]] = {}
        self._queued_exec: dict[str, float] = {}
        self._round_queue_wait_s = 0.0
        self._model_intervals: list[tuple[float, float]] = []
        # Active iteration live-progress state mirrored atomically to live_state.json.
        self._iteration: int | None = None
        self._phase: str = "idle"
        self._model_started_at: float | None = None
        self._tools_started_at: float | None = None
        self._input_summary: dict[str, Any] = {}
        self._stream_reasoning: str = ""
        self._stream_reasoning_chars: int = 0
        self._stream_content: str = ""
        self._stream_content_chars: int = 0
        self._live_tools: list[dict[str, Any]] = []
        self._retry: dict[str, Any] | None = None
        self._compacting: bool = False
        self._last_live_flush: float = 0.0

    def bind_spec(self, spec: Any) -> None:
        self._spec = spec

    def wants_streaming(self) -> bool:
        return True

    @property
    def call_id(self) -> str | None:
        return self._call_id.get()

    @staticmethod
    def accepts_runner_event(event_type: type) -> bool:
        return event_type.__name__ in ("RetryStatusEvent", "ContextCompactionEvent")

    async def observe_runner_event(self, event: Any) -> None:
        """Surface provider retry waits and context compaction in live_state.json."""
        kind = type(event).__name__
        if kind == "RetryStatusEvent":
            state = getattr(event, "state", None)
            with self._lock:
                if state == "waiting":
                    self._retry = {
                        "state": "waiting",
                        "attempt": getattr(event, "attempt", None),
                        "max_attempts": getattr(event, "max_attempts", None),
                        "error_kind": getattr(event, "error_kind", None),
                        "next_retry_at": getattr(event, "next_retry_at", None),
                    }
                else:
                    self._retry = None
            self._flush_live_state(force=True)
        elif kind == "ContextCompactionEvent":
            phase = getattr(event, "phase", None)
            with self._lock:
                self._compacting = phase == "started"
            self._flush_live_state(force=True)

    def _build_live_snapshot(self) -> dict[str, Any]:
        with self._lock:
            phase = "compacting" if self._compacting else self._phase
            return {
                "iteration": self._iteration,
                "phase": phase,
                "model": self.model,
                "reasoning_effort": self.reasoning_effort,
                "started_at": self.started or None,
                "model_started_at": self._model_started_at,
                "tools_started_at": self._tools_started_at,
                "updated_at": time.time(),
                "input_summary": dict(self._input_summary),
                "streaming_reasoning": self._stream_reasoning,
                "streaming_reasoning_chars": self._stream_reasoning_chars,
                "streaming_content": self._stream_content,
                "streaming_content_chars": self._stream_content_chars,
                "tool_calls": [dict(tc) for tc in self._live_tools],
                "retry": dict(self._retry) if self._retry is not None else None,
            }

    def _flush_live_state(self, *, force: bool = False) -> None:
        if not force and (time.monotonic() - self._last_live_flush) < _LIVE_FLUSH_INTERVAL_S:
            return
        with self._live_write_lock:
            if not force and (time.monotonic() - self._last_live_flush) < _LIVE_FLUSH_INTERVAL_S:
                return
            payload = self._build_live_snapshot()
            try:
                write_json_atomic(self.live_path, payload)
                self._last_live_flush = time.monotonic()
            except (OSError, TypeError, ValueError):
                pass

    def clear_live_state(self) -> None:
        """Remove ``live_state.json`` once the agent loop terminates."""
        with self._live_write_lock:
            try:
                self.live_path.unlink(missing_ok=True)
            except OSError:
                pass

    def finalize_aborted_iteration(self, reason: str) -> None:
        """Persist an explicitly incomplete round record when the loop aborts mid-iteration."""
        with self._lock:
            iteration = self._iteration
            phase = self._phase
            if iteration is None or phase in ("idle", "between_rounds"):
                return
            started = self.started
            reasoning = self._stream_reasoning or None
            content = self._stream_content or None
            live_tools = [dict(item) for item in self._live_tools]
            pending_timings = dict(self._tool_timings)
            queue_wait_s = round(self._round_queue_wait_s, 4)
            model_intervals = list(self._model_intervals)
            self._phase = "idle"
            self._iteration = None

        finished_at = time.time()
        end_clock = time.perf_counter()
        round_s = round(max(0.0, end_clock - self._iter_clock), 4) if self._iter_clock else 0.0
        model_start = self._model_clock if self._model_clock is not None else self._iter_clock
        if model_intervals:
            llm_s = round(interval_duration(model_intervals), 4)
        elif self._tools_clock is not None and model_start:
            llm_s = round(max(0.0, self._tools_clock - model_start), 4)
        elif model_start:
            llm_s = round(max(0.0, end_clock - model_start), 4)
        else:
            llm_s = 0.0
        tool_s = round(max(0.0, end_clock - self._tools_clock), 4) if self._tools_clock is not None else 0.0

        tool_calls: list[dict[str, Any]] = []
        for item in live_tools:
            status = item.get("status")
            outcome_state = (
                "completed" if status == "completed"
                else "failed" if status == "failed"
                else "unconfirmed" if status == "running"
                else "not_started"
            )
            entry: dict[str, Any] = {
                "id": item.get("id"),
                "name": item.get("name"),
                "arguments": item.get("arguments"),
                "status": outcome_state,
            }
            if item.get("result_preview"):
                entry["result_preview"] = item["result_preview"]
            if item.get("error"):
                entry["error"] = item["error"]
            entry.update(pending_timings.get(item.get("id"), {}))
            tool_calls.append(entry)

        record = {
            "iteration": iteration,
            "incomplete": True,
            "aborted_phase": phase,
            "started_at": started,
            "finished_at": finished_at,
            "timing": {
                "round_s": round_s,
                "llm_s": llm_s,
                "tool_s": tool_s,
                "queue_wait_s": queue_wait_s,
            },
            "input": [],
            "content": content,
            "reasoning": reasoning,
            "finish_reason": reason,
            "tool_calls": tool_calls,
            "tool_events": [],
            "stop_reason": reason,
            "error": "Episode timeout budget exhausted" if reason == "timeout" else None,
        }
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass

    def observe_model_attempt(self, start: float, duration: float) -> None:
        with self._lock:
            self._model_intervals.append((start, start + duration))

    def observe_event(self, event: Any) -> None:
        """Track scheduler queue wait for tools executed during the active iteration."""
        if type(event).__name__ != "ToolExecution":
            return
        event_role = getattr(event, "role", "") or "main"
        if event_role != (self.role or "main") or getattr(event, "role_run", "") != self.role_run:
            return
        eid = getattr(event, "execution_id", "") or getattr(event, "job_id", "")
        ts = getattr(event, "timestamp_unix_s", None)
        phase = getattr(event, "phase", "")
        if not eid or ts is None:
            return
        with self._lock:
            if phase == "queued":
                self._queued_exec[eid] = float(ts)
            elif phase == "started" and eid in self._queued_exec:
                self._round_queue_wait_s += max(0.0, float(ts) - self._queued_exec.pop(eid))

    def _check_cancelled(self) -> None:
        if self._is_cancelled is not None and self._is_cancelled():
            raise _LoopAborted("cancelled")
        if self._is_expired is not None and self._is_expired():
            raise _LoopAborted("timeout")

    async def before_execute_tool(self, context, tool_call, tool, params) -> None:
        del context, tool
        self._check_cancelled()
        # nanobot invokes this in the task which executes this validated call.
        self._call_id.set(tool_call.id)
        now = time.time()
        with self._lock:
            for item in self._live_tools:
                if item["id"] == tool_call.id:
                    item["status"] = "running"
                    item["started_at"] = now
                    if isinstance(params, dict) and params and not item.get("arguments"):
                        item["arguments"] = _json_safe(params)
                    break
        self._flush_live_state(force=True)

    async def after_execute_tool(self, context, tool_call, tool, params, result) -> None:
        del context, tool, params
        now = time.time()
        is_error = bool(getattr(result, "is_error", False))
        preview = _preview_tool_result(result)
        with self._lock:
            if not is_error:
                self.completed_tool_calls += 1
            for item in self._live_tools:
                if item["id"] == tool_call.id:
                    item["status"] = "failed" if is_error else "completed"
                    item["finished_at"] = now
                    if item.get("started_at") is not None:
                        item["duration_s"] = round(max(0.0, now - item["started_at"]), 4)
                    if preview:
                        item["result_preview"] = preview
                    break
        self._flush_live_state(force=True)

    async def on_execute_tool_error(self, context, tool_call, tool, params, error) -> None:
        del context, tool, params
        now = time.time()
        with self._lock:
            for item in self._live_tools:
                if item["id"] == tool_call.id:
                    item["status"] = "failed"
                    item["finished_at"] = now
                    if item.get("started_at") is not None:
                        item["duration_s"] = round(max(0.0, now - item["started_at"]), 4)
                    item["error"] = str(error)[:300]
                    break
        self._flush_live_state(force=True)

    def record_tool_timing(self, *, started_at: float, finished_at: float,
                           duration_s: float, background_job: str | None = None) -> None:
        call_id = self._call_id.get()
        if call_id is None:
            return
        self._call_id.set(None)
        with self._lock:
            self._tool_timings[call_id] = ({"execution_id": background_job} if background_job else {
                "started_at": started_at, "finished_at": finished_at, "duration_s": duration_s,
            })

    async def before_iteration(self, context) -> None:
        self._check_cancelled()
        self.started = time.time()
        self._iter_clock = time.perf_counter()
        self._model_clock = None
        self._tools_clock = None
        new_messages = context.messages[self.seen:] if getattr(context, "messages", None) else []
        with self._lock:
            self._tool_timings = {}
            self._round_queue_wait_s = 0.0
            self._model_intervals.clear()
            self._iteration = context.iteration
            self._phase = "preparing"
            self._model_started_at = None
            self._tools_started_at = None
            self._input_summary = _summarize_input_messages(new_messages)
            self._stream_reasoning = ""
            self._stream_reasoning_chars = 0
            self._stream_content = ""
            self._stream_content_chars = 0
            self._live_tools = []
            self._retry = None
            self._compacting = False
        self._flush_live_state(force=True)

    async def before_model_request(self) -> None:
        self._check_cancelled()
        now = time.time()
        if self._model_clock is None:
            self._model_clock = time.perf_counter()
        with self._lock:
            if self._model_started_at is None:
                self._model_started_at = now
            else:
                # A second model request inside the same iteration (e.g. stream recovery or
                # malformed-tool retry) starts a fresh response stream.
                self._stream_reasoning = ""
                self._stream_reasoning_chars = 0
                self._stream_content = ""
                self._stream_content_chars = 0
            self._phase = "thinking"
            self._retry = None
        self._flush_live_state(force=True)

    async def emit_reasoning(self, reasoning_content: str | None) -> None:
        if not reasoning_content:
            return
        with self._lock:
            self._stream_reasoning_chars += len(reasoning_content)
            self._stream_reasoning = _bound_live_text(self._stream_reasoning + reasoning_content)
            if self._phase in ("preparing", "thinking"):
                self._phase = "streaming_reasoning"
        self._flush_live_state(force=False)

    async def emit_reasoning_end(self) -> None:
        self._flush_live_state(force=True)

    async def on_stream(self, context, delta: str) -> None:
        del context
        if not delta:
            return
        with self._lock:
            self._stream_content_chars += len(delta)
            self._stream_content = _bound_live_text(self._stream_content + delta)
            self._phase = "streaming"
        self._flush_live_state(force=False)

    async def on_stream_end(self, context, *, resuming: bool) -> None:
        del context, resuming
        self._flush_live_state(force=True)

    async def before_execute_tools(self, context) -> None:
        self._check_cancelled()
        self._tools_clock = time.perf_counter()
        now = time.time()
        response = getattr(context, "response", None)
        final_reasoning = getattr(response, "reasoning_content", None) or ""
        final_content = getattr(response, "content", None) or ""
        planned = [
            {
                "id": c.id,
                "name": c.name,
                "arguments": _json_safe(c.arguments),
                "status": "pending",
                "started_at": None,
                "finished_at": None,
                "duration_s": None,
                "result_preview": None,
                "error": None,
            }
            for c in (getattr(context, "tool_calls", None) or ())
        ]
        with self._lock:
            self._tools_started_at = now
            self._phase = "executing_tools"
            self._retry = None
            if final_reasoning and len(final_reasoning) >= self._stream_reasoning_chars:
                self._stream_reasoning_chars = len(final_reasoning)
                self._stream_reasoning = _bound_live_text(final_reasoning)
            if final_content and len(final_content) >= self._stream_content_chars:
                self._stream_content_chars = len(final_content)
                self._stream_content = _bound_live_text(final_content)
            self._live_tools = planned
        self._flush_live_state(force=True)

    async def after_iteration(self, context) -> None:
        finished_at = time.time()
        end_clock = time.perf_counter()
        round_s = round(max(0.0, end_clock - self._iter_clock), 4)
        model_start = self._model_clock if self._model_clock is not None else self._iter_clock
        if self._tools_clock is not None:
            llm_s = round(max(0.0, self._tools_clock - model_start), 4)
            tool_s = round(max(0.0, end_clock - self._tools_clock), 4)
        else:
            llm_s = round(max(0.0, end_clock - model_start), 4)
            tool_s = 0.0
        with self._lock:
            if self._model_intervals:
                llm_s = round(interval_duration(self._model_intervals), 4)
            pending_timings = dict(self._tool_timings)
            queue_wait_s = round(self._round_queue_wait_s, 4)

        tool_calls: list[dict[str, Any]] = []
        for c in context.tool_calls:
            entry: dict[str, Any] = {"id": c.id, "name": c.name, "arguments": c.arguments}
            entry.update(pending_timings.get(c.id, {}))
            tool_calls.append(entry)

        response = context.response
        new = context.messages[self.seen:]
        self.seen = len(context.messages)
        record = {
            "iteration": context.iteration,
            "started_at": self.started,
            "finished_at": finished_at,
            "timing": {
                "round_s": round_s,
                "llm_s": llm_s,
                "tool_s": tool_s,
                "queue_wait_s": queue_wait_s,
            },
            "input": [{"role": m.get("role"), "name": m.get("name"), "content": _scrub(m.get("content"))} for m in new],
            "content": getattr(response, "content", None),
            "reasoning": getattr(response, "reasoning_content", None),
            "finish_reason": getattr(response, "finish_reason", None),
            "tool_calls": tool_calls,
            "tool_events": context.tool_events,
            "stop_reason": context.stop_reason,
            "error": context.error,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self.completed_rounds += 1
        if self._should_stop is not None and self._spec is not None and self._should_stop():
            self.stopped_by_episode = True
            self._spec.max_iterations = context.iteration + 1
        with self._lock:
            self._phase = "between_rounds"
        with self._live_write_lock:
            try:
                write_json_atomic(self.live_path, {
                    "iteration": context.iteration,
                    "phase": "between_rounds",
                    "model": self.model,
                    "reasoning_effort": self.reasoning_effort,
                    "completed_iteration": context.iteration,
                    "updated_at": finished_at,
                })
                self._last_live_flush = time.monotonic()
            except (OSError, TypeError, ValueError):
                pass

    def finalize_content(self, context, content: str | None) -> str | None:
        """Suppress nanobot's max-iterations fallback text when stopping cleanly on episode end."""
        del context
        if self.stopped_by_episode:
            return ""
        return content
