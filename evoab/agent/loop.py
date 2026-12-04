"""EvoAB's single built-in tool-calling agent.

``--model`` names a model preset from :mod:`evoab.agent.models.catalog`, which owns
provider connections, request APIs, retries and usage accounting. Every capability
(motion, direct action chunks, continuous code, perception, skills, policies,
delegation, episode completion) is exposed as a tool in this unified loop.
"""

from __future__ import annotations

import asyncio
import inspect
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from evoab.agent.contracts import AgentLaunch, AgentResult
from evoab.agent.models.probe import probe_native_preset
from evoab.records.artifacts.usage import llm_call_scope, sum_usages
from evoab.runtime.correlation import execution_role


def _consolidator(workspace: Path, registry):
    """Transcript consolidator over run-local storage."""
    from nanobot.agent.memory import Consolidator, MemoryStore
    from nanobot.session.manager import SessionManager

    workspace.mkdir(parents=True, exist_ok=True)
    return Consolidator(
        store=MemoryStore(workspace),
        sessions=SessionManager(workspace),
        build_messages=lambda history, current_message=None, **_: list(history),
        get_tool_definitions=registry.get_definitions,
    )


def _scoped_compaction(fn, *, session_dir: Path | None, role: str, preset: str):
    async def _wrapped(*args, **kwargs):
        with llm_call_scope(session_dir, role=role, phase="compaction", preset=preset):
            result = fn(*args, **kwargs)
            return await result if inspect.isawaitable(result) else result

    return _wrapped


class NativeAgent:
    workbench_launch = AgentLaunch(
        label="EvoAB 内置 Agent",
        description="使用 EvoAB 统一工具 Agent 与模型预设。",
        probe_preset=probe_native_preset,
    )

    @classmethod
    def validate_config(cls, args, explicit: set[str]) -> None:
        from evoab.agent.models import catalog

        names = {p["name"] for p in catalog.presets()}
        if args.model not in names:
            raise ValueError(
                f"--model must name a model preset (evoab models); configured: {', '.join(sorted(names)) or 'none'}"
            )

    @classmethod
    def config_options(cls, args) -> dict[str, Any]:
        return {"reasoning_effort": args.reasoning_effort}

    def __init__(
        self,
        *,
        model: str,
        timeout_s: float | None = None,
        reasoning_effort: str | None = None,
        role: str = "main",
        accounting_dir: Path | None = None,
    ):
        self.preset = model
        self.timeout_s = timeout_s
        self.reasoning_effort = reasoning_effort
        self.role = role
        self.accounting_dir = accounting_dir
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._cancel_reason: str | None = None
        self._cancelled = False
        self._timed_out = False
        self._active_loop: asyncio.AbstractEventLoop | None = None
        self._active_task: asyncio.Task[Any] | None = None

    def cancel(self, reason: str) -> None:
        with self._lock:
            self._cancelled = True
            self._cancel_reason = reason
            self._cancel_event.set()
            loop = self._active_loop
            task = self._active_task
        if loop is not None and task is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass

    def close(self) -> None:
        return None

    def run(
        self,
        *,
        prompt,
        task: str,
        toolkit,
        executor,
        max_turns: int = 50,
        event_bus=None,
        session_dir: Path | None = None,
        role: str | None = None,
        should_stop: Callable[[], bool] | None = None,
        deadline: float | None = None,
        on_abort: Callable[[str], None] | None = None,
    ) -> AgentResult:
        """Run the unified tool-calling loop with only this role's enabled tools registered."""
        from nanobot.agent.runner import AgentRunner, AgentRunSpec
        from nanobot.agent.tools.registry import ToolRegistry
        from nanobot.events import EventSink
        from nanobot.llm_usage.context import llm_usage_source
        from nanobot.utils.llm_runtime import LLMRuntime

        from evoab.agent.calls import ImageInbox, RecordingHook, _LoopAborted, encode_model_image, robot_tools
        from evoab.agent.models.catalog import ModelClient

        resolved_role = role or self.role
        call_dir = self.accounting_dir or session_dir
        role_run = Path(session_dir).name if self.accounting_dir is not None else None
        started = time.time()
        effective_deadline = deadline
        if effective_deadline is None and self.timeout_s is not None:
            effective_deadline = time.monotonic() + max(0.0, float(self.timeout_s))
        is_expired = (
            (lambda: time.monotonic() >= effective_deadline)
            if effective_deadline is not None
            else None
        )
        if self._cancel_event.is_set():
            return AgentResult(
                success=False,
                message="",
                error=None,
                stop_reason="cancelled",
                turns_used=0,
                tool_calls=0,
                steps_used=0,
                elapsed_s=0.0,
                trace_format="native",
            )
        if is_expired is not None and is_expired():
            if on_abort is not None:
                on_abort("timeout")
            return AgentResult(
                success=False,
                message="",
                error="Episode timeout budget exhausted",
                stop_reason="timeout",
                turns_used=0,
                tool_calls=0,
                steps_used=0,
                elapsed_s=0.0,
                trace_format="native",
            )
        client = ModelClient(self.preset, reasoning_effort=self.reasoning_effort, prune_stale_images=True)
        registry = ToolRegistry()
        inbox = ImageInbox()
        root = Path(session_dir or ".") / "agent"
        hook = RecordingHook(
            root,
            role=resolved_role,
            role_run=role_run,
            model=client.model,
            reasoning_effort=client.reasoning_effort,
            should_stop=should_stop,
            is_cancelled=self._cancel_event.is_set,
            is_expired=is_expired,
        )
        for tool in robot_tools(executor, inbox, hook=hook):
            registry.register(tool)
        runtime = LLMRuntime.capture(
            client._provider,
            client.model,
            context_window_tokens=200_000,
            model_preset=self.preset,
        ).with_generation_overrides(
            reasoning_effort=client.reasoning_effort,
            max_tokens=client.max_tokens,
        )
        user_blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt.user}]
        if getattr(prompt, "observation_text", None):
            user_blocks.append({"type": "text", "text": prompt.observation_text})
        for image in prompt.images:
            from nanobot.utils.helpers import build_image_content_blocks

            data, mime = encode_model_image(image.data, image.mime_type)
            user_blocks += build_image_content_blocks(
                data, mime, image.name or "image", image.name or "image"
            )
        messages = (
            ([{"role": "system", "content": prompt.system}] if prompt.system else [])
            + [{"role": "user", "content": user_blocks}]
        )
        consolidator = _consolidator(root / "workspace", registry)
        session_key = f"evoab:{root.parent.name}"
        definitions = registry.get_definitions()
        spec = AgentRunSpec(
            initial_messages=messages,
            tools=registry,
            runtime=runtime,
            max_iterations=max_turns or 1000,
            max_tool_result_chars=16_000,
            hook=hook,
            finalize_on_max_iterations=False,
            error_message=None,
            llm_usage_source="api",
            session_key=session_key,
            injection_callback=inbox.drain,
            events=EventSink(publish=hook.observe_runner_event, accepts_type=hook.accepts_runner_event),
            consolidate_history=_scoped_compaction(
                partial(
                    consolidator.summarize_transcript,
                    runtime=runtime,
                    session_key=session_key,
                    tools=definitions,
                    persist=False,
                ),
                session_dir=call_dir,
                role=resolved_role,
                preset=self.preset,
            ),
            consolidate_provider_compaction=_scoped_compaction(
                partial(
                    consolidator.summarize_provider_compaction,
                    runtime=runtime,
                    session_key=session_key,
                    tools=definitions,
                    persist=False,
                ),
                session_dir=call_dir,
                role=resolved_role,
                preset=self.preset,
            ),
        )
        hook.bind_spec(spec)

        async def go():
            with (
                execution_role(resolved_role, role_run or ""),
                llm_usage_source("api"),
                llm_call_scope(
                    call_dir,
                    role_run=role_run,
                    role=resolved_role,
                    phase="agent",
                    preset=self.preset,
                    observe_attempt=hook.observe_model_attempt,
                ),
            ):
                return await AgentRunner().run(spec)

        observer = hook.observe_event
        if event_bus is not None:
            event_bus.subscribe(observer)
        outcome = None
        cancelled = False
        timed_out = False
        self._timed_out = False

        async def _run_tracked():
            task = asyncio.current_task()
            loop = asyncio.get_running_loop()
            timer_handle = None
            with self._lock:
                self._active_loop = loop
                self._active_task = task
                already_cancelled = self._cancel_event.is_set()
            if already_cancelled:
                raise _LoopAborted("cancelled")
            if effective_deadline is not None:
                remaining = effective_deadline - time.monotonic()
                if remaining <= 0:
                    self._timed_out = True
                    raise _LoopAborted("timeout")

                def _expire() -> None:
                    self._timed_out = True
                    if on_abort is not None:
                        try:
                            on_abort("timeout")
                        except Exception:  # noqa: BLE001
                            pass
                    if task is not None and not task.done():
                        task.cancel()

                timer_handle = loop.call_later(remaining, _expire)
            try:
                return await go()
            finally:
                if timer_handle is not None:
                    timer_handle.cancel()

        try:
            outcome = client._loop.run_until_complete(_run_tracked())
        except _LoopAborted as exc:
            if exc.reason == "timeout":
                timed_out = True
            else:
                cancelled = True
        except asyncio.CancelledError:
            if self._timed_out and not self._cancel_event.is_set():
                timed_out = True
            else:
                cancelled = True
        finally:
            with self._lock:
                self._active_task = None
                self._active_loop = None
            if timed_out or (self._timed_out and not self._cancel_event.is_set()):
                if on_abort is not None:
                    try:
                        on_abort("timeout")
                    except Exception:  # noqa: BLE001
                        pass
                hook.finalize_aborted_iteration("timeout")
            elif cancelled or self._cancel_event.is_set():
                if on_abort is not None:
                    try:
                        on_abort("cancelled")
                    except Exception:  # noqa: BLE001
                        pass
                hook.finalize_aborted_iteration("cancelled")
            hook.clear_live_state()
            if event_bus is not None:
                event_bus.unsubscribe(observer)
            client.close()
        if timed_out or (self._timed_out and not self._cancel_event.is_set()):
            return AgentResult(
                success=False,
                message="",
                error="Episode timeout budget exhausted",
                stop_reason="timeout",
                turns_used=hook.completed_rounds,
                tool_calls=hook.completed_tool_calls,
                steps_used=hook.completed_rounds + hook.completed_tool_calls,
                elapsed_s=time.time() - started,
                trace_format="native",
            )
        if cancelled or self._cancel_event.is_set():
            return AgentResult(
                success=False,
                message="",
                error=None,
                stop_reason="cancelled",
                turns_used=hook.completed_rounds,
                tool_calls=hook.completed_tool_calls,
                steps_used=hook.completed_rounds + hook.completed_tool_calls,
                elapsed_s=time.time() - started,
                trace_format="native",
            )
        round_usages = getattr(outcome, "round_usages", None) or ()
        usage = sum_usages(round_usages, requests_per_item=1)
        stop_reason = (
            "episode_ended"
            if hook.stopped_by_episode
            else (None if outcome.stop_reason == "completed" else outcome.stop_reason)
        )
        return AgentResult(
            success=outcome.error is None,
            message="" if hook.stopped_by_episode else (outcome.final_content or ""),
            error=outcome.error,
            stop_reason=stop_reason,
            turns_used=len(outcome.round_usages),
            tool_calls=len(outcome.tools_used),
            steps_used=len(outcome.round_usages) + len(outcome.tools_used),
            elapsed_s=time.time() - started,
            trace_format="native",
            usage=usage,
        )


def agent_launch(name: str) -> AgentLaunch | None:
    """Studio's launch settings for the built-in agent; there is no other agent."""
    return NativeAgent.workbench_launch if name == "native" else None


def list_agent_launches() -> dict[str, AgentLaunch]:
    return {"native": NativeAgent.workbench_launch}
