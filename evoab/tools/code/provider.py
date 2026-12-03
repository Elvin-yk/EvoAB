"""Continuous code generation (``write_code``) and persistent execution (``run_code``) tools.

Both tools operate on ONE persistent episode workspace (``<session_dir>/scratch/``,
default file ``main.py``) and per-role sandboxed Python workers connected over
private authenticated AF_UNIX socketpair channels to each role's authorized
robot ``ToolView``.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping
import heapq
import json
import os
from pathlib import Path
import queue
import select
import socket
import stat
import subprocess
import threading
import time
from typing import Any

from evoab.agent.context.prompt import PromptContribution
from evoab.envs.composition import ModuleSelection, ToolModule
from evoab.runtime.correlation import active_held_leases, current_call, current_role, current_role_run
from evoab.runtime.scheduler import ToolExecutionPolicy
from evoab.tools.code.bridge import CodePolicyBridge
from evoab.tools.code.sandbox import prepare_worker_launch
from evoab.tools.toolkit import ImageAttachment, ToolOutput, ToolProvider, ToolSpec, bind_tools, schema

WRITE_CODE = "write_code"
RUN_CODE = "run_code"
NAMES = (WRITE_CODE, RUN_CODE)
DEFAULT_FILE = "main.py"
MAX_OUTPUT_CHARS = 12_000
MAX_IMAGES = 6
_MAX_IMAGE_BYTES = 16 * 1024 * 1024
_MAX_TOTAL_IMAGE_BYTES = 32 * 1024 * 1024
_SHUTDOWN_GRACE_S = 1.5
_STARTUP_TIMEOUT_S = 15.0


def tool_policies(names=NAMES) -> dict[str, ToolExecutionPolicy]:
    policies = {
        WRITE_CODE: ToolExecutionPolicy(resource_key="code", concurrency="exclusive"),
        RUN_CODE: ToolExecutionPolicy(resource_key="code", concurrency="exclusive", mutates_world=True),
    }
    return {name: policies[name] for name in names}


def tool_specs(names=NAMES) -> list[ToolSpec]:
    specs = [
        ToolSpec(
            WRITE_CODE,
            "Create, append to, or surgically edit a Python file inside this episode's continuous code workspace "
            "(default 'main.py'). Build on existing code across turns with mode='append' or mode='edit' instead of "
            "rewriting from scratch. Syntax is checked before saving; returns numbered preview and workspace file list.",
            schema(
                {
                    "path": {
                        "type": "string",
                        "default": DEFAULT_FILE,
                        "description": "Relative .py path inside the episode code workspace (default 'main.py').",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["write", "append", "edit"],
                        "default": "write",
                        "description": "write: create/replace file; append: add block to end; edit: replace old_text with new_text.",
                    },
                    "code": {
                        "type": "string",
                        "description": "Python source to write or append (also accepted as replacement text for edit).",
                    },
                    "old_text": {
                        "type": "string",
                        "description": "Exact existing text to replace when mode='edit'.",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "Replacement text when mode='edit'.",
                    },
                    "replace_all": {
                        "type": "boolean",
                        "default": False,
                        "description": "Replace every occurrence of old_text when mode='edit'.",
                    },
                },
            ),
        ),
        ToolSpec(
            RUN_CODE,
            "Execute a workspace Python file, entry function, or inline snippet inside this episode's persistent "
            "Python session. Variables, imports, helper functions and the pre-connected `robot` client persist across "
            "calls. Camera images captured by robot calls are attached automatically.",
            schema(
                {
                    "path": {
                        "type": "string",
                        "description": "Optional relative .py workspace file to execute (defaults to 'main.py' if code is omitted).",
                    },
                    "code": {
                        "type": "string",
                        "description": "Optional Python snippet to run directly in the persistent namespace.",
                    },
                    "entry": {
                        "type": "string",
                        "description": "Optional function name in the workspace namespace to invoke after loading path.",
                    },
                    "reset": {
                        "type": "boolean",
                        "default": False,
                        "description": "Reset the in-memory Python namespace before running (workspace files are preserved).",
                    },
                    "timeout_s": {
                        "type": "number",
                        "minimum": 1,
                        "maximum": 3600,
                        "default": 300,
                        "description": "Wall-clock execution timeout in seconds.",
                    },
                },
            ),
        ),
    ]
    return [spec for spec in specs if spec.name in names]


class _WorkerCancelled(RuntimeError):
    """Raised when a worker is cancelled or closed before or during spawn."""


class _WorkerStartupError(RuntimeError):
    """Raised when the isolated worker fails to complete sandbox startup within the budget."""


class _PersistentWorker:
    """Supervise one sandboxed, long-lived Python subprocess for continuous ``run_code`` calls."""

    def __init__(
        self,
        workspace_dir: Path,
        image_dir: Path,
        *,
        repo_root: Path,
        open_channel: Callable[[], tuple[socket.socket, Callable[[], None]]] | None = None,
        extra_env: dict[str, str] | None = None,
    ):
        self._workspace_dir = workspace_dir
        self._image_dir = image_dir
        self._repo_root = repo_root
        self._open_channel = open_channel
        self._extra_env = dict(extra_env or {})
        self._exec_lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._resp_queue: queue.Queue[str | None] | None = None
        self._channel_close: Callable[[], None] | None = None
        self._cancelled = False
        self._closed = False

    def _spawn_locked(self) -> tuple[subprocess.Popen[str], queue.Queue[str | None]]:
        """Spawn a new sandboxed worker generation (no ``preexec_fn``) with its own response queue."""
        if self._cancelled or self._closed:
            raise _WorkerCancelled("Code worker was cancelled or closed")
        self._workspace_dir.mkdir(parents=True, exist_ok=True)
        child_sock: socket.socket | None = None
        channel_close: Callable[[], None] | None = None
        spec_r_fd: int | None = None
        pass_fds: list[int] = []
        bridge_fd: int | None = None
        if self._open_channel is not None:
            child_sock, channel_close = self._open_channel()
            bridge_fd = child_sock.fileno()
            os.set_inheritable(bridge_fd, True)
            pass_fds.append(bridge_fd)
        try:
            launch = prepare_worker_launch(
                self._workspace_dir,
                self._image_dir,
                repo_root=self._repo_root,
                bridge_fd=bridge_fd,
                extra_env=self._extra_env,
            )
            env = dict(launch.env)
            if launch.sandbox_spec_bytes is not None:
                r_fd, w_fd = os.pipe()
                view = memoryview(launch.sandbox_spec_bytes)
                try:
                    while view:
                        written = os.write(w_fd, view)
                        view = view[written:]
                finally:
                    os.close(w_fd)
                os.set_inheritable(r_fd, True)
                spec_r_fd = r_fd
                pass_fds.append(r_fd)
                env["EVOAB_CODE_SANDBOX_FD"] = str(r_fd)

            proc = subprocess.Popen(
                launch.argv,
                cwd=launch.cwd,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                pass_fds=tuple(pass_fds),
            )
        except BaseException:
            if channel_close is not None:
                channel_close()
            raise
        finally:
            if spec_r_fd is not None:
                try:
                    os.close(spec_r_fd)
                except OSError:
                    pass
            if child_sock is not None:
                try:
                    child_sock.close()
                except OSError:
                    pass

        assert proc.stdin is not None
        os.set_blocking(proc.stdin.fileno(), False)

        resp_queue: queue.Queue[str | None] = queue.Queue()
        self._proc = proc
        self._resp_queue = resp_queue
        self._channel_close = channel_close

        def _pump(target_proc: subprocess.Popen[str], target_queue: queue.Queue[str | None]) -> None:
            assert target_proc.stdout is not None
            try:
                for line in target_proc.stdout:
                    target_queue.put(line)
            except OSError:
                pass
            finally:
                target_queue.put(None)

        threading.Thread(
            target=_pump,
            args=(proc, resp_queue),
            name="evoab-code-worker-reader",
            daemon=True,
        ).start()
        return proc, resp_queue

    def _ensure_process(self, *, deadline: float) -> tuple[subprocess.Popen[str], queue.Queue[str | None]]:
        stale_proc: subprocess.Popen[str] | None = None
        stale_ch: Callable[[], None] | None = None
        spawned = False
        with self._proc_lock:
            if self._cancelled or self._closed:
                raise _WorkerCancelled("Code worker was cancelled or closed")
            if self._proc is None or self._proc.poll() is not None or self._resp_queue is None:
                stale_proc, stale_ch = self._detach_locked()
                proc, resp_queue = self._spawn_locked()
                spawned = True
            else:
                proc, resp_queue = self._proc, self._resp_queue
        if stale_proc is not None or stale_ch is not None:
            self._terminate_proc(stale_proc, stale_ch, graceful=False, timeout_s=0.5)
        if spawned:
            # Wait for the trusted launcher's {"ready": true} handshake under a bounded startup deadline.
            startup_wait = min(_STARTUP_TIMEOUT_S, max(0.05, deadline - time.monotonic()))
            try:
                ready_line = resp_queue.get(timeout=startup_wait)
            except queue.Empty as exc:
                self._drop_and_terminate(proc, graceful=False, timeout_s=0.5)
                raise _WorkerStartupError("Sandboxed code worker timed out during isolation startup") from exc
            if ready_line is None:
                stderr_tail = self._bounded_stderr(proc)
                self._drop_and_terminate(proc, graceful=False, timeout_s=0.5)
                with self._proc_lock:
                    if self._cancelled or self._closed:
                        raise _WorkerCancelled("Code worker cancelled during startup")
                raise _WorkerStartupError(
                    stderr_tail.strip() or "Sandboxed code worker failed during isolation startup"
                )
            try:
                ready_payload = json.loads(ready_line)
            except ValueError as exc:
                self._drop_and_terminate(proc, graceful=False, timeout_s=0.5)
                raise _WorkerStartupError(f"Malformed worker startup handshake: {ready_line[:200]}") from exc
            if not ready_payload.get("ready"):
                self._drop_and_terminate(proc, graceful=False, timeout_s=0.5)
                raise _WorkerStartupError(f"Worker isolation handshake failed: {ready_payload}")
        return proc, resp_queue

    def _detach_locked(self) -> tuple[subprocess.Popen[str] | None, Callable[[], None] | None]:
        proc = self._proc
        channel_close = self._channel_close
        self._proc = None
        self._resp_queue = None
        self._channel_close = None
        return proc, channel_close

    def _drop_and_terminate(
        self,
        proc: subprocess.Popen[str],
        *,
        graceful: bool = False,
        timeout_s: float = _SHUTDOWN_GRACE_S,
    ) -> None:
        with self._proc_lock:
            if self._proc is proc:
                old_proc, old_ch = self._detach_locked()
            else:
                old_proc, old_ch = proc, None
        self._terminate_proc(old_proc, old_ch, graceful=graceful, timeout_s=timeout_s)

    @staticmethod
    def _terminate_proc(
        proc: subprocess.Popen[str] | None,
        channel_close: Callable[[], None] | None,
        *,
        graceful: bool = False,
        timeout_s: float = _SHUTDOWN_GRACE_S,
    ) -> None:
        """Signal/kill process BEFORE closing pipes so cancellation never blocks on a full stdin pipe."""
        if channel_close is not None:
            try:
                channel_close()
            except Exception:  # noqa: BLE001
                pass
        if proc is None:
            return
        if graceful and proc.poll() is None and proc.stdin is not None:
            try:
                fd = proc.stdin.fileno()
                _, writable, _ = select.select([], [fd], [], 0.1)
                if writable:
                    os.write(fd, (json.dumps({"cmd": "shutdown"}) + "\n").encode("utf-8"))
                    proc.wait(timeout=min(0.4, timeout_s))
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
        # Terminate / kill FIRST to unblock any stalled pipe reader or writer immediately.
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream:
                    stream.close()
            except OSError:
                pass

    @staticmethod
    def _write_line_with_deadline(proc: subprocess.Popen[str], data: bytes, *, deadline: float) -> tuple[bool, bool]:
        """Write ``data`` to non-blocking stdin within ``deadline``.

        Returns ``(completed, bytes_written_any)`` so callers never automatically resend a
        partially transmitted request.
        """
        assert proc.stdin is not None
        fd = proc.stdin.fileno()
        view = memoryview(data)
        sent = 0
        total = len(data)
        while sent < total:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False, sent > 0
            try:
                _, writable, _ = select.select([], [fd], [], min(remaining, 0.25))
            except (OSError, ValueError):
                return False, sent > 0
            if not writable:
                if proc.poll() is not None:
                    return False, sent > 0
                continue
            try:
                written = os.write(fd, view[sent:])
            except BlockingIOError:
                continue
            except OSError:
                return False, sent > 0
            if written <= 0:
                return False, sent > 0
            sent += written
        return True, sent > 0

    @staticmethod
    def _bounded_stderr(proc: subprocess.Popen[str]) -> str:
        """Read bounded stderr ONLY after confirming the process has actually exited."""
        if proc.poll() is None:
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                return ""
        if proc.stderr is None:
            return ""
        try:
            return proc.stderr.read(4096)
        except OSError:
            return ""

    def execute(self, payload: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        with self._exec_lock:
            try:
                proc, resp_queue = self._ensure_process(deadline=deadline)
            except _WorkerCancelled:
                return {
                    "ok": False,
                    "exit_code": None,
                    "stdout": "",
                    "stderr": "run_code cancelled before execution",
                    "traceback": "",
                    "defined_names": [],
                    "cancelled": True,
                    "no_execution": True,
                }
            except _WorkerStartupError as error:
                return {
                    "ok": False,
                    "exit_code": 1,
                    "stdout": "",
                    "stderr": str(error),
                    "traceback": "",
                    "defined_names": [],
                    "no_execution": True,
                }

            encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            written_ok, sent_any = self._write_line_with_deadline(proc, encoded, deadline=deadline)
            if not written_ok:
                # Never auto-resend if any byte may have reached the worker.
                if not sent_any and proc.poll() is not None:
                    self._drop_and_terminate(proc, graceful=False, timeout_s=0.5)
                    try:
                        proc, resp_queue = self._ensure_process(deadline=deadline)
                    except (_WorkerCancelled, _WorkerStartupError) as error:
                        return {
                            "ok": False,
                            "exit_code": None if isinstance(error, _WorkerCancelled) else 1,
                            "stdout": "",
                            "stderr": str(error),
                            "traceback": "",
                            "defined_names": [],
                            "no_execution": True,
                            **({"cancelled": True} if isinstance(error, _WorkerCancelled) else {}),
                        }
                    written_ok, sent_any = self._write_line_with_deadline(proc, encoded, deadline=deadline)

            if not written_ok:
                self._drop_and_terminate(proc, graceful=False, timeout_s=_SHUTDOWN_GRACE_S)
                with self._proc_lock:
                    was_cancelled = self._cancelled or self._closed
                return {
                    "ok": False,
                    "exit_code": None,
                    "stdout": "",
                    "stderr": (
                        "run_code cancelled while sending request"
                        if was_cancelled
                        else f"Code request write timed out after {timeout_s:g} s; execution state is uncertain."
                    ),
                    "traceback": "",
                    "defined_names": [],
                    "timed_out": not was_cancelled,
                    "cancelled": was_cancelled,
                    "execution_uncertain": sent_any,
                    **({"no_execution": True} if not sent_any else {}),
                }

            remaining = max(0.001, deadline - time.monotonic())
            try:
                line = resp_queue.get(timeout=remaining)
            except queue.Empty:
                self._drop_and_terminate(proc, graceful=False, timeout_s=_SHUTDOWN_GRACE_S)
                return {
                    "ok": False,
                    "exit_code": None,
                    "stdout": "",
                    "stderr": f"Code execution timed out after {timeout_s:g} s; robot calls already sent may have run.",
                    "traceback": "",
                    "defined_names": [],
                    "timed_out": True,
                    "execution_uncertain": True,
                }
            if line is None:
                with self._proc_lock:
                    was_cancelled = self._cancelled or self._closed
                stderr_tail = self._bounded_stderr(proc)
                self._drop_and_terminate(proc, graceful=False, timeout_s=0.5)
                return {
                    "ok": False,
                    "exit_code": None if was_cancelled else (proc.returncode if proc.returncode is not None else 1),
                    "stdout": "",
                    "stderr": (
                        "run_code cancelled"
                        if was_cancelled
                        else (stderr_tail or "Persistent Python worker exited unexpectedly.")
                    ),
                    "traceback": "",
                    "defined_names": [],
                    **({"cancelled": True} if was_cancelled else {}),
                }
            return json.loads(line)

    def cancel(self) -> None:
        """Stop this worker immediately without waiting on ``_exec_lock`` and forbid future spawns."""
        with self._proc_lock:
            self._cancelled = True
            proc, channel_close = self._detach_locked()
        self._terminate_proc(proc, channel_close, graceful=False, timeout_s=_SHUTDOWN_GRACE_S)

    def close(self) -> None:
        """Close this worker with a bounded deadline independent of any in-flight script timeout."""
        with self._proc_lock:
            self._closed = True
            proc, channel_close = self._detach_locked()
        self._terminate_proc(proc, channel_close, graceful=True, timeout_s=_SHUTDOWN_GRACE_S)


class CodeTools(ToolProvider):
    """Continuous workspace code authoring (``write_code``) and persistent execution (``run_code``)."""

    provider_id = "code"

    def __init__(
        self,
        workspace_dir: Path,
        image_dir: Path,
        *,
        names=NAMES,
        extra_env: dict[str, str] | None = None,
    ):
        if not names or len(set(names)) != len(names) or not set(names) <= set(NAMES):
            raise ValueError("Select distinct supported code tools")
        self.names = tuple(names)
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.history_dir = self.workspace_dir / ".history"
        self.image_dir = Path(image_dir).resolve()
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self._extra_env = dict(extra_env or {})
        self._bridge: CodePolicyBridge | None = None
        self._default_role: str = "main"
        self._workers: dict[str, _PersistentWorker] = {}
        self._role_schemas: dict[str, list[dict[str, Any]]] = {}
        self._versions: dict[str, int] = {}
        self._lock = threading.Lock()
        self._cancelled = False
        self._closed = False

    def bind_executor(self, executor, *, event_bus=None, default_role: str = "main") -> None:
        """Bind one robot tool executor for single-role code runs."""
        self.bind_role_executors({default_role: executor}, default_role=default_role, event_bus=event_bus)

    def bind_role_executors(
        self,
        role_executors: Mapping[str, Any],
        *,
        default_role: str = "main",
        event_bus=None,
    ) -> None:
        """Bind per-role robot tool executors so each role only invokes its own authorized tools."""
        if self._bridge is not None:
            return
        self._default_role = default_role if default_role in role_executors else next(iter(role_executors))
        self._bridge = CodePolicyBridge(role_executors, default_role=self._default_role, event_bus=event_bus)
        self._role_schemas = {
            role: list(self._bridge.get_tool_schemas(role))
            for role in role_executors
        }
        self._write_api_reference(self._default_role)

    def set_event_bus(self, event_bus) -> None:
        if self._bridge is not None:
            self._bridge.set_event_bus(event_bus)

    def cancel(self, reason: str = "cancelled") -> None:
        del reason
        with self._lock:
            self._cancelled = True
            workers = list(self._workers.values())
        if self._bridge is not None:
            self._bridge.revoke()
        for worker in workers:
            worker.cancel()

    def _write_api_reference(self, role: str) -> None:
        schemas = self._role_schemas.get(role) or []
        if not schemas:
            return
        lines = [
            "# Robot API reference (available via pre-connected `robot` inside `run_code`)",
            "",
            "Use `robot.tools.<name>(**kwargs)` or `robot.call('<name>', **kwargs)`.",
            "Each call returns a `CodeResult` with `.data`, `.images`, `.call_ok`, `.state`, `.feedback`.",
            "Print receipts with `print(result)`; camera images from robot calls are attached automatically.",
            "",
        ]
        for spec in schemas:
            lines.append(f"## {spec['name']}")
            if spec.get("description"):
                lines.append(spec["description"])
            lines.append("```json")
            lines.append(json.dumps(spec.get("input_schema") or {}, indent=2))
            lines.append("```")
            lines.append("")
        (self.workspace_dir / "robot_api.md").write_text("\n".join(lines), encoding="utf-8")

    def prompt_contributions_for(self, role: str | None = None):
        target_role = role or self._default_role
        schemas = self._role_schemas.get(target_role, ())
        api_lines = []
        for spec in schemas:
            props = list(((spec.get("input_schema") or {}).get("properties") or {}).keys())
            sig = ", ".join(props)
            api_lines.append(f"- `robot.tools.{spec['name']}({sig})`")
        api_block = ("\nAvailable Robot API inside `run_code`:\n" + "\n".join(api_lines)) if api_lines else ""
        text = (
            "Continuous code workspace (`write_code` + `run_code`): all `.py` files live in one persistent workspace "
            "(default `main.py`). Prefer `write_code(mode='append'|'edit')` to iterate on existing code rather than "
            "rewriting from scratch. `run_code` executes in one persistent Python session where variables, functions "
            "and the connected `robot` client persist across calls (pass `reset=True` only to clear memory). "
            "Robot calls inside code return `CodeResult(data, images, call_id)` and attach new camera images automatically."
            + api_block
        )
        return (PromptContribution(system=text, source="tools/code"),)

    @property
    def prompt_contributions(self):
        return self.prompt_contributions_for(self._default_role)

    def get_tools(self):
        return bind_tools(
            tool_specs(self.names),
            provider_id=self.provider_id,
            handlers={WRITE_CODE: self.write_code, RUN_CODE: self.run_code},
        )

    def _resolve_workspace_file(self, raw_path: str | None) -> tuple[str, Path]:
        rel = (raw_path or DEFAULT_FILE).strip()
        if not rel:
            rel = DEFAULT_FILE
        candidate = Path(rel)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError("path must be a relative .py path inside the episode workspace")
        if any(part.startswith(".") for part in candidate.parts):
            raise ValueError("hidden files and directories are reserved in the code workspace")
        if candidate.suffix != ".py":
            raise ValueError("path must end with .py")
        resolved = (self.workspace_dir / candidate).resolve()
        if not resolved.is_relative_to(self.workspace_dir):
            raise ValueError("path escapes the episode code workspace")
        return candidate.as_posix(), resolved

    def _workspace_files(self) -> list[str]:
        files = []
        for path in sorted(self.workspace_dir.rglob("*.py")):
            if path.is_relative_to(self.history_dir):
                continue
            resolved = path.resolve()
            if resolved.is_relative_to(self.workspace_dir) and resolved.is_file():
                files.append(resolved.relative_to(self.workspace_dir).as_posix())
        return files

    def write_code(
        self,
        path: str = DEFAULT_FILE,
        mode: str = "write",
        code: str | None = None,
        old_text: str | None = None,
        new_text: str | None = None,
        replace_all: bool = False,
    ) -> ToolOutput:
        try:
            rel_path, target = self._resolve_workspace_file(path)
        except ValueError as error:
            return ToolOutput(success=False, error=str(error), extra={"no_execution": True})

        with self._lock:
            existing = target.read_text(encoding="utf-8") if target.is_file() else ""
            if mode == "write":
                if code is None or not str(code).strip():
                    return ToolOutput(success=False, error="code is required for mode='write'", extra={"no_execution": True})
                updated = str(code).rstrip() + "\n"
            elif mode == "append":
                if code is None or not str(code).strip():
                    return ToolOutput(success=False, error="code is required for mode='append'", extra={"no_execution": True})
                addition = str(code).lstrip("\n").rstrip() + "\n"
                updated = (existing.rstrip() + "\n\n" + addition) if existing.strip() else addition
            elif mode == "edit":
                if not target.is_file():
                    return ToolOutput(
                        success=False,
                        error=f"{rel_path} does not exist yet; use mode='write' first",
                        extra={"no_execution": True},
                    )
                if not old_text:
                    return ToolOutput(success=False, error="old_text is required for mode='edit'", extra={"no_execution": True})
                replacement = new_text if new_text is not None else code
                if replacement is None:
                    return ToolOutput(
                        success=False,
                        error="new_text (or code) is required for mode='edit'",
                        extra={"no_execution": True},
                    )
                count = existing.count(old_text)
                if count == 0:
                    return ToolOutput(
                        success=False,
                        error="old_text was not found in the file",
                        extra={"path": rel_path, "no_execution": True, "preview": _numbered_preview(existing)},
                    )
                if count > 1 and not replace_all:
                    return ToolOutput(
                        success=False,
                        error=f"old_text matched {count} places; pass a more specific snippet or replace_all=true",
                        extra={"path": rel_path, "no_execution": True},
                    )
                updated = existing.replace(old_text, replacement) if replace_all else existing.replace(old_text, replacement, 1)
                if not updated.endswith("\n"):
                    updated += "\n"
            else:
                return ToolOutput(success=False, error=f"unsupported write_code mode {mode!r}", extra={"no_execution": True})

            try:
                ast.parse(updated, filename=rel_path)
            except SyntaxError as error:
                return ToolOutput(
                    success=False,
                    error=f"Python syntax error at line {error.lineno}: {error.msg}",
                    extra={"path": rel_path, "line": error.lineno, "offset": error.offset, "no_execution": True},
                )

            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(updated, encoding="utf-8")
            version = self._versions.get(rel_path, 0) + 1
            self._versions[rel_path] = version
            self.history_dir.mkdir(parents=True, exist_ok=True)
            snap_name = rel_path.replace("/", "__").removesuffix(".py") + f".v{version:03d}.py"
            (self.history_dir / snap_name).write_text(updated, encoding="utf-8")

            total_lines = updated.count("\n")
            return ToolOutput(
                success=True,
                extra={
                    "path": rel_path,
                    "mode": mode,
                    "version": version,
                    "total_lines": total_lines,
                    "files": self._workspace_files(),
                    "preview": _numbered_preview(updated),
                },
            )

    def _ensure_worker(self, role: str) -> _PersistentWorker:
        with self._lock:
            if self._cancelled or self._closed:
                raise _WorkerCancelled("Code execution session is closed or cancelled")
            worker = self._workers.get(role)
            if worker is None:
                repo_root = Path(__file__).resolve().parents[3]
                open_channel = (
                    (lambda r=role: self._bridge.open_role_channel(r))
                    if self._bridge is not None
                    else None
                )
                worker = _PersistentWorker(
                    self.workspace_dir,
                    self.image_dir,
                    repo_root=repo_root,
                    open_channel=open_channel,
                    extra_env=self._extra_env,
                )
                self._workers[role] = worker
            return worker

    def run_code(
        self,
        path: str | None = None,
        code: str | None = None,
        entry: str | None = None,
        reset: bool = False,
        timeout_s: float = 300.0,
    ) -> ToolOutput:
        caller_role = current_role.get() or self._default_role
        if self._bridge is not None and caller_role not in self._bridge.authorized_roles():
            return ToolOutput(
                success=False,
                error=f"Role {caller_role!r} is not authorized to execute run_code",
                extra={"no_execution": True},
            )
        rel_path: str | None = None
        if path is not None:
            try:
                rel_path, target = self._resolve_workspace_file(path)
            except ValueError as error:
                return ToolOutput(success=False, error=str(error), extra={"no_execution": True})
            if not target.is_file():
                return ToolOutput(
                    success=False,
                    error=f"{rel_path} does not exist yet; create it with write_code first",
                    extra={"files": self._workspace_files(), "no_execution": True},
                )
        elif not code:
            default_target = self.workspace_dir / DEFAULT_FILE
            if not default_target.is_file():
                return ToolOutput(
                    success=False,
                    error="No code snippet given and main.py does not exist yet; call write_code first or pass code.",
                    extra={"files": self._workspace_files(), "no_execution": True},
                )
            rel_path = DEFAULT_FILE

        try:
            worker = self._ensure_worker(caller_role)
        except _WorkerCancelled:
            return ToolOutput(
                success=False,
                error="run_code cancelled before execution",
                extra={"no_execution": True, "cancelled": True},
            )

        # Snapshot existing regular images BEFORE execution for deterministic per-call attribution.
        prior_images = self._snapshot_image_files()
        call_info = current_call()
        held_leases = active_held_leases()
        if self._bridge is not None:
            with self._bridge.active_scope(
                role=caller_role,
                role_run=current_role_run.get() or None,
                call_id=call_info.get("call_id"),
                batch_id=call_info.get("batch_id", ""),
                held_leases=held_leases,
            ) as auth_token:
                reply = worker.execute(
                    {
                        "path": rel_path,
                        "code": code,
                        "entry": entry,
                        "reset": bool(reset),
                        "auth_token": auth_token,
                    },
                    timeout_s=float(timeout_s),
                )
        else:
            reply = worker.execute(
                {"path": rel_path, "code": code, "entry": entry, "reset": bool(reset)},
                timeout_s=float(timeout_s),
            )
        images = self._collect_new_images(prior_images)
        ok = bool(reply.get("ok"))
        stdout = _clip(str(reply.get("stdout") or ""))
        stderr = _clip(str(reply.get("stderr") or ""))
        tb = _clip(str(reply.get("traceback") or ""))
        extra: dict[str, Any] = {
            "path": rel_path,
            "entry": entry,
            "exit_code": reply.get("exit_code"),
            "stdout": stdout,
            "stderr": stderr,
            "defined_names": reply.get("defined_names") or [],
            "workspace_files": self._workspace_files(),
        }
        if reply.get("cancelled"):
            extra["cancelled"] = True
        if reply.get("no_execution"):
            extra["no_execution"] = True
        if reply.get("execution_uncertain"):
            extra["execution_uncertain"] = True
        if tb:
            extra["traceback"] = tb
        if images:
            extra["images"] = [image.name for image in images]
        error_msg = None if ok else (tb.splitlines()[-1] if tb else stderr.splitlines()[-1] if stderr else "code execution failed")
        return ToolOutput(success=ok, error=error_msg, extra=extra, images=images)

    def _snapshot_image_files(self) -> dict[str, tuple[int, int, int, int]]:
        """Record existing regular image files (rel_path -> (st_dev, st_ino, st_mtime_ns, st_size)) without following symlinks."""
        dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            root_fd = os.open(self.image_dir, dir_flags)
        except OSError:
            return {}
        seen: dict[str, tuple[int, int, int, int]] = {}

        def _walk(dir_fd: int, prefix: str) -> None:
            try:
                names = os.listdir(dir_fd)
            except OSError:
                return
            for name in names:
                if name in {".", ".."}:
                    continue
                rel = f"{prefix}/{name}" if prefix else name
                try:
                    lst = os.lstat(name, dir_fd=dir_fd)
                except OSError:
                    continue
                if stat.S_ISLNK(lst.st_mode):
                    continue
                if stat.S_ISDIR(lst.st_mode):
                    try:
                        sub_fd = os.open(name, dir_flags, dir_fd=dir_fd)
                    except OSError:
                        continue
                    try:
                        _walk(sub_fd, rel)
                    finally:
                        os.close(sub_fd)
                elif stat.S_ISREG(lst.st_mode) and Path(name).suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    seen[rel] = (lst.st_dev, lst.st_ino, lst.st_mtime_ns, lst.st_size)

        try:
            _walk(root_fd, "")
        finally:
            os.close(root_fd)
        return seen

    def _collect_new_images(self, prior: dict[str, tuple[int, int, int, int]]) -> list[ImageAttachment]:
        """Collect only images created/updated since ``prior``, bounding memory and rejecting symlinks."""
        dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            root_fd = os.open(self.image_dir, dir_flags)
        except OSError:
            return []

        # Phase 1: walk metadata only, retaining a bounded min-heap of the MAX_IMAGES newest candidates.
        top_candidates: list[tuple[int, str, str]] = []

        def _scan(dir_fd: int, prefix: str) -> None:
            try:
                names = sorted(os.listdir(dir_fd))
            except OSError:
                return
            for name in names:
                if name in {".", ".."}:
                    continue
                rel = f"{prefix}/{name}" if prefix else name
                try:
                    lst = os.lstat(name, dir_fd=dir_fd)
                except OSError:
                    continue
                if stat.S_ISLNK(lst.st_mode):
                    continue
                if stat.S_ISDIR(lst.st_mode):
                    try:
                        sub_fd = os.open(name, dir_flags, dir_fd=dir_fd)
                    except OSError:
                        continue
                    try:
                        _scan(sub_fd, rel)
                    finally:
                        os.close(sub_fd)
                    continue
                suffix = Path(name).suffix.lower()
                if not stat.S_ISREG(lst.st_mode) or suffix not in {".png", ".jpg", ".jpeg"}:
                    continue
                if lst.st_size <= 0 or lst.st_size > _MAX_IMAGE_BYTES:
                    continue
                sig = (lst.st_dev, lst.st_ino, lst.st_mtime_ns, lst.st_size)
                if prior.get(rel) == sig:
                    continue
                item = (lst.st_mtime_ns, rel, suffix)
                if len(top_candidates) < MAX_IMAGES:
                    heapq.heappush(top_candidates, item)
                elif item > top_candidates[0]:
                    heapq.heapreplace(top_candidates, item)

        def _open_rel_nofollow(rel: str) -> int | None:
            parts = rel.split("/")
            cur_fd = root_fd
            opened_dirs: list[int] = []
            try:
                for segment in parts[:-1]:
                    nxt = os.open(segment, dir_flags, dir_fd=cur_fd)
                    opened_dirs.append(nxt)
                    cur_fd = nxt
                return os.open(parts[-1], file_flags, dir_fd=cur_fd)
            except OSError:
                return None
            finally:
                for dfd in reversed(opened_dirs):
                    os.close(dfd)

        attachments: list[ImageAttachment] = []
        total_bytes = 0
        try:
            _scan(root_fd, "")
            # Phase 2: open and read ONLY the bounded newest candidates under a cumulative byte cap.
            for _, rel, suffix in sorted(top_candidates):
                fd = _open_rel_nofollow(rel)
                if fd is None:
                    continue
                try:
                    fst = os.fstat(fd)
                    if not stat.S_ISREG(fst.st_mode) or fst.st_size <= 0 or fst.st_size > _MAX_IMAGE_BYTES:
                        continue
                    remaining_budget = _MAX_TOTAL_IMAGE_BYTES - total_bytes
                    if remaining_budget <= 0 or fst.st_size > remaining_budget:
                        continue
                    limit = min(_MAX_IMAGE_BYTES, remaining_budget)
                    chunks: list[bytes] = []
                    read_size = 0
                    while True:
                        chunk = os.read(fd, 65536)
                        if not chunk:
                            break
                        read_size += len(chunk)
                        if read_size > limit:
                            chunks = []
                            break
                        chunks.append(chunk)
                    if not chunks:
                        continue
                    raw = b"".join(chunks)
                    total_bytes += len(raw)
                    mime = "image/png" if suffix == ".png" else "image/jpeg"
                    attachments.append(ImageAttachment(raw, mime, rel))
                finally:
                    os.close(fd)
        finally:
            os.close(root_fd)
        return attachments

    def close(self) -> None:
        with self._lock:
            self._closed = True
            workers = list(self._workers.values())
            self._workers.clear()
        if self._bridge is not None:
            self._bridge.revoke()
        for worker in workers:
            worker.close()
        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None


def configure_code(session, selection: ModuleSelection) -> CodeTools:
    names = selection.tools or NAMES
    return CodeTools(
        workspace_dir=session.context.session_dir / "scratch",
        image_dir=session.context.session_dir / "images" / "code",
        names=names,
    )


CODE_MODULE = ToolModule(
    "code",
    configure_code,
    tool_policies(NAMES),
    tools=NAMES,
    label="Continuous Code",
    description="Author/edit persistent workspace code (write_code) and run it in a persistent Python session (run_code).",
)


def _clip(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    half = MAX_OUTPUT_CHARS // 2
    return f"{text[:half]}\n… {len(text) - MAX_OUTPUT_CHARS} characters omitted …\n{text[-half:]}"


def _numbered_preview(text: str, *, max_lines: int = 120) -> str:
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return "\n".join(f"{i:4d} | {line}" for i, line in enumerate(lines, 1))
    head = lines[:60]
    tail = lines[-40:]
    return "\n".join([
        *(f"{i:4d} | {line}" for i, line in enumerate(head, 1)),
        f"     | … ({len(lines) - 100} lines omitted) …",
        *(f"{i:4d} | {line}" for i, line in enumerate(tail, len(lines) - 39)),
    ])
