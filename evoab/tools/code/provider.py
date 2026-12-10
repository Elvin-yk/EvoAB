"""Continuous code generation (``write_code``) and persistent execution (``run_code``) tools.

Both tools operate on ONE persistent episode workspace (``<session_dir>/scratch/``,
default file ``main.py``) and per-role persistent Python workers connected over
authenticated loopback HTTP MCP to each role's authorized robot ``ToolView``.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from evoab.agent.context.prompt import PromptContribution
from evoab.envs.composition import ModuleSelection, ToolModule
from evoab.runtime.correlation import active_held_leases, current_call, current_role, current_role_run
from evoab.runtime.scheduler import ToolExecutionPolicy
from evoab.tools.code.bridge import CodePolicyBridge
from evoab.tools.toolkit import ActionOutcome, ImageAttachment, ToolOutput, ToolProvider, ToolSpec, bind_tools, schema

WRITE_CODE = "write_code"
RUN_CODE = "run_code"
NAMES = (WRITE_CODE, RUN_CODE)
DEFAULT_FILE = "main.py"
MAX_OUTPUT_CHARS = 12_000
MAX_IMAGES = 6
_MAX_IMAGE_BYTES = 16 * 1024 * 1024
_SHUTDOWN_GRACE_S = 1.5
_SECRET_ENV_SUFFIXES = ("_API_KEY", "_SECRET", "_TOKEN", "_PASSWORD")
_SECRET_ENV_NAMES = frozenset({
    "EVOAB_AGENT_HOME",
    "EVOAB_ENV_URL",
    "EVOAB_SAM3_URL",
    "EVOAB_ACTION_MODEL_URL",
})


def _build_worker_env(
    workspace_dir: Path,
    image_dir: Path,
    *,
    repo_root: Path,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Preserve normal scientific/GPU runtime env while stripping obvious host API credentials."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in _SECRET_ENV_NAMES and not any(k.upper().endswith(suffix) for suffix in _SECRET_ENV_SUFFIXES)
    }
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_py}" if existing_py else str(repo_root)
    env["PYTHONSAFEPATH"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["EVOAB_CODE_WORKSPACE"] = str(workspace_dir)
    env["EVOAB_CODE_IMAGES"] = str(image_dir)
    if extra_env:
        env.update(extra_env)
    return env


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
            "Create, append to, or edit a .py file in the episode workspace (default 'main.py'). Syntax-checked; prefer append/edit over full rewrites.",
            schema(
                {
                    "path": {
                        "type": "string",
                        "default": DEFAULT_FILE,
                        "description": "Relative .py path (default 'main.py').",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["write", "append", "edit"],
                        "default": "write",
                        "description": "write=replace, append=add to end, edit=replace old_text with new_text.",
                    },
                    "code": {
                        "type": "string",
                        "description": "Python source (also accepted as edit replacement).",
                    },
                    "old_text": {
                        "type": "string",
                        "description": "Exact snippet to replace (mode='edit').",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "Replacement snippet (mode='edit').",
                    },
                    "replace_all": {
                        "type": "boolean",
                        "default": False,
                        "description": "Replace all occurrences (mode='edit').",
                    },
                },
            ),
        ),
        ToolSpec(
            RUN_CODE,
            "Run a workspace .py file, entry function, or inline snippet in the persistent Python session (variables, imports and `robot` client persist; robot camera images attach automatically).",
            schema(
                {
                    "path": {
                        "type": "string",
                        "description": "Relative .py file (default 'main.py' if code omitted).",
                    },
                    "code": {
                        "type": "string",
                        "description": "Inline Python snippet to execute in persistent namespace.",
                    },
                    "entry": {
                        "type": "string",
                        "description": "Optional function name to call after loading path.",
                    },
                    "reset": {
                        "type": "boolean",
                        "default": False,
                        "description": "Reset in-memory namespace before running.",
                    },
                    "timeout_s": {
                        "type": "number",
                        "minimum": 1,
                        "maximum": 3600,
                        "default": 300,
                        "description": "Timeout in seconds.",
                    },
                },
            ),
        ),
    ]
    return [spec for spec in specs if spec.name in names]


class _WorkerCancelled(RuntimeError):
    """Raised when a worker is cancelled or closed before or during execution."""


class _PersistentWorker:
    """Supervise one long-lived Python subprocess for continuous ``run_code`` calls."""

    def __init__(
        self,
        workspace_dir: Path,
        image_dir: Path,
        *,
        repo_root: Path,
        extra_env: dict[str, str] | None = None,
    ):
        self._workspace_dir = workspace_dir
        self._image_dir = image_dir
        self._repo_root = repo_root
        self._extra_env = dict(extra_env or {})
        self._exec_lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._resp_queue: queue.Queue[str | None] | None = None
        self._stderr_lock = threading.Lock()
        self._stderr_chunks: list[str] = []
        self._stderr_chars = 0
        self._cancelled = False
        self._closed = False

    def _spawn_locked(self) -> tuple[subprocess.Popen[str], queue.Queue[str | None]]:
        if self._cancelled or self._closed:
            raise _WorkerCancelled("Code worker was cancelled or closed")
        self._workspace_dir.mkdir(parents=True, exist_ok=True)
        worker_script = Path(__file__).resolve().with_name("worker.py")
        env = _build_worker_env(
            self._workspace_dir,
            self._image_dir,
            repo_root=self._repo_root,
            extra_env=self._extra_env,
        )
        rpc_r_fd, rpc_w_fd = os.pipe()
        env["EVOAB_CODE_RPC_FD"] = str(rpc_w_fd)
        try:
            proc = subprocess.Popen(
                [sys.executable, "-P", "-u", str(worker_script)],
                cwd=str(self._repo_root),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                pass_fds=(rpc_w_fd,),
                start_new_session=(os.name == "posix"),
            )
        except Exception:
            os.close(rpc_r_fd)
            os.close(rpc_w_fd)
            raise
        os.close(rpc_w_fd)
        rpc_stream = os.fdopen(rpc_r_fd, "r", encoding="utf-8", errors="replace")
        resp_queue: queue.Queue[str | None] = queue.Queue()
        with self._stderr_lock:
            self._stderr_chunks = []
            self._stderr_chars = 0
        self._proc = proc
        self._resp_queue = resp_queue

        def _pump_rpc(stream, target_queue: queue.Queue[str | None]) -> None:
            try:
                for line in stream:
                    target_queue.put(line)
            except OSError:
                pass
            finally:
                try:
                    stream.close()
                except OSError:
                    pass
                target_queue.put(None)

        def _drain_pipe(stream, *, record_stderr: bool) -> None:
            if stream is None:
                return
            try:
                while True:
                    chunk = stream.read(4096)
                    if not chunk:
                        break
                    if record_stderr:
                        with self._stderr_lock:
                            if self._stderr_chars < MAX_OUTPUT_CHARS:
                                remaining = MAX_OUTPUT_CHARS - self._stderr_chars
                                piece = chunk[:remaining]
                                self._stderr_chunks.append(piece)
                                self._stderr_chars += len(piece)
            except (OSError, ValueError):
                pass

        threading.Thread(
            target=_pump_rpc,
            args=(rpc_stream, resp_queue),
            name="evoab-code-worker-rpc",
            daemon=True,
        ).start()
        threading.Thread(
            target=_drain_pipe,
            args=(proc.stdout,),
            kwargs={"record_stderr": False},
            name="evoab-code-worker-stdout",
            daemon=True,
        ).start()
        threading.Thread(
            target=_drain_pipe,
            args=(proc.stderr,),
            kwargs={"record_stderr": True},
            name="evoab-code-worker-stderr",
            daemon=True,
        ).start()
        return proc, resp_queue

    def _ensure_process(self) -> tuple[subprocess.Popen[str], queue.Queue[str | None]]:
        stale_proc: subprocess.Popen[str] | None = None
        with self._proc_lock:
            if self._cancelled or self._closed:
                raise _WorkerCancelled("Code worker was cancelled or closed")
            if self._proc is None or self._proc.poll() is not None or self._resp_queue is None:
                stale_proc = self._proc
                self._proc = None
                self._resp_queue = None
                proc, resp_queue = self._spawn_locked()
            else:
                proc, resp_queue = self._proc, self._resp_queue
        if stale_proc is not None:
            self._terminate_proc(stale_proc, graceful=False, timeout_s=0.5)
        return proc, resp_queue

    def _drop_and_terminate(
        self,
        proc: subprocess.Popen[str],
        *,
        graceful: bool = False,
        timeout_s: float = _SHUTDOWN_GRACE_S,
    ) -> None:
        with self._proc_lock:
            if self._proc is proc:
                self._proc = None
                self._resp_queue = None
        self._terminate_proc(proc, graceful=graceful, timeout_s=timeout_s)

    @staticmethod
    def _terminate_proc(
        proc: subprocess.Popen[str] | None,
        *,
        graceful: bool = False,
        timeout_s: float = _SHUTDOWN_GRACE_S,
    ) -> None:
        """Terminate/kill the process before closing pipes so cancel/close never blocks."""
        if proc is None:
            return
        if graceful and proc.poll() is None and proc.stdin is not None:
            try:
                proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=min(0.4, timeout_s))
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    pass
            else:
                try:
                    os.killpg(proc.pid, 0)
                    time.sleep(min(0.05, timeout_s))
                except OSError:
                    pass
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
        elif proc.poll() is None:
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

    def _bounded_stderr(self, proc: subprocess.Popen[str]) -> str:
        if proc.poll() is None:
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        with self._stderr_lock:
            return "".join(self._stderr_chunks)[:4096]

    def execute(self, payload: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
        with self._exec_lock:
            try:
                proc, resp_queue = self._ensure_process()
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
            assert proc.stdin is not None
            encoded = json.dumps(payload, ensure_ascii=False) + "\n"
            try:
                proc.stdin.write(encoded)
                proc.stdin.flush()
            except OSError:
                self._drop_and_terminate(proc, graceful=False, timeout_s=0.5)
                try:
                    proc, resp_queue = self._ensure_process()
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
                assert proc.stdin is not None
                proc.stdin.write(encoded)
                proc.stdin.flush()

            try:
                line = resp_queue.get(timeout=timeout_s)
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
                    "execution_uncertain": True,
                    **({"cancelled": True} if was_cancelled else {}),
                }
            try:
                return json.loads(line)
            except ValueError as error:
                self._drop_and_terminate(proc, graceful=False, timeout_s=0.5)
                return {
                    "ok": False,
                    "exit_code": None,
                    "stdout": "",
                    "stderr": f"Malformed worker RPC reply: {error}",
                    "traceback": "",
                    "defined_names": [],
                    "execution_uncertain": True,
                }

    def cancel(self) -> None:
        """Stop this worker immediately without waiting behind ``_exec_lock``."""
        with self._proc_lock:
            self._cancelled = True
            proc = self._proc
            self._proc = None
            self._resp_queue = None
        self._terminate_proc(proc, graceful=False, timeout_s=_SHUTDOWN_GRACE_S)

    def close(self) -> None:
        """Close this worker within a bounded deadline independent of in-flight scripts."""
        with self._proc_lock:
            self._closed = True
            proc = self._proc
            self._proc = None
            self._resp_queue = None
        self._terminate_proc(proc, graceful=True, timeout_s=_SHUTDOWN_GRACE_S)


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
            "Continuous code (`write_code` + `run_code`): persistent workspace (default `main.py`, prefer `append`/`edit`) "
            "and persistent Python namespace with pre-connected `robot` (`CodeResult(data, images, call_id)`). "
            "Combine deterministic multi-waypoint sequences (e.g. pre-grasp -> descend -> close -> lift) or 3D geometry "
            "math into one `run_code` call rather than burning separate LLM turns per waypoint."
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
        rel = (raw_path or DEFAULT_FILE).strip() or DEFAULT_FILE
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
                extra_env = dict(self._extra_env)
                if self._bridge is not None:
                    url, token = self._bridge.start_role(role)
                    extra_env["EVOAB_CODE_URL"] = url
                    extra_env["EVOAB_CODE_TOKEN"] = token
                worker = _PersistentWorker(
                    self.workspace_dir,
                    self.image_dir,
                    repo_root=repo_root,
                    extra_env=extra_env,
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

        prior_images = self._snapshot_image_files()
        call_info = current_call()
        held_leases = active_held_leases()
        req = {"path": rel_path, "code": code, "entry": entry, "reset": bool(reset)}
        receipt = None
        if self._bridge is not None:
            with self._bridge.active_scope(
                role=caller_role,
                role_run=current_role_run.get() or None,
                call_id=call_info.get("call_id"),
                batch_id=call_info.get("batch_id", ""),
                held_leases=held_leases,
            ) as receipt:
                reply = worker.execute(req, timeout_s=float(timeout_s))
        else:
            reply = worker.execute(req, timeout_s=float(timeout_s))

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
        for flag in ("cancelled", "no_execution", "execution_uncertain"):
            if reply.get(flag):
                extra[flag] = True
        if tb:
            extra["traceback"] = tb
        if images:
            extra["images"] = [image.name for image in images]
        worker_uncertain = bool(extra.get("execution_uncertain"))
        inner_uncertain = bool(receipt and receipt.any_uncertain)
        inner_operator = bool(receipt and receipt.operator_required)
        inner_mutated = bool(receipt and receipt.any_mutated)
        inner_stopped = receipt.stopped if receipt is not None else True
        if worker_uncertain or inner_uncertain:
            extra["execution_uncertain"] = True
            stopped = False if inner_stopped is False else None
            action = ActionOutcome(
                complete=False,
                executed="unknown",
                stopped=stopped,
                operator_required=inner_operator,
            )
            ok = False
        elif inner_operator:
            executed = "full" if ok else ("partial" if inner_mutated else "none")
            action = ActionOutcome(
                complete=False,
                executed=executed,
                stopped=inner_stopped,
                operator_required=True,
            )
            ok = False
        elif ok:
            if inner_stopped is not True:
                action = ActionOutcome(
                    complete=False,
                    executed="partial" if inner_mutated else "unknown",
                    stopped=inner_stopped,
                )
                ok = False
            else:
                action = ActionOutcome(complete=True, executed="full", stopped=True)
        elif inner_mutated:
            action = ActionOutcome(complete=False, executed="partial", stopped=inner_stopped)
        else:
            action = ActionOutcome(complete=False, executed="none", stopped=True)
        error_msg = None if ok else (
            tb.splitlines()[-1]
            if tb
            else stderr.splitlines()[-1]
            if stderr
            else "inner robot tool requires operator recovery or has uncertain execution"
            if (inner_uncertain or inner_operator or inner_stopped is not True)
            else "code execution failed"
        )
        return ToolOutput(success=ok, error=error_msg, extra=extra, images=images, action=action)

    def _snapshot_image_files(self) -> dict[str, tuple[int, int]]:
        """Snapshot regular image files (rel_path -> (mtime_ns, size)) before execution."""
        if not self.image_dir.is_dir():
            return {}
        seen: dict[str, tuple[int, int]] = {}
        for path in self.image_dir.rglob("*"):
            if path.is_symlink() or path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            try:
                if not path.is_file():
                    continue
                st = path.stat()
                rel = path.relative_to(self.image_dir).as_posix()
                seen[rel] = (st.st_mtime_ns, st.st_size)
            except OSError:
                continue
        return seen

    def _collect_new_images(self, prior: dict[str, tuple[int, int]]) -> list[ImageAttachment]:
        """Collect new/updated regular images since ``prior``, skipping symlinks and oversized files."""
        if not self.image_dir.is_dir():
            return []
        candidates: list[tuple[int, str, Path]] = []
        for path in self.image_dir.rglob("*"):
            if path.is_symlink() or path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            try:
                resolved = path.resolve()
                if not resolved.is_relative_to(self.image_dir) or not resolved.is_file():
                    continue
                st = resolved.stat()
                if st.st_size <= 0 or st.st_size > _MAX_IMAGE_BYTES:
                    continue
                rel = path.relative_to(self.image_dir).as_posix()
                if prior.get(rel) == (st.st_mtime_ns, st.st_size):
                    continue
                candidates.append((st.st_mtime_ns, rel, resolved))
            except OSError:
                continue
        candidates.sort()
        attachments: list[ImageAttachment] = []
        for _, rel, resolved in candidates[-MAX_IMAGES:]:
            try:
                raw = resolved.read_bytes()
            except OSError:
                continue
            mime = "image/png" if resolved.suffix.lower() == ".png" else "image/jpeg"
            attachments.append(ImageAttachment(raw, mime, rel))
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
