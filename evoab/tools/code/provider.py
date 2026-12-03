"""Continuous code generation (``write_code``) and persistent execution (``run_code``) tools.

Both tools operate on ONE persistent episode workspace (``<session_dir>/scratch/``,
default file ``main.py``) and ONE persistent Python worker process connected to the
episode's robot API bridge, so code and runtime state evolve continuously instead of
restarting from zero on every turn.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
from typing import Any

from evoab.agent.context.prompt import PromptContribution
from evoab.envs.composition import ModuleSelection, ToolModule
from evoab.runtime.correlation import active_held_resources, current_call, current_role, current_role_run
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


class _PersistentWorker:
    """Supervise one sandboxed, long-lived Python subprocess for continuous ``run_code`` calls."""

    def __init__(
        self,
        cwd: Path,
        image_dir: Path,
        *,
        repo_root: Path,
        bridge_url: str | None,
        extra_env: dict[str, str] | None = None,
    ):
        self._cwd = cwd
        self._image_dir = image_dir
        self._repo_root = repo_root
        self._bridge_url = bridge_url
        self._extra_env = dict(extra_env or {})
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._responses: queue.Queue[str | None] = queue.Queue()
        self._reader: threading.Thread | None = None

    def _spawn(self) -> None:
        self._cwd.mkdir(parents=True, exist_ok=True)
        self._responses = queue.Queue()
        launch = prepare_worker_launch(
            self._cwd,
            self._image_dir,
            repo_root=self._repo_root,
            bridge_url=self._bridge_url,
            extra_env=self._extra_env,
        )
        proc = subprocess.Popen(
            launch.argv,
            cwd=str(self._cwd),
            env=launch.env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._proc = proc

        def _pump() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    self._responses.put(line)
            finally:
                self._responses.put(None)

        self._reader = threading.Thread(target=_pump, name="evoab-code-worker-reader", daemon=True)
        self._reader.start()

    def execute(self, payload: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._spawn()
            assert self._proc is not None and self._proc.stdin is not None
            try:
                self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self._proc.stdin.flush()
            except OSError:
                self._kill_locked()
                self._spawn()
                assert self._proc is not None and self._proc.stdin is not None
                self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self._proc.stdin.flush()
            try:
                line = self._responses.get(timeout=timeout_s)
            except queue.Empty:
                self._kill_locked()
                return {
                    "ok": False,
                    "exit_code": None,
                    "stdout": "",
                    "stderr": f"Code execution timed out after {timeout_s:g} s; robot calls already sent may have run.",
                    "traceback": "",
                    "defined_names": [],
                    "timed_out": True,
                }
            if line is None:
                stderr_tail = ""
                if self._proc is not None and self._proc.stderr is not None:
                    try:
                        stderr_tail = self._proc.stderr.read()[:2000]
                    except OSError:
                        pass
                self._kill_locked()
                return {
                    "ok": False,
                    "exit_code": 1,
                    "stdout": "",
                    "stderr": stderr_tail or "Persistent Python worker exited unexpectedly.",
                    "traceback": "",
                    "defined_names": [],
                }
            return json.loads(line)

    def _kill_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
        for stream in (proc.stdout, proc.stderr):
            try:
                if stream:
                    stream.close()
            except OSError:
                pass

    def terminate_active(self) -> None:
        """Abort an in-flight worker immediately (used by Session.cancel)."""
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            if proc is not None and proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    proc.stdin.flush()
                    proc.wait(timeout=1.5)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            self._kill_locked()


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
        self._bridge_url: str | None = None
        self._default_role: str = "main"
        self._workers: dict[str, _PersistentWorker] = {}
        self._role_schemas: dict[str, list[dict[str, Any]]] = {}
        self._versions: dict[str, int] = {}
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()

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
        self._bridge_url = self._bridge.start()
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
        self._cancel_event.set()
        if self._bridge is not None:
            self._bridge.revoke()
        with self._lock:
            workers = list(self._workers.values())
        for worker in workers:
            worker.terminate_active()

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
            worker = self._workers.get(role)
            if worker is None:
                repo_root = Path(__file__).resolve().parents[3]
                worker = _PersistentWorker(
                    self.workspace_dir,
                    self.image_dir,
                    repo_root=repo_root,
                    bridge_url=self._bridge_url,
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
        if self._cancel_event.is_set():
            return ToolOutput(
                success=False,
                error="run_code cancelled before execution",
                extra={"no_execution": True, "cancelled": True},
            )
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

        since = time.time()
        worker = self._ensure_worker(caller_role)
        call_info = current_call()
        held = active_held_resources()
        scope_ctx = (
            self._bridge.active_scope(
                role=caller_role,
                role_run=current_role_run.get() or None,
                call_id=call_info.get("call_id"),
                batch_id=call_info.get("batch_id", ""),
                held_resources=held,
            )
            if self._bridge is not None
            else _NullContext()
        )
        with scope_ctx:
            reply = worker.execute(
                {"path": rel_path, "code": code, "entry": entry, "reset": bool(reset)},
                timeout_s=float(timeout_s),
            )
        images = self._new_images(since)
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
        if tb:
            extra["traceback"] = tb
        if images:
            extra["images"] = [image.name for image in images]
        error_msg = None if ok else (tb.splitlines()[-1] if tb else stderr.splitlines()[-1] if stderr else "code execution failed")
        return ToolOutput(success=ok, error=error_msg, extra=extra, images=images)

    def _new_images(self, since: float) -> list[ImageAttachment]:
        if not self.image_dir.is_dir():
            return []
        paths = sorted(
            (
                p for p in self.image_dir.rglob("*")
                if p.is_file() and p.stat().st_mtime >= since - 0.05 and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
            ),
            key=lambda p: p.stat().st_mtime,
        )
        return [
            ImageAttachment(
                p.read_bytes(),
                "image/png" if p.suffix.lower() == ".png" else "image/jpeg",
                str(p.relative_to(self.image_dir)),
            )
            for p in paths[-MAX_IMAGES:]
        ]

    def close(self) -> None:
        if self._bridge is not None:
            self._bridge.revoke()
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for worker in workers:
            worker.close()
        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, *_args):
        return False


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
