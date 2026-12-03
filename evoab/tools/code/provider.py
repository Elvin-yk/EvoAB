"""Continuous code generation (``write_code``) and persistent execution (``run_code``) tools.

Both tools operate on ONE persistent episode workspace (``<session_dir>/scratch/``,
default file ``main.py``) and ONE persistent Python worker process connected to the
episode's robot API bridge, so code and runtime state evolve continuously instead of
restarting from zero on every turn.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Any

from evoab.agent.context.prompt import PromptContribution
from evoab.envs.composition import ModuleSelection, ToolModule
from evoab.runtime.scheduler import ToolExecutionPolicy
from evoab.tools.code.bridge import CodePolicyBridge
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
    """Supervise one long-lived Python subprocess for an episode's continuous ``run_code`` calls."""

    def __init__(self, cwd: Path, env: dict[str, str]):
        self._cwd = cwd
        self._env = env
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._responses: queue.Queue[str | None] = queue.Queue()
        self._reader: threading.Thread | None = None

    def _spawn(self) -> None:
        self._cwd.mkdir(parents=True, exist_ok=True)
        self._responses = queue.Queue()
        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "evoab.tools.code.worker"],
            cwd=str(self._cwd),
            env={**os.environ, **self._env},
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
        self._worker: _PersistentWorker | None = None
        self._robot_schemas: list[dict[str, Any]] = []
        self._versions: dict[str, int] = {}
        self._lock = threading.Lock()

    def bind_executor(self, executor, *, event_bus=None) -> None:
        """Bind the underlying robot tool executor so Python code reaches ``robot.tools.*``."""
        if self._bridge is not None:
            return
        self._bridge = CodePolicyBridge(executor, event_bus=event_bus)
        self._bridge_url = self._bridge.start()
        self._robot_schemas = list(self._bridge.get_tool_schemas())
        self._write_api_reference()

    def set_event_bus(self, event_bus) -> None:
        if self._bridge is not None:
            self._bridge.set_event_bus(event_bus)

    def _write_api_reference(self) -> None:
        if not self._robot_schemas:
            return
        lines = [
            "# Robot API reference (available via pre-connected `robot` inside `run_code`)",
            "",
            "Use `robot.tools.<name>(**kwargs)` or `robot.call('<name>', **kwargs)`.",
            "Each call returns a `CodeResult` with `.data`, `.images`, `.call_ok`, `.state`, `.feedback`.",
            "Print receipts with `print(result)`; camera images from robot calls are attached automatically.",
            "",
        ]
        for spec in self._robot_schemas:
            lines.append(f"## {spec['name']}")
            if spec.get("description"):
                lines.append(spec["description"])
            lines.append("```json")
            lines.append(json.dumps(spec.get("input_schema") or {}, indent=2))
            lines.append("```")
            lines.append("")
        (self.workspace_dir / "robot_api.md").write_text("\n".join(lines), encoding="utf-8")

    @property
    def prompt_contributions(self):
        api_lines = []
        for spec in self._robot_schemas:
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

    def _ensure_worker(self) -> _PersistentWorker:
        if self._worker is None:
            repo_root = str(Path(__file__).resolve().parents[3])
            env = {
                "PYTHONPATH": os.pathsep.join(filter(None, [repo_root, os.environ.get("PYTHONPATH")])),
                "EVOAB_CODE_IMAGES": str(self.image_dir),
                **self._extra_env,
            }
            if self._bridge_url:
                env["EVOAB_CODE_URL"] = self._bridge_url
            self._worker = _PersistentWorker(self.workspace_dir, env)
        return self._worker

    def run_code(
        self,
        path: str | None = None,
        code: str | None = None,
        entry: str | None = None,
        reset: bool = False,
        timeout_s: float = 300.0,
    ) -> ToolOutput:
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
        worker = self._ensure_worker()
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
        if self._worker is not None:
            self._worker.close()
            self._worker = None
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
