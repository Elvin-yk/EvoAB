"""Persistent Python execution worker for continuous episode-scoped ``run_code``.

Launched directly as a trusted script with ``python -P -u`` from a read-only
working directory AFTER OS kernel isolation (Seatbelt on macOS, or
``unshare(CLONE_NEWNET)`` + Landlock LSM + ``seccomp-BPF`` on Linux) is already
active. Only then does the worker ``chdir`` into the episode scratch workspace.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import sys
import traceback
from typing import Any

_RESERVED_NAMES = frozenset({"__builtins__", "__name__", "__file__", "__package__", "__doc__", "robot", "Robot"})


def _make_robot():
    raw_fd = os.environ.pop("EVOAB_CODE_BRIDGE_FD", None)
    if raw_fd:
        from evoab.tools.code.client import Robot

        return Robot(bridge_fd=int(raw_fd), image_dir=os.environ.get("EVOAB_CODE_IMAGES"))
    url = os.environ.get("EVOAB_CODE_URL")
    if not url:
        return None
    from evoab.tools.code.client import Robot

    return Robot(url=url, image_dir=os.environ.get("EVOAB_CODE_IMAGES"))


def _new_namespace(workspace: Path, robot_instance: Any) -> dict[str, Any]:
    from evoab.tools.code.client import Robot

    ns: dict[str, Any] = {
        "__name__": "__main__",
        "__builtins__": __builtins__,
        "Robot": Robot,
    }
    if robot_instance is not None:
        ns["robot"] = robot_instance
    ws_str = str(workspace.resolve())
    if ws_str not in sys.path:
        sys.path.insert(0, ws_str)
    return ns


def _summarize_namespace(ns: dict[str, Any]) -> list[str]:
    summary: list[str] = []
    for name, value in ns.items():
        if name.startswith("_") or name in _RESERVED_NAMES:
            continue
        if callable(value):
            summary.append(f"{name}()")
        else:
            summary.append(f"{name}:{type(value).__name__}")
        if len(summary) >= 40:
            break
    return sorted(summary)


def main(*, emit_ready: bool = False) -> int:
    # Kernel sandbox is already active before execve; now enter the writable episode scratch workspace.
    workspace = Path(os.environ.get("EVOAB_CODE_WORKSPACE") or os.getcwd()).resolve()
    os.chdir(workspace)

    rpc_in = sys.stdin
    rpc_out = sys.stdout
    has_bridge = bool(os.environ.get("EVOAB_CODE_BRIDGE_FD") or os.environ.get("EVOAB_CODE_URL"))
    robot_instance = _make_robot() if has_bridge else None
    namespace = _new_namespace(workspace, robot_instance)
    if emit_ready:
        rpc_out.write(json.dumps({"ready": True}) + "\n")
        rpc_out.flush()

    for raw in rpc_in:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except ValueError as error:
            rpc_out.write(json.dumps({"ok": False, "error": f"Invalid RPC payload: {error}"}) + "\n")
            rpc_out.flush()
            continue

        if req.get("cmd") == "shutdown":
            break

        if req.get("reset"):
            namespace = _new_namespace(workspace, robot_instance)
        elif robot_instance is not None and "robot" not in namespace:
            namespace["robot"] = robot_instance

        auth_token = req.get("auth_token")
        if robot_instance is not None:
            robot_instance.set_auth_token(auth_token)

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        ok = True
        tb_text = ""
        exit_code = 0

        importlib.invalidate_caches()
        rel_path = req.get("path")
        entry = req.get("entry")
        code = req.get("code")

        try:
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                if rel_path:
                    target = (workspace / rel_path).resolve()
                    if not target.is_relative_to(workspace) or not target.is_file():
                        raise FileNotFoundError(f"Code file not found in workspace: {rel_path}")
                    source = target.read_text(encoding="utf-8")
                    namespace["__file__"] = str(target)
                    exec(compile(source, str(rel_path), "exec"), namespace)
                if entry:
                    fn = namespace.get(entry)
                    if not callable(fn):
                        raise NameError(f"Entry point {entry!r} is not a callable in the current workspace")
                    returned = fn()
                    if returned is not None:
                        print(returned)
                if code:
                    exec(compile(str(code), "<run_code>", "exec"), namespace)
        except SystemExit as exc:
            code_val = exc.code
            if code_val not in (None, 0):
                ok = False
                exit_code = code_val if isinstance(code_val, int) else 1
                tb_text = f"SystemExit: {code_val}"
        except BaseException:  # noqa: BLE001 - capture any runtime error inside user code
            ok = False
            exit_code = 1
            tb_text = traceback.format_exc()
        finally:
            if robot_instance is not None:
                robot_instance.set_auth_token(None)

        reply = {
            "ok": ok,
            "exit_code": exit_code,
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
            "traceback": tb_text,
            "defined_names": _summarize_namespace(namespace),
        }
        rpc_out.write(json.dumps(reply, ensure_ascii=False) + "\n")
        rpc_out.flush()

    if robot_instance is not None:
        try:
            robot_instance.close()
        except Exception:  # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
