"""Persistent Python execution worker for continuous episode-scoped ``run_code``.

Launched with ``python -P -u /abs/path/worker.py`` from the read-only package root
so workspace scripts (e.g. ``scratch/evoab.py``) cannot shadow ``evoab`` at startup,
then changes into the episode scratch workspace and serves JSON-line execution requests.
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
    url = os.environ.get("EVOAB_CODE_URL")
    if not url:
        return None
    from evoab.tools.code.client import Robot

    return Robot(
        url=url,
        image_dir=os.environ.get("EVOAB_CODE_IMAGES"),
        auth_token=os.environ.get("EVOAB_CODE_TOKEN"),
    )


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


def main() -> int:
    # Import evoab cleanly first (launched with -P from repo root), then enter scratch workspace.
    robot_instance = _make_robot()
    workspace = Path(os.environ.get("EVOAB_CODE_WORKSPACE") or os.getcwd()).resolve()
    os.chdir(workspace)
    namespace = _new_namespace(workspace, robot_instance)

    rpc_in = sys.stdin
    rpc_fd_raw = os.environ.pop("EVOAB_CODE_RPC_FD", None)
    if rpc_fd_raw:
        rpc_fd = int(rpc_fd_raw)
        os.set_inheritable(rpc_fd, False)
        rpc_out = os.fdopen(rpc_fd, "w", encoding="utf-8")
    else:
        rpc_out = sys.stdout
    try:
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
    finally:
        if rpc_out is not sys.stdout:
            try:
                rpc_out.close()
            except OSError:
                pass
        if robot_instance is not None:
            try:
                robot_instance.close()
            except Exception:  # noqa: BLE001
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
