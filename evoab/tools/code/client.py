"""Synchronous robot API client used inside continuous code execution sessions."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import cached_property, partial
import hashlib
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import httpx

from evoab.tools.results import MotionFeedback, ResultFields, ResultState


@dataclass(frozen=True)
class CodeResult:
    """Original payload/images with full JSON output and optional typed feedback.

    Treat data as a receipt, not mutable robot state. Typed views are constructed
    lazily; inspecting them or formatting the full receipt performs no robot calls.
    """

    data: dict[str, Any]
    images: tuple[Path, ...]
    call_id: str

    @cached_property
    def _fields(self) -> ResultFields:
        return ResultFields.model_validate(self.data)

    @property
    def call_ok(self) -> bool | None:
        return self._fields.call_ok

    @property
    def error(self) -> str | None:
        return self._fields.error

    @property
    def snapshot_id(self) -> str | None:
        return self._fields.snapshot_id

    @property
    def artifact_error(self) -> str | None:
        return self._fields.artifact_error

    @property
    def state(self) -> ResultState | None:
        return self._fields.state

    @property
    def feedback(self) -> MotionFeedback | None:
        return self._fields.feedback

    def __str__(self) -> str:
        """Serialize the complete receipt for printing or saving."""
        return json.dumps({
            "data": self.data,
            "images": [str(path) for path in self.images],
            "call_id": self.call_id,
        }, ensure_ascii=False)


class ToolCallError(RuntimeError):
    """A failed tool call; inspect result without automatically replaying it."""

    def __init__(self, result: CodeResult):
        super().__init__(str(result))
        self.result = result


class _SocketPairTransport:
    """Serialized JSON-RPC transport over an inherited pre-connected AF_UNIX socketpair.

    Uses raw POSIX ``read``/``write`` via ``os.fdopen`` rather than ``socket.send`` so
    Linux ``seccomp-BPF`` can unconditionally deny ``sendto``/``sendmsg``/``socket``/``connect``.
    A single transport lock keeps each write+flush+readline pair atomic across threads.
    """

    def __init__(self, fd: int):
        read_fd = os.dup(fd)
        self._io_lock = threading.Lock()
        self._reader = os.fdopen(read_fd, "r", encoding="utf-8", buffering=1)
        self._writer = os.fdopen(fd, "w", encoding="utf-8", buffering=1)

    def post(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._io_lock:
            self._writer.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._writer.flush()
            line = self._reader.readline()
            if not line:
                raise ValueError("Code bridge socket closed unexpectedly")
            return json.loads(line)

    def close(self) -> None:
        with self._io_lock:
            for obj in (self._reader, self._writer):
                try:
                    obj.close()
                except OSError:
                    pass


class Robot:
    """Connect to the current episode; each call waits for completed feedback."""

    def __init__(
        self,
        url: str | None = None,
        *,
        image_dir: str | Path | None = None,
        bridge_fd: int | None = None,
        auth_token: str | None = None,
        scope_token: str | None = None,
    ):
        self._image_dir = Path(image_dir or os.environ["EVOAB_CODE_IMAGES"])
        # For HTTP mode: auth_token is the server Bearer credential and scope_token is the
        # per-call X-EvoAB-Scope-Token header. For AF_UNIX mode: scope_token (or auth_token)
        # carries the per-call scope token.
        self._http_auth_token: str | None = auth_token
        self._scope_token: str | None = scope_token if scope_token is not None else (
            auth_token if bridge_fd is not None else None
        )
        self._sock_transport: _SocketPairTransport | None = None
        self._http: httpx.Client | None = None
        self._url: str | None = None
        self._closed = False

        if bridge_fd is not None:
            self._sock_transport = _SocketPairTransport(bridge_fd)
        else:
            self._url = url or os.environ["EVOAB_CODE_URL"]
            self._http = httpx.Client(timeout=None, trust_env=False)
        try:
            self._request("initialize", {})
            self.schemas = self._request("tools/list", {})["tools"]
            self.tools = SimpleNamespace(**{
                spec["name"]: partial(self.call, spec["name"]) for spec in self.schemas
            })
        except BaseException:
            self.close()
            raise

    def set_auth_token(self, token: str | None) -> None:
        """Update the active per-call scope token."""
        self._scope_token = token

    def set_scope_token(self, token: str | None) -> None:
        """Update the active per-call scope token."""
        self._scope_token = token

    def __enter__(self) -> Robot:
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        self._closed = True
        if self._sock_transport is not None:
            self._sock_transport.close()
        if self._http is not None:
            self._http.close()

    def _request(self, method: str, params: dict) -> dict:
        if self._closed:
            raise RuntimeError("Robot client is closed; do not replay an uncertain action")
        request_id = uuid4().hex
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        try:
            if self._sock_transport is not None:
                if self._scope_token is not None:
                    payload["auth_token"] = self._scope_token
                body = self._sock_transport.post(payload)
            else:
                assert self._http is not None and self._url is not None
                headers = {"Accept": "application/json"}
                if self._http_auth_token is not None:
                    headers["Authorization"] = f"Bearer {self._http_auth_token}"
                if self._scope_token is not None:
                    headers["X-EvoAB-Scope-Token"] = self._scope_token
                response = self._http.post(self._url, json=payload, headers=headers)
                response.raise_for_status()
                body = response.json()
            if body.get("id") != request_id or "result" not in body:
                raise ValueError(f"Invalid MCP response: {body}")
            return body["result"]
        except (httpx.HTTPError, ValueError, OSError) as error:
            self.close()
            raise RuntimeError(
                "Robot connection failed. Execution may have occurred; do not replay "
                "the request or continue control. Report the uncertainty to the session owner."
            ) from error

    def call(self, name: str, **arguments: Any) -> CodeResult:
        """Call an exact declared tool name with its unchanged keyword arguments."""
        if name not in {spec["name"] for spec in self.schemas}:
            raise ValueError(f"Undeclared robot tool: {name}")
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        images, data = [], {}
        for block in result["content"]:
            if block["type"] == "image":
                raw = base64.b64decode(block["data"], validate=True)
                suffix = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}.get(
                    block["mimeType"], ".img"
                )
                self._image_dir.mkdir(parents=True, exist_ok=True)
                path = self._image_dir / (hashlib.sha256(raw).hexdigest() + suffix)
                path.write_bytes(raw)
                images.append(path.resolve())
            elif block["type"] == "text":
                try:
                    data.update(json.loads(block["text"]))
                except (ValueError, TypeError):
                    data["error"] = block["text"]
        output = CodeResult(data, tuple(images), result.get("_meta", {}).get("evoab/call_id", ""))
        if result.get("isError"):
            raise ToolCallError(output)
        return output
