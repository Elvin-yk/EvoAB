"""Per-role authenticated bridge between isolated code workers and the session executor."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import hmac
import json
import secrets
import socket
import threading
from threading import Event, Lock
from typing import Any
from uuid import uuid4

from evoab.runtime import ExecutionResult, ToolExecutor
from evoab.runtime.correlation import (
    ResourceLease,
    call_context,
    current_call,
    current_http_scope_token,
    execution_role,
    held_resources_scope,
)
from evoab.servers.mcp.http import HttpMcpServer
from evoab.servers.mcp.results import encode_call_error, encode_call_result
from evoab.tools.client import ToolClient
from evoab.tools.toolkit import ToolOutput


@dataclass(frozen=True)
class _ActiveScope:
    role: str
    role_run: str | None = None
    parent_call_id: str | None = None
    batch_id: str = ""
    held_leases: dict[str, ResourceLease] | None = None


class CodePolicyBridge(ToolExecutor):
    """Authorize per-call code requests over private AF_UNIX channels (or authenticated HTTP)."""

    def __init__(
        self,
        executors: ToolExecutor | Mapping[str, ToolExecutor],
        *,
        default_role: str = "main",
        event_bus=None,
    ):
        if isinstance(executors, Mapping):
            if not executors:
                raise ValueError("CodePolicyBridge requires at least one role executor")
            self._executors: dict[str, ToolExecutor] = dict(executors)
            self._default_role = default_role if default_role in self._executors else next(iter(self._executors))
        else:
            self._executors = {default_role: executors}
            self._default_role = default_role
        self._closed = Event()
        self._lock = Lock()
        self._scope_lock = Lock()
        self._active_tokens: dict[str, _ActiveScope] = {}
        self._channels: set[Callable[[], None]] = set()
        self._event_bus = event_bus
        self._clients = {
            role: ToolClient(executor, self._require_active)
            for role, executor in self._executors.items()
        }
        self._http_auth_token = secrets.token_urlsafe(32)
        self._server: HttpMcpServer | None = None
        self.finish_request: dict | None = None

    @property
    def http_auth_token(self) -> str:
        return self._http_auth_token

    def start(self) -> str:
        """Start an optional authenticated loopback HTTP MCP server (for external HTTP clients)."""
        if self._server is None:
            self._server = HttpMcpServer(
                self,
                event_bus=self._event_bus,
                auth_token=self._http_auth_token,
            )
            return self._server.start()
        return self._server.url

    def set_event_bus(self, event_bus) -> None:
        self._event_bus = event_bus
        if self._server is not None:
            self._server._event_bus = event_bus

    def revoke(self) -> None:
        # Never wait behind a physical action to revoke subsequent admissions.
        self._closed.set()
        with self._scope_lock:
            self._active_tokens.clear()

    def _require_active(self) -> None:
        if self._closed.is_set():
            raise RuntimeError("Code execution session no longer accepts calls")

    def authorized_roles(self) -> frozenset[str]:
        return frozenset(self._executors)

    @contextmanager
    def active_scope(
        self,
        *,
        role: str,
        role_run: str | None = None,
        call_id: str | None = None,
        batch_id: str = "",
        held_leases: dict[str, ResourceLease] | None = None,
    ):
        """Mint a single-call cryptographic scope token bound strictly to ``role`` and its live leases."""
        if role not in self._executors:
            raise PermissionError(f"Role {role!r} is not authorized to invoke robot tools from code")
        token = secrets.token_urlsafe(32)
        scope = _ActiveScope(
            role=role,
            role_run=role_run,
            parent_call_id=call_id,
            batch_id=batch_id,
            held_leases=dict(held_leases) if held_leases else None,
        )
        with self._scope_lock:
            self._active_tokens[token] = scope
        try:
            yield token
        finally:
            with self._scope_lock:
                self._active_tokens.pop(token, None)

    def _resolve_scope(self, token: str | None, *, expected_role: str | None = None) -> _ActiveScope | None:
        if not token or not isinstance(token, str):
            return None
        with self._scope_lock:
            for active_token, scope in self._active_tokens.items():
                if hmac.compare_digest(active_token, token):
                    if expected_role is not None and scope.role != expected_role:
                        return None
                    return scope
        return None

    def get_tool_schemas(self, role: str | None = None) -> list[dict[str, Any]]:
        target_role = role or self._default_role
        executor = self._executors.get(target_role)
        if executor is None:
            return []
        return executor.get_tool_schemas()

    @property
    def tool_execution_seq(self):
        return self._executors[self._default_role].tool_execution_seq

    def call_with_token(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        auth_token: str | None,
        expected_role: str | None = None,
        child_call_id: str | None = None,
    ) -> ExecutionResult:
        """Execute one robot tool call only when ``auth_token`` matches an active scope."""
        with self._lock:
            self._require_active()
            scope = self._resolve_scope(auth_token, expected_role=expected_role)
            if scope is None:
                return ExecutionResult.completed(
                    ToolOutput(
                        success=False,
                        error="Unauthorized or inactive code execution scope",
                        extra={"no_execution": True},
                    )
                )
            client = self._clients.get(scope.role)
            if client is None:
                return ExecutionResult.completed(
                    ToolOutput(
                        success=False,
                        error=f"Role {scope.role!r} is not authorized to invoke robot tools from code",
                        extra={"no_execution": True},
                    )
                )
            effective_call_id = child_call_id or current_call().get("call_id") or ("mcp_" + uuid4().hex)
            call_ctx = call_context(
                effective_call_id,
                scope.batch_id,
                parent_call_id=scope.parent_call_id,
            )
            try:
                with (
                    execution_role(scope.role, scope.role_run),
                    call_ctx,
                    held_resources_scope(scope.held_leases),
                ):
                    output = client.call(name, arguments)
            except Exception:
                # An exception after submission does not establish zero execution.
                self.revoke()
                raise
            if (output.extra.get("execution_uncertain")
                    or output.extra.get("execution", {}).get("execution_uncertain")):
                self.revoke()
            if name == "finish" and output.success and not output.error and output.extra.get("submitted"):
                self.finish_request = dict(arguments)
                self.revoke()
            return ExecutionResult.completed(output)

    def call(self, name, arguments):
        """HTTP MCP dispatch entrypoint: reads the per-call scope token from HTTP header context."""
        scope_token = current_http_scope_token()
        child_call_id = current_call().get("call_id")
        return self.call_with_token(
            name,
            arguments,
            auth_token=scope_token,
            child_call_id=child_call_id,
        )

    def open_role_channel(self, role: str) -> tuple[socket.socket, Callable[[], None]]:
        """Create a dedicated AF_UNIX socketpair serving ONLY ``role``'s authorized ToolView."""
        if role not in self._executors:
            raise PermissionError(f"Role {role!r} is not authorized to open a code bridge channel")
        parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        stop_event = Event()

        def _dispatch_rpc(body: dict[str, Any]) -> dict[str, Any]:
            req_id = body.get("id")
            method = body.get("method")
            params = body.get("params") or {}
            if method == "initialize":
                result = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "evoab-code-bridge", "version": "0.2.0"},
                }
            elif method == "tools/list":
                result = {
                    "tools": [
                        {
                            "name": spec["name"],
                            "description": spec.get("description", ""),
                            "inputSchema": spec.get("input_schema", {"type": "object"}),
                        }
                        for spec in self.get_tool_schemas(role)
                    ]
                }
            elif method == "tools/call":
                name = params.get("name", "")
                arguments = params.get("arguments", {})
                token = body.get("auth_token") or params.get("auth_token")
                if not isinstance(name, str) or not isinstance(arguments, dict):
                    result = {"content": [{"type": "text", "text": "Invalid tool name or arguments"}], "isError": True}
                else:
                    transport_call_id = "mcp_" + uuid4().hex
                    if self._event_bus is not None:
                        from evoab.records.events import ToolCall as ToolCallEvent

                        self._event_bus.emit(
                            ToolCallEvent(
                                tool_name=name,
                                arguments=arguments,
                                call_id=transport_call_id,
                                source_step=self.tool_execution_seq + 1,
                            )
                        )
                    try:
                        res = self.call_with_token(
                            name,
                            arguments,
                            auth_token=token,
                            expected_role=role,
                            child_call_id=transport_call_id,
                        )
                        encoded = encode_call_result(res)
                    except Exception as error:  # noqa: BLE001 - tool errors are MCP results.
                        encoded = encode_call_error(error)
                    encoded["_meta"] = {"evoab/call_id": transport_call_id}
                    result = encoded
            else:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method: {method}"}}
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        def _serve() -> None:
            reader = parent_sock.makefile("r", encoding="utf-8", buffering=1)
            writer = parent_sock.makefile("w", encoding="utf-8", buffering=1)
            try:
                for raw in reader:
                    if stop_event.is_set():
                        break
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        body = json.loads(raw)
                        reply = _dispatch_rpc(body)
                    except Exception as exc:  # noqa: BLE001
                        reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
                    writer.write(json.dumps(reply, ensure_ascii=False) + "\n")
                    writer.flush()
            except OSError:
                pass
            finally:
                for stream in (reader, writer):
                    try:
                        stream.close()
                    except OSError:
                        pass
                try:
                    parent_sock.close()
                except OSError:
                    pass

        thread = threading.Thread(target=_serve, name=f"evoab-code-bridge-{role}", daemon=True)
        thread.start()

        def _close_channel() -> None:
            stop_event.set()
            with self._scope_lock:
                self._channels.discard(_close_channel)
            try:
                parent_sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                parent_sock.close()
            except OSError:
                pass

        with self._scope_lock:
            self._channels.add(_close_channel)
        return child_sock, _close_channel

    def close(self) -> None:
        self.revoke()
        with self._scope_lock:
            closers = list(self._channels)
            self._channels.clear()
        for closer in closers:
            try:
                closer()
            except Exception:  # noqa: BLE001
                pass
        if self._server is not None:
            self._server.stop()
            self._server = None
