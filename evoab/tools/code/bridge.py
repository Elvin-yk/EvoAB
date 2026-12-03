"""Adapt role-scoped session executors to blocking code-tool calls without owning them."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from threading import Event, Lock
from typing import Any

from evoab.runtime import ExecutionResult, ToolExecutor
from evoab.runtime.correlation import call_context, execution_role, held_resources_scope
from evoab.servers.mcp.http import HttpMcpServer
from evoab.tools.client import ToolClient
from evoab.tools.toolkit import ToolOutput


@dataclass(frozen=True)
class _ActiveScope:
    role: str
    role_run: str | None = None
    call_id: str | None = None
    batch_id: str = ""
    held_resources: dict[str, str] | None = None


class CodePolicyBridge(ToolExecutor):
    """Serialize program calls against the active calling role's authorized robot tools."""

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
        self._scope: _ActiveScope | None = None
        self._clients = {
            role: ToolClient(executor, self._require_active)
            for role, executor in self._executors.items()
        }
        self._server = HttpMcpServer(self, event_bus=event_bus)
        self.finish_request: dict | None = None

    def start(self) -> str:
        return self._server.start()

    def set_event_bus(self, event_bus) -> None:
        self._server._event_bus = event_bus

    def revoke(self) -> None:
        # Never wait behind a physical action to revoke subsequent admissions.
        self._closed.set()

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
        held_resources: dict[str, str] | None = None,
    ):
        """Bind the active ``run_code`` caller's role and exclusive resource leases for bridge calls."""
        next_scope = _ActiveScope(
            role=role,
            role_run=role_run,
            call_id=call_id,
            batch_id=batch_id,
            held_resources=dict(held_resources) if held_resources else None,
        )
        with self._scope_lock:
            previous = self._scope
            self._scope = next_scope
        try:
            yield
        finally:
            with self._scope_lock:
                self._scope = previous

    def _current_scope(self) -> _ActiveScope:
        with self._scope_lock:
            return self._scope or _ActiveScope(role=self._default_role)

    def get_tool_schemas(self, role: str | None = None) -> list[dict[str, Any]]:
        target_role = role or self._current_scope().role
        executor = self._executors.get(target_role)
        if executor is None:
            return []
        return executor.get_tool_schemas()

    @property
    def tool_execution_seq(self):
        return self._executors[self._default_role].tool_execution_seq

    def call(self, name, arguments):
        with self._lock:
            self._require_active()
            scope = self._current_scope()
            client = self._clients.get(scope.role)
            if client is None:
                return ExecutionResult.completed(
                    ToolOutput(
                        success=False,
                        error=f"Role {scope.role!r} is not authorized to invoke robot tools from code",
                        extra={"no_execution": True},
                    )
                )
            call_ctx = (
                call_context(scope.call_id, scope.batch_id)
                if scope.call_id
                else nullcontext()
            )
            try:
                with (
                    execution_role(scope.role, scope.role_run),
                    call_ctx,
                    held_resources_scope(scope.held_resources),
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

    def close(self) -> None:
        self.revoke()
        self._server.stop()
