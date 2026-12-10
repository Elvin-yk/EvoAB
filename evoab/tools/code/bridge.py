"""Per-role authenticated loopback MCP bridge for ``run_code`` workers."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import secrets
from threading import Event, Lock
from typing import Any
from uuid import uuid4

from evoab.runtime import ExecutionResult, ToolExecutor
from evoab.runtime.correlation import (
    ResourceLease,
    call_context,
    current_call,
    execution_role,
    held_resources_scope,
)
from evoab.servers.mcp.http import HttpMcpServer
from evoab.tools.client import ToolClient
from evoab.tools.toolkit import ToolOutput


@dataclass
class CodeExecutionReceipt:
    """Aggregate inner-tool execution facts observed during one ``run_code`` call."""

    any_mutated: bool = False
    any_uncertain: bool = False
    operator_required: bool = False
    stopped: bool | None = True

    def record_uncertain(self, *, mutated: bool = True) -> None:
        if mutated:
            self.any_mutated = True
        self.any_uncertain = True
        if self.stopped is True:
            self.stopped = None

    def record(self, output: ToolOutput, *, mutates_world: bool) -> None:
        exec_extra = output.extra.get("execution")
        uncertain_extra = bool(
            output.extra.get("execution_uncertain")
            or (isinstance(exec_extra, dict) and exec_extra.get("execution_uncertain"))
        )
        outcome = output.action
        if outcome is not None:
            if outcome.executed != "none":
                self.any_mutated = True
            if outcome.executed == "unknown" or uncertain_extra:
                self.any_uncertain = True
            if outcome.operator_required:
                self.operator_required = True
            if outcome.stopped is False:
                self.stopped = False
            elif outcome.stopped is None and self.stopped is not False:
                self.stopped = None
            elif uncertain_extra and self.stopped is True:
                self.stopped = None
            return
        if uncertain_extra:
            self.record_uncertain(mutated=True)
            return
        if not mutates_world:
            return
        if output.success and not output.error:
            self.any_mutated = True
        elif output.extra.get("no_execution") is not True:
            # Matches replanning.action_outcome: a failed mutating tool without explicit
            # no_execution or ActionOutcome cannot claim zero execution.
            self.record_uncertain(mutated=True)


@dataclass(frozen=True)
class _ActiveScope:
    role: str
    role_run: str | None = None
    parent_call_id: str | None = None
    batch_id: str = ""
    held_leases: dict[str, ResourceLease] | None = None
    receipt: CodeExecutionReceipt = None  # type: ignore[assignment]


class _RoleBridgeExecutor(ToolExecutor):
    """Per-role ToolExecutor adapter exposed by one authenticated loopback HttpMcpServer."""

    def __init__(self, bridge: CodePolicyBridge, role: str):
        self._bridge = bridge
        self._role = role

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return self._bridge.get_tool_schemas(self._role)

    def call(self, name: str, arguments: dict[str, Any]) -> ExecutionResult:
        return self._bridge.call_for_role(self._role, name, arguments)

    @property
    def tool_execution_seq(self):
        return self._bridge.tool_execution_seq

    def close(self) -> None:
        return None


class CodePolicyBridge(ToolExecutor):
    """Route code worker tool calls to each role's authorized ToolView over loopback HTTP."""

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
        self._active_scopes: dict[str, _ActiveScope] = {}
        self._servers: dict[str, tuple[HttpMcpServer, str]] = {}
        self._event_bus = event_bus
        self._clients = {
            role: ToolClient(executor, self._require_active)
            for role, executor in self._executors.items()
        }
        self.finish_request: dict | None = None

    def start_role(self, role: str | None = None) -> tuple[str, str]:
        """Start (or reuse) an authenticated loopback HttpMcpServer bound strictly to ``role``."""
        target_role = role or self._default_role
        if target_role not in self._executors:
            raise PermissionError(f"Role {target_role!r} is not authorized to invoke robot tools from code")
        with self._scope_lock:
            existing = self._servers.get(target_role)
            if existing is not None:
                server, token = existing
                return server.url, token
            token = secrets.token_urlsafe(32)
            server = HttpMcpServer(
                _RoleBridgeExecutor(self, target_role),
                event_bus=self._event_bus,
                auth_token=token,
            )
            url = server.start()
            self._servers[target_role] = (server, token)
            return url, token

    def start(self) -> str:
        """Start the default role's authenticated loopback server and return its URL."""
        url, _ = self.start_role(self._default_role)
        return url

    def auth_token_for(self, role: str | None = None) -> str | None:
        target_role = role or self._default_role
        with self._scope_lock:
            entry = self._servers.get(target_role)
            return entry[1] if entry is not None else None

    def set_event_bus(self, event_bus) -> None:
        self._event_bus = event_bus
        with self._scope_lock:
            for server, _ in self._servers.values():
                server._event_bus = event_bus

    def revoke(self) -> None:
        # Never wait behind a physical action to stop further admissions.
        self._closed.set()
        with self._scope_lock:
            self._active_scopes.clear()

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
        """Activate tool-bridge admission for ``role`` for the duration of one ``run_code`` call."""
        if role not in self._executors:
            raise PermissionError(f"Role {role!r} is not authorized to invoke robot tools from code")
        receipt = CodeExecutionReceipt()
        scope = _ActiveScope(
            role=role,
            role_run=role_run,
            parent_call_id=call_id,
            batch_id=batch_id,
            held_leases=dict(held_leases) if held_leases else None,
            receipt=receipt,
        )
        with self._scope_lock:
            previous = self._active_scopes.get(role)
            self._active_scopes[role] = scope
        try:
            yield receipt
        finally:
            with self._scope_lock:
                if previous is None:
                    self._active_scopes.pop(role, None)
                else:
                    self._active_scopes[role] = previous

    def get_tool_schemas(self, role: str | None = None) -> list[dict[str, Any]]:
        target_role = role or self._default_role
        executor = self._executors.get(target_role)
        if executor is None:
            return []
        return executor.get_tool_schemas()

    @property
    def tool_execution_seq(self):
        return self._executors[self._default_role].tool_execution_seq

    def call_for_role(self, role: str, name: str, arguments: dict[str, Any]) -> ExecutionResult:
        with self._lock:
            self._require_active()
            with self._scope_lock:
                scope = self._active_scopes.get(role)
            if scope is None:
                return ExecutionResult.completed(
                    ToolOutput(
                        success=False,
                        error="Unauthorized or inactive code execution scope",
                        extra={"no_execution": True},
                    )
                )
            client = self._clients.get(role)
            if client is None:
                return ExecutionResult.completed(
                    ToolOutput(
                        success=False,
                        error=f"Role {role!r} is not authorized to invoke robot tools from code",
                        extra={"no_execution": True},
                    )
                )
            child_call_id = current_call().get("call_id") or ("mcp_" + uuid4().hex)
            mutates_world = self._executors[role].tool_mutates_world(name)
            try:
                with (
                    execution_role(scope.role, scope.role_run),
                    call_context(child_call_id, scope.batch_id, parent_call_id=scope.parent_call_id),
                    held_resources_scope(scope.held_leases),
                ):
                    output = client.call(name, arguments)
            except Exception:
                # An exception after submission does not establish zero execution.
                scope.receipt.record_uncertain(mutated=True)
                self.revoke()
                raise
            scope.receipt.record(output, mutates_world=mutates_world)
            if (output.extra.get("execution_uncertain")
                    or output.extra.get("execution", {}).get("execution_uncertain")):
                self.revoke()
            if name == "finish" and output.success and not output.error and output.extra.get("submitted"):
                self.finish_request = dict(arguments)
                self.revoke()
            return ExecutionResult.completed(output)

    def call(self, name: str, arguments: dict[str, Any]) -> ExecutionResult:
        return self.call_for_role(self._default_role, name, arguments)

    def close(self) -> None:
        self.revoke()
        with self._scope_lock:
            servers = [server for server, _ in self._servers.values()]
            self._servers.clear()
        for server in servers:
            server.stop()
