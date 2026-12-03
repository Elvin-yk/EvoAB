"""Adapt the session executor to blocking code-tool calls without owning it."""

from __future__ import annotations

from threading import Event, Lock

from evoab.runtime import ExecutionResult, ToolExecutor
from evoab.servers.mcp.http import HttpMcpServer
from evoab.tools.client import ToolClient


class CodePolicyBridge(ToolExecutor):
    """Serialize program calls against the underlying robot tools."""

    def __init__(self, executor: ToolExecutor, *, event_bus=None):
        self._executor = executor
        self._closed = Event()
        self._lock = Lock()
        self._client = ToolClient(executor, self._require_active)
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

    def get_tool_schemas(self):
        return self._executor.get_tool_schemas()

    @property
    def tool_execution_seq(self):
        return self._executor.tool_execution_seq

    def call(self, name, arguments):
        with self._lock:
            self._require_active()
            try:
                output = self._client.call(name, arguments)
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
