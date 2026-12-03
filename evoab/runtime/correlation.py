"""Transport-neutral call identity and active resource leases propagated into workers."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import threading

_call = ContextVar("tool_call_identity", default=None)
_held_resources: ContextVar[dict[str, "ResourceLease"] | None] = ContextVar("held_resource_leases", default=None)
_http_scope_token: ContextVar[str | None] = ContextVar("http_code_scope_token", default=None)


current_role: ContextVar[str] = ContextVar("execution_role", default="")


current_role_run: ContextVar[str] = ContextVar("execution_role_run", default="")


class ResourceLease:
    """Live exclusive-resource lease held by an enclosing tool invocation.

    Nested bridge calls may bypass the enclosing lock ONLY while ``active`` is set,
    and they hold an ``in_flight`` count so the outer invocation drains every active
    nested call before releasing the underlying exclusive lock.
    """

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self._lock = threading.Lock()
        self._active = True
        self._in_flight = 0
        self._drained = threading.Event()
        self._drained.set()

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    def try_enter_nested(self) -> bool:
        """Register one in-flight nested call if the outer lease is still active."""
        with self._lock:
            if not self._active:
                return False
            self._in_flight += 1
            self._drained.clear()
            return True

    def exit_nested(self) -> None:
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)
            if self._in_flight == 0:
                self._drained.set()

    def revoke_and_drain(self) -> None:
        """Stop admitting new nested bypasses and wait for in-flight nested calls to finish."""
        with self._lock:
            self._active = False
            done = self._in_flight == 0
        if not done:
            self._drained.wait()


def active_held_leases() -> dict[str, ResourceLease]:
    """Live exclusive resource leases currently held by an enclosing tool invocation."""
    raw = _held_resources.get() or {}
    return {key: lease for key, lease in raw.items() if lease.active}


def active_held_resources() -> dict[str, str]:
    """Active resource_key -> job_id mapping for currently live leases."""
    return {key: lease.job_id for key, lease in active_held_leases().items()}


@contextmanager
def resource_lease(resource_key: str, job_id: str):
    """Hold a live lease on ``resource_key`` and drain in-flight nested calls before exit."""
    lease = ResourceLease(job_id)
    updated = dict(_held_resources.get() or {})
    updated[resource_key] = lease
    token = _held_resources.set(updated)
    try:
        yield lease
    finally:
        lease.revoke_and_drain()
        _held_resources.reset(token)


@contextmanager
def held_resources_scope(held: dict[str, ResourceLease] | None):
    """Propagate an outer tool's live exclusive resource leases onto a bridge thread."""
    if not held:
        yield
        return
    updated = dict(_held_resources.get() or {})
    updated.update(held)
    token = _held_resources.set(updated)
    try:
        yield
    finally:
        _held_resources.reset(token)


@contextmanager
def execution_role(role: str, role_run: str | None = None):
    token = current_role.set(role or current_role.get())
    invocation = current_role_run.set(current_role_run.get() if role_run is None else role_run)
    try:
        yield
    finally:
        current_role_run.reset(invocation)
        current_role.reset(token)


def current_call():
    return dict(_call.get() or {})


@contextmanager
def call_context(call_id, batch_id="", *, parent_call_id: str | None = None):
    payload = {"call_id": call_id, "batch_id": batch_id}
    if parent_call_id:
        payload["parent_call_id"] = parent_call_id
    token = _call.set(payload)
    try:
        yield
    finally:
        _call.reset(token)


def current_http_scope_token() -> str | None:
    return _http_scope_token.get()


@contextmanager
def http_scope_token_context(token_value: str | None):
    token = _http_scope_token.set(token_value)
    try:
        yield
    finally:
        _http_scope_token.reset(token)
