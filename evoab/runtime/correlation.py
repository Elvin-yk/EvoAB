"""Transport-neutral call identity propagated into execution workers."""
from contextlib import contextmanager
from contextvars import ContextVar

_call = ContextVar("tool_call_identity", default=None)
_held_resources: ContextVar[dict[str, str] | None] = ContextVar("held_resource_leases", default=None)


current_role: ContextVar[str] = ContextVar("execution_role", default="")


current_role_run: ContextVar[str] = ContextVar("execution_role_run", default="")


def active_held_resources() -> dict[str, str]:
    """Exclusive resource keys currently held by an enclosing tool invocation."""
    return dict(_held_resources.get() or {})


@contextmanager
def resource_lease(resource_key: str, job_id: str):
    """Record that the current tool invocation holds ``resource_key`` under ``job_id``."""
    updated = active_held_resources()
    updated[resource_key] = job_id
    token = _held_resources.set(updated)
    try:
        yield
    finally:
        _held_resources.reset(token)


@contextmanager
def held_resources_scope(held: dict[str, str] | None):
    """Propagate an outer tool's exclusive resource leases onto a bridge thread."""
    if not held:
        yield
        return
    updated = active_held_resources()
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
def call_context(call_id, batch_id=""):
    token = _call.set({"call_id": call_id, "batch_id": batch_id})
    try:
        yield
    finally:
        _call.reset(token)
