"""Expose recipe roles as tools: ``delegate_<role>(instruction)``."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from evoab.runtime.scheduler import ToolExecutionPolicy
from evoab.tools.toolkit import ToolOutput, ToolProvider, ToolSpec, bind_tools, schema


@dataclass(frozen=True)
class DelegateTarget:
    name: str
    description: str
    tools: tuple[str, ...] = ()


def tool_name(role: str) -> str:
    return f"delegate_{role}"


def tool_policies(targets: Mapping[str, DelegateTarget]) -> dict[str, ToolExecutionPolicy]:
    return {
        tool_name(name): ToolExecutionPolicy(resource_key="delegation", concurrency="parallel")
        for name in targets
    }


def tool_specs(targets: Mapping[str, DelegateTarget]) -> list[ToolSpec]:
    specs = []
    for name, target in targets.items():
        tool_hint = f" ({', '.join(target.tools)})" if target.tools else ""
        description = (
            f"Hand a sub-goal to the {name!r} role{tool_hint}, which runs against the "
            "current episode and returns a report when it stops. "
            + (target.description.strip() + " " if target.description.strip() else "")
            + "Give a self-contained instruction. Observe the scene afterwards; the report "
              "does not prove that the sub-goal succeeded."
        )
        specs.append(
            ToolSpec(
                tool_name(name),
                description,
                schema({"instruction": {"type": "string", "minLength": 1}}, ("instruction",)),
            )
        )
    return specs


class DelegationTools(ToolProvider):
    provider_id = "delegation"

    def __init__(self, targets: Mapping[str, DelegateTarget], run_role: Callable[[str, str], dict]):
        self.targets = dict(targets)
        self.run_role = run_role

    def get_tools(self):
        handlers = {tool_name(name): self._handler(name) for name in self.targets}
        return bind_tools(tool_specs(self.targets), provider_id=self.provider_id, handlers=handlers)

    def _handler(self, role: str):
        def delegate(instruction: str) -> ToolOutput:
            report = self.run_role(role, instruction)
            return ToolOutput(
                success=not report.get("error"),
                error=report.get("error"),
                extra={"role": role, "report": report},
            )

        return delegate
