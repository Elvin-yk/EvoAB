"""The component catalog: every building block a recipe can name.

Everything is a composable tool capability owned by either the integration
(``IntegrationSpec.tool_modules``) or the harness (``code``, ``delegate``,
``observation``). Register additional harness components with
:func:`register_component`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

Slot = Literal["brain", "capability", "action", "context", "loop"]


@dataclass(frozen=True)
class Component:
    id: str
    slot: Slot
    label: str
    description: str
    requires: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    options: dict = field(default_factory=dict)
    owner: Literal["harness", "integration", "agent"] = "harness"

    def to_dict(self) -> dict:
        return asdict(self)


_COMPONENTS: dict[tuple[str, str], Component] = {}


def register_component(component: Component) -> Component:
    key = (component.slot, component.id)
    if key in _COMPONENTS and _COMPONENTS[key] != component:
        raise ValueError(f"component {component.slot}/{component.id} is already registered")
    _COMPONENTS[key] = component
    return component


for _component in (
    Component("abs_eef", "action", "Absolute EEF",
              "Absolute grasp-site poses [x, y, z, qw, qx, qy, qz, gripper] for move_chunk.",
              requires=("pose control",)),
    Component("delta_eef", "action", "Delta EEF",
              "Stepwise world-frame grasp-site deltas [dx, dy, dz, drx, dry, drz, gripper] for move_chunk.",
              requires=("pose control",)),
    Component("joint_abs", "action", "Absolute joints",
              "Absolute joint positions per arm plus gripper opening for move_chunk; bypasses IK.",
              requires=("joint control",)),
    Component("identity", "context", "Bounded tool-turn context",
              "Keep the fixed initial prompt, maintained robot_state/located_objects/working_memory "
              "slots, and only the latest tool-call batch."),
    Component("code", "capability", "Continuous Code",
              "Continuously edit Python files in one episode workspace (write_code) and execute them "
              "in a persistent Python session connected to the robot API (run_code).",
              tools=("write_code", "run_code")),
    Component("delegate", "capability", "Delegate to role",
              "Expose other roles as tools: the caller hands a sub-goal to a role, which runs with its own "
              "brain and capabilities against the same episode and returns a report.",
              options={"roles": "list of role names"}),
    Component("observation", "capability", "Observation sidecar",
              "Integration observation profile: snapshots, freshness and observer insights.",
              options={"profile": "integration name"}),
    Component("single", "loop", "Single episode", "The entry role runs one episode."),
    Component("episodes", "loop", "Episode sequence",
              "Repeat episodes and carry programs forward between them."),
):
    register_component(_component)

#: Harness capabilities that are not integration tool modules.
HARNESS_CAPABILITIES = ("code", "delegate", "observation")


def components(slot: Slot | None = None, *, integration: str | None = None) -> list[Component]:
    """Harness components plus, when an integration is given, its tool modules and brains."""
    result = [c for c in _COMPONENTS.values() if slot in (None, c.slot)]
    if slot in (None, "brain"):
        result.extend(_brains())
    if integration is not None and slot in (None, "capability"):
        result.extend(integration_capabilities(integration))
    return result


def integration_capabilities(integration: str) -> list[Component]:
    from evoab.envs import load_integration

    spec = load_integration(integration).get_integration_spec()
    return [module_component(module) for module in spec.tool_modules]


def module_component(module) -> Component:
    options = {name: str(field.annotation) for name, field in module.options.model_fields.items()}
    return Component(
        module.name,
        "capability",
        module.label or module.name,
        module.description,
        tools=module.tools,
        options=options,
        owner="integration",
    )


def _brains() -> list[Component]:
    return [
        Component(
            "native",
            "brain",
            "EvoAB built-in agent",
            "Model presets from evoab models.",
            owner="agent",
        )
    ]


def catalog(integration: str | None = None) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for component in components(integration=integration):
        grouped.setdefault(component.slot, []).append(component.to_dict())
    return grouped
