"""Generate the component catalog in docs/architecture.md."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evoab.embody import ROBOT_BACKENDS
from evoab.envs.catalog import REGISTRY
from evoab.recipe.components import Component, Slot, components
from evoab.recipe.methods import CARD_FILE, RECIPE_FILE, list_methods
from evoab.recipe.schema import Recipe

DOCUMENT = ROOT / "docs/architecture.md"
START = "<!-- component-catalog:start -->"
END = "<!-- component-catalog:end -->"
SLOTS: dict[Slot, str] = {
    "brain": "Agent runtime",
    "act": "Ways of acting",
    "capability": "Capabilities",
    "action": "Action representations",
    "context": "Context policies",
    "loop": "Episode loops",
}
ComponentKey = tuple[Slot, str]


@dataclass
class Variant:
    component: Component
    targets: list[str] = field(default_factory=list)


def catalog_entries() -> dict[ComponentKey, list[Variant]]:
    entries = {(item.slot, item.id): [Variant(item)] for item in components()}
    targets = {entry.integration for entry in REGISTRY} | set(ROBOT_BACKENDS)
    for target in sorted(targets):
        for item in components("capability", integration=target):
            if item.owner != "integration":
                continue
            variants = entries.setdefault((item.slot, item.id), [])
            variant = next((variant for variant in variants if variant.component == item), None)
            if variant is None:
                variant = Variant(item)
                variants.append(variant)
            variant.targets.append(target)
    return entries


def recipe_components(recipe: Recipe) -> set[ComponentKey]:
    loop = "episodes" if recipe.loop.episodes.repeat > 1 else "single"
    used: set[ComponentKey] = {("brain", "native"), ("loop", loop)}
    for role in recipe.roles.values():
        used.update(("act", channel) for channel in role.act)
        used.update(("capability", capability.id) for capability in role.capabilities)
        used.add(("context", "stateless_window" if role.stateless else "identity"))
        if role.action is not None:
            used.add(("action", role.action.representation))
    return used


def method_links(entries: dict[ComponentKey, list[Variant]]) -> dict[ComponentKey, list[str]]:
    links: dict[ComponentKey, list[str]] = defaultdict(list)
    for method in list_methods(include_user=False):
        root = method.root
        assert root is not None
        path = root / CARD_FILE
        if not path.is_file():
            path = path.with_name(RECIPE_FILE)
        link = f"[{method.id}](../{path.relative_to(ROOT).as_posix()})"
        allowed = method.recipe.integrations
        for key in recipe_components(method.recipe):
            if any(not variant.targets or allowed is None or set(variant.targets).intersection(allowed)
                   for variant in entries.get(key, ())):
                links[key].append(link)
    return links


def code_list(values: Iterable[str]) -> str:
    return ", ".join(f"`{value}`" for value in values) or "—"


def variant_cells(variants: list[Variant]) -> list[str]:
    rows = []
    for variant in variants:
        item = variant.component
        description = item.description
        if variant.targets:
            description += f" **Targets** {code_list(variant.targets)}."
        details = []
        if item.requires:
            details.append(f"**Requires** {', '.join(item.requires)}")
        if item.tools:
            details.append(f"**Tools** {code_list(item.tools)}")
        if item.options:
            options = (f"{name}: {value}" for name, value in sorted(item.options.items()))
            details.append(f"**Options** {code_list(options)}")
        detail = ", ".join(details) or "—"
        if len(variants) > 1:
            detail = f"{code_list(variant.targets)}: {detail}"
        rows.append([description, code_list(item.channels), detail])
    return ["<br>".join(dict.fromkeys(cells)) for cells in zip(*rows)]


def render_catalog() -> str:
    entries = catalog_entries()
    links = method_links(entries)
    sections = []
    for slot, title in SLOTS.items():
        rows = [
            f"### {title}",
            "",
            "| Component | Purpose and availability | Channels | Requirements, tools and options | Built-in methods |",
            "| --- | --- | --- | --- | --- |",
        ]
        for key, variants in sorted(entries.items()):
            if key[0] == slot:
                labels = " / ".join(dict.fromkeys(variant.component.label for variant in variants))
                cells = [f"`{key[1]}` ({labels})", *variant_cells(variants),
                         ", ".join(links[key]) if key in links else "No built-in method yet"]
                rows.append("| " + " | ".join(" ".join(cell.split()).replace("|", r"\|") for cell in cells) + " |")
        sections.append("\n".join(rows))
    return "\n\n".join(sections)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the generated section is out of date")
    args = parser.parse_args()
    text = DOCUMENT.read_text(encoding="utf-8")
    before, _, rest = text.partition(f"{START}\n")
    _, end, after = rest.partition(f"{END}\n")
    if text.count(START) != 1 or text.count(END) != 1 or not end:
        parser.exit(1, "docs/architecture.md must have one ordered pair of component-catalog markers\n")
    updated = f"{before}{START}\n\n{render_catalog()}\n\n{END}\n{after}"
    if updated == text:
        return 0
    if args.check:
        parser.exit(1, "Component catalog is out of date. Run python scripts/component_catalog.py\n")
    DOCUMENT.write_text(updated, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
