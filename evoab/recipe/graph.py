"""Project a recipe onto nodes and edges for display (Studio graph view, docs)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from evoab.recipe.schema import Recipe


def recipe_graph(recipe: Recipe) -> dict[str, Any]:
    nodes: list[dict] = []
    edges: list[dict] = []

    def node(id_: str, kind: str, label: str, **extra):
        nodes.append({"id": id_, "kind": kind, "label": label, **extra})
        return id_

    body = node("body", "body", "Environment", detail="Simulation benchmark in Docker")
    for name, role in recipe.roles.items():
        role_id = node(f"role:{name}", "role", name, entry=name == recipe.loop.entry, detail=role.description)
        brain = role.brain
        edges.append({
            "from": node(
                f"{name}:brain",
                "brain",
                "agent",
                detail=" · ".join(filter(None, [brain.model_preset or brain.model, brain.reasoning_effort])),
            ),
            "to": role_id,
            "kind": "drives",
        })
        channel = node(f"{name}:channel", "channel", "tools", detail="unified tool calling")
        edges.append({"from": role_id, "to": channel, "kind": "acts through"})
        edges.append({"from": node(f"{name}:context", "context", "identity"), "to": role_id, "kind": "context"})
        if role.job_tools:
            jobs = node(
                f"{name}:cap:jobs",
                "capability",
                "jobs",
                tools=role.job_tools,
                detail=", ".join(role.job_tools),
            )
            edges.append({"from": channel, "to": jobs, "kind": "calls"})
        for capability in role.capabilities:
            if capability.id == "delegate":
                for target in capability.options.get("roles", []):
                    edges.append({"from": channel, "to": f"role:{target}", "kind": "delegates"})
                continue
            detail = ", ".join(capability.tools) if capability.tools else ""
            if capability.options:
                detail = "; ".join(filter(None, [detail, json.dumps(capability.options, sort_keys=True)]))
            cap = node(
                f"{name}:cap:{capability.id}",
                "capability",
                capability.id,
                detail=detail,
                tools=capability.tools,
                style=role.style,
                **(
                    {"binding": capability.options["binding"]}
                    if capability.id == "hybrid" and capability.options.get("binding")
                    else {}
                ),
            )
            edges.append({"from": channel, "to": cap, "kind": "calls"})
            edges.append({"from": cap, "to": body, "kind": "operates"})
    episodes = recipe.loop.episodes
    if episodes.repeat > 1 or episodes.carry:
        loop = node(
            "loop",
            "loop",
            f"{episodes.repeat} episodes",
            detail=f"carry {', '.join(episodes.carry) or 'nothing'} (keep: {episodes.keep})",
        )
        edges.append({"from": loop, "to": f"role:{recipe.loop.entry}", "kind": "repeats"})
    return {"recipe": recipe.id, "nodes": nodes, "edges": edges}


def annotate_with_trace(graph: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    """Count executed tool calls per capability from a run's trajectory (read-only)."""
    tools: Counter[str] = Counter()
    role_calls: Counter[tuple[str, str]] = Counter()
    has_role_records = False
    trajectory = Path(run_dir) / "trajectory.jsonl"
    if trajectory.is_file():
        for line in trajectory.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "ToolExecution" and event.get("phase") == "started" and event.get("tool_name"):
                has_role_records |= "role" in event
                name = event["tool_name"]
                tools[name] += 1
                role_calls[event.get("role") or "", name] += 1

    capabilities = {
        item["id"]: item["tools"]
        if item.get("tools") is not None
        else [name for name in tools if _owner(name) == item["label"]]
        for item in graph["nodes"]
        if item["kind"] == "capability"
    }
    owners = Counter(name for names in capabilities.values() for name in names)
    for item in graph["nodes"]:
        if item["kind"] == "role" and not item.get("entry"):
            item["calls"] = tools.get(f"delegate_{item['label']}", 0)
        if item["kind"] == "capability":
            names = capabilities[item["id"]]
            role = item["id"].split(":", 1)[0]
            ambiguous = any(role_calls["", name] and owners[name] > 1 for name in names)
            if item["label"] == "jobs" and not has_role_records and not any(tools[name] for name in names):
                ambiguous = True
            item["calls"] = None if ambiguous else sum(role_calls[role, name] + role_calls["", name] for name in names)
    graph["tool_calls"] = tools
    return graph


_OWNERS = {
    "move": "gripper",
    "move_chunk": "gripper",
    "check_move_feasibility": "gripper",
    "write_code": "code",
    "run_code": "code",
    "view_env_state": "scene",
    "capture_scene": "scene",
    "locate": "scene",
    "get_robot_status": "scene",
    "list_skills": "skills",
    "read_skill": "skills",
    "write_skill": "skills",
    "finish": "episode",
    "actor_act": "hybrid",
}


def _owner(tool: str) -> str:
    if tool.startswith("delegate_"):
        return "delegate"
    return _OWNERS.get(tool, "")
