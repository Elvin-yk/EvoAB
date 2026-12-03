"""Three-layer static prompt assembly (Benchmark / Embodiment / Sensors) and runtime persistence.

Static system prompts are assembled right after environment deployment from the
environment's capability description (``/info``) and the active tools—never
depending on Step 0 camera images or measured state. The user message carries
only the user's instruction (plus optional runtime initial observation images
when attached at episode start).
"""

from __future__ import annotations

import copy
import json
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from evoab.tools.toolkit import ImageAttachment

#: Evaluation-side and actor-private facts that the agent model must never receive.
EVALUATION_ONLY = ("max_episode_steps", "remaining_steps", "actor_observation_state")

#: Internal EnvironmentDescription metadata keys that are not model-facing.
INTERNAL_ENV_METADATA = (
    "max_episode_steps",
    "remaining_steps",
    "image_recording_stride",
    "observation_source",
    "benchmark_prompt",
    "robot_prompt",
    "robot_resources",
    "artifacts",
    "artifact_payloads",
    "artifact_texts",
)

_PLACEHOLDER = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


def environment_for_model(environment, *, indent: int | None = None) -> str:
    """Sanitized environment description JSON without evaluation or internal fields."""
    data = environment.model_dump(mode="json")
    data.pop("max_episode_steps", None)
    meta = data.get("metadata")
    if isinstance(meta, dict):
        for key in INTERNAL_ENV_METADATA:
            meta.pop(key, None)
        if not meta:
            data.pop("metadata", None)
    return json.dumps(data, ensure_ascii=False, indent=indent)


def without_evaluation_facts(state: dict[str, Any]) -> dict[str, Any]:
    """A copy of an environment state without evaluation-side or actor-private metadata."""
    result = copy.deepcopy(state)
    meta = result.get("metadata")
    if isinstance(meta, dict):
        for key in EVALUATION_ONLY:
            meta.pop(key, None)
    return result


def state_json_for_model(state) -> str:
    """An environment state as JSON for model observation payloads."""
    raw = state.model_dump(mode="json") if hasattr(state, "model_dump") else dict(state)
    return json.dumps(without_evaluation_facts(raw), ensure_ascii=False)


@dataclass(frozen=True)
class PromptSection:
    """One named section in the assembled system prompt."""

    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Prompt:
    """Initial system/user input for one agent session."""

    user: str
    system: str | None = None
    sources: tuple[str, ...] = ()
    images: tuple[ImageAttachment, ...] = ()
    sections: tuple[PromptSection, ...] = ()
    observation_text: str | None = None

    def flatten(self) -> str:
        """Render the static assembled prompt (system sections + user instruction)."""
        parts: list[str] = []
        if self.system:
            parts.append(self.system.rstrip())
        parts.append("## User Instruction\n\n" + self.user.strip())
        return "\n\n".join(parts) + "\n"

    def append(
        self,
        *,
        system: str | None = None,
        user: str | None = None,
        source: str | None = None,
    ) -> Prompt:
        """Append a section with consistent paragraph spacing and source tracking."""
        next_system = _append_text(self.system, system) if system else self.system
        next_user = _append_text(self.user, user) if user else self.user
        sources = self.sources + ((source,) if source else ())
        return replace(self, user=next_user, system=next_system, sources=sources)


@dataclass(frozen=True)
class PromptContext:
    """Complete static prompt inputs for one agent session."""

    integration_name: str
    task: str
    action_model_name: str | None = None
    episode: Any | None = None
    session_dir: Path | None = None
    observation_profile: str = "none"
    style: str = "full"
    initial_observation: bool = False
    skill_writing: bool = False
    tool_return_mode: str = "background"
    resource_scheduling: str = "per-resource"
    tool_names: tuple[str, ...] = ()
    tool_prompt_resources: tuple[str, ...] = ()


@dataclass(frozen=True)
class PromptContribution:
    """Capability-owned prompt contribution routed into the appropriate prompt layer."""

    system: str | None = None
    user: str | None = None
    source: str | None = None


PromptBuilder = Callable[[PromptContext], Prompt]
TaskPromptBuilder = Callable[[str], Prompt]


def _benchmark_section(context: PromptContext, base_system: str | None) -> str:
    """Layer 1: Benchmark / environment rules and boundaries."""
    lines = [f"Environment: `{context.integration_name}`."]
    if base_system and base_system.strip():
        lines.append(base_system.strip())
    else:
        lines.append(
            "You are an embodied agent controlling a robot solely through the declared tools in this session. "
            "Do not inspect simulator internals, hidden task state, or bypass the declared tools."
        )
    env = getattr(getattr(context.episode, "description", None), "environment", None)
    bench_prompt = (env.metadata or {}).get("benchmark_prompt") if env is not None else None
    if isinstance(bench_prompt, str) and bench_prompt.strip():
        lines.append(bench_prompt.strip())
    has_finish = "finish" in context.tool_names
    finish_rule = (
        "Call `finish(status='success', summary=...)` only when every requirement of the user instruction is "
        "verified by current observations; submitting `finish` does not override the official outcome."
        if has_finish
        else "Keep acting until the user instruction is achieved or the environment ends the episode."
    )
    lines.append(
        "Verify every physical effect from observations and returned tool feedback; tool completion or pose "
        f"arrival does not establish object contact or task success. {finish_rule}"
    )
    return "\n\n".join(lines)


def _embodiment_section(context: PromptContext, motion_notes: list[str]) -> str:
    """Layer 2: Embodiment (robot kinematics, frames, control rate and motion contracts)."""
    env = getattr(getattr(context.episode, "description", None), "environment", None)
    lines: list[str] = []
    if env is not None:
        hz = env.control_frequency_hz
        lines.append(
            f"Control frequency: {hz:g} Hz ({1 / hz:.4g} s per control step). "
            "Positions are in metres; measured `control_pose` quaternions use unit `wxyz` order; "
            "normalized gripper opening is `0 = closed, 1 = open`."
        )
        constraints = (env.metadata or {}).get("control_constraints")
        if constraints:
            lines.append(f"Control constraints: {constraints}")
        if env.arms:
            arm_lines = ["Controlled arms:"]
            for arm in env.arms:
                joints = f", {len(arm.joint_names)} joints ({', '.join(arm.joint_names)})" if arm.joint_names else ""
                radius = f", rotation_radius={arm.rotation_radius_m:g} m" if arm.rotation_radius_m else ""
                arm_lines.append(
                    f"- `{arm.name}` (frame: `{arm.control_frame}`{radius}{joints}): {arm.grasp_site_description}"
                )
            lines.append("\n".join(arm_lines))
    else:
        lines.append("Follow each arm's declared control frame and tool parameter schema.")
    for note in motion_notes:
        if note.strip():
            lines.append(note.strip())
    return "\n\n".join(lines)


def _sensors_section(context: PromptContext, sensor_notes: list[str]) -> str:
    """Layer 3: Sensors (cameras, viewpoints, depth and calibration contracts)."""
    env = getattr(getattr(context.episode, "description", None), "environment", None)
    lines: list[str] = []
    if env is not None and env.cameras:
        cam_lines = ["Available cameras:"]
        for cam in env.cameras:
            channels = "RGB + depth" if cam.has_depth else "RGB"
            calib = (
                "calibrated pinhole (`intrinsic_K`, `T_world_from_optical`)"
                if cam.has_calibration
                else "uncalibrated"
            )
            cam_lines.append(f"- `{cam.name}` (role: `{cam.role}`): {channels}, {calib}.")
        lines.append("\n".join(cam_lines))
        if any(cam.has_calibration for cam in env.cameras):
            lines.append(
                "Camera calibration matrices (`intrinsic_K`, `T_world_from_optical`) belong to the exact "
                "captured snapshot; never infer metric 3D coordinates from RGB alone."
            )
    else:
        lines.append("Use returned observations and images according to the declared tool schemas.")
    for note in sensor_notes:
        if note.strip():
            lines.append(note.strip())
    return "\n\n".join(lines)


def _active_tool_notes(context: PromptContext, extra_notes: list[str]) -> str:
    """Concise rules strictly scoped to tools actually enabled in this session."""
    from evoab.tools.selection import TOOL_GROUPS

    prompts = get_prompts_dir()
    tool_set = set(context.tool_names)
    notes: list[str] = []

    if tool_set & {"list_skills", "read_skill"}:
        namespace = context.integration_name
        if context.episode is not None:
            namespace = context.episode.description.metadata.get("skill_namespace", namespace)
        notes.append(
            f"Skills: use `list_skills` and `read_skill` to consult shared `general/` and `{namespace}/` "
            "manipulation guides when helpful. Skills are guidance, not live scene state."
        )
    if context.skill_writing:
        namespace = context.integration_name
        if context.episode is not None:
            namespace = context.episode.description.metadata.get("skill_namespace", namespace)
        path = prompts / "guides" / "meta_skill.md"
        notes.append(_render(path, {"skill_namespace": namespace}).strip())

    if context.tool_return_mode == "background" and (tool_set & set(TOOL_GROUPS["@jobs"])):
        sched = (
            "Physical calls and `capture_scene` share an exclusive FIFO episode queue; independent perception "
            "over immutable snapshots can overlap."
            if context.resource_scheduling == "per-resource"
            else "All tools share one exclusive FIFO queue and run one at a time in admission order."
        )
        notes.append(
            f"Async execution & batching: {sched} Batch already-determined read/perception calls together. "
            "Background calls return a `job_id` acceptance receipt (not completion); call `wait_for_tool` in a "
            "later turn after receiving the `job_id`, and cancel queued dependents if a prerequisite fails."
        )

    for name in context.tool_prompt_resources:
        path = prompts / "runtime" / name
        if path.is_file():
            notes.append(path.read_text(encoding="utf-8").strip())
        integration_path = _resolve_integration_resource(context.integration_name, name)
        if integration_path is not None:
            notes.append(integration_path.read_text(encoding="utf-8").strip())

    for note in extra_notes:
        if note.strip():
            notes.append(note.strip())

    return "\n\n".join(notes)


def assemble_prompt(
    base: Prompt,
    context: PromptContext,
    contributions: tuple[PromptContribution, ...] = (),
) -> Prompt:
    """Assemble the three-layer static prompt and persist ``effective_prompt.md`` + ``prompt_sections.json``."""
    if context.tool_return_mode not in {"immediate", "background"}:
        raise ValueError(f"Invalid tool return mode: {context.tool_return_mode}")
    if context.resource_scheduling not in {"per-resource", "global-serial"}:
        raise ValueError(f"Invalid resource scheduling: {context.resource_scheduling}")

    motion_notes: list[str] = []
    sensor_notes: list[str] = []
    extra_notes: list[str] = []
    extra_user: list[str] = []
    sources: list[str] = list(base.sources)

    for contribution in contributions:
        if contribution.source:
            sources.append(contribution.source)
        if contribution.user:
            extra_user.append(contribution.user)
        if not contribution.system:
            continue
        src = contribution.source or ""
        if src == "tools/gripper" or src.startswith("tools/gripper/"):
            motion_notes.append(contribution.system)
        elif src == "tools/scene" or src.startswith("tools/scene/"):
            sensor_notes.append(contribution.system)
        else:
            extra_notes.append(contribution.system)

    sections = [
        PromptSection("benchmark", "Benchmark 提示词", _benchmark_section(context, base.system)),
        PromptSection("embodiment", "本体提示词", _embodiment_section(context, motion_notes)),
        PromptSection("sensors", "传感器提示词", _sensors_section(context, sensor_notes)),
    ]
    active_tools_text = _active_tool_notes(context, extra_notes)
    if active_tools_text:
        sections.append(PromptSection("tools", "已启用工具说明", active_tools_text))

    heading_titles = {
        "benchmark": "## 1. Benchmark",
        "embodiment": "## 2. Embodiment",
        "sensors": "## 3. Sensors",
        "tools": "## 4. Active Tools",
    }
    system_text = "\n\n".join(f"{heading_titles[s.id]}\n\n{s.text}" for s in sections)
    user_text = base.user
    for addition in extra_user:
        user_text = _append_text(user_text, addition)

    prompt = Prompt(
        user=user_text,
        system=system_text,
        sources=tuple(sources),
        images=base.images,
        sections=tuple(sections),
        observation_text=base.observation_text,
    )

    if context.session_dir is not None:
        assembled_at = time.time()
        flattened = prompt.flatten()
        (context.session_dir / "effective_prompt.md").write_text(flattened, encoding="utf-8")
        section_meta = {
            "assembled_at": assembled_at,
            "user_instruction": prompt.user,
            "system_chars": len(system_text),
            "total_chars": len(flattened),
            "sections": [
                {
                    "id": s.id,
                    "title": s.title,
                    "chars": len(s.text),
                    "text": s.text,
                }
                for s in sections
            ],
        }
        (context.session_dir / "prompt_sections.json").write_text(
            json.dumps(section_meta, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return prompt


def _resolve_integration_resource(integration: str, filename: str) -> Path | None:
    root = get_prompts_dir().resolve()
    path = (root / integration / filename).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Integration prompt path must remain inside bundled resources")
    return path if path.is_file() else None


def get_prompts_dir() -> Path:
    """Resolve bundled prompt resources independently of the working directory."""
    return Path(__file__).resolve().parents[2] / "resources" / "prompts"


def render_prompt_files(
    prompt_dir: str | Path,
    *,
    variables: Mapping[str, object],
) -> Prompt:
    """Render system.md and user.md while preserving message roles."""
    prompt_path = Path(prompt_dir)
    return Prompt(
        system=_render(prompt_path / "system.md", variables),
        user=_render(prompt_path / "user.md", variables),
        sources=(str(prompt_path / "system.md"), str(prompt_path / "user.md")),
    )


def _render(path: Path, variables: Mapping[str, object]) -> str:
    text = path.read_text(encoding="utf-8")

    def replace_match(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in variables:
            raise KeyError(f"missing prompt variable {name!r} for {path}")
        return str(variables[name])

    return _PLACEHOLDER.sub(replace_match, text)


def _append_text(current: str | None, addition: str) -> str:
    """Join prompt sections using stable blank-line rules."""
    if not current:
        return addition
    return f"{current.rstrip()}\n\n{addition.lstrip()}"


_PROMPT_REGISTRY: dict[str, PromptBuilder] = {}


def register_prompt_builder(integration: str) -> Callable[[PromptBuilder], PromptBuilder]:
    """Register the environment builder for one integration."""

    def wrapper(builder: PromptBuilder) -> PromptBuilder:
        _PROMPT_REGISTRY[integration] = builder
        return builder

    return wrapper


def get_prompt_builder(integration: str) -> PromptBuilder:
    """Resolve an environment builder, falling back to the generic base prompt."""
    return _PROMPT_REGISTRY.get(integration, _PROMPT_REGISTRY["*"])


@register_prompt_builder("*")
def _default_prompt(context: PromptContext) -> Prompt:
    return Prompt(
        system=(
            f"You are an embodied agent interacting with the `{context.integration_name}` environment "
            "strictly through the declared tools. Follow each tool's parameter schema and never inspect "
            "simulator internals, service processes, or hidden state."
        ),
        user=context.task,
    )
