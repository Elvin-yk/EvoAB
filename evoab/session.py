"""Runtime assembly and single-episode SDK, CLI and Studio lifecycles."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, BinaryIO
from uuid import uuid4

from evoab.agent.context.prompt import (
    PromptContext,
    PromptContribution,
    assemble_prompt,
    get_prompt_builder,
    without_evaluation_facts,
)
from evoab.agent.contracts import AgentInterrupted
from evoab.agent.loop import NativeAgent
from evoab.config import SessionConfig, runtime_env
from evoab.envs import load_integration
from evoab.envs.base import EpisodeOutcome, IntegrationContext, IntegrationSession
from evoab.envs.observation import load_observation_profile
from evoab.records.artifacts.records import RunResult
from evoab.records.artifacts.run import build_run_result, normalize_run_result
from evoab.records.artifacts.store import ArtifactStore
from evoab.records.artifacts.trajectory import (
    TRAJECTORY,
    compact_summary,
    read_run_records,
    write_start_failure,
)
from evoab.records.artifacts.usage import LLM_CALLS_FILE, collect_run_timing, flush_run_calls
from evoab.records.events import AgentRunFinished, ErrorEvent, Event, EventBus, SessionClosed, SessionOpened
from evoab.records.events.core import RunSummary
from evoab.records.events.subscribers import ConsoleSubscriber, EventJsonlSubscriber, EventSubscriptions
from evoab.records.telemetry import TelemetrySession, create_telemetry
from evoab.records.telemetry.logging import get_logger
from evoab.runtime import ToolExecutor, connect_execution_events, create_executor
from evoab.runtime.views import ToolView
from evoab.tools.client import ToolClient
from evoab.tools.code.provider import NAMES as CODE_TOOL_NAMES
from evoab.tools.toolkit import Toolkit


@dataclass
class SessionAssembly:
    """Shared assembly with environment resources owned by the session."""

    toolkit: Toolkit
    executor: ToolExecutor
    build_prompt: Callable[..., Any]
    integration_session: IntegrationSession
    session_dir: Path
    artifacts: ArtifactStore
    observation_profile: Any | None
    telemetry: TelemetrySession
    allow_automatic_retry: bool = True
    # What the entry role sees of the shared executor.
    entry_executor: ToolExecutor | None = None
    role_tools: dict[str, frozenset[str]] = field(default_factory=dict)
    delegation: "RoleDispatch | None" = None
    obs_proxy: Any | None = None
    experience_lock: BinaryIO | None = None
    code_tools: Any | None = None
    role_code_tools: dict[str, frozenset[str]] = field(default_factory=dict)
    cancellable_providers: tuple[Any, ...] = ()
    initial_robot_state: dict[str, Any] | None = None


def _snapshot_robot_state(episode, *, source: str) -> dict[str, Any] | None:
    """Capture an embodiment-adaptive robot_state pose snapshot directly from episode.state."""
    raw_state = getattr(episode, "state", None)
    if raw_state is None:
        return None
    if hasattr(raw_state, "model_dump"):
        raw_state = raw_state.model_dump(mode="json")
    if not isinstance(raw_state, dict) or not isinstance(raw_state.get("arms"), dict) or not raw_state["arms"]:
        return None
    from evoab.agent.context.tool_turn import arm_control_frames, format_robot_state_snapshot
    from evoab.tools.presentation import state_for_model

    environment = getattr(getattr(episode, "description", None), "environment", None)
    return format_robot_state_snapshot(
        state_for_model(raw_state),
        arm_control_frames=arm_control_frames(environment),
        source=source,
    )


class RoleDispatch:
    """Late binding between delegate tools (assembled first) and the session that runs roles."""

    def __init__(self):
        self._run = None

    def bind(self, run: Callable[[str, str], dict]) -> None:
        self._run = run

    def __call__(self, role: str, instruction: str) -> dict:
        if self._run is None:
            return {"role": role, "error": "Delegation is only available while an agent runs"}
        return self._run(role, instruction)


def _union_modules(compiled) -> tuple:
    """Instantiate each module once for all roles: the union of their tool subsets."""
    from evoab.envs.composition import ModuleSelection, SelectedModule

    merged: dict[str, SelectedModule] = {}
    order = [compiled.entry, *(role for name, role in compiled.roles.items() if name != compiled.recipe.loop.entry)]
    for role in order:
        for item in role.modules:
            current = merged.get(item.name)
            if current is None:
                merged[item.name] = item
                continue
            a, b = current.selection, item.selection
            if a.options != b.options or a.style != b.style:
                raise ValueError(
                    f"roles select capability {item.name!r} with different options or styles; "
                    "one episode instantiates each capability once"
                )
            tools = None if a.tools is None or b.tools is None else tuple(dict.fromkeys(a.tools + b.tools))
            merged[item.name] = SelectedModule(item.module, ModuleSelection(tools, a.options, a.style))
    return tuple(merged.values())


def _augment_code_backend_modules(selected: tuple, integration_spec, *, multi_role: bool = False) -> tuple[tuple, frozenset[str]]:
    """For a single-role pure-code recipe (no direct robot capabilities), instantiate robot APIs privately."""
    names = {item.name for item in selected}
    if multi_role or "code" not in names:
        return selected, frozenset()
    robot_names = names - {"code", "episode"}
    if robot_names:
        return selected, frozenset()
    from evoab.envs.composition import module_catalog

    catalog = module_catalog(integration_spec)
    extra = []
    added_names: list[str] = []
    for cap_id in ("scene", "gripper", "episode"):
        if cap_id not in names and cap_id in catalog:
            extra.append(catalog[cap_id].select())
            added_names.append(cap_id)
    return (*selected, *extra), frozenset(added_names)


def _capture_observation(
    episode,
    *,
    capture_fresh: bool,
    persist_path: Path | None = None,
) -> tuple[tuple, str | None]:
    """Capture a Step-0 or role-start observation with images and state from one consistent version."""
    description = getattr(episode, "description", None)
    if description is None:
        return (), None
    from evoab.tools.clean import result_view
    from evoab.tools.scene.perception import snapshot_images, snapshot_metadata

    has_cameras = bool(getattr(getattr(description, "environment", None), "cameras", ()))
    if capture_fresh and has_cameras:
        snapshot = episode.observation()
    else:
        snapshot = episode.latest_snapshot
    captured_at = time.time()
    cameras_present = bool(has_cameras and isinstance(snapshot, dict) and snapshot.get("cameras"))
    images = tuple(snapshot_images(episode.env, snapshot, mirror=episode.artifact_mirror)) if cameras_present else ()
    snap_meta = (
        snapshot_metadata(snapshot, [image.name for image in images], mirror=episode.artifact_mirror)
        if cameras_present
        else {}
    )
    # Keep state metadata aligned with the snapshot's own state_version so concurrent
    # per-resource updates cannot tear images/calibration from the attached robot state.
    snapshot_state = snapshot.get("state") if isinstance(snapshot, dict) else None
    if isinstance(snapshot_state, dict) and snapshot_state:
        raw_state = snapshot_state
    else:
        raw_state = episode.state.model_dump(mode="json")
    metadata = {
        "state": without_evaluation_facts(raw_state),
        **snap_meta,
        "captured_at": captured_at,
        "image_cameras": [image.name for image in images],
    }
    if persist_path is not None:
        persist_path.parent.mkdir(parents=True, exist_ok=True)
        persist_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    if not capture_fresh:
        return (), None
    model_metadata = result_view(metadata, initial=True)
    obs_text = (
        "Initial Step 0 observation (images in observation.image_cameras order):\n"
        + json.dumps(model_metadata, allow_nan=False, separators=(",", ":"))
    )
    return images, obs_text


def assemble_session(args) -> SessionAssembly:
    """Assemble environment, tools, static 3-layer prompt, and then Step 0 initial observation."""
    from evoab.agent.memory import experience

    session = None
    executor = None
    observation_profile = None
    obs_proxy = None
    experience_lock = None
    code_tools_provider = None
    output_dir = args.output_dir
    session_id = f"{args.integration}_{args.agent_backend or 'agent'}_{int(time.time())}_{uuid4().hex[:8]}"
    session_dir = Path(getattr(args, "_session_dir", None) or Path(output_dir) / session_id).resolve()
    session_dir.mkdir(parents=True, exist_ok=True)
    if receipt := os.environ.get("_EVOAB_SEQUENCE_RECEIPT"):
        Path(receipt).write_text(str(session_dir), encoding="utf-8")
    (session_dir / "scratch").mkdir(exist_ok=True)
    telemetry = create_telemetry(session_dir, getattr(args, "telemetry", "off"), component="harness")

    artifacts = ArtifactStore(session_dir)
    try:
        compiled = args.compiled_recipe
        if getattr(args, "experience_dir", None) and args.recipe.loop.episodes.carry:
            experience_lock = experience.reserve(Path(args.experience_dir))
        experience.prepare(args, session_dir)
        (session_dir / "recipe.json").write_text(
            json.dumps(
                {
                    "id": args.recipe_id,
                    "source": getattr(args, "recipe_source", None),
                    "overrides": getattr(args, "recipe_overrides", {}),
                    "recipe": compiled.recipe.model_dump(mode="json"),
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        multi_role = len(compiled.roles) > 1
        selected = _union_modules(compiled) if multi_role else compiled.entry.modules
        integration_mod = load_integration(args.integration)
        integration_spec = integration_mod.get_integration_spec()
        selected_for_session, augmented_code_modules = _augment_code_backend_modules(
            selected, integration_spec, multi_role=multi_role
        )

        if getattr(args, "obs_pipeline", None) and not getattr(args, "_obs_proxied", False):
            from evoab.envs.observation.toolpackage import ObservationProxyServer, load_pipeline_config

            obs_proxy = ObservationProxyServer(
                upstream_url=args.env_url,
                config=load_pipeline_config(args.obs_pipeline),
                archive_dir=session_dir / "obs_toolpackage",
                accounting_dir=session_dir,
                default_sam3_url=getattr(args, "sam3_url", None),
            )
            obs_proxy.start()
            args._upstream_env_url = args.env_url
            args.env_url = obs_proxy.url
            args._obs_proxied = True

        # Stage 1: connect environment service & verify static capabilities (/info)
        session = integration_spec.create_session(
            IntegrationContext(
                args=args,
                session_dir=session_dir,
                artifacts=artifacts,
                tracer=telemetry.tracer,
                tool_modules=selected_for_session,
            )
        )
        session.start()
        from evoab.recipe.compiler import check_inputs

        check_inputs(args.recipe.inputs, getattr(session.episode, "description", None))

        telemetry.annotate(
            integration=args.integration,
            agent_backend=args.agent_backend,
            model=args.model,
            recipe=args.recipe_id,
            tool_return_mode=args.tool_return_mode,
            resource_scheduling=args.resource_scheduling,
            tool_modules=args.tool_modules,
        )

        # Stage 2: assemble tools, executor & bind code bridge
        assembly = session.tool_assembly
        tools = assembly.tools
        policies = assembly.policies
        module_tools = {
            item.name: {tool.name for tool in provider.get_tools()}
            for item, provider in zip(assembly.selected, assembly.providers)
        }
        dispatch = None
        targets = {}
        for role in compiled.roles.values():
            for name in role.delegates:
                target = compiled.roles[name]
                from evoab.agent.team.delegation.provider import DelegateTarget

                targets[name] = DelegateTarget(name, target.role.description, target.selected_tools)
        if targets:
            from evoab.agent.team.delegation.provider import DelegationTools, tool_policies as delegation_policies

            dispatch = RoleDispatch()
            tools.extend(DelegationTools(targets, dispatch).get_tools())
            policies.update(delegation_policies(targets))

        profile_name = getattr(args, "observation_profile", "none")
        if profile_name != "none":
            if args.resource_scheduling != "per-resource":
                raise ValueError("observation profiles currently require resource_scheduling per-resource")
            profile_mod = load_observation_profile(profile_name)
            observation_profile = profile_mod.create_observation_profile(session.episode, session_dir)
            tools.extend(observation_profile.tools)

        def visible(role) -> frozenset[str]:
            from evoab.agent.team.delegation.provider import tool_name

            names: set[str] = set()
            for item in role.modules:
                provided = module_tools.get(item.name, set())
                names |= provided if item.selection.tools is None else provided & set(item.selection.tools)
            names |= {tool_name(target) for target in role.delegates}
            return frozenset(names)

        role_tools = {name: visible(role) for name, role in compiled.roles.items()}
        entry_name = compiled.recipe.loop.entry
        extra_entry = (
            {tool.name for tool in tools}
            - set().union(*module_tools.values(), set())
            - {f"delegate_{name}" for name in targets}
        )
        role_tools[entry_name] = role_tools[entry_name] | frozenset(extra_entry)

        toolkit = Toolkit()
        toolkit.register_tools(sorted(tools, key=lambda tool: tool.name))
        listeners = ()
        if observation_profile is not None:
            policies.update(observation_profile.policies)
            listeners = observation_profile.listeners
        execution_mode = getattr(args, "execution_mode", None) or integration_spec.execution_mode
        telemetry.annotate(execution_mode=execution_mode)
        executor = create_executor(
            execution_mode,
            toolkit,
            policies,
            listeners=listeners,
            tracer=telemetry.tracer,
            tool_return_mode=args.tool_return_mode,
            resource_scheduling=args.resource_scheduling,
        )

        # Bind CodeTools per authorized role so a role's Python code can only invoke
        # robot tools granted to that role (never tools belonging solely to another role).
        delegate_tool_names = {f"delegate_{name}" for name in targets}
        excluded_from_code = set(CODE_TOOL_NAMES) | delegate_tool_names
        augmented_code_tools = (
            set().union(*(module_tools.get(mod, set()) for mod in augmented_code_modules))
            if augmented_code_modules
            else set()
        )
        cancellable_providers = []
        role_code_tools: dict[str, frozenset[str]] = {}
        for provider in assembly.providers:
            if callable(getattr(provider, "set_cancel_event", None)):
                cancellable_providers.append(provider)
            if provider.provider_id == "code":
                code_tools_provider = provider
                role_code_views: dict[str, ToolExecutor] = {}
                for role_name, granted in role_tools.items():
                    if "run_code" not in granted:
                        continue
                    allowed_for_role = set(granted) - excluded_from_code
                    if not multi_role and role_name == entry_name and augmented_code_tools:
                        allowed_for_role |= augmented_code_tools - excluded_from_code
                    role_code_tools[role_name] = frozenset(allowed_for_role)
                    role_code_views[role_name] = ToolView(
                        executor,
                        frozenset(allowed_for_role),
                        role=role_name,
                    )
                if role_code_views:
                    provider.bind_role_executors(role_code_views, default_role=entry_name)
            elif hasattr(provider, "bind_executor"):
                provider.bind_executor(executor)

        all_registered = set(toolkit.get_tool_names())
        needs_view = multi_role or role_tools[entry_name] != all_registered
        if needs_view:
            entry_executor = ToolView(
                executor,
                role_tools[entry_name],
                role=entry_name,
            )
        else:
            entry_executor = executor

        schemas = entry_executor.get_tool_schemas()
        visible_schema_names = tuple(spec["name"] for spec in schemas)
        (session_dir / "tools.json").write_text(json.dumps(schemas, indent=2, allow_nan=False) + "\n")

        toolkit.set_solved_fn(session.task_succeeded)
        description = getattr(session.episode, "description", None)
        prompt_integration = getattr(description, "integration", args.integration)
        prompt_builder = get_prompt_builder(prompt_integration)
        prompt_context = PromptContext(
            integration_name=prompt_integration,
            task="",
            action_model_name=session.action_model_name,
            episode=session.episode,
            session_dir=session_dir,
            observation_profile=profile_name,
            style=args.tool_style,
            initial_observation=args.initial_observation,
            tool_return_mode=args.tool_return_mode,
            resource_scheduling=args.resource_scheduling,
            tool_names=visible_schema_names,
            tool_prompt_resources=tuple(
                path for item in compiled.entry.modules for path in item.module.runtime_prompts
            ),
        )
        obs_contributions = tuple(getattr(observation_profile, "prompt_contributions", ()))

        def _assemble_static_prompt(task: str, role: str | None = None):
            compiled_role = compiled.roles[role or entry_name]
            is_entry = compiled_role.name == entry_name
            if is_entry:
                context = replace(prompt_context, task=task)
            else:
                role_tool_names = tuple(sorted(role_tools[compiled_role.name]))
                context = replace(
                    prompt_context,
                    task=task,
                    style=compiled_role.role.style,
                    initial_observation=compiled_role.role.initial_observation,
                    session_dir=None,
                    observation_profile="none",
                    tool_names=role_tool_names,
                    tool_prompt_resources=tuple(
                        path for item in compiled_role.modules for path in item.module.runtime_prompts
                    ),
                )
            base_prompt = prompt_builder(context)
            role_contributions: list[PromptContribution] = list(
                assembly.contributions_for(compiled_role.tool_modules, role=compiled_role.name)
            )
            if compiled_role.prompt_text:
                role_contributions.append(
                    PromptContribution(
                        system=compiled_role.prompt_text,
                        source=f"recipe:{args.recipe_id}:{compiled_role.name}",
                    )
                )
            if is_entry and getattr(args, "programs_dir", None):
                role_contributions.append(
                    PromptContribution(
                        system=experience.PROGRAMS_NOTE.format(path=args.programs_dir),
                        source="experience:programs",
                    )
                )
            if is_entry and obs_contributions:
                role_contributions.extend(obs_contributions)
            prompt = assemble_prompt(base_prompt, context, tuple(role_contributions))
            if not is_entry:
                directory = session_dir / "prompts"
                directory.mkdir(exist_ok=True)
                (directory / f"{compiled_role.name}.md").write_text(prompt.flatten(), encoding="utf-8")
            return prompt

        # Stage 2 (cont.): Assemble static 3-layer prompt & persist BEFORE Step 0 observation capture!
        entry_instruction = getattr(args, "instruction", None) or session.episode.instruction
        preassembled_entry_prompt = _assemble_static_prompt(entry_instruction)

        # Stage 3: Capture Step 0 initial observation AFTER prompt & tools are assembled.
        # Check whether the entry role can self-observe either directly or via its actual code view.
        entry_obs_tools = set(visible_schema_names) | set(role_code_tools.get(entry_name, ()))
        can_self_observe = bool(entry_obs_tools & {"capture_scene", "view_env_state"})
        attach_initial_observation = bool(args.initial_observation) or not can_self_observe
        initial_images, initial_obs_text = _capture_observation(
            session.episode,
            capture_fresh=attach_initial_observation,
            persist_path=session_dir / "initial_observation.json",
        )

        def build_prompt(task: str, role: str | None = None, *, images=None, observation_text: str | None = None):
            compiled_role = compiled.roles[role or entry_name]
            is_entry = compiled_role.name == entry_name
            if is_entry and task == entry_instruction:
                prompt = preassembled_entry_prompt
            else:
                prompt = _assemble_static_prompt(task, role)
            if images is not None or observation_text is not None:
                prompt = replace(
                    prompt,
                    images=tuple(images) if images is not None else prompt.images,
                    observation_text=observation_text if observation_text is not None else prompt.observation_text,
                )
            elif is_entry and attach_initial_observation and (initial_images or initial_obs_text):
                prompt = replace(prompt, images=initial_images, observation_text=initial_obs_text)
            return prompt

        return SessionAssembly(
            toolkit=toolkit,
            executor=executor,
            build_prompt=build_prompt,
            integration_session=session,
            session_dir=session_dir,
            artifacts=artifacts,
            observation_profile=observation_profile,
            telemetry=telemetry,
            allow_automatic_retry=integration_spec.allow_automatic_retry,
            entry_executor=entry_executor,
            role_tools=role_tools,
            delegation=dispatch,
            obs_proxy=obs_proxy,
            experience_lock=experience_lock,
            code_tools=code_tools_provider,
            role_code_tools=role_code_tools,
            cancellable_providers=tuple(cancellable_providers),
            initial_robot_state=_snapshot_robot_state(session.episode, source="initial"),
        )
    except BaseException as exc:
        for resource in (
            experience_lock,
            code_tools_provider,
            executor,
            observation_profile,
            session,
            obs_proxy,
            telemetry,
        ):
            close_resource(resource)
        artifact_storage = finish_artifacts(artifacts)
        try:
            record = build_run_result(
                args,
                agent_result=None,
                error_msg=str(exc),
                elapsed_s=0.0,
                outcome=EpisodeOutcome(success=None, accepted=False, failure_category="session_start_failed"),
                artifact_storage=artifact_storage,
            )
            write_start_failure(session_dir, normalize_run_result(session_dir, record))
        except Exception as write_error:
            logger.warning("Failed to record startup failure: %s", write_error)
        raise


def close_resource(resource) -> None:
    if resource is None or not callable(getattr(resource, "close", None)):
        return
    try:
        resource.close()
    except Exception as exc:  # noqa: BLE001 - one close failure must not block remaining cleanup.
        logger.warning("Failed to close run resource: %s", exc)


def finish_artifacts(artifacts: ArtifactStore) -> dict:
    """Finish the sole image writer without changing the official task outcome."""
    error = None
    try:
        artifacts.close()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        logger.warning("Could not finish artifact storage: %s", error)
    status = artifacts.status()
    if error:
        status["close_error"] = error
    if status["failed"] or status["pending"]:
        logger.warning("Incomplete artifact storage: %s", status)
    return status


logger = get_logger("session")


class Session:
    """Synchronous ownership of one episode, its tools, optional agent and records."""

    def __init__(self, config: SessionConfig):
        self._initialize(config.resolve())

    def _initialize(self, args, *, console=False):
        self._args = args
        self._console = console
        self._assembly = None
        self._agent = None
        self._agent_result = None
        self._agent_started = False
        self._closed = False
        self._started = time.time()
        self._ready_at: float | None = None
        self._agent_started_at: float | None = None
        self._deadline = None
        self._tools = None
        self._role_agents: set = set()
        self._role_runs = 0
        self._role_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self.result: RunResult | None = None
        self.events = EventBus()
        self._subscriptions = EventSubscriptions(self.events)

    @classmethod
    def _from_resolved(cls, args, *, console=False):
        session = cls.__new__(cls)
        session._initialize(args, console=console)
        return session

    @property
    def session_dir(self) -> Path:
        if self._assembly is None:
            raise RuntimeError("Session has not started")
        return self._assembly.session_dir

    @property
    def tools(self) -> ToolClient:
        self._require_active()
        return self._tools

    def _require_active(self):
        if self._closed or self._assembly is None:
            raise RuntimeError("Session is not open")
        if self._deadline is not None and time.monotonic() >= self._deadline:
            raise TimeoutError("Session episode budget exhausted")

    def start(self) -> Session:
        if self._closed:
            raise RuntimeError("Session is closed; create a new Session for a new episode")
        if self._assembly is not None:
            self._require_active()
            return self
        args = self._args
        self._started = time.time()
        timeout_s = args.episode_timeout_s or None
        if deadline := getattr(args, "_episode_deadline", None):
            timeout_s = max(0.001, deadline - time.time())
        if timeout_s:
            self._deadline = time.monotonic() + timeout_s
        try:
            entry_role = getattr(getattr(getattr(args, "compiled_recipe", None), "recipe", None), "loop", None)
            entry_role_name = getattr(entry_role, "entry", "main") or "main"
            if args.agent_backend is not None:
                entry_agent = NativeAgent(
                    model=args.model,
                    timeout_s=timeout_s,
                    role=entry_role_name,
                    **NativeAgent.config_options(args),
                )
                with self._role_lock:
                    self._agent = entry_agent
                    already_cancelled = self._cancel_event.is_set()
                if already_cancelled:
                    entry_agent.cancel("interrupted")
            self._assembly = assemble_session(args)
            assembly = self._assembly
            if self._console:
                self._subscriptions.add(ConsoleSubscriber())
            self._subscriptions.add(EventJsonlSubscriber(assembly.session_dir, artifacts=assembly.artifacts))
            assembly.toolkit.set_event_bus(self.events)
            if assembly.code_tools is not None:
                assembly.code_tools.set_event_bus(self.events)
                if self._cancel_event.is_set():
                    assembly.code_tools.cancel("interrupted")
            for provider in assembly.cancellable_providers:
                provider.set_cancel_event(self._cancel_event)
            connect_execution_events(assembly.executor, self.events)
            self._tools = ToolClient(assembly.executor, self._require_active)
            if args.instruction is None:
                args.instruction = assembly.integration_session.episode.instruction
            self.events.emit(SessionOpened(integration=args.integration, instruction=args.instruction))
            bind_events = getattr(assembly.integration_session.episode, "bind_events", None)
            if bind_events is not None:
                bind_events(self.events.emit)
            self._ready_at = time.time()
            return self
        except BaseException as error:
            if self._assembly is not None:
                self.finish(error=f"Session startup failed: {error}")
            else:
                self._closed = True
                close_resource(self._agent)
                close_resource(self._subscriptions)
            raise

    def run_agent(self) -> RunResult:
        if self._args.agent_backend is None:
            raise ValueError("run_agent requires SessionConfig.agent")
        if self._agent_started:
            raise RuntimeError("This session has already run an agent")
        try:
            self.start()
            self._require_active()
        except BaseException as error:
            self.finish(error=f"Agent startup failed: {error}")
            raise
        self._agent_started = True
        self._agent_started_at = time.time()
        args, assembly = self._args, self._assembly
        error_msg = None
        episode = assembly.integration_session.episode
        should_stop = lambda: bool(episode.finished or episode.state.ended)
        try:
            logger.info("Task: %s", args.instruction)
            if assembly.delegation is not None:
                assembly.delegation.bind(self._run_role)
            with assembly.telemetry.tracer.span(
                "agent.run",
                agent_backend=args.agent_backend,
                model=args.model,
                recipe=args.recipe_id,
            ):
                environment = None if episode is None else episode.description.environment
                current_robot_state = _snapshot_robot_state(episode, source="initial") or assembly.initial_robot_state
                self._agent_result = _run_agent(
                    self._agent,
                    prompt=assembly.build_prompt(args.instruction),
                    task=args.instruction,
                    toolkit=assembly.toolkit,
                    executor=assembly.entry_executor,
                    max_turns=args.max_turns,
                    event_bus=self.events,
                    session_dir=assembly.session_dir,
                    should_stop=should_stop,
                    deadline=self._deadline,
                    on_abort=self._abort_active_work,
                    environment=environment,
                    initial_robot_state=assembly.initial_robot_state,
                    current_robot_state=current_robot_state,
                )
            if self._agent_result is not None and not self._agent_result.message:
                if isinstance(episode.finish_request, dict) and episode.finish_request.get("summary"):
                    self._agent_result.message = str(episode.finish_request["summary"])
                elif self._agent_result.stop_reason == "episode_ended" and episode.state.ended:
                    self._agent_result.message = "Episode ended."
            _log_agent_result(self._agent_result)
        except KeyboardInterrupt as error:
            self.cancel()
            error_msg = "Interrupted by user (Ctrl-C)"
            if isinstance(error, AgentInterrupted):
                self._agent_result = error.result
            else:
                self.events.emit(AgentRunFinished(success=False, message=error_msg))
            raise
        except Exception as error:
            error_msg = f"Agent crashed: {type(error).__name__}: {error}"
            logger.exception(error_msg)
            self.events.emit(ErrorEvent(message=error_msg))
            self.events.emit(AgentRunFinished(success=False, message=error_msg))
        finally:
            self.finish(error=error_msg)
        return self.result

    def _run_role(self, role: str, instruction: str) -> dict:
        """Run another recipe role against this episode; called by its delegate tool."""
        from evoab.agent.team.roles import role_namespace

        args, assembly = self._args, self._assembly
        compiled = args.compiled_recipe.roles[role]
        role_args = role_namespace(args, compiled)
        with self._role_lock:
            self._role_runs += 1
            run_dir = assembly.session_dir / "roles" / f"{self._role_runs:03d}_{role}"
        (run_dir / "scratch").mkdir(parents=True, exist_ok=True)
        timeout_s = None if self._deadline is None else max(0.001, self._deadline - time.monotonic())
        started = time.time()
        agent_name = role_args.agent_backend
        agent = NativeAgent(
            model=role_args.model,
            timeout_s=timeout_s,
            role=role,
            accounting_dir=assembly.session_dir,
            **NativeAgent.config_options(role_args),
        )
        episode = assembly.integration_session.episode
        role_visible = assembly.role_tools.get(role, frozenset())
        should_stop = lambda: bool(episode.finished or episode.state.ended)
        role_obs_tools = set(role_visible) | set(assembly.role_code_tools.get(role, ()))
        role_can_self_observe = bool(role_obs_tools & {"capture_scene", "view_env_state"})
        role_wants_initial_obs = bool(compiled.role.initial_observation) or (
            not role_can_self_observe and bool(role_visible & {"move", "move_chunk"})
        )
        role_images: tuple = ()
        role_obs_text: str | None = None
        if role_wants_initial_obs and getattr(episode, "description", None) is not None:
            role_images, role_obs_text = _capture_observation(
                episode,
                capture_fresh=True,
                persist_path=run_dir / "initial_observation.json",
            )
            if role_obs_text:
                role_obs_text = role_obs_text.replace(
                    "Initial Step 0 observation",
                    "Current observation at delegation start",
                    1,
                )
        with self._role_lock:
            self._role_agents.add(agent)
            already_cancelled = self._cancel_event.is_set()
        if already_cancelled:
            agent.cancel("interrupted")
        try:
            with assembly.telemetry.tracer.span(
                "role.run",
                role=role,
                agent_backend=agent_name,
                model=role_args.model,
            ):
                view = ToolView(
                    assembly.executor,
                    assembly.role_tools[role],
                    role=role,
                    role_run=run_dir.name,
                )
                role_episode = assembly.integration_session.episode
                role_environment = None if role_episode is None else role_episode.description.environment
                role_current_state = _snapshot_robot_state(role_episode, source="delegation_start") or assembly.initial_robot_state
                result = _run_agent(
                    agent,
                    prompt=assembly.build_prompt(
                        instruction,
                        role,
                        images=role_images if (role_images or role_obs_text) else None,
                        observation_text=role_obs_text,
                    ),
                    task=instruction,
                    toolkit=assembly.toolkit,
                    executor=view,
                    max_turns=compiled.role.max_turns,
                    event_bus=self.events,
                    session_dir=run_dir,
                    announce_finish=False,
                    should_stop=should_stop,
                    deadline=self._deadline,
                    on_abort=self._abort_active_work,
                    environment=role_environment,
                    initial_robot_state=assembly.initial_robot_state,
                    current_robot_state=role_current_state,
                )
        except Exception as error:  # noqa: BLE001 - a failed sub-run is a report, not a crashed episode.
            logger.exception("Role %s failed", role)
            return {
                "role": role,
                "error": f"{type(error).__name__}: {error}",
                "run_dir": str(run_dir),
                "elapsed_s": round(time.time() - started, 3),
            }
        finally:
            with self._role_lock:
                self._role_agents.discard(agent)
        if result is not None and not result.message:
            if isinstance(episode.finish_request, dict) and episode.finish_request.get("summary"):
                result.message = str(episode.finish_request["summary"])
            elif result.stop_reason == "episode_ended" and episode.state.ended:
                result.message = "Episode ended."
        finished_at = time.time()
        role_timing = None
        try:
            role_timing = collect_run_timing(
                run_dir,
                started_at=started,
                agent_started_at=started,
                finalize_started_at=finished_at,
                finished_at=finished_at,
                call_directory=assembly.session_dir,
                role_run=run_dir.name,
            )
        except Exception as error:  # noqa: BLE001 - accounting must not abort role completion.
            logger.warning("Could not collect role timing for %s: %s", role, error)
        report = {
            "role": role,
            "success": result.success,
            "message": result.message[:4000],
            "error": result.error,
            "stop_reason": result.stop_reason,
            "turns": result.turns_used,
            "tool_calls": result.tool_calls,
            "steps": result.steps_used,
            "elapsed_s": round(finished_at - started, 3),
            "run_dir": str(run_dir),
        }
        if role_timing is not None:
            report["timing"] = role_timing
        (run_dir / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
        return report

    def subscribe(self, callback: Callable[[Event], None]) -> None:
        if self._closed:
            raise RuntimeError("Session is closed")
        self._subscriptions.add(callback)

    def _abort_active_work(self, reason: str = "interrupted") -> None:
        """Revoke code bridge admission and stop in-flight motion/code work without replaying receipts."""
        self._cancel_event.set()
        if self._assembly is not None and self._assembly.code_tools is not None:
            self._assembly.code_tools.cancel(reason)

    def cancel(self) -> None:
        if self._closed:
            return
        self._abort_active_work("interrupted")
        with self._role_lock:
            agents = [self._agent, *self._role_agents]
        for agent in agents:
            if agent is not None:
                agent.cancel("interrupted")

    def finish(self, *, error: str | None = None) -> RunResult | None:
        if self._closed:
            return self.result
        self._closed = True
        if self._assembly is None:
            close_resource(self._subscriptions)
            return None
        assembly = self._assembly
        pending_job = None
        try:
            self.result, pending_job = _finalize_run(
                assembly,
                self._subscriptions,
                self._args,
                self._agent_result,
                error,
                self._started,
                ready_at=self._ready_at,
                agent_started_at=self._agent_started_at,
                cancelled=self._cancel_event.is_set(),
                bus=self.events,
            )
        finally:
            for resource in (
                assembly.experience_lock,
                assembly.code_tools,
                self._agent,
                assembly.integration_session,
                assembly.obs_proxy,
                assembly.telemetry,
            ):
                close_resource(resource)
        if pending_job is not None and self.result is not None:
            self.result = _run_post_seal_verification(
                self.result,
                pending_job,
                self._args,
                on_update=lambda updated: setattr(self, "result", updated),
            )
        return self.result

    def close(self) -> None:
        self.finish()

    def __enter__(self) -> Session:
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.finish(error=f"{exc_type.__name__}: {exc}" if exc_type else None)


def run_session(config: SessionConfig) -> RunResult:
    """Run one configured agent and return its official episode result."""
    if config.agent is None:
        raise ValueError("run requires SessionConfig.agent; use Session for direct tools")
    with Session(config) as session:
        return session.run_agent()


def run(args) -> None:
    """CLI-owned presentation wraps the SDK session without changing its configuration."""
    monitor = None
    state, error = "finished", None
    try:
        if getattr(args, "monitor", False) and not getattr(args, "_monitor_parent", False):
            from evoab.apps.web.runtime import LiveMonitor

            if not getattr(args, "_session_dir", None):
                args._session_dir = str(Path(args.output_dir) / f"{args.integration}_{int(time.time())}_{uuid4().hex[:8]}")
            monitor = LiveMonitor(args, args._session_dir).start()
            if args.env_url:
                monitor.attach(args.env_url)
        _run_cli(args)
    except BaseException as exc:
        state = "cancelled" if isinstance(exc, KeyboardInterrupt) else "error"
        error = str(exc)
        raise
    finally:
        if monitor is not None:
            monitor.close(state, error)


def _run_cli(args) -> None:
    if deadline := runtime_env("EPISODE_DEADLINE"):
        args._episode_deadline = float(deadline)
    logger.info(
        "Starting: integration=%s, agent=%s, return=%s, scheduling=%s, execution=%s",
        args.integration,
        args.agent_backend,
        args.tool_return_mode,
        args.resource_scheduling,
        getattr(args, "execution_mode", None) or "integration default",
    )
    logger.info(
        "Limits: max_turns=%s, timeout=%s, reasoning_effort=%s",
        args.max_turns,
        args.episode_timeout_s or "none",
        args.reasoning_effort,
    )
    session = Session._from_resolved(args, console=True)
    try:
        session.start()
    except Exception as error:
        logger.error("Integration session startup failed: %s", error)
        raise SystemExit(1) from error
    try:
        result = session.run_agent()
    except KeyboardInterrupt:
        result = session.result
    if result is not None and result.exit_code:
        raise SystemExit(result.exit_code)


def _log_agent_result(result):
    if result.success:
        logger.info("Completed (turns=%d): %s", result.turns_used, result.message[:200])
    else:
        logger.error("Failed (turns=%d): %s", result.turns_used, (result.error or result.message)[:200])


def _finalize_run(
    assembly,
    subscriptions,
    args,
    result,
    error_msg,
    started,
    *,
    ready_at: float | None = None,
    agent_started_at: float | None = None,
    cancelled: bool = False,
    bus,
) -> tuple[RunResult, Any]:
    """Drain physical work, seal the episode, then publish its result."""
    finalize_started_at = time.time()
    lifecycle_outcome: EpisodeOutcome | None = (
        EpisodeOutcome(
            success=None,
            accepted=False,
            retryable=True,
            failure_category="execution_uncertain",
        )
        if result is not None and result.cleanup_error
        else None
    )
    # Normal finalize drains accepted background jobs (including run_code) BEFORE
    # closing the code bridge/workers; cancellation already revoked the bridge early.
    try:
        assembly.executor.close()
    except Exception as exc:
        logger.error("Runtime did not finish physical actions: %s", exc)
        lifecycle_outcome = lifecycle_outcome or EpisodeOutcome(
            success=None,
            accepted=False,
            retryable=True,
            failure_category="execution_uncertain",
        )
    close_resource(assembly.code_tools)

    close_resource(assembly.observation_profile)

    storage_errors = None
    try:
        finalized = assembly.integration_session.finalize(agent_result=result, error=error_msg)
        storage_errors = finalized.metadata.get("storage_errors")
        outcome = lifecycle_outcome or finalized
    except Exception as e:  # noqa: BLE001 - persist results and reclaim resources even on failure.
        logger.warning("Integration session finalization failed: %s", e)
        outcome = lifecycle_outcome or EpisodeOutcome(
            success=None,
            accepted=False,
            failure_category="session_finalize_failed",
        )

    provider_error = getattr(result, "provider_error", None)
    if provider_error and lifecycle_outcome is None:
        outcome = EpisodeOutcome(
            success=None,
            accepted=False,
            retryable=True,
            failure_category="provider_transport",
            metadata=outcome.metadata,
        )
    cancelled_run = bool(
        cancelled
        or (error_msg and "Interrupted by user" in error_msg)
        or getattr(result, "stop_reason", None) == "cancelled"
        or outcome.failure_category == "cancelled"
    )
    if cancelled_run and outcome.failure_category not in (
        "cancelled",
        "execution_uncertain",
        "session_finalize_failed",
    ):
        outcome = replace(outcome, failure_category="cancelled")
    if not assembly.allow_automatic_retry and outcome.retryable:
        outcome = replace(outcome, retryable=False)
    task_success = outcome.success
    try:
        from evoab.agent.memory import experience

        experience.persist(args, assembly.session_dir, outcome.success)
    except Exception as error:  # noqa: BLE001 - experience is secondary to the official record.
        storage_errors = {**(storage_errors or {}), "experience": str(error)}

    storage_errors = {**(storage_errors or {}), **subscriptions.errors} or None
    try:
        flush_run_calls(assembly.session_dir)
    except OSError as error:
        storage_errors = {**(storage_errors or {}), LLM_CALLS_FILE: str(error)}
    artifact_storage = finish_artifacts(assembly.artifacts)
    finally_error = None
    finished_at = time.time()
    try:
        timing = collect_run_timing(
            assembly.session_dir,
            started_at=started,
            ready_at=ready_at,
            agent_started_at=agent_started_at,
            finalize_started_at=finalize_started_at,
            finished_at=finished_at,
        )
    except Exception as error:  # noqa: BLE001 - timing summary must never block sealing.
        logger.warning("Could not collect run timing: %s", error)
        storage_errors = {**(storage_errors or {}), "timing": f"{type(error).__name__}: {error}"}
        timing = None
    record = build_run_result(
        args,
        agent_result=result,
        error_msg=error_msg,
        elapsed_s=finished_at - started,
        outcome=outcome,
        storage_errors=storage_errors,
        artifact_storage=artifact_storage,
        timing=timing,
    )
    verifier_url = getattr(args, "verifier_url", None)
    verifier_model = getattr(args, "verifier_model", None)
    # Never block shutdown with a post-seal VLM verification call on a user-cancelled run.
    verify_requested = bool(verifier_url or verifier_model) and not cancelled_run
    job = None
    if verify_requested:
        from evoab.servers.verifier.contracts import VerificationJob

        candidate = VerificationJob.for_session(assembly.session_dir, uuid4())
        errors = record.get("storage_errors", {})
        unavailable = []
        episode = assembly.integration_session.episode
        if getattr(episode, "outcome", None) is None or "native_outcome" in errors:
            unavailable.append("native_outcome")
        trajectory_failed = any(EventJsonlSubscriber.__name__ in key.split("/") for key in errors)
        if trajectory_failed or "sample_index" in errors or not candidate.trajectory_path.is_file():
            unavailable.append(TRAJECTORY)
        if unavailable:
            record["verification"] = {
                "status": "incomplete",
                "missing_inputs": unavailable,
                "error": "Execution evidence could not be finalized",
            }
        else:
            job = candidate
            pending = {"request_id": str(job.request_id), "status": "pending"}
            if verifier_model:
                pending["preset"] = verifier_model
            record["verification"] = pending
    record = normalize_run_result(assembly.session_dir, record)
    try:
        bus.emit(RunSummary(summary=compact_summary(record)))
        bus.emit(
            SessionClosed(
                task_success=outcome.success,
                accepted=outcome.accepted,
                failure_category=outcome.failure_category,
            )
        )
    except Exception as error:
        finally_error = error
    finally:
        close_resource(subscriptions)
    if subscriptions.errors:
        record.setdefault("storage_errors", {}).update(subscriptions.errors)
    if any(EventJsonlSubscriber.__name__ in key.split("/") for key in subscriptions.errors):
        finally_error = finally_error or RuntimeError("Trajectory could not be sealed")
    if finally_error:
        logger.error("Failed to seal trajectory: %s", finally_error)
        record.setdefault("storage_errors", {})[TRAJECTORY] = str(finally_error)
    else:
        logger.info("Evaluation result: task_success=%s -> %s", task_success, assembly.session_dir / TRAJECTORY)

    exit_code = _result_exit_code(
        outcome=outcome,
        task_success=task_success,
        agent_result=result,
        error_msg=error_msg,
    )
    pending_job = job if (job is not None and not finally_error) else None
    if (finally_error or (verify_requested and job is None)) and not exit_code:
        exit_code = 1
    return RunResult(assembly.session_dir, record, exit_code), pending_job


def _run_post_seal_verification(
    run_result: RunResult,
    job,
    args,
    *,
    on_update: Callable[[RunResult], None] | None = None,
) -> RunResult:
    """Run external or in-process verification after episode/container resources are released."""
    session_dir = run_result.session_dir
    record = run_result.record
    exit_code = run_result.exit_code
    verifier_url = getattr(args, "verifier_url", None)
    verifier_model = getattr(args, "verifier_model", None)
    if verifier_url:
        from evoab.servers.verifier.client import submit_verification

        try:
            submit_verification(verifier_url, job, args.verifier_timeout_s)
        except Exception as error:
            logger.error("Verification completion unconfirmed for %s: %s", job.request_id, error)
            exit_code = exit_code or 1
    elif verifier_model:
        from evoab.servers.verifier.server import process_job

        try:
            process_job(job, session_dir.parent.resolve(), model_preset=verifier_model)
        except BaseException as error:  # noqa: BLE001 - persist failed status even on interrupt.
            is_interrupt = not isinstance(error, Exception)
            reason = "Verification interrupted before completion" if is_interrupt else f"Verification failed: {error}"
            logger.error("In-process verification failed for %s: %s", job.request_id, error)
            failed_payload = {
                "request_id": str(job.request_id),
                "status": "failed",
                "backend": "vlm",
                "preset": verifier_model,
                "result": "insufficient_evidence",
                "evidence": [],
                "failure_reason": reason,
                "lesson": "",
            }
            try:
                from evoab.records.artifacts.trajectory import append_verification

                append_verification(job.trajectory_path, failed_payload)
            except (OSError, ValueError) as persist_error:
                logger.error("Could not persist failed verification status for %s: %s", job.request_id, persist_error)
            exit_code = exit_code or 1
            try:
                persisted = read_run_records(session_dir).result
            except (OSError, ValueError):
                persisted = None
            if isinstance(persisted, dict) and (persisted.get("verification") or {}).get("status") == "failed":
                record = persisted
            else:
                record = {**record, "verification": failed_payload}
            updated = RunResult(session_dir, record, exit_code)
            if on_update is not None:
                on_update(updated)
            if is_interrupt:
                raise
            return updated
    try:
        persisted = read_run_records(session_dir).result or {}
        saved = persisted.get("verification")
        if not isinstance(saved, dict) or saved.get("request_id") != str(job.request_id):
            raise ValueError("No matching verification request in the trajectory")
        record = persisted
        if saved.get("status") != "completed":
            raise ValueError("No matching completed verification in the trajectory")
    except (OSError, ValueError) as error:
        logger.error("Incomplete persisted verification: %s", error)
        exit_code = exit_code or 1
    updated = RunResult(session_dir, record, exit_code)
    if on_update is not None:
        on_update(updated)
    return updated


def _result_exit_code(*, outcome, task_success, agent_result, error_msg) -> int:
    """Return 75 for retryable outcomes, 0 for success, and 1 for other failures."""
    if outcome.retryable:
        return 75
    if not outcome.accepted:
        return 1
    if task_success is None:
        ok = not error_msg and (agent_result is None or agent_result.success)
    else:
        ok = task_success and not error_msg
    return 0 if ok else 1


def _run_agent(
    agent,
    *,
    announce_finish: bool = True,
    **request,
):
    """Run the unified built-in agent once."""
    event_bus = request.get("event_bus")
    result = None
    interruption = None
    cleanup_errors = []

    def cancel_agent(reason):
        try:
            agent.cancel(reason)
        except Exception as exc:
            cleanup_errors.append(f"Cancellation failed: {exc}")

    try:
        result = agent.run(**request)
        if result.stop_reason or result.error:
            cancel_agent(result.stop_reason or "agent_error")
    except AgentInterrupted as error:
        result = error.result
        interruption = error
        cancel_agent("interrupted")
    except BaseException:
        cancel_agent("interrupted")
        raise
    finally:
        try:
            agent.close()
        except Exception as exc:
            cleanup_errors.append(f"Agent cleanup failed: {exc}")
    if cleanup_errors:
        result.cleanup_error = "; ".join(cleanup_errors)
        result.error = result.error or result.cleanup_error
        logger.error(result.cleanup_error)
        if event_bus is not None:
            event_bus.emit(ErrorEvent(message=result.cleanup_error))
    task_success = None
    solved = getattr(request.get("toolkit"), "task_succeeded", None)
    if callable(solved):
        try:
            task_success = solved()
        except Exception as exc:
            logger.warning("Failed to read task_success: %s", exc)
    if event_bus is not None and announce_finish:
        event_bus.emit(
            AgentRunFinished(
                success=result.success,
                task_success=task_success,
                turns=result.turns_used,
                steps=result.steps_used,
                tool_calls=result.tool_calls,
                message=result.error or result.message,
                elapsed_s=result.elapsed_s,
            )
        )
    if interruption is not None:
        raise interruption
    return result
