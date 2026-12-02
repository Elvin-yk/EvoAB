# Architecture

How EvoAB is built, and where each kind of extension goes. Development rules for
contributors are in [AGENTS.md](../AGENTS.md); running EvoAB is covered in the
[guide](guide.md).

## Idea

Robot-use agents keep a frozen general-purpose model and differ in the harness
around it. EvoAB makes the harness out of shared components and expresses every
method as a **recipe** over them:

| Axis | Choices | Examples |
|---|---|---|
| What the model sees | Multi-view RGB, proprioception, calibration; optional depth and perception | `inputs.depth: false`, SAM3 segmentation |
| How it acts | Any combination of tool calls, code and action chunks; end-effector targets with host-side IK, or joints | `act: [tools]`, `act: [code]` (Code as Policies), `act: [action]` (Astranomy Direct), `act: [tools, code, action]` |
| Policies | A VLA/WAM or other policy as one callable tool, or none | `hybrid` capability (`actor_act`) |
| Roles | One agent, or roles that delegate to each other | `delegate` capability |
| Experience | Skills or programs carried across episodes | `loop.episodes.carry: [programs]` (RAX) |
| Context | Full history, or a stateless window of frames | per role |

If a paper does not fit, the missing component is added to EvoAB rather than
special-cased in the method.

Two rules hold everywhere:

1. **An agent acts in exactly three ways, in any combination** (a role's `act`):
   `tools` (it calls tools), `code` (its programs call the same tools through
   `run_program`), and `action` (the model itself emits action chunks). Acting
   only through `action` is the stateless Direct loop; next to `tools` or `code`,
   the chunk is one more call in the agent's session. There is no fourth way.
2. **Everything else is a tool.** Motion and gripper control (`move`), perception
   (`locate`) and **policies** are tools reached through `tools` or `code`; motion
   tools are not "direct control". A policy (a VLA, a world-action
   model, a scripted or learned controller) maps observations and an instruction
   to actions behind one actor-service interface (`servers/actor/`), and agents
   call it as a tool. Adding a policy to an environment means a binding and a
   checkpoint, never environment-specific tool code. Users can add their own tools
   the same way.

How the agent works is configured only in the recipe (inputs, ways of acting, tools and
their options, context, budgets, loop); the command line selects the run (task,
services, model, outputs). New capabilities land in the CLI, recipes and SDK
first; Studio follows later.

## Layers

The layers follow the System 2 / 1 / 0 split of agentic robotics: the agent
(model plus harness) reasons, tools and policies are its skills, and the
environment is the body.

```
evoab/
├── cli.py config.py session.py __init__.py   entry: CLI, settings, one run, SDK exports
├── recipe/      recipe schema, compiler, method library, graphs
├── methods/     tools, code, action: one method.yaml + CARD.md each
├── agent/       System 2: the built-in agent
│   ├── loop.py      the model loop over a role's calls
│   ├── act/         the three ways of acting: code/ (run_program, bridge), action/ (chunks, Direct loop)
│   ├── context/     prompt assembly
│   ├── models/      model presets and their client
│   ├── memory/      skills and programs carried across episodes
│   └── team/        roles and delegate_<role>
├── tools/       System 1: model-visible tools (gripper, scene, skills, episode, hybrid policy, @tool)
├── runtime/     scheduling, resource exclusion, background jobs, replanning
├── envs/        Simulation benchmarks and shared episode integration
│   ├── protocol/    the environment HTTP protocol (snapshots, receipts)
│   ├── observation/ observation pipeline and ToolPackage proxy
│   └── docker/      benchmark images (pull) and containers (start)
├── embody/      robot targets, their simulation and hardware backends, and vendor SDK bindings
├── servers/     user-run services: actor (VLA/WAM), perception (SAM3), session verifier
├── records/     artifacts, telemetry and events of a run
├── apps/        console, Studio, replay and the runs/benchmarks commands (workbench/)
└── resources/   prompts and skills the robot agent reads at run time
```

`session.py` assembles one run: it compiles the recipe, prepares the episode,
builds each role's tools and prompt, runs the entry role and finalizes.
`resources/` holds the prompts and skills the robot agent reads at run time;
editing them changes method behavior.

## One run

1. Configuration loads the method, applies `--set` overrides and compiles every
   role against the integration's tool modules (`recipe/compiler.py`).
   Errors stop the run here, before any service starts.
2. The environment is started in its Docker container or, on the developer
   path, connected (`--env-url`), and its description supplies arms, cameras,
   calibration, limits and instruction.
3. All roles share one executor; each role sees its own tools through a view.
   `delegate_<role>` tools run another role against the same episode.
4. The entry role runs: an agent session over its calls (tools, `run_program`
   for `code`, the chunk tool for `action`), or, when it acts only through
   `action`, the stateless Direct loop.
5. The run drains outstanding work, finalizes the episode, records the official
   outcome (never shown to the agent) and writes the run directory.

## Components

`evoab methods components --benchmark X` prints the catalog for a benchmark.
The tables below use the same catalog and link components to the built-in
methods that use them by default. Regenerate them with
`python scripts/component_catalog.py`.

<!-- component-catalog:start -->

### Agent runtime

| Component | Purpose and availability | Channels | Requirements, tools and options | Built-in methods |
| --- | --- | --- | --- | --- |
| `native` (EvoAB built-in agent) | Model presets from evoab models. | `tools`, `code`, `action` | **Options** `model: str \| None`, `model_preset: str \| None`, `reasoning_effort: Optional[Literal['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max']]` | [action](../evoab/methods/action/CARD.md), [code](../evoab/methods/code/CARD.md), [tools](../evoab/methods/tools/CARD.md) |

### Ways of acting

| Component | Purpose and availability | Channels | Requirements, tools and options | Built-in methods |
| --- | --- | --- | --- | --- |
| `action` (Action chunks) | The agent emits action chunks that the environment controller executes row by row. Alone, every inference is one stateless request; next to tools or code, the chunk is one more call in the agent's session. | `action` | **Options** `blocks: list[str] \| None`, `custom_prompt: str`, `history: tuple[int, int]`, `horizon: tuple[int, int]`, `joint_step_limit_rad: float`, `max_calls: int`, `repair_attempts: int`, `representation: str`, `robot_prompt_file: str \| None`, `step_limits: tuple[float, float]` | [action](../evoab/methods/action/CARD.md) |
| `code` (Code) | The agent writes Python programs that call the same tools, runs them with run_program, inspects receipts and images, and writes the next program. | `code` | — | [code](../evoab/methods/code/CARD.md) |
| `tools` (Tool calls) | The agent calls registered tools and reads each result before deciding. | `tools` | — | [tools](../evoab/methods/tools/CARD.md) |

### Capabilities

| Component | Purpose and availability | Channels | Requirements, tools and options | Built-in methods |
| --- | --- | --- | --- | --- |
| `delegate` (Delegate to role) | Expose other roles as tools: the caller hands a sub-goal to a role, which runs with its own brain, ways of acting and capabilities against the same episode and returns a report. | `tools`, `code` | **Options** `roles: list of role names` | No built-in method yet |
| `episode` (Episode) | Submit a completion claim; the environment decides success. **Targets** `calvin`, `custom`, `libero`, `libero_pro`, `r1_lite`, `r1_lite_mujoco`. | `tools`, `code` | **Tools** `finish` | [code](../evoab/methods/code/CARD.md), [tools](../evoab/methods/tools/CARD.md) |
| `gripper` (Gripper motion) | Use move for pose goals, grasp, release and hold. **Targets** `calvin`, `custom`, `libero`, `libero_pro`.<br>Use move for pose goals, grasp, release and hold. **Targets** `r1_lite`, `r1_lite_mujoco`. | `tools`, `code` | `calvin`, `custom`, `libero`, `libero_pro`: **Tools** `move`<br>`r1_lite`, `r1_lite_mujoco`: **Tools** `move`, `check_move_feasibility` | [code](../evoab/methods/code/CARD.md), [tools](../evoab/methods/tools/CARD.md) |
| `hybrid` (Action model (Hybrid)) | Ask a VLA / world-action model for bounded, reviewed action chunks. **Targets** `calvin`, `libero`, `libero_pro`. | `tools`, `code` | **Tools** `actor_act`, **Options** `binding: str \| None`, `review: bool \| None` | No built-in method yet |
| `observation` (Observation sidecar) | Integration observation profile: snapshots, freshness and observer insights. | `tools` | **Options** `profile: integration name` | No built-in method yet |
| `scene` (Scene perception) | Measured state, calibrated multi-view capture and 2D segmentation. **Targets** `calvin`, `custom`, `libero`, `libero_pro`, `r1_lite`, `r1_lite_mujoco`. | `tools`, `code` | **Tools** `view_env_state`, `capture_scene`, `locate`, `get_robot_status`, **Options** `segmentation: bool` | [code](../evoab/methods/code/CARD.md), [tools](../evoab/methods/tools/CARD.md) |
| `skills` (Skill library) | List and read Markdown skills; optionally write environment-local experience. **Targets** `calvin`, `custom`, `libero`, `libero_pro`, `r1_lite`, `r1_lite_mujoco`. | `tools`, `code` | **Tools** `list_skills`, `read_skill`, `write_skill`, **Options** `write: bool` | [code](../evoab/methods/code/CARD.md), [tools](../evoab/methods/tools/CARD.md) |
| `user_tools` (Your tools) | Python functions marked with @tool, from the file in options.file. **Targets** `calvin`, `custom`, `libero`, `libero_pro`, `r1_lite`, `r1_lite_mujoco`. | `tools`, `code` | **Options** `file: str` | No built-in method yet |

### Action representations

| Component | Purpose and availability | Channels | Requirements, tools and options | Built-in methods |
| --- | --- | --- | --- | --- |
| `abs_eef` (Absolute EEF) | Absolute grasp-site poses [x, y, z, qw, qx, qy, qz, gripper], solved by the environment's IK. | `action` | **Requires** pose control | [action](../evoab/methods/action/CARD.md) |
| `delta_eef` (Delta EEF) | Stepwise world-frame grasp-site deltas [dx, dy, dz, drx, dry, drz, gripper]. | `action` | **Requires** pose control | No built-in method yet |
| `joint_abs` (Absolute joints) | Absolute joint positions per arm plus gripper closure; bypasses IK. | `action` | **Requires** joint control | No built-in method yet |

### Context policies

| Component | Purpose and availability | Channels | Requirements, tools and options | Built-in methods |
| --- | --- | --- | --- | --- |
| `identity` (Full history) | Keep the complete transcript, text and images. | `tools`, `code`, `action` | — | [code](../evoab/methods/code/CARD.md), [tools](../evoab/methods/tools/CARD.md) |
| `stateless_window` (Stateless frames) | No transcript; each request carries a sampled window of recent frames (act: [action] only). | `action` | — | [action](../evoab/methods/action/CARD.md) |

### Episode loops

| Component | Purpose and availability | Channels | Requirements, tools and options | Built-in methods |
| --- | --- | --- | --- | --- |
| `episodes` (Episode sequence) | Repeat episodes and carry skills or programs forward between them. | — | **Options** `carry: list[typing.Literal['skills', 'programs']]`, `keep: Literal['success', 'always']`, `repeat: int`, `stop_on_success: bool` | No built-in method yet |
| `single` (Single episode) | The entry role runs one episode. | — | — | [action](../evoab/methods/action/CARD.md), [code](../evoab/methods/code/CARD.md), [tools](../evoab/methods/tools/CARD.md) |

<!-- component-catalog:end -->

Perception: `locate` uses SAM3 when the recipe enables `segmentation` (the run
passes `--sam3-url`), and depth or
calibrated multi-view triangulation for 3D. The Observation ToolPackage
(`envs/observation/toolpackage/`, `--obs-pipeline` or `evoab ob-proxy`) runs SAM3,
FoundationPose and mask-IoU NMS as a proxy in front of the environment and adds
annotated images and detections without changing image size; making it a recipe
capability is tracked in [#12](https://github.com/Elvin-yk/EvoAB/issues/12).

## Episodes and the environment protocol

Environments are HTTP services (`envs/protocol/`, protocol v4). The
environment owns native state, immutable snapshots, one primitive step at a time
and execution receipts. Tools compose those steps into higher-level actions and
check stopping conditions; the service exposes one primitive step per request.

- **Snapshots** bind images, calibration and robot state; `locate` reads a
  snapshot, so it can run while the arm moves.
- **Live state** is an optional adapter operation advertised as
  `live_robot_state`. `GET /state` serializes the measurement with the episode's
  execution lock. It leaves the snapshot store, action sequence and receipts intact.
- **Pose path IK** is an optional adapter operation advertised as `pose_path_ik`.
  The shared gripper tool generates nominal waypoints with the same interpolation,
  profile and tolerances as stepwise `move`. `POST /pose-path-checks` binds those
  waypoints to the measured start state and solves them under the execution
  lock without advancing the environment or allocating an action receipt.
  The service checks the start version, and the hardware adapter re-reads
  the SDK to detect pose or joint drift between measurement and solving.
- **Pose holds** use an explicit per-arm intent on the pose-step protocol.
  The service resolves it from measured state, and the R1 Lite hardware
  adapter resolves it from the same feedback used to check motion bounds
  immediately before publishing the command.
- **Receipts** settle every command. A lost acknowledgement is reconciled, never
  replayed. Model-request retries never authorize physical retries.
- **Metadata** in the environment description adjusts shared tools without new
  schemas: `finish_statuses` (default `["success"]`; also `failure`, `give_up`),
  `motion_profiles`, `physical_hardware`, `motion_execution` (`stepwise` or
  `wholepath`), `normalized_opening_tolerance`.
- **Outcomes**: tool success, agent completion and task success are separate.
  `finish` returns an acknowledgement; the official outcome is recorded for
  evaluation only.

## Session verification

The environment service owns the sampled-image index. Its `GET /samples?start=N`
endpoint returns references to durable manifests and PNGs. The Session emits
one `observation_sampled` event per camera group, including groups collected
inside a multi-step command.

The Session records the environment's original verdict as a `native_outcome`
event when it receives the finish response. It drains outstanding work and
artifact writes, records `run_summary` and `SessionClosed`, and flushes and
closes `trajectory.jsonl`. A session with sufficient evidence records a
pending verification ID in the summary and posts `request_id` and
`trajectory_path` to `/verification/jobs` after the file is closed.
The verifier reads the execution records up to the seal, appends
`verification_completed`, and acknowledges after persisting it. The trajectory
is the source of the result and native outcome for new runs. Studio, replay,
and the Python SDK can still read archives that used separate JSON files.
Repeated requests with the same ID acknowledge the existing verdict.
The stub records the four output fields and labels its response with its backend.

The model receives the task and acceptance criteria, when available, plus the
native outcome fields `task_success`, `score`, and `stop_reason`. The worker
selects up to 32 `ToolCall`, `ToolResult`, `ToolExecution`, and `ErrorEvent`
records across the episode up to `SessionClosed`. This includes `finish`
records as candidates. The worker sends the sampled camera PNGs from shared
storage in batches with their event sequence, native step, and camera labels.
Each subsequent request also receives cited observations from the preceding
review. The worker writes the verdict after the last batch succeeds. It accepts
a JSON verdict only when its event citations resolve to records presented to
the model and its result agrees with `native_outcome.task_success`.
Model and response errors leave the request pending for retry.
The client uses a bounded wait and leaves trajectory append ownership with the worker
after submission.

## Scheduling

The trajectory records the first tool queue snapshot and each subsequent change
to the active queues. Snapshot timestamps and event IDs are excluded from this
comparison. Persisted events retain their original event IDs, so the trajectory
may contain gaps in `event_seq`.

Each tool declares a policy: return mode (`immediate` or `background`) and
placement (`exclusive` on a resource, or `parallel`). Physical actions,
`capture_scene` and `finish` share the exclusive `episode` resource and run in
submission order; background calls return job handles (`wait_for_tool`,
`get_tool_result`, `cancel_tool`, `flush_queue`). Recipe settings:

| Setting | Values |
|---|---|
| `execution.return_mode` | `immediate`, `background` |
| `execution.resource_scheduling` | `per-resource`, `global-serial` |
| `execution.mode` | `parallel`, or `replanning`: after a failed world-changing action, queued actions are cancelled and new ones are refused until the result is read, the stop is confirmed and a fresh `capture_scene` is taken |

Tools report what an action did in `ToolOutput.action` (`executed` none/some/unknown,
`stopped`, `operator_required`); the executor never reads tool-specific fields.

## Extend EvoAB

| To add | Do this |
|---|---|
| **A method** | A recipe file; a directory in `evoab/methods/` only for a new way of acting's reference method. Paper reproductions are recipes over the three ways plus capabilities ([guide](guide.md#methods-and-recipes)). Never branch on a method id in code. |
| **A tool for your own methods** | A `@tool` function in a file selected with `user_tools` ([guide](guide.md#methods-and-recipes)); no EvoAB code changes. |
| **A capability** | A `ToolModule` (provider factory `create(session, selection)`, policies, selectable `tools`, typed `options`, label) whose schemas and handlers live in `tools/<family>/`; integrations that support it publish it in `tool_modules`. |
| **An action representation** | A `Representation` in `agent/act/action/actions.py`. There is no fourth way of acting. |
| **A robot** | Declare the backends in `embody/<robot>/` and register them in `embody/`. Each backend supplies an integration spec and an expected episode identity. The CLI, SDK and Studio use the same catalog. Native dependencies load on the service host. |
| **A benchmark** | An integration package with `get_integration_spec()`: native execution, observations and outcome in the adapter, an accurate description (arms, frames, units, limits, cameras, calibration), the tool modules it supports, a deployment module with a `container.toml` naming a published simulator image pinned by digest (EvoAB supports only benchmarks that publish one; see `envs/docker/container.py`), optional `suites` on its spec when task IDs are `SUITE/TASK` (one `Suite(name, summary)` each; `evoab benchmarks tasks` groups the image's tasks by them), and a section in [benchmarks](benchmarks.md). Environments run only in containers. It must not define its own model tools. |
| **An action model** | An `ActorBackend` registered in `servers/actor/registry.py`; environment-specific conversion stays in the integration's binding. |
| **A model vendor** | Add a provider and preset with `evoab models` (or Studio, 设置 → 模型); no code changes. |

## Validation

```bash
python scripts/validation/recipe_composition.py     # recipes, roles, experience, run_program
python scripts/validation/tool_composition.py       # tool schemas, visibility, prompts, act combinations
python scripts/validation/calvin_actor.py           # CALVIN Hybrid execution against fixture services
python scripts/validation/libero_actor.py           # LIBERO policy observation and native action binding
python scripts/validation/observation_toolpackage.py
python scripts/component_catalog.py --check           # generated Components section
evoab methods validate METHOD --benchmark X
```

For a behavior-preserving change to shared tools or prompts, compare
`tool_composition.py --compare SNAPSHOT` against a snapshot taken before the change.
CPU checks are not evidence of simulator or hardware success; state hardware
validation separately.

## Packaging

Two distributions share one version: `evoab` (CLI, SDK, Studio) and
`evoab-runtime` (baked into a service image only with `evoab images pull --wheel`;
otherwise images carry EvoAB's dependencies and every container mounts the host's
`evoab` package read-only, see `envs/docker/container.py`). Build both with
`python scripts/release/prepare.py --output-dir DIR` and check them with
`scripts/validation/release_contents.py` and `scripts/validation/sdk_release.py`;
`evoab images pull --wheel` accepts only the matching runtime wheel.
