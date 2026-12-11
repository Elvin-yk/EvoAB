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
| How it acts | Everything is a tool inside one unified agent session: pose goals (`move`), direct action chunks (`move_chunk`), continuous code (`write_code` + `run_code`), perception (`locate`), policies (`actor_act`), user `@tool`s | Full `agent`, Direct (`move_chunk` only), Continuous Code (`write_code` + `run_code`) |
| Policies | A VLA/WAM or other policy as one callable tool, or none | `hybrid` capability (`actor_act`) |
| Roles | One agent, or roles that delegate to each other | `delegate` capability |
| Experience | Programs carried across episodes | `loop.episodes.carry: [programs]` (RAX) |
| Context | Fixed initial prompt, in-place `robot_state` / `located_objects` / `working_memory` slots, and latest tool turn | per role |

If a paper does not fit, the missing tool capability is added to EvoAB rather than
special-cased in the method.

Two rules hold everywhere:

1. **Everything is a tool inside one unified agent loop.** Direct action chunks
   (`move_chunk`) live alongside pose moves (`move`) in `tools/gripper/`;
   continuous code authoring (`write_code`) and persistent Python execution
   (`run_code`) live in `tools/code/`; perception (`locate`) and
   policies (`actor_act`) are tool capabilities. Disabling all other tools and
   leaving only `move_chunk` (or `move`) naturally yields direct control (with
   automatic Step 0 visual observation and clean termination when the
   environment ends). There are no separate acting paradigms or stateless loops.
2. **A policy is also a tool.** A VLA, world-action model, or learned controller
   maps observations and an instruction to actions behind one actor-service
   interface (`servers/actor/`), and agents call it via `actor_act`. Adding a
   policy to an environment means a binding and a checkpoint, never
   environment-specific tool code. Users can add their own tools with `@tool`.

How the agent works is configured only in the recipe (inputs, capabilities and
enabled tools, options, context, budgets, loop); the command line selects the
run (task, services, model, outputs). New capabilities land in the CLI, recipes
and SDK first; Studio exposes them through its unified tool picker.

## Layers

The layers follow the System 2 / 1 / 0 split of agentic robotics: the agent
(model plus harness) reasons, tools and policies are its skills, and the
environment is the body.

```
evoab/
├── cli.py config.py session.py __init__.py   entry: CLI, settings, one run, SDK exports
├── recipe/      recipe schema, compiler, method library, graphs
├── methods/     agent: the single unified built-in method (method.yaml + CARD.md)
├── agent/       System 2: the built-in agent
│   ├── loop.py      the unified model loop over a role's tools
│   ├── context/     three-layer static prompt assembly (Benchmark / Embodiment / Sensors)
│   ├── models/      model presets and their client
│   ├── memory/      programs carried across episodes
│   └── team/        roles and delegate_<role>
├── tools/       System 1: model-visible tools (gripper: move & move_chunk, code: write_code & run_code, scene, episode, hybrid policy, @tool)
├── runtime/     scheduling, resource exclusion, background jobs, replanning
├── envs/        Simulation benchmarks and shared episode integration
│   ├── protocol/    the environment HTTP protocol (snapshots, receipts)
│   ├── observation/ observation pipeline and ToolPackage proxy
│   └── docker/      benchmark images (pull) and containers (start)
├── embody/      robot targets, their simulation and hardware backends, and vendor SDK bindings
├── servers/     user-run services: actor (VLA/WAM), perception (SAM3), session verifier
├── records/     artifacts, telemetry and events of a run
├── apps/        console, Studio, replay and the runs/benchmarks commands (workbench/)
└── resources/   prompts the robot agent reads at run time
```

`session.py` assembles one run: it compiles the recipe, prepares the episode,
builds each role's tools and prompt, runs the entry role and finalizes.
`resources/` holds the prompts the robot agent reads at run time;
editing them changes method behavior.

## One run

1. Configuration loads the method, applies `--set` overrides and compiles every
   role against the integration's tool modules (`recipe/compiler.py`).
   Errors stop the run here, before any service starts.
2. The environment is started in its Docker container or, on the developer
   path, connected (`--env-url`), and `/info` supplies arms, cameras,
   calibration, limits and instruction.
3. All roles share one executor; each role sees its selected tools through a
   view (`delegate_<role>` runs another role against the same episode;
   `code` binds `write_code` and `run_code` to an episode-local persistent
   workspace and Python worker over the robot bridge).
4. **Static prompt assembly runs before Step 0 observation**: EvoAB builds the
   three-layer system prompt (**Benchmark**, **Embodiment**, **Sensors**, plus
   notes scoped strictly to enabled tools) and persists `effective_prompt.md`,
   `prompt_sections.json`, and `tools.json`.
5. **Step 0 initial observation** is captured (`initial_observation.json`);
   when `initial_observation: true` or the entry role exposes no direct
   observation/code tool (such as pure `move_chunk` direct control), Step 0
   camera images and sanitized state are attached to the first user message
   alongside the pure user instruction.
6. The entry role runs one unified agent session (`agent/loop.py`), ending on
   `finish` or automatically when `episode.state.ended` becomes true.
7. The run drains outstanding work, finalizes the episode, records the official
   outcome (never shown to the agent) and writes the run directory.

## Components

`evoab methods components --benchmark X` prints the catalog that recipes are
checked against:

- **Capabilities** (tool modules published by integrations and the harness):

  | Module | Tools | Options |
  |---|---|---|
  | `gripper` | `move`, `move_chunk`, `check_move_feasibility` where supported | `chunk_representation` (`abs_eef`, `delta_eef`, `joint_abs`), `chunk_horizon`, `chunk_step_limits`, `chunk_joint_step_limit_rad` |
  | `code` | `write_code`, `run_code` (harness, continuous workspace + persistent Python worker) | |
  | `scene` | `view_env_state`, `capture_scene`, `get_robot_status`, `locate` | `segmentation` (SAM3) |
  | `episode` | `finish` | |
  | `hybrid` | `actor_act`: run a policy (VLA/WAM) from the actor service | `binding`, `review` |
  | `user_tools` | your `@tool` functions (every environment) | `file` |
  | `delegate` | `delegate_<role>` (harness) | `roles` |
  | `observation` | observation sidecar profile (harness) | |

- **Chunk representations** (`gripper.options.chunk_representation` for `move_chunk`):
  `abs_eef`, `delta_eef` (through the environment's IK), `joint_abs`.
- **Context**: each tool-calling request sends the fixed initial prompt
  (instructions, task, and any initial observation), a maintained state block
  containing a required `robot_state` slot with two embodiment-adaptive
  snapshots—immutable Step-0 `initial_pose` and monotonically updated
  `now_pose` (`arms`, optional `base` and `torso`)—plus optional per-object
  `located_objects` (keyed by `locate`'s `target`) and bounded text-only
  `working_memory` (for loaded skills, continuous `write_code`/`run_code`
  workspace state, `delegate_<role>` reports, `check_move_feasibility`/failure
  diagnostics, and custom `@tool` receipts), followed by only the latest
  assistant tool-call batch, its receipts, and its images. `robot_state` is
  populated from Turn 1 using the episode's Step-0 state (`initial_pose` stays
  pinned across turns and delegated roles so arm-reset tasks never re-query
  `view_env_state(step=0)`), while `located_objects` and `working_memory` start
  absent (pure visual closed-loop runs omit `working_memory`). All slots persist
  across compacted turns, and `now_pose` / `located_objects` update
  monotonically by `(state_version, measured_at)` so historical lookups,
  unversioned updates, or failed calls never roll them back. Full round history
  is still recorded on disk for replay.
- **Loops**: single episode, or an episode sequence that carries programs.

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
  snapshot, so it can run while the arm moves. `POST /steps` returns motion
  receipts without waiting for camera capture or image encoding: sampled step
  snapshots are published by a bounded background worker with their step's
  `state_version` and `native_steps`, and backends with pre-encoded streams
  (such as ROS 2 `CompressedImage`) publish their native compressed bytes
  without PNG re-encoding. `POST /captures` captures on demand for tool results,
  and `POST /finish` flushes pending snapshots before closing.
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

Resource policies determine whether tool executions share an exclusive queue
or run in parallel. Physical actions, `capture_scene` and `finish` share the
`episode` resource. Model-facing calls return completed results. SDK callers can
explicitly submit asynchronous work and retrieve its result through the job API.

| Setting | Values |
|---|---|
| `execution.return_mode` | Session calls use `immediate`; legacy `background` recipes use the same completed-result behavior |
| `execution.resource_scheduling` | `per-resource`, `global-serial` |
| `execution.mode` | `parallel`, or `replanning`: after a failed world-changing action, queued actions are cancelled and new ones are refused until the result is read, the stop is confirmed and a fresh `capture_scene` is taken |

Tools report what an action did in `ToolOutput.action` (`executed` none/some/unknown,
`stopped`, `operator_required`); the executor never reads tool-specific fields.

## Extend EvoAB

| To add | Do this |
|---|---|
| **A method** | A recipe file selecting capabilities and tools ([guide](guide.md#methods-and-recipes)). `evoab/methods/` holds only the unified `agent` method. Never branch on a method id in code. |
| **A tool for your own methods** | A `@tool` function in a file selected with `user_tools` ([guide](guide.md#methods-and-recipes)); no EvoAB code changes. |
| **A capability** | A `ToolModule` (provider factory `create(session, selection)`, policies, selectable `tools`, typed `options`, label) whose schemas and handlers live in `tools/<family>/`; integrations that support it publish it in `tool_modules`. |
| **An action chunk representation** | A `Representation` in `tools/gripper/chunks.py` selected through `gripper.options.chunk_representation`. |
| **A robot** | Declare the backends in `embody/<robot>/` and register them in `embody/`. Each backend supplies an integration spec, an expected episode identity and the default service port. The CLI, SDK and Studio use the same catalog. Native dependencies load on the service host. |
| **A benchmark** | An integration package with `get_integration_spec()`: native execution, observations and outcome in the adapter, an accurate description (arms, frames, units, limits, cameras, calibration), the tool modules it supports, a deployment module with a `container.toml` naming a published simulator image pinned by digest (EvoAB supports only benchmarks that publish one; see `envs/docker/container.py`), optional `suites` on its spec when task IDs are `SUITE/TASK` (one `Suite(name, summary)` each; `evoab benchmarks tasks` groups the image's tasks by them), and a section in [benchmarks](benchmarks.md). Environments run only in containers. It must not define its own model tools. |
| **An action model** | An `ActorBackend` registered in `servers/actor/registry.py`; environment-specific conversion stays in the integration's binding. |
| **A model vendor** | Add a provider and preset with `evoab models` (or Studio, 设置 → 模型); no code changes. |

### Adapting a robot simulation

Shared serial-arm IK and URDF loading live in embody/kinematics.py; workspace
and pose-step guards live in embody/pose_control.py, and quaternion math lives
in envs/protocol/pose.py. These modules use NumPy and typed environment contracts,
without a simulator runtime. Fixed-base MuJoCo backends share their native
execution and rendering adapter in embody/mujoco/. Robot packages supply model,
gripper, camera and task bindings. MuJoCo is installed only in the service
environment; CLI discovery, recipe validation and hardware bridges do not need it.

1. Pin the model revision and identify the controllable groups, units, frames,
   joint order and permitted combinations.
2. Verify actuators, joint limits, collision shapes and contacts in the native
   simulator. For a mobile base, measure chassis travel and settling.
3. Register a peer robot backend in `embody/` and expose its prepared episode
   through the existing environment service. Advertise only supported capabilities.
4. Bind the shared motion and observation tools to native execution, measured
   state, calibrated cameras and definitive or partial execution receipts.
5. Bind read-only path checks to the same model and starting state as execution.
   Exercise unreachable targets, intermediate collisions and stale state versions.
6. Drive a successful task and a refused motion through the public tool path on
   the simulation host. Record the model revision, measured results and regression
   results for existing integrations.

Mobile robots may declare `base_motion` and/or `torso_motion` to extend
`move`, its read-only check, and measured status. The tool selects one group;
the typed command carries the state version observed by the caller. The service
rejects a stale move before execution. A read-only check takes its own fresh
measurement and leaves the caller's action version unchanged. Native wheel or
joint control, collision geometry and feedback tracking belong to the backend.

### Read-only move feasibility

The gripper tools expose `check_move_feasibility` when the selected episode
provides live state and pose-path IK. The tool builds nominal waypoints for
that episode and delegates the check to its backend. A new embodiment adds
`measure_state()` and `check_pose_path()` to its adapter, with no tool schema
change. The path check starts from measured joints, runs under the motion
lock, and returns the first failed waypoint without sending motion commands.
For offline callers, use
`evoab.embody.feasibility.check_pose_path(model, joints, waypoints)` with a
configured `OpenArmKinematics(side)` or the R1 Lite model returned by
`evoab.embody.kinematics.load_urdf_kinematics(...)`.
Supply joint angles in radians in the configured joint order and complete
waypoints keyed by arm. Targets are expressed in the model's base frame
(`arm_origin` for OpenArm, configured URDF base link for R1 Lite), with metre
positions and WXYZ quaternions. OpenArm requires RuboClaw's native IK/FK
package on the Python import path. The result reports feasibility, the
solved waypoint count and the first failure. No episode or simulator is
needed. Online, the adapter checks the freshness of the starting state
before solving.

## Validation

```bash
python scripts/validation/recipe_composition.py     # recipes, roles, experience, write_code/run_code, move_chunk
python scripts/validation/tool_composition.py       # tool schemas, visibility, 3-layer prompts, startup ordering
python scripts/validation/tool_context.py           # bounded tool-turn context, maintained slots, locate.target validation
python scripts/validation/robot_kinematics.py       # simulator-free serial IK and sampled artifact mirroring
python scripts/validation/body_motion.py            # body tools and receipts; set H1_NATIVE_ROOT for MuJoCo limit checks
python scripts/validation/calvin_actor.py           # CALVIN Hybrid execution against fixture services
python scripts/validation/libero_actor.py           # LIBERO policy observation and native action binding
python scripts/validation/observation_toolpackage.py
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
