# Changelog

## Unreleased

- Fix runtime abort, scheduling, replanning, and code-worker reliability, and
  expand CI validation:
  - Separate episode timeout from user cancellation in `Session` so timeouts
    preserve `failure_category="timeout"` and still run post-seal VLM
    verification; preserve completed-round token `usage` on abort, propagate
    `provider_error`, use `ModelClient.context_window_tokens`, and refuse
    remaining tool calls in a batch once the episode ends.
  - Cancel and clear queued jobs in `ResourceScheduler.close()` before joining
    exclusive workers so queued actions never execute after shutdown/abort.
  - Fix `ReplanningToolExecutor` deadlocks for `move_chunk` (remove
    contradictory `replan_observation=True`), `run_code`, and `actor_act` by
    emitting explicit `ActionOutcome` receipts, and aggregate inner-tool
    execution outcomes through `CodePolicyBridge` so mid-script exceptions
    after world-mutating calls report `executed="partial"` (or `"unknown"` on
    uncertain inner execution) instead of `"none"`.
  - Isolate `tools/code/worker.py` JSON-RPC responses onto a dedicated OS pipe
    (`EVOAB_CODE_RPC_FD`), drain worker `stdout`/`stderr` in background threads,
    terminate full POSIX process groups on cancel/timeout, and strip service
    URLs (`EVOAB_ENV_URL`, `EVOAB_SAM3_URL`, `EVOAB_ACTION_MODEL_URL`) from
    worker environments.
  - Run all 15 pure-CPU offline validation suites in GitHub Actions CI.

- Wire OpenArm MuJoCo self-collision guards, enforce live `step_pose`
  self-collision checks, and harden episode protocol and telemetry teardown:
  - Added `openarm_capsule_links` / `make_openarm_collision_from_frames` and
    bound them in `OpenArm._capsule_guards()` (`evoab/embody/openarm/mujoco_sim.py`),
    closing the missing same-arm capsule preflight in OpenArm MuJoCo (#139).
  - Enforced `capsule_guards` during live `FixedBaseMuJoCoAdapter.step_pose`
    before any actuator write, and updated `R1LiteHardware.step_pose` to
    respect `config.kinematics.capsule_self_collision` instead of hardcoding
    `check_self_collision=False`.
  - Hardened `EnvironmentService` (`_SnapshotPublisher.close(timeout_s=...)`,
    dropped-snapshot error surfacing, skipping superseded async live camera
    captures, and transitioning `self._lifecycle = "failed"` when a step
    returns `execution_outcome="unknown"`).
  - Hardened `AsyncSink` (`evoab/records/telemetry/sinks.py`) so sink `emit()`
    exceptions never kill the drain thread or deadlock `close()` on a full queue.

- Fix pose-only capability gating, CLI `--set` parsing and custom image removal,
  bounded tool-turn context, observation proxy routes/locking, workbench cache
  thread-safety, dead code, and documentation drift:
  - Declared `ArmControlCapabilities(commands=["pose"])` on LIBERO, CALVIN, and
    custom Gym adapters so `joint_abs` is rejected at session assembly instead
    of failing mid-episode.
  - Parsed `evoab runs launch --set PATH=VALUE` with `parse_assignment` /
    `parse_value` (fixing double JSON encoding of lists/booleans/numbers),
    corrected the `evoab benchmarks tasks` hint to `--recipe agent`, removed
    the stale `codex` runtime example, and enabled `evoab images rm` /
    `benchmarks.uninstall` for custom benchmarks.
  - Hardened `ToolTurnContext` (`evoab/agent/context/tool_turn.py`): prevent
    same-version unmeasured snapshots from rolling back a live
    `get_robot_status` reading, reset `max_measured_at` when `state_version`
    advances, cap `located_objects` at 24 entries (LRU), and retain `turns` and
    `steps` in `_compact_delegation_report`.
  - Fixed `ObservationProxyService` (`evoab/envs/observation/toolpackage/`):
    added `GET /samples` passthrough, enhanced nested `result.snapshot` on
    `GET /requests/{request_id}`, detected JPEG/WebP/PNG MIME types for VLM
    first-frame prompts, and added locks around lazy HTTP client initialization
    in `Sam3Processor` and `FoundationPoseProcessor`.
  - Closed gzip handles and added locks for mutable caches in
    `evoab/apps/workbench/trace.py` and `evoab/apps/workbench/service.py`,
    removed dead `AgentInterrupted` and `evoab/tools/selection.py`, and
    reconciled `evoab/recipe/components.py`, `docs/guide.md` (`120 GiB`,
    `mujoco==3.3.7`), `README.md`, and `docs/benchmarks.md`.

- Harden multi-episode sequences, Docker deployment ownership and GPU mapping,
  experience promotion, and custom benchmark task IDs:
  - `run_sequence` (`evoab/recipe/episodes.py`) only triggers `stop_on_success`
    when an episode records an authoritative `task_success=True`, never
    fabricates `task_success=True` when no receipt was read, and preserves
    `task_success=None` in `sequence_summary.json` when no episode has a verdict.
  - Docker `Deployment` (`evoab/envs/docker/manager.py`, `container.py`,
    `process.py`) uses per-launch sanitized container names and `--cidfile` so
    cleanup only removes a container created by that launch, maps logical
    `--env-gpu`/`--gpu` indices through host `CUDA_VISIBLE_DEVICES` into
    `docker run --gpus device=<host_id>`, and skips GPU resolution for
    `gpu = false` CPU-only containers.
  - `experience._replace` (`evoab/agent/memory/experience.py`) swaps via a
    `.previous` backup with rollback on error and automatic recovery on the next
    `prepare()`.
  - `apply_target` (`evoab/envs/__init__.py`) preserves custom benchmark task
    IDs containing `/` verbatim to match the custom benchmark manifest schema.

- Studio robot debugging and `evoab run --robot-sim PROFILE --task TASK` can
  launch a host-configured MuJoCo scene and release it after the run. To use
  automatic startup, install a robot profile on the simulation host. Existing
  benchmark and external-service commands require no migration.

- Bound tool-calling agent requests to the fixed initial prompt, an in-place
  maintained state block (required `robot_state` with immutable Step-0
  `initial_pose` and monotonically updated `now_pose` adapted to the connected
  embodiment, per-object `located_objects` keyed by `locate`'s `target`
  argument, and bounded text-only `working_memory` for skills,
  `write_code`/`run_code` workspace state, `delegate_<role>` reports,
  `check_move_feasibility` / failure diagnostics, and custom `@tool` receipts),
  and only the most recent tool turn (including parallel calls, receipts, and
  images). Supports both default and `style: compact` (`result_view` /
  `state_view`) payloads, omits redundant top-level `"frame": "world"` from
  `robot_state` in favor of each arm's `control_frame`, emits `state_version`
  and `step` in `get_robot_status` for unified monotonic anti-rollback across
  mixed live/recorded state reads, and requires `target` for
  `locate(method="pixels"|"triangulate")` even when segmentation is enabled.
  Full transcripts are still recorded for replay.
  - Removed the superseded `WatermarkedImagePruner`, `prune_stale_images`,
    `ModelClient(..., prune_stale_images=...)`, `make_provider(..., image_pruner=...)`,
    and `_scoped_compaction` paths now that `ToolTurnContext` bounds images and
    context directly at the context-governor layer.

- Fixed-base MuJoCo preview and execution both reject out-of-workspace starts.
  Standalone replay reads sampled camera frames from the client run directory.
  Studio uses the default port declared by each robot backend and preserves
  manually entered URLs. Manual package publishing requires robot validation.

- Integrate the OpenArm MuJoCo reach and fixed-pedestal stacking backend with the
  unified agent, CLI, SDK and Studio. The Gazebo backend and Zerith H1 remain
  registered. Native MuJoCo execution and rendering stay in optional services;
  shared IK, pose math and hardware guards do not depend on MuJoCo.
- Share fixed-base simulation execution and camera capture between OpenArm and
  R1 Lite. Preserve R1 Lite sampled capsule path checks and main motion
  tolerances. Both backends verify pinned model and mesh checksums.
- Migration: import shared IK from evoab.embody.kinematics and use
  load_urdf_kinematics with explicit arm joint names. Import pose math from
  evoab.envs.protocol.pose. Robot packages provide
  optional collision profiles. Initial images use the unified agent recipe's
  initial_observation setting rather than the former branch's Studio checkbox.
- Restart prepared environment services and clients together: sampled recordings
  now advertise sampled_artifact_index and mirror portable RGB/manifest
  references into each client run directory. Upgrade and roll back both sides as
  one deployment: an older client cannot record samples from the new service.
  Existing run evidence is retained. A later sample sync can retry failed local
  artifact writes after storage recovers, independently of robot commands.


- Add the Zerith H1 Pro MuJoCo robot with separately commanded base, torso and
  dual arms, live body state and collision-aware motion previews. The additional
  `base` and `torso` targets are capability-gated; existing arm clients keep their
  arguments. A supported episode can include jaw targets in its pose-path check.
  Update the client and simulation service together when enabling these capabilities.
  Body moves use the caller's observed version. H1 preflight and execution
  accept independent torso moves when a held joint settles past a soft limit.

- Improve agent latency, visual/text token efficiency, VLM verifier reliability,
  and stop/custom-instruction lifecycle:
  - Enforce prefix-cache-friendly visual context pruning (`WatermarkedImagePruner`)
    at the provider boundary before `nanobot`'s inline image encoding, and
    transcode opaque RGB model/verifier PNG frames to same-resolution JPEG
    (q=85) to avoid multi-second base64 bloat and upstream 32-image resize lag.
  - Speed up and harden the VLM verifier: default `reasoning_effort="low"`,
    cap reviewed timeline samples to 8 groups (16 images, 1 VLM call),
    deduplicate/cap evidence IDs to 32 and observations to 4000 chars before
    Pydantic validation, and retry malformed/out-of-scope batches once.
  - Trim tool schemas and wire JSON payloads: compact `ToolOutput` JSON
    separators, always strip verbose pose/profile/IK noise in `feedback_view`
    and `GripperTools.action_output`, omit constant camera intrinsics and
    static extrinsics on repeated action snapshots, and drop redundant `rows`
    traces from `move_chunk` wire feedback.
  - Enable `initial_observation: true` in `evoab/methods/agent/method.yaml`,
    halt agent loops immediately once `finish` is called or the episode ends,
    raise `triangulate` reprojection tolerance to 8 px, and return
    `approximate_point_xyz` + reprojected pixel hints/overlay ticks on failure.
  - Skip post-seal VLM verification on user-cancelled runs, cancel async
    `ModelClient.complete` tasks cleanly on interrupt, and propagate custom
    `--instruction` overrides to LIBERO, LIBERO-PRO, CALVIN, and custom Gym
    adapters so native oracle success does not prematurely end custom-goal runs.

- Share sampled capsule clearance across OpenArm and R1 Lite
  `check_move_feasibility`. R1 Lite MuJoCo enables the profile with its
  pose-path check. Calibrated stock hardware can enable the profile with
  `[kinematics].capsule_self_collision`.

- OpenArm `check_move_feasibility` checks sampled paths for overlap between
  configured rigid links of the active arm. A `self_collision` failure reports
  the link pair, signed clearance in metres, and fraction of the failed
  waypoint segment.

- Decouple `POST /steps` motion receipts from synchronous camera capture and
  PNG encoding: `EnvironmentService` now publishes sampled step snapshots
  asynchronously off the step path (flushing before `finish`), supports native
  compressed camera frames (`image/jpeg`, `image/png`, `image/webp`) without
  re-encoding, and splits R1 Lite ROS 2 hardware cameras into a dedicated
  `--cameras-only` reader with 400 ms `image_recording_stride`.

- Expose one simulator-independent pose-path validation API for configured
  R1 Lite and OpenArm models. OpenArm uses RuboClaw IK/FK outside Gazebo.

- Add OpenArm 2.0 Gazebo pose-path feasibility through the shared
  `check_move_feasibility` tool, alongside the existing R1 Lite backends.
  Select the OpenArm simulator with `--robot openarm --backend gazebo`.

- Remove the seven model-facing background job controls. Session calls now
  return completed results. Remove `job_tools` from custom recipes; explicit
  SDK submission and internal resource scheduling remain available.

- Archive the robot skill library outside the installed package. Remove the
  runtime skill capability and `EVOAB_SKILLS_DIR`. Remove `skills` from custom
  recipe capabilities and episode carry settings; program carry still works.

- Improve default `agent` harness token efficiency and grasp reliability:
  - Switch `evoab/methods/agent/method.yaml` to synchronous `execution.return_mode: immediate` (removing redundant `wait_for_tool` rounds by default; recipes that need asynchronous `@jobs` tools can declare `execution.return_mode: background` with `job_tools`).
  - Measure and publish each embodiment's exact local finger closing axis directly from MuJoCo (LIBERO) and PyBullet (CALVIN) in Layer 2 (`Embodiment`) prompts, and update `grasp-geometry/references/contact-calculation.md` to derive the closing axis dynamically instead of assuming `local Y`.
  - Tighten `MOTION_PROFILES` arrival tolerances (`standard` 15 mm, `approach` 8 mm, `precision` 4 mm), raise `MoveRequest.max_steps` (`32`/`48`), `PathCommand.max_segments` (`48`), and `PosePathCheckRequest.waypoints` (`48`) via a shared constant, and allow pure in-place rotations in `pose_waypoint` to use the full per-step displacement budget (2× faster rotation).
  - Add prefix-cache-friendly batch visual context pruning (`prune_stale_images`, keeping the latest 2 image turns whenever active image messages exceed 4).

- Switch CodeRabbit to advisory-only pull request reviews (disabling automatic
  approvals, failing commit status, and Triage auto-merge) and return `main`
  merge control to repository maintainers while keeping the five package build
  and installation CI checks required.

- Unify all robot-agent paradigms (`tools`, `code`, `action`) under one
  everything-is-a-tool `agent` method (`evoab/methods/agent/method.yaml`),
  removing the separate `tools` / `code` / `action` methods, `Role.act`,
  `Role.action`, `DirectPolicy`, `run_program`, and legacy `direct/` trace
  replay:
  - **Direct Control as a tool (`move_chunk`)**: added `move_chunk` alongside
    `move` in `evoab/tools/gripper/` (`chunks.py`, `provider.py`) supporting
    `abs_eef`, `delta_eef`, and `joint_abs` with unified `0 = closed, 1 = open`
    gripper semantics, per-row step-limit clamping, and automatic multi-view RGB
    feedback. Selecting only `move_chunk` (or `move`) automatically attaches
    Step 0 visual observations and stops cleanly when `episode.state.ended`
    becomes true.
  - **Continuous Code as tools (`write_code` + `run_code`)**: added
    `evoab/tools/code/` operating on one persistent episode workspace
    (`<run_dir>/scratch/`, default `main.py`, with `write` / `append` / `edit`,
    AST syntax checks and `.history/` snapshots) and one persistent Python
    worker process that keeps variables, helper functions, and the connected
    `robot` API client alive across turns.
  - **Three-layer static prompt and corrected startup order**: reordered session
    initialization to `deploy -> assemble 3-layer static prompt & tools ->
    capture Step 0 observation -> agent turn 1`, persisting
    `effective_prompt.md`, `prompt_sections.json`, and
    `initial_observation.json`. The system prompt now cleanly separates
    `## 1. Benchmark`, `## 2. Embodiment`, `## 3. Sensors`, and strictly
    tool-gated notes, stripping leaked `robot_prompt`, raw `artifacts`,
    `actor_observation_state`, and obsolete runtime instructions; user messages
    carry only the user instruction (and optional Step 0 observation).
  - **Unified Studio tool picker & timeline**: replaced the 3-method dropdown on
    `#new` with a unified tool-toggle popover (quick presets for all tools,
    direct `move_chunk`, pose `move`, and continuous code, per-tool checkboxes,
    and inline `move_chunk` representation selector), reordered the right-hand
    inspector to `deploy -> prompt (3-layer breakdown) -> Step 0 observe`,
    removed misleading `场景原指令` from prompt metadata and legacy `direct/`
    replay paths, and rendered rich drawers for `move_chunk`, `write_code`, and
    `run_code`.
  - **Migration**: replace `--recipe tools|code|action` with `--recipe agent`
    (or `examples/recipes/direct.yaml` / `examples/recipes/code.yaml`), replace
    `roles.<r>.act` / `roles.<r>.action.*` overrides with tool selection and
    `roles.<r>.capabilities.gripper.options.chunk_*`, and remove legacy
    `direct/` run directories produced by earlier builds.

- Add visual scene selection and inline initial-scene preview on Studio's New Run
  screen (`evoab/apps/workbench/scene_previews.py`, `evoab/envs/libero/preview.py`,
  `evoab/envs/calvin/preview.py`, and
  `GET|POST /api/benchmarks/{integration}/{profile}/previews/...`): opening the
  scene picker presents a two-column visual browser with thumbnails, suite
  filters, object-aware search, batch thumbnail generation and live hover
  preview; selecting a scene renders an inline stage card above the prompt
  composer with real step-0 `scene`/`wrist` camera views, lightbox zoom, and
  clickable BDDL/scene object chips that insert directly into the prompt.
  Previews are rendered inside the benchmark's prepared Docker container on
  demand and cached under `<runtime_root>/scene_previews/` with symlink
  containment; `POST .../previews/ensure` enforces loopback operator
  authorization while status and image `GET` routes remain readable without it.
- Add run archiving and permanent deletion across Studio, the Workbench API, and
  CLI (`POST /api/runs/archive`, `GET /api/runs/disk-usage`, `DELETE /api/runs`,
  `evoab runs archive|unarchive|delete --yes`, and `evoab runs list --archived|--all`):
  archiving hides finished runs from the active sidebar via `.studio/archived.json`
  with one-click undo while preserving files and usage totals; permanent deletion
  shows exact disk space to be freed behind a confirmation dialog, blocks active
  runs, enforces loopback operator authorization and symlink containment, and
  removes the run directory, launcher records and cached preview videos.
- Add independent VLM visual verification for custom-instruction and robot runs
  through the shared verifier (`evoab/servers/verifier/`): `Episode.finalize`
  forwards overridden benchmark instructions so fixed native detectors do not
  score custom goals, `evoab.servers.verifier.model` issues independent
  `success` / `failure` / `insufficient_evidence` verdicts when
  `native.task_success` is `null` without leaking `scene_outcome`, and
  `evoab run --verifier-model` / `evoab runs launch --verifier-model` runs the
  verifier in-process after sealing the trajectory (enabled automatically by
  Studio and the workbench launcher for custom-instruction and robot runs when
  no external verifier service is configured).
- Refine the Studio v2 right-hand execution inspector and run-status
  projection: unfold **详情** as an inline drawer above the always-visible
  semantic step rail alongside key-step filtering and a floating jump-to-latest
  button, render VLM verification verdicts with clickable evidence-frame jump
  chips and per-step frame-sync pills, classify user-cancelled runs as
  `interrupted`, and prefer authoritative container native instructions when
  detecting custom-instruction overrides.

- Rebuild the EvoAB Studio desktop web client (`evoab/apps/studio/static/`) into
  a three-pane workbench: a searchable run-history sidebar with quick links to
  models, benchmarks and usage; a single-screen launch canvas (`#new`) with
  capsule pickers and free-form task instruction input (replacing the old
  six-step wizard, history table, and split `studio.js`/`run.js`/`direct.js`/
  `composition.js` scripts); and a run view pairing a large multi-camera stage,
  physical telemetry bar and outcome card with a full-height semantic
  `步骤 | 详情` inspector.
- Unlock optional custom `--instruction` overrides for managed benchmark runs in
  Studio (`POST /api/runs`) and `evoab runs launch --instruction`. Preserve
  custom instructions in `LiveMonitor` (`monitor.json`), expose
  `default_instruction` and `custom_instruction` on run summaries and traces,
  and report finished custom-instruction benchmark runs whose native verifier
  returns `task_success: null` as `unverified` instead of `failure`.
- Hydrate stride-sampled camera images (`observation_sampled` in
  `trajectory.jsonl`) and per-arm telemetry in both `trace.build_trace` and
  `direct_trace.build`, allow reading `environment/images/` and legacy
  `environment/artifacts/images/` frames through Studio's run-file route, and
  include cached and reasoning token totals in Direct traces.

- R1 Lite hardware with calibrated kinematics now checks each pose step before
  SDK dispatch. Hardware and MuJoCo use the same IK joint-jump, singularity
  and optional controller-limit guards. Existing `[kinematics]` configurations
  pick up the documented defaults. Upgrade episode clients and services
  together to read the new `joint_jump_rejected` and `singular_configuration`
  path failures, then restart the service with the installed controller bounds.

- Unify Docker build network resolution across `evoab images pull`, Studio, the
  SDK and `evoab benchmarks check` (`evoab/envs/docker/network.py`): reachable
  unauthenticated HTTP(S) host proxies are verified per protocol and forwarded
  automatically, stale or unreachable proxies are ignored, and mainland China
  mirrors are selected when direct access to Hugging Face fails
  (`EVOAB_CONTAINER_BUILD_PROXY=0|1` overrides, including proxies with
  credentials). Align Studio and `evoab runs launch` reasoning effort choices
  with `evoab run` (`evoab/config.py:REASONING_EFFORTS`).

- Create `ArtifactStore` `images/` and `artifacts/` directories lazily on write
  and store managed environment outputs directly under `environment/images/`
  and `environment/artifacts/` instead of nested `environment/artifacts/...`.
  Existing readers continue to resolve previously recorded archives.

- The SimpleMemVLA actor can serve the RMBench policy profile. The source
  checkout includes its pinned reference simulator and baseline recorder in
  `scripts/validation/` for external policy validation. Managed benchmark
  discovery continues to use the published simulator catalog.

- For zero-state R1 Lite reachability checks, start the simulator with
  `--task kinematics_check` and select `--robot r1_lite --backend mujoco`
  in place of `--benchmark r1_lite_kinematics`. The episode keeps its
  fixed zero state, fingertip grasp sites, scene camera and read-only tools.

- Move review and merge automation for all changes to CodeRabbit Automatic
  Approvals and Triage. Replace the two-approval rule with one approval for
  the current revision and retire the EvoAB merge App workflow. The package
  build and four installation checks remain required.

- R1 Lite hardware `check_move_feasibility` now uses NumPy and the calibrated
  URDF. Existing `[kinematics]` settings continue to work. Hardware setup
  can drop the separate MuJoCo installation step. The R1 Lite simulator
  supplies its arm geometry to the same waypoint solver.

- R1 Lite simulation and hardware feasibility checks now clamp each arm joint's
  IK seed angle to its model limits before testing for convergence.

- Select R1 Lite with `--robot r1_lite --backend mujoco` or `--backend hardware`
  and a prepared episode URL. These replace `--benchmark r1_lite_mujoco` and
  `--benchmark r1_lite` in scripts and SDK configuration. Restart the simulator
  using `python -m evoab.embody.r1_lite.mujoco_sim` so it publishes its backend
  identity. SDK callers use `SessionConfig(robot=..., backend=..., env_url=...)`.
  Studio offers both backends under **连接机器人**. **运行评测集** starts the
  selected task in a managed Docker container. Studio accepts episode URLs for
  robot probes and robot launches only. Studio tool and team endpoints
  move from `/api/benchmarks/{integration}/` to `/api/targets/{integration}/`.
  The stop endpoint returns `stop_requested` when it signals the local worker.
  Hardware operators confirm the physical stop before preparing another instance.
  Existing run archives remain readable. Completed simulations now have a Studio
  single camera area for the event timeline and saved recordings. The R1 Lite
  simulator now uses the SDK pose-control interface, joint and gripper feedback,
  and head and wrist RGB. MuJoCo captures `scene`, `left_wrist`, and `right_wrist`
  by default. Hardware exposes the installed wrists configured in `[wrist_topics]`.
  Hardware probe consumers read the per-camera `camera_shapes` map in place of
  `scene_shape`. Use pose commands in the declared control frame for both backends.
  Use `--pose-path-ik` to match hardware that enables the optional read-only IK check.
  Studio history and
  `evoab runs list` now include nested experiment directories under the runs root.
  The Studio benchmark command preview uses
  `env -u EVOAB_ENV_URL evoab run` to select managed Docker. Concurrent Studio
  launches of the same robot service instance now return a conflict across
  URL aliases. Studio API clients pass the probe's `episode_instance_id` alongside
  `episode_id` when submitting a robot launch. A worker starts after Studio
  persists its launch record.
  Restart prepared robot services with this version to accept the run instruction
  at finish. Clients check this capability before starting a robot run.
  MuJoCo scores the final stack at finish and allows further motion
  after a stable stack. A custom instruction keeps the native scene verdict as
  evidence in both the service archive and the run record.

- Every physical provider attempt, including retries, compaction, delegated work,
  observation prompts, and post-session verification, writes to the run's
  `llm_calls.jsonl`. CLI, Studio, and the SDK aggregate that ledger by model,
  phase, source and role. Readers of `run_summary.usage` or
  `verification_completed.usage` should use `RunResult.usage`.
  Runs without this ledger report zero usage in the CLI, Studio, and SDK.
  For archived runs with sealed totals, Direct attempts or Q0 responses, run
  `python -m scripts.migrate_run_usage RUN_DIRECTORY` from a source checkout.
  The importer reconciles available totals with existing attempts and leaves
  unknown identities unattributed. Incompatible archive totals and damaged
  records mark accounting as incomplete. Sequence summaries expose recording
  and completeness flags for each episode and for the whole sequence.
  Missing per-attempt attribution is shown as unknown. Older releases cannot
  reconstruct new run totals from their sealed summaries after a downgrade.

- Run records and replay show iteration, model, execution, and queue-wait
  timing. A missing scheduler timestamp leaves the affected named-tool interval
  unknown. Overall timing covers the observed intervals. Background tools use
  scheduler events. Each repeated recipe writes
  a separate sequence summary and updates the latest summary.

- R1 Lite hardware workspace bounds are optional per arm. Keep a configured
  arm's section to enforce its existing XYZ limits. Remove its entire
  `[workspace.left]` or `[workspace.right]` section to omit that limit.

- R1 Lite simulation and configured hardware sessions expose the read-only
  `check_move_feasibility` tool. To enable it on hardware, add the calibrated
  URDF and SDK frame links under `[kinematics]` in the hardware TOML and restart
  the service. The pose path protocol now takes the measured `start` state in
  place of `expected_state_version`. Upgrade the EvoAB client and the prepared
  environment service together.

### One runs directory

`evoab run`, `evoab deploy env`, the verifier stub, `evoab doctor`, Studio and
`evoab runs` all use the same root: `$EVOAB_RUNS_ROOT`, else `~/evoab-runs`.
Before, `run` wrote to `./outputs` and `deploy env` to `./runs`, relative to the
current directory, where Studio did not see them. `EVOAB_OUTPUT_DIR` is removed;
set `EVOAB_RUNS_ROOT` instead. The SDK's `DeploymentConfig.output_dir` defaults
to the same root. Move existing runs from `./outputs` or `./runs` into
the configured root (`$EVOAB_RUNS_ROOT` or `~/evoab-runs`) to see them in Studio. `--output-dir` still picks another root
for one run.

- Installation uses uv: `uv venv -p 3.11` and `uv pip install -e '.[agent]'`.
  The environment has no `pip`; install into it with `uv pip`.

### No compatibility paths

Old spellings and old record formats are no longer accepted; the replacements
already existed.

- CLI: the underscore aliases `--env_url`, `--sam3_url`, `--action_model_url`
  and `--obs_pipeline` are removed; use the dashed flags. The hidden
  `--deploy local` is removed. To start a managed environment, omit
  `--env-url` and unset `EVOAB_ENV_URL`. If set, the variable selects a
  prepared environment. Studio clears it for managed launches.
- `evoab doctor` no longer reports `EVOAB_API_KEY`, `EVOAB_PROVIDER_URL` or
  `EVOAB_ENV_URL`: models use presets, nothing reads a provider URL variable,
  and the environment URL is a developer path.
- Image records from before schema 2 or for a native interpreter get the same
  "pull it again" error as any record from another EvoAB version
  (`evoab images pull BENCHMARK`). Image cleanup reads a record's image only
  from its container entry.
- Studio team cards must carry `delegate_to`; a card without it is rejected
  instead of delegating to every other card.
- Direct-control traces read image paths as recorded (run-relative); runs
  recorded with absolute paths before run-relative paths no longer resolve
  their images. The run list no longer falls back to a run config's
  `provider_url`.

- Session verification can call a hosted multimodal model API through an EvoAB
  preset for evidence-based verdicts and failure diagnosis.

- Add an opt-in HTTP verifier stub for Session runs. The trajectory records
  sampled camera paths, and the worker writes a placeholder verdict to
  `result.json` before acknowledging completion.

### Benchmarks by name, images as their own commands

`--integration` becomes `--benchmark` everywhere (`run`, `deploy env`, `doctor`,
`methods`, `runs launch`), and the SDK's `SessionConfig`, `ImageConfig` and
`DeploymentConfig` take `benchmark=` (`integration_options` is now
`benchmark_options`). `--runtime-profile` is removed: a task ID carries its
suite (`--task libero_spatial/pick_up_...`, as `evoab benchmarks tasks` lists
it), and a custom benchmark is named directly (`--benchmark NAME`). `evoab setup`
is replaced by `evoab images pull | check | list | rm`; `pull` no longer
downloads LIBERO-PRO's preview videos (`evoab benchmarks previews libero_pro`)
and `check` is the former `--check-launch`. The SDK's `setup(SetupConfig(...))`
is `pull_image(ImageConfig(...))`. Pulled images and records stay valid.
`evoab benchmarks tasks BENCHMARK` first shows the benchmark's suites (task
counts, step limits and what each tests, declared by the benchmark through
`IntegrationSpec.suites`); `--suite NAME` and `--all` list task IDs.
`evoab benchmarks list` shows each benchmark's task and suite count.

**Migration:** `evoab setup --integration X [--runtime-profile S]` →
`evoab images pull X`; `evoab run --integration X --runtime-profile S --task T` →
`evoab run --benchmark X --task S/T`; custom: `--integration custom
--runtime-profile NAME` → `--benchmark NAME`.

### Only benchmarks with published images

EvoAB now supports only benchmarks whose simulator image is published and
pulled as is: LIBERO, LIBERO-PRO and CALVIN (AllenAI's images), plus `custom`
with your own image. Removed, with all their code, assets, prompts, skills and
scripts: RoboDojo, RoboTwin, LIBERO-Plus and MetaWorld (the shared LIBERO adapter
moved into `envs/libero/`). Removed with them: the OpenPI, XPolicyLab and
SmolVLA-MetaWorld actor backends, actor recipes and the `pi05` alias, the
in-process Direct actor behind `actor_act` (use `act: [tools, action]`), the
`robodojo` and `xpolicylab` extras, `inputs.calibration`,
`inputs.task_supplements`, and the `--layout`, `--layout-id`, `--assets-dir` and
`--camera-calibration` options. Observation profiles fall back to the shared
snapshot profile for every environment.

### Tools, code and action in any combination

A role's `act` replaces `channel`: any non-empty set of `tools`, `code` and
`action`. Acting only through `action` keeps the stateless one-request-per-chunk
loop. Next to `tools` or `code`, the action chunk is a tool in the agent's
session (`emit_eef_actions` and similar, returning the measured state and
current images), and `code` adds `run_program` beside direct tool calls.

- **Migration**: replace `channel: X` with `act: [X]` in your recipes. Run
  records write `act` instead of `channel`.
- **Methods**: the library is `tools`, `code` and `action` (formerly `agentic`,
  `code_as_policy` and `direct_action`). `agent_policy`, `clean` and
  `code_iterate` moved to `examples/recipes/` (`policy.yaml`, `clean.yaml`,
  `code_iterate.yaml`); `tool_team` is removed (Studio agent cards start from
  `tools`). The recipe field `paradigms` is removed.
- Both modes keep the same tool schemas. The tools prompt is unchanged; the
  code prompt uses the new `from evoab.agent.act.code import Robot` import.

### Layered package layout

`evoab/` is regrouped by layer: `agent/` (loop, `act/code`, `act/action`,
`context`, `models`, `memory`, `team`), `recipe/`, `methods/`, `tools/`,
`runtime/` (was `execution/`), `envs/` (was `integrations/`, plus `protocol/`,
`observation/` and `docker/`), `servers/` (actor, perception and verifier), `records/`
(artifacts, telemetry, events) and `apps/` (console, Studio, replay,
workbench). There are no compatibility aliases; update imports such as
`evoab.integrations.X` to `evoab.envs.X` and `evoab.services.environment` to
`evoab.envs.protocol`.

### Images no longer contain EvoAB's code

Setup's local layer holds only EvoAB's runtime dependencies and the benchmark's
`prepare` commands; every container mounts the host's `evoab` package read-only.
Image tags derive from the recipe, base image, dependencies and pins
(`evoab/<name>:env-<hash>`), and setup reuses an existing image, so code changes
never require a rebuild. `--wheel` still bakes a pinned `evoab-runtime`. Runtime
records move to schema 2: rerun `evoab setup --integration X` once for each
prepared benchmark.

Removed leftovers: the agent registry and agent protocol (one agent remains),
the empty SFT export package and the `train_*` result fields.

### Real robots removed

EvoAB now targets simulated benchmarks in Docker only. Removed, with all their
code: the ARX ONE and Piper-X integrations, their `arx_one`/`piper_x` extras,
and the device protocol only they used (`/device-*` and `/interrupts` routes,
`DeviceEpisodeInfo`, device steps and interrupts in the environment client and
service). Tool schemas and prompts are unchanged for every simulated environment.

- Removed the built-in `planner_direct` recipe. On RoboDojo, the planner can
  call Direct through `actor_act` using the existing `agent_policy` recipe.
  Standalone `direct_action` remains available.

### One agent: the built-in agent over model presets

EvoAB now runs every method on its built-in agent; models come from presets
(`evoab models`). Removed, with all their code:

- The Codex, Claude Code, OpenCode, Gemini CLI and Antigravity agent runtimes,
  `--agent` and the runtime flags (`--agent-python`, `--opencode-*`,
  `--gemini-*`, `--mcp-timeout-s`, `--claude-max-budget-usd`), the
  `openai-codex` and `claude-agent-sdk` dependencies and the `antigravity` extra.
- `evoab serve`, `evoab tools` and `evoab stop` (episodes exposed over MCP).
- The Q0-Preview external evaluator (`q0_preview_upstream`).
- The provider gateway those runtimes used (`--provider-url`,
  `--provider-profile`, `--model-preset`, `--save-exchanges`, provider
  timeouts and retries) and the context window policies that needed it
  (`context.policy` sliding_window / observation_window). Recipes drop
  `context`, `brain.agent` and `execution.parallel_tool_calls`.
- The VLA chunk reviewer now uses a model preset: `--vla-review-model PRESET`
  (default: the run's model) replaces `--vla-review-base-url`,
  `--vla-review-adapter` and `--vla-review-api-key`.

### Ideas from dimos: your own tools, MCP serving, replay

- `@tool` (`from evoab import tool`): a decorated Python function is an agent
  tool; the docstring is its description, type hints its arguments, and `robot`
  calls the episode's other tools. Select a file with the `user_tools`
  capability (every environment). Example: `examples/tools/lift.py` (#43).
- `evoab serve` starts an episode and serves the recipe's tools over MCP until
  `evoab stop`; `evoab tools list|call` call them by hand and any MCP client
  (Claude Code, Cursor) can be the agent (#44). It replaces `evoab tui`, which is
  removed with the Textual dependency and its file tools.
- `evoab replay RUN…` replaces `evoab monitor --run-dir` (#45).

### Benchmark environments run only in Docker

Every benchmark environment now runs in a Docker container, like Harbor: an
upstream image (or the user's own) plus EvoAB's service layer, started by the
framework for each launch. Native runtimes (isolated venvs and adopted
installations) are removed. Policy (VLA/WAM actor) and SAM3 services are no
longer prepared or started by EvoAB: run them yourself and pass
`--action-model-url` / `--sam3-url`, as is usual for model servers.

- New container recipe for MetaWorld: a small CPU-only image with OSMesa
  rendering, so the quickstart needs Docker but no GPU.
- Custom benchmarks name a Docker image in their manifest (`image`, with
  `python` now the interpreter inside it, `gpu`, and host directories in
  `path`/`mounts`) instead of a host interpreter.
- Removed benchmarks that only had native runtimes: RMBench, RoboLab, DexJoCo,
  BEHAVIOR and IsaacLab Arena, with their actor profiles (`dexjoco_pick_bucket`,
  `behavior_r1pro_pi05`, `arena_g1_gr00t`), the GR00T actor backend, prompts,
  skills, examples and the `robolab` extra.
- Removed the model-service lifecycle: `evoab setup --service actor|sam3`,
  `evoab deploy actor|sam3`, `--profile`, `--checkpoint` and
  `--checkpoint-sha256` on setup/deploy, the `service`, `profile` and checkpoint
  fields of `SetupConfig`/`DeploymentConfig`, the actor and SAM3 deployment
  modules and the SAM3 recipe. The clients (`ActorClient`, `PerceptionClient`),
  actor contracts, environment bindings, the `hybrid` capability and scene
  segmentation are unchanged, and `python -m evoab.services.actor.server` /
  `python -m evoab.services.perception.server` remain for running those servers
  yourself.
- Removed options: `--container` (containers are the only runtime),
  `--runtime-python`, `--native-root`, `--worker-python`, `--runtime-env` and
  `setup --python`. Studio no longer shows native installations or a native
  deploy button.
- Deployment modules provide `image_data(args)` (run inside the image) or
  `container_data(args, root, report)` (host side) instead of
  `external_data`/`prepare`; `services.deployment.setup.Preparation` is now
  `HostPreparation` (host-side sources and downloads only).

**Migration.** Drop `--container` from scripts. Prepared container runtimes
keep working (their cache paths and image identities are unchanged). Native
runtimes and adopted installations are ignored; run `evoab setup --integration X`
once to build the image. Start actor and SAM3 servers yourself (for example
`python -m evoab.services.actor.server --config ACTOR.toml`) and pass their URLs.
Custom benchmark manifests need an `image` (and `python` inside it). To run a
removed integration, use a release that includes its adapter.

### Plain recipes and a clearer command line

- `evoab run` starts the benchmark's environment itself by default (`--deploy
  local` is implied). `--env-url` still connects to a running environment but is
  an internal and developer path and is no longer shown in help or the guide.
- NaVILA (Go2 navigation) is removed: the integration, its actor backend and
  profile, prompts, skills and examples.

- `direct_policy` is renamed `direct_action` ("policy" means a VLA-style tool).
  Use `--recipe direct_action`.
- Recipe `parameters` (named shortcuts such as `--set horizon=3:10`) are removed.
  Every built-in `method.yaml` now writes out its settings with a comment on
  each; override any value by dotted path, read as YAML:
  `--set 'roles.main.action.horizon=[16,32]'`. `evoab runs launch --set` and the
  SDK's `recipe_overrides` take the same paths.
- `evoab methods show` and `evoab methods graph` are removed; `evoab methods list`
  prints where each `method.yaml` lives.
- `evoab benchmarks list` shows benchmarks only (no real robots) with
  integration, title and status (ready or not prepared).
- `evoab benchmarks tasks` shows each task's capability dimension, its real
  instruction and step limit read from the native task source (RoboDojo), and
  which seeds and layouts can be chosen.

### How the agent works is configured only in the recipe

The recipe says how the agent works; the command line only selects the run
(task and scene, where services run, which model, outputs).

- New recipe section `inputs`: `depth`, `calibration` (applied by
  `--deploy local`, checked against a connected environment's description) and
  `task_supplements` (environments that publish them; RoboDojo).
- New capability options: `scene` `segmentation` (SAM3 for `locate`) and
  `hybrid` `binding` and `review` (the policy tool's environment binding and
  chunk reviewer).
- Studio's tool picker writes the narrowed recipe for the run.
- Removed from `evoab run` and the SDK, with their replacements:

  | Removed | Use |
  |---|---|
  | `--no-depth`, `--no-camera-calibration`, `--cameras` | `--set inputs.depth=false`, `--set inputs.calibration=false` (`deploy env` keeps the flags) |
  | `--include-extra-task-requirements` | `--set inputs.task_supplements=true` |
  | `--no-sam3` | nothing: SAM3 is off unless the recipe sets `scene` `segmentation: true` (then pass `--sam3-url`) |
  | `--no-vla-review`, `--action-model-binding X` | `--set roles.<role>.capabilities.hybrid.options.review=false`, `….binding=X` |
  | `--max-turns N` | `--set roles.<role>.max_turns=N` |
  | `--visible-tools …` | narrow `roles.<role>.capabilities.<id>.tools` |
  | `--model-parallel-tool-calls`, `--mcp-parallel-dispatch` | `execution.parallel_tool_calls` in the recipe; Codex always delivers calls one at a time to EvoAB's executor |
  | `--codex-base-prompt`, `--codex-web-search` | nothing: every agent gets the assembled robot prompt and only the recipe's tools (Codex web search is off) |
  | `--claude-effort` | `--reasoning-effort` (Claude Code accepts none, low, medium, high, max) |
  | `--log-level`, `--telemetry debug` | `--debug` (`--telemetry off\|standard` stays) |
  | `--tool-debug`, `--tools` | narrow capabilities in the recipe; the declared-but-unavailable tool catalog is removed |
  | SDK `no_sam3`, `visible_tools`, `AgentConfig.max_turns`, `integration_options` `include_extra_task_requirements`, `vla_review`, `action_model_binding`, `tool_debug`, `tools`, `model_parallel_tool_calls`, `codex_*`, `mcp_parallel_dispatch`, `claude_effort`; `telemetry="debug"` | `recipe_overrides` with the paths above; `debug=True` |

### RUA folded into the core

- RUA (arXiv 2611.01560) is EvoAB's own harness, so it is no longer a separate
  method or agent. The `rua` method was identical to `agentic` and is removed. Removed the `rua_upstream` external
  evaluator, the `rua` agent adapter (`evoab/agents/rua/`), the `rua/` directory
  and `AgentLaunch.tool_groups`, which only that adapter used. Use
  `--recipe agentic` where `--recipe rua` was used; to run the original
  uni-robot-agent package, install it on its own.

### Documentation

- Documentation is now four files: `README.md`, `docs/guide.md` (install, models,
  Studio, running, methods and recipes, results, SDK), `docs/architecture.md`
  (layers, components, protocol, scheduling, extension points, validation) and
  `docs/benchmarks.md` (preparing every environment and robot). The 36 former
  pages, `CONTRIBUTING.md` and `examples/README.md` were merged into them or
  removed where obsolete (platform design notes, release procedure details).
  Upstream `SOURCE.md` provenance files, method cards and the real-robot
  manuals stay beside their code. Both wheels use `README.md` as their readme.

- Add the Q0-Preview reproduction for simulated RoboDojo X5 episodes, with calibrated RGB observations, single-step receipts and native outcome recording. On an RTX 4090 D, GPT-6.2 Astra through Codex CLI completed the frozen `stack_bowls` task in 483 steps.

- **Recipes replace interaction modes and tool profiles (breaking).** A run's
  method is a recipe (`evoab/composition/`): roles with a brain, a channel
  (`tools`, `code`, `action`), capabilities and a context policy, connected by a
  loop. `--recipe METHOD` and `--set PATH=VALUE` replace `--interaction-mode`,
  `--tool-profile`/`--action-profile`, `--direct-*`, `--skill-writing`,
  `--tool-return-mode`, `--resource-scheduling`, `--execution-mode`,
  `--observation-profile` and `--context-*`; `SessionConfig(recipe=...,
  recipe_overrides=...)` replaces the matching SDK fields. Migration:
  `--tool-profile direct` → `--recipe agentic`, `hybrid` → `agent_policy`,
  `clean` → `clean`; `--interaction-mode code_as_policy|direct_policy` →
  `--recipe code_as_policy|direct_policy`; `--direct-horizon 3:15` →
  `--set horizon=3:15`; execution flags → `--set execution.<name>=...`.
  Single-role recipes produce the former tool schemas and prompts byte for byte.
- `IntegrationSpec.tool_profiles`/`default_tool_profile` become `tool_modules`
  (a catalog) and `default_recipe`; `ToolModule.create(session, selection)`
  receives the role's tool subset, typed options and style.
- Method library (`evoab/methods/`, `EVOAB_METHODS_DIR`) with reproduction
  cards; `evoab methods list|show|graph|components|validate`.
- Multi-role recipes: `delegate_<role>` tools run another role (its own brain,
  channel and tool view) against the same episode. New `planner_direct` method.
- Experience across episodes: `loop.episodes.repeat/carry/keep` with staged,
  success-gated promotion of skills and programs. New `code_iterate` method.
- Direct control in joint space: `joint_abs` representation (`JointCommand`).
- RUA becomes native: the `rua` method is the paper setting (arXiv 2611.01560)
  as a recipe; the external evaluator is the `rua_upstream` method. The one-off
  resource migration tooling (`rua/migrate_resources.py`, `rua/link_resources.py`)
  and its test are removed.
- `--model-preset` lets HTTP agents use a Studio preset; Codex and Claude Code
  can be launched from Studio, including code methods.
- Managed runs (`--deploy local`) pass the recipe to the agent process as data
  and recompile it there.
- Delegation: tool/code delegations no longer hold an exclusive queue (and are
  rejected under `global-serial`); `Session.cancel()` and the episode deadline
  reach delegated roles; action delegations report executed steps for replanning.
- Removed unused code: `AgentLaunch.modes`, Studio's legacy method aliases,
  several unused helpers, three unreferenced validation scripts and two orphaned docs.
- Studio: method step from the library with component graphs and generic
  parameter forms; run pages show the recipe graph annotated with call counts.

- Studio can uninstall one prepared Docker deployment (卸载 beside 部署/已部署):
  `DELETE /api/benchmarks/<integration>/<profile>/setup` removes that
  deployment's records and local runtime image while keeping runs and
  trajectories, import archives, shared upstream images and build caches, and
  host assets. It refuses while the integration has an active setup, an active
  Studio run or any container (stopped included) using the image, never stops
  containers, prunes images or forces removal, keeps images another recorded
  deployment references, retains the setup log but clears its failed status, and
  unregisters only after Docker positively reports an already-missing image.
  Native installations are not uninstalled. See `docs/containers.md`.

- Studio can import single-image Docker archives from a server directory it shows,
  reuse container deployment checks, and require a successful environment launch
  before offering imported runtimes. That directory defaults to the cache's
  `image-imports` and can be edited, saved or reset in Studio; the saved setting
  and `EVOAB_IMAGE_IMPORT_DIR` both feed the archive listing and the setup child.

- RUA uses the shared HTTP preset resolver and its declared wire profiles.
  Studio shows incompatible presets with provider-specific reasons. The existing
  Codex OAuth preset requires separate authorization for public Responses.
  The RUA evaluator also rejects model replies that echo request credentials.

- Studio groups registered Agent implementations under Agentic Policy.
  RoboDojo offers the built-in Agent and RUA, with model presets and settings
  supplied by each adapter. `evoab runs launch --method agentic --agent rua`
  and its legacy `--method rua` alias start the same evaluator. RUA runs on the
  host and connects to EvoAB's prepared Docker episode. See
  RUA on RoboDojo for configuration and verification.

- Studio serves the nanobot settings UI as versioned, cacheable assets. Benchmark
  registration and manifest management have been removed from Studio, the HTTP
  API and the CLI. Existing profiles and historical runs remain readable.

- Container runtimes (`docs/containers.md`): `evoab setup --container` /
  `evoab benchmarks prepare --container` pull a public upstream image pinned by
  digest, or build a recipe shipped with the integration, then add the
  `evoab-runtime` wheel in a local layer; `evoab run --container` launches the
  environment service in it (host network, host user, GPU, run directory
  mounted at the same path) and removes the container afterwards. LIBERO-PRO
  uses allenai/vla-evaluation-harness's public image plus the official
  perturbation suites (200 tasks); LIBERO-Plus builds locally from a pinned
  recipe; RoboDojo builds its pinned upstream Isaac Sim 5.1 Dockerfile
  (`--accept-license "NVIDIA Isaac Sim EULA"`) with sources and assets prepared
  on the host and mounted. Without a runtime wheel, the local layer installs the
  `evoab` package Studio runs. CALVIN uses allenai's public image (revisions
  match EvoAB's pins); RoboTwin builds its pinned revision locally with
  PyTorch 2.8 / CUDA 12.8 and CuRobo compiled for SM 8.0–12.0. Studio lists only
  benchmarks it can deploy in one step, each with one status and one button
  (部署, or 已部署 once ready; the LIBERO catalog placeholder is gone). Studio
  deployments end with `evoab setup --check-launch`, which starts one task's
  environment service once (`evoab deploy env --check`); a failure shows 部署失败,
  and runtimes from an older container recipe show 未部署. RoboDojo's container
  points Vulkan at the ICD the NVIDIA Container Toolkit mounts. Plus a
  部署条件 check (Docker, GPU containers, disk, model presets; also
  `evoab benchmarks check`), picks build download sources itself (Tsinghua +
  hf-mirror when huggingface.co is unreachable; Studio has no mirror or runtime
  wheel settings), marks container runtimes and launches runs in them. Native
  source checks accept a recorded `.evoab-revision` in images without `.git`.

- Rerunning setup for a recorded LIBERO-Plus or LIBERO-PRO installation may
  publish an empty task catalog: removing every eligible asset now disables the
  stale tasks in Studio, the task API and launch validation instead of failing
  before `runtime.json` is updated. Other installations and failed scans keep
  the previous record, and restored assets return on the next setup. LIBERO-Plus
  setup also rejects a native runtime whose `evoab` version differs and runs the
  pinned-revision and `robosuite==1.4.0` checks through that version check.

- Studio marks a registered runtime with no selectable tasks instead of showing
  it as ready, with recovery guidance for RoboDojo layouts and LIBERO assets;
  setup reports the same condition, and the CLI still accepts an explicit
  `--layout` for RoboDojo.

- CALVIN resolves the Panda URDF from its native asset directory regardless of
  the working directory used to start the service.

- The episode step budget is evaluation-side for every method: the environment
  description in system prompts drops `max_episode_steps`, model-facing state
  drops `remaining_steps` / `max_episode_steps` metadata, robot tool results and
  the code-as-policy `CodeResult` no longer report `remaining_steps`, and tool
  guidance, runtime prompts and the general skill no longer refer to it
  (`evoab/context/prompt.py`: `environment_for_model`, `state_json_for_model`).
  Per-call limits such as `move`'s `max_steps` are unchanged.

- Direct policies (`--interaction-mode direct_policy`, `evoab/direct/`): the
  model emits action chunks (`emit_eef_actions`, absolute or delta EEF) that the
  benchmark controller executes one row per control step, with per-benchmark
  prompt packs, environment-derived timing/gripper/camera geometry blocks,
  complete validation and bounded retries on the same observation. Exhausted
  retries end the run with an error and consume zero control steps. Historical
  runs retain any measured-pose holds they actually executed. Records in
  `direct/` (policy, prompt, per-step frames, per-inference calls and requests).
  This replaces "Direct" meaning tool calls to `move`. The episode's step
  budget and remaining steps are never shown to the model.

- Built-in agent `--agent native` (`pip install 'evoab[agent]'`): model presets,
  providers and usage records in `~/.config/evoab/agent/`; tool calling with only
  the robot tools and transcript consolidation (run-local storage). Both Studio
  methods (Direct Policy, Agentic Policy) use it. `evoab models` manages presets
  and providers; `evoab usage` reports recorded calls. The earlier provider store
  (`evoab providers`, `~/.config/evoab/providers.json`) and model probing are
  removed.

- Custom benchmarks (`--integration custom`, `docs/custom-benchmarks.md`): a
  Gym-style `make(task_id, seed)` plus a TOML manifest mapping observations,
  actions and success; registered with `evoab benchmarks add` or in Studio, and
  checked in the benchmark's own interpreter. Example: `examples/benchmarks/`.

- Studio: settings are 概览 (usage), 模型 (presets and providers) and 评测集
  (benchmarks, runtime wheel, custom benchmarks); the separate 评测集 page,
  provider list, model probing, usage and general pages are gone. Direct runs
  open in a step-by-step player: synchronized cameras, a control-step track
  segmented by inference (optionally including real inference waits), play /
  replay call / previous-next call / speed, CALL·STEP·ACTION telemetry, the
  action chunk with measured tracking error, model note, repair / clamp / hold
  alerts and per-inference requests and replies. The single-column Chinese
  review shows the task and playback first, with expandable configuration,
  ending details, trajectories and inference history. Task instructions, model notes and prompts are
  displayed as recorded. Each launch picks a free environment port.

- Studio's operations move to `evoab/workbench/` and are exposed as
  `evoab runs | providers | benchmarks | usage | settings | studio` commands
  with `--json`; Studio's HTTP routes call the same methods. `evoab studio`
  replaces `python -m evoab.ui.studio` (which still works).

- Codex robot agents no longer receive `AGENTS.md` project docs or Codex's
  bundled skills (`project_doc_max_bytes=0`, bundled skills and skill
  instructions disabled), and start in the run's `scratch` directory instead of
  the launcher's working directory. Earlier runs launched from a checkout carried
  that checkout's developer instructions in the agent's context.

- Studio run review rebuilt around a reconstructed trace (`/api/trace/<run>`):
  fixed harness stages, one round per model request (trigger, new input, full
  context on demand, latency, retries, tokens, output) and every tool execution
  with arguments, timing, environment effect, result and the round that used it.
  Handles Codex code mode (`exec` scripts calling robot tools) and context
  compaction, and states why each run ended. Cameras play side by side over one
  shared time axis. The old embedded replay view is removed.

- Removed the RoboUse integration, CLI and Studio launch entries, native workers and setup recipes. LIBERO-PRO and LIBERO-Plus use their own Panda controller.

- Rename the package, CLI and environment variables to `evoab`, `evoab` and
  `EVOAB_*`; the runtime distribution is `evoab-runtime`.

- Share precise local-computation cancellation guidance across Clean, Direct,
  Hybrid and Code as Policy instead of limiting it to Code as Policy.

- Restore Piper-X quarantine from every unknown operation after restart and
  enforce device-scoped credentials for stop, receipt, lease and stream access.

- Move Piper-X near-bound entry targets 0.03 rad inside native limits and retain
  strict measured entry verification. Apply the margin to other boundary joints
  on the recovering arm while retaining unaffected arms. Report stationary
  feedback separately from failed hold requests and unknown operations; these
  observations never clear quarantine or replay motion.

- Add the Piper-X physical integration with its native Body runtime, pinned
  installation/calibration configuration and dual-arm whole-path control. It
  reuses the existing Direct tools and replanning executor; an explicit
  `readonly` profile exposes observation, skills and completion only. Physical
  task success remains externally assessed. See the integration README for
  migration and validation limits.

## 0.2.0 — 2026-11-11

Upgrade the CLI/planner and native environment/actor services together, then
restart those services. This release uses scalar environment protocol 4,
scalar tool schema 8 and actor HTTP protocol v3; old services are not compatible.
The main and runtime distributions must be version-matched and installed in
separate environments. `minimal` remains an alias for `clean`.

- Let environments declare tool settings through their description metadata:
  `finish_statuses` (success, failure, give_up), whole `motion_profiles`, and
  `normalized_opening_tolerance` for measured 0-1 gripper openings.
  Environments that declare nothing keep the previous tools.
- `--execution-mode` returns with the values `parallel` and `replanning`;
  the former `serial` value is not accepted. Unset, a run uses its
  integration's mode, `parallel` unless the integration declares otherwise.
  `replanning` keeps parallel scheduling and adds result reads before the next
  world-mutating call and a replan after a failed action. Results of an
  environment that declares `physical_hardware` count as stopped only when its
  receipt confirms the stop. Job controls now list each cancelled job, and a
  cancelled result carries `no_execution`, `execution_status` and `reason`.
- Add the `wholepath` motion mode (environment metadata `motion_execution`):
  `move` sends one preflighted `PathCommand` through an optional backend
  `step_path`, and gripper-only actions hold every joint for `steps` control
  periods. `stepwise` stays the default and its tools are unchanged.
- Add the ARX ONE real-robot integration (two ARX X5 arms, three RealSense D405
  cameras) with its Body device process, offline calibration and deployment
  templates. It runs in the `replanning` execution mode.
- Report recovery through one model-facing field. `StepReceipt` gains typed
  `execution_outcome`, `stop_confirmed` and `requires_operator_recovery` facts,
  and `replanning` derives the `replan` report from them; its unrecoverable
  phase is now `operator_required` (was `stop_unconfirmed`). A failed action
  that ran nothing no longer requires a new observation. ARX ONE drops its own
  `control_status` recovery state: a control lease that expires while the model
  thinks is taken again by the next command after a readiness check.

- Rename the minimal tool profile to `clean`; retain `minimal` as a CLI/Python
  configuration alias without changing tools, observations or context behavior.

- Compact clean-mode result JSON while retaining readable image/snapshot paths
  and full stored observations. Add opt-in `observation_window` history selection
  for recent observation images and calibration; action history and reasoning remain.
- Honor `reasoning_effort="none"` in the Qwen Chat adapter by disabling thinking.

- Add `capture_scene` to clean mode for observations without action steps,
  alongside readable snapshot JSON and initial robot reference resources across
  gripper integrations. Preserve existing scene fields and ordinary tool profiles.

- Clarify clean-mode gripper sequencing, action budgets, recovery and
  evidence required before submitting task completion.

- Generalize Hybrid predictions to numeric chunks and symbolic navigation, with
  source-clock camera history and coordinated joint/base/height commands. Keep
  `actor_act` and existing numeric bindings on the shared execution path.
- Add experimental BEHAVIOR R1Pro/Pi0.5, IsaacLab Arena G1/GR00T and NaVILA-Bench
  Go2/NaVILA integrations. CPU contract checks do not establish native rollouts;
  pinned runtime and GPU limits are documented in each integration guide.
- Centralize lazy actor backend registration and delegate configuration and
  preparation to each backend. OpenPI recipes reuse one inference implementation.
- Upgrade actor HTTP protocol to v3: clients and services must upgrade and restart
  together. New mobile adapters use device protocol/tool schema `devices-2`;
  existing scalar and `devices-1` environments retain their contracts.

- Add an offline `evoab doctor` command that checks the installed
  package split, required and optional dependencies, agent CLI binaries,
  provider profiles, integration imports, skills root, output-directory
  writability and environment-variable presence without connecting to services,
  probing credentials or creating directories.
- Add explicit integration tool compositions selected with `--tool-profile`.
  All eight integrations declare their supported profiles. Direct no longer
  constructs an inactive Hybrid provider; legacy `--action-profile`, debug
  visibility and foreground/background job controls retain their behavior.

- Add an optional, pinned Antigravity Python SDK backend for Qwen tool calling,
  with explicit MCP call identity, native lifecycle records, a dedicated
  GenerateContent dialect adapter and installed-package smoke validation.

- Add Direct RMBench memory-task episodes with cached four-view observations.
- Add Direct CALVIN single-task episodes with native task predicates, explicit
  reset provenance and calibrated RGB; five-task chain evaluation is not included.

- Add typed Code as Policy feedback, generated return-field documentation and
  explicit receipt summaries, preserving existing tool payloads and images.

- Add experimental OpenCode and Gemini CLI backends with Qwen protocol bridges,
  explicit tool-call identity, response delivery gates and isolated subprocess
  state in `tool_calling` interaction mode. Gemini requires a separately built
  ACP compatibility patch and manifest covering its split bundle and assets.
- Add offline configuration and package checks plus an inert Qwen image/tool
  smoke runner. OpenCode `1.19.5` and the patched Gemini CLI
  `0.69.0-nightly.20261104.g89e9d25d6` passed live image/tool smoke runs with
  `qwen3.8-flash`; the pinned Gemini source also passed its full build and
  type-check. See tested versions and limits.
- Reject incomplete Chat tool generations and emit complete Responses text events.
  Preserve Codex's Qwen thinking default while disabling it for the new adapters.
- Add a Direct RoboTwin 2.0 adapter with dual-arm TCP control, measured gripper
  state, native seed admission and calibrated cached observations.

- Add a separate Direct LIBERO-PRO entry point for pinned base and perturbation
  suites, reusing the LIBERO-family controller and native observation path.

- Add a Direct LIBERO-Plus environment adapter with official task/initial-state
  selection, native corrupted images and explicit evaluation budgets.
- Extract Hybrid into an independent tool family with one receipt-aware execution
  loop, capability-derived schemas and integration-owned semantic bindings.
- Generalize XPolicyLab wire mappings; actor v2 separates observation/action
  semantics and timing. Upgrade actor clients/services and migrate bridge configs.
- Add RoboLab DROID joint-policy binding and native nominal FK preview, plus
  RoboUse LIBERO full-pose and RoboCasa translation-only bindings. Checkpoints
  still require explicit compatibility validation.
- Upgrade scalar environment protocol to 4 and tool schema to 8. Hybrid uses
  `active_groups` and capability-specific `constraints`; retain unknown device
  receipts to prevent replay. See migration.

- Add opt-in `code_as_policy` interaction for Codex and Claude Code: run ordinary
  Python programs against the registered robot tools, with completed feedback,
  local image paths, and the existing session lifecycle.

- Add an optional XPolicyLab WebSocket bridge for explicitly validated RoboDojo
  X5 joint policies, with declared camera selection and action horizon.
- Add `--action-model-binding robodojo_x5_joint` and its SDK option to reuse
  hybrid review and correction with compatible actors; retain the Pi0.5 default.
- Record actor identity/profile in proposal archives and reviewer context;
  preserve full output chunks while bounding FK preview and execution prefixes.

- Add the `tencent.responses` provider for Tencent TokenHub, including HY4,
  preserving native Responses fields and losslessly encoding inline PNG images.
- Document provider configuration and validate Tencent support in installed SDKs.

## 0.1.1 — 2026-11-04

- Generate native CuRobo robot configs during setup in a private asset overlay;
  shared downloaded assets remain unchanged. Detect missing configs before launch.
- Accept the audited X5 URDF's byte-equivalent CRLF snapshot alongside its LF
  form, retaining exact mesh checks and checking these assets before GPU startup.

- Install a matching `evoab-runtime` in native service environments,
  excluding planner SDK and UI dependencies while preserving the main CLI/SDK.
- Align RoboDojo and RoboUse Factory FastAPI/Uvicorn constraints with Isaac Sim
  5.1; retain strict dependency checks.
- Build both distributions from one source tree and verify independent sdists,
  resource parity, native HTTP hosting, and upgrades from 0.1.0.
- Build the pinned IsaacLab fork with a documented, checksum-guarded Starlette
  metadata correction and a local version suffix, preserving native module bytes.
- Install all IsaacLab base extensions and verify their required imports before
  marking the simulator runtime ready.
- `setup --wheel` now requires the runtime wheel at the CLI version.

Known issue: on containers that do not reap zombie descendants, SDK shutdown
can wait about 35 extra seconds and report forced cleanup after the simulator
has exited. The validated runs left no live simulator or GPU allocation behind.

## 0.1.0 — 2026-11-03

Initial open-source release of evoab, a robot agent built on Codex and
Claude Code.

### Agent and robot tools

- Default RoboDojo task supplements to the simplified instruction_supplements
  catalog; retain the full task_requirements catalog as a reference. Keep its
  CLI switch and Python configuration field exclusive to RoboDojo.
- Support pure RGB RoboDojo observations with depth and camera calibration disabled;
  expose only 2D segmentation and retain robot proprioception and robot geometry.
- Wait for calibrated camera data alongside RGB when capturing RoboDojo scenes,
  including with depth disabled. Capture errors report no physical execution
  and allow subsequent actions instead of leaving the client locked.
- Guide RoboDojo planners to reposition a free arm for a clearer wrist-camera
  view, then recapture calibrated observations and use the updated extrinsics.
- Observe scenes, plan actions and execute manipulation tasks through shared
  perception, motion, skill and completion tools.
- Use Direct motion or RoboDojo Hybrid control with Pi0.5 proposals and an optional
  reviewer. Preserve execution receipts and report partial execution explicitly.
- Read shared and environment skills; write environment-local experience only
  when an external skill library and skill writing are explicitly enabled.
- Connect model providers through protocol adapters while preserving tool identity,
  call/result pairing and available model traces.

### CLI, SDK and monitoring

- Reject camera-calibration overrides outside RoboDojo environment deployment,
  including connections to an existing service, instead of silently ignoring them.
- Document episode timeout start points separately for external services and
  managed local deployment.

- Simplify the Hybrid example to use normal budgets and task supplements;
  exclude default run artifacts from Git.
- Add minimal RoboDojo, RoboLab and RoboUse episode scripts with preparation
  instructions, explicit model selection and offline configuration checks.
- Select the Codex calculation interpreter with `--agent-python`, independently
  of the agent runtime and service interpreters.
- Prepare isolated runtimes and resources with `setup`; start environment, actor
  and SAM3 services separately with `deploy`; use `run --deploy local` to run the
  agent on one task and clean up owned processes.
- Expose typed Python configuration, direct tools and queued jobs, built-in agent
  execution, events, saved results, and explicit setup/deployment APIs.
- Monitor live runs and replay result directories locally, including synchronized
  camera views, tool batches, resource queues and native outcome/step metrics.
  Multiple saved directories open a card overview; replay does not launch tasks.
- Preserve completed Codex counters and finalize model records on interruption
  before propagating cancellation to the caller.
- Keep tool success, agent completion and native task success distinct. Record
  explicit false outcomes, zero counters and storage failures without replacing
  the original execution outcome.

### Distribution

- Remove the unimplemented physical-home entry point and obsolete RoboUse test
  claims; document the worker interpreter's required installed package.
- Make source launchers prefer their own checkout over inherited Python paths.
- Supply RoboDojo observation guidance from its integration, keeping shared
  observation code independent of environment names.

- Remove experiment-specific provider bridging and obsolete diagnostic probes
  from the public distribution.
- Prepare checked release candidates and SHA-256 manifests without uploading;
  run Linux/macOS installation checks and explicitly dispatch tagged releases
  to PyPI or TestPyPI through Trusted Publishing.
- Document package-index installation for the CLI and SDK, matching-version
  runtime setup, and source/wheel installation before the first publication.

- Include official RoboDojo and RoboUse runtime recipes; LIBERO tasks use RoboUse.
  Other included adapters retain their existing connection workflows and stated
  validation limits. See integrations.
- Include SDK type information, prompts, skills and local monitoring resources,
  plus a standalone installation/configuration validator.
- Use `evoab` for the distribution/CLI and `evoab` for imports.
- Use `EVOAB_*` configuration and consistent names for actor protocols,
  RoboUse workers, tool metadata and default storage paths. Update agent and
  service runtimes together; select existing pose libraries with `--store` or
  `--hand-pose-store`. New provider records use trace format 5.
