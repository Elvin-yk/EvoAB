# Guide

Install EvoAB, connect models, and run, compose and inspect methods. How it is
built and extended is in [architecture](architecture.md); preparing each
simulator is in [benchmarks](benchmarks.md).

## Install

Use Linux with Python 3.11 (3.12 works for the CLI), [uv](https://docs.astral.sh/uv/) and Docker to run a benchmark.
Methods that use a policy or SAM3 connect to a service you run separately. macOS can view runs and drive remote
environments.

```bash
git clone https://github.com/Elvin-yk/EvoAB.git ~/evoab && cd ~/evoab
uv venv -p 3.11 && source .venv/bin/activate
uv pip install -e '.[agent]'
evoab doctor
```

Install uv with `curl -LsSf https://astral.sh/uv/install.sh | sh`; `uv venv -p 3.11`
downloads Python 3.11 when the machine lacks it. The environment has no `pip`:
install into it with `uv pip`, since a bare `pip` reaches another Python.

If cloning fails, run `gh auth login` and `gh repo clone Elvin-yk/EvoAB ~/evoab`.
Extras add harness-side dependencies only (`agent` is required; `benchmarks`,
`dev`); benchmark images and model checkpoints are prepared separately
([benchmarks](benchmarks.md)).

**Docker**: Docker Engine and the user in the `docker` group, plus the NVIDIA
Container Toolkit (`sudo nvidia-ctk runtime configure --runtime=docker`, then
restart Docker). Allow about 60 GiB of disk for the benchmark images.
`evoab benchmarks check` reports anything missing.

**Networks.** If proxy variables break HTTPS to PyPI, install without them
(`env -u https_proxy -u http_proxy …`); in mainland China set
`UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple`, which
`evoab images pull` also forwards into image builds. Start Studio with
`env -u all_proxy -u ALL_PROXY` when `all_proxy` is a SOCKS proxy.

**Coding agents installing EvoAB** check `nvidia-smi` and free disk, install as
above, set up Docker GPU access asking before every `sudo`, start Studio in tmux,
run `evoab benchmarks check` and hand over the Studio URL. They never ask for,
type or store API keys: the user enters them in Studio.

## Models

The built-in agent calls models through **presets**: a provider (base URL,
protocol, key) plus a model ID with its limits and reasoning effort. Presets and
recorded usage live in `~/.config/evoab/agent/` (keys mode 600), managed in
Studio (设置 → 模型) or with the CLI, which reads keys only from an environment
variable or standard input:

```bash
evoab models add-provider "My API" --base-url https://host/v1 --key-env MY_API_KEY
evoab models add-preset my-model --provider my_api --model MODEL_ID --effort medium
evoab models list
evoab usage
```

Every method runs on EvoAB's built-in agent; `--model` picks the preset.

## Studio

```bash
tmux new-session -d -s evoab-studio "evoab studio --port 8770"
```

Open `http://<host>:8770`. The sidebar header shows the commit Studio runs and
turns amber when that build has local changes or was updated while the page was
open. Under **新运行**, choose a deployed benchmark, scene, tool configuration
(unified **工具开关** capsule with quick presets for all tools, pure direct
control `move_chunk`, pure pose control `move`, continuous code
`write_code` + `run_code`, plus individual checkboxes and `move_chunk`
representation selector) and model preset with reasoning effort from the capsule
pickers, then enter any task instruction (or click **填入默认指令** to load the
scene's native reference task). Opening the scene picker on wide viewports shows a two-column visual browser
with cached initial-frame thumbnails, tabletop object summaries, suite filters
and a live hover preview pane (plus one-click batch thumbnail generation for
uncached suites); on viewports `<= 820px` it keeps the scrollable thumbnail
list while hiding the right hover pane, and selecting a scene still displays
the full preview above the prompt composer. Selecting a scene displays its initial camera
views (`scene` / `wrist` toggle, mini PiP and lightbox zoom) and clickable
scene-object chips directly above the instruction composer, automatically
rendering and caching step-0 previews inside the benchmark's container when not
yet cached (`<runtime_root>/scene_previews/`). Starting the run launches its Docker container
on the Studio host; custom instructions override the scene's default task via
`--instruction` and automatically attach the shared VLM verifier
(`--verifier-model` using the selected model preset unless `EVOAB_VERIFIER_URL`
or `EVOAB_VERIFIER_MODEL` is set) so custom-instruction runs receive a visual
`success` / `failure` / `insufficient_evidence` verdict instead of relying on
the fixed native detector.
If no benchmarks are ready yet, deploy or import one under **评测集** in the
sidebar footer. For robot simulation or hardware, choose **连接外部机器人服务…**
from the benchmark picker, select the backend, enter its service URL and choose
**只读检测并连接**. Review the active episode ID and cameras before launching.
Studio reserves the service-generated episode instance ID until the run exits.
Launchers sharing the same Studio configuration reject a duplicate with HTTP 409
across all addresses of that service. Independent services can reuse a run ID.
Studio trusts its callers to choose services reachable from the Studio host.
Use its default loopback binding and an authenticated tunnel for remote operators.
Studio's stop action interrupts the local run process. Use the robot's hardware
controls to stop physical motion and confirm it has stopped.
Studio and `evoab runs list` read runs throughout the configured runs root,
including sessions inside experiment folders. Filter the sidebar run list by
instruction, task, run ID, or relative directory, switch between active and
archived runs (`活跃 / 已归档`), archive or restore finished runs with one click
(metadata recorded under `.studio/archived.json` without moving files or
dropping usage history), or permanently delete finished runs after reviewing
their disk footprint to remove the run directory, launcher logs and cached
preview videos (`evoab runs archive|unarchive|delete --yes`). The CLI accepts
that directory as a run reference even when several experiments use the same
run folder name.
Selecting a run opens the center scene stage (user task instruction banner,
synchronized multi-camera live/replay viewport with physical end-effector
telemetry, and outcome card, plus **同场景重跑** to relaunch in the same scene)
paired with a full-height right execution inspector that projects every unified
agent run (deploy → 3-layer prompt & tools → Step 0 observation → model rounds,
`move_chunk`, `write_code`, `run_code`, perception and motion tool calls) into a
continuous semantic step rail (with key-step filtering, per-step frame-sync
chips, clickable VLM verification evidence frames, and a collapsible **详情**
drawer unfolding above the timeline for token, verifier and environment
telemetry). Clicking any step jumps the camera
stage to that frame; in the viewport header, switch between the frame timeline
and any recorded MP4/WebM track. Runs with only a recording open directly in video mode.
Studio plays MP4 or WebM files in the run directory or its `videos/` folder.
Open Studio on loopback or through an authenticated SSH tunnel to list and play
recordings. For runs with camera frames, the first playback creates a seekable
MP4. The generated movies share a 1 GiB limit under
`.studio/video-cache/`. If it fills, stop Studio and clear the generated files
there to make room. Studio discovers runs and aliases inside the configured runs
root. To open a separate archive, select it explicitly with `evoab replay PATH`.
An archive with only an MP4 or WebM is playable and has an unverified outcome.
Studio requires the local operator connection for original camera images and raw
run files, including originals in its replay monitor. Viewers with access to
Studio can read run summaries, structured traces and resized replay previews
from the selected runs root and its discovered subdirectories.
Runs without recorded footage show an empty state.
The sidebar footer links to **模型** (provider and preset management), **评测集**
(Docker deployment, offline image import and uninstall) and **用量** (30-day
model usage overview). Every Studio action is also a command
(`evoab runs launch [--instruction TEXT]`, `evoab runs list|trace|stop`,
`evoab benchmarks list|tasks`, add `--json`); the HTTP API is at `/openapi.json`.

## Run from the command line

One `evoab run` is one episode. The split is strict:

- **The recipe says how the agent works**: what it is given (`inputs`), which
  capabilities and tools are enabled (including `move_chunk` for direct control
  and `write_code` + `run_code` for continuous code), their options, context,
  budget and loop. Change it in the YAML or for one run with `--set PATH=VALUE`.
- **The command line says which run**: benchmark, task and scene, where the
  environment and services run, which model, and where output goes.

EvoAB starts the benchmark's container for the episode and stops it afterwards.
Unset `EVOAB_ENV_URL` to select Docker when your shell provides a prepared episode URL.
An explicit `--env-url` selects a prepared benchmark episode.

```bash
evoab run --benchmark calvin --task open_drawer \
  --recipe agent --model my-model --monitor

# Direct control (move_chunk only) with delta-EEF chunks and RGB-only observations
evoab run --benchmark calvin --task open_drawer --recipe examples/recipes/direct.yaml --model my-model \
  --set inputs.depth=false --set 'roles.main.capabilities.gripper.options.chunk_representation=delta_eef'
```

| Flag | Selects |
|---|---|
| `--benchmark`, `--recipe`, `--set` | The benchmark (`libero`, `libero_pro`, `calvin` or a custom one), the method (id, directory or file), recipe overrides |
| `--task`, `--seed`, `--instruction` | The episode; task IDs are what `evoab benchmarks tasks` lists (LIBERO: `SUITE/TASK`) |
| `--env-gpu` | Which GPU the environment's container uses |
| `--sam3-url`, `--action-model-url`, `--action-model-checkpoint-sha256` | Where perception and policy services run, and which checkpoint |
| `--model`, `--reasoning-effort` | Which model preset, and its effort |
| `--verifier-model`, `--verifier-url` | Run post-episode VLM visual verification in-process with a model preset (`none` disables automatic verification), or submit to a shared verifier service |
| `--episode-timeout-s`, `--output-dir`, `--experience-dir`, `--monitor` | Wall-clock budget, outputs, live console |
| `--debug` | Verbose logs and raw model requests in the run record; never changes what the agent sees or does |
| `--validate-config`, `--print-config` | Check or print the resolved configuration offline |

`evoab run --benchmark X --help` lists everything.

**Outcomes.** Tool success, agent completion and task success are separate. The
agent ends with `finish`, which returns an acknowledgement; the environment
decides success and the agent never sees the verdict.

## Connect a robot

Studio accepts robot probes and launches from a local operator. Use the loopback
Studio URL, or an authenticated SSH tunnel terminating on the Studio host.
Set `EVOAB_STUDIO_ROBOT_URLS` to the comma-separated base URLs of prepared
services before starting Studio. Studio suggests the selected backend's default service URL and preserves a custom URL.
The default allowlist covers loopback ports 18790, 18791 and 18792. Include the
Gazebo service explicitly when using its default port 18794. The CLI and SDK use the URL selected by the
operator directly. A Studio worker reserves its episode for the local OS user across Studio configurations.
Use one operator host and user per prepared robot service for the duration of an episode.
Other hosts and direct SDK clients do not share the Studio reservation.
On hardware, each released worker claims its prepared episode instance for one
run. If it exits before remote finalization, confirm the physical robot is
stopped and prepare a fresh service instance before running another episode.
After loss or replacement of the coordinator's claim storage, treat any
still-active hardware service as previously claimed and prepare a fresh instance.

List targets with `evoab robots list`. Start the selected backend on the robot or simulation host.
Set `ENV_URL` to its episode service address as reachable from the harness.
Inspect the identity and cameras before starting the agent. A prepared service hosts one episode.
The probe returns an `episode_instance_id` specific to that service instance.
Studio pins it automatically. Pass `--episode-instance-id` to pin it in a CLI
run or set `SessionConfig.episode_instance_id` in the SDK. A replacement service
requires a fresh probe, even when it uses the same address and run ID.

```bash
evoab robots probe --robot "$ROBOT" --backend "$BACKEND" --env-url "$ENV_URL"
evoab run --robot "$ROBOT" --backend "$BACKEND" --env-url "$ENV_URL" \
  --instruction "$INSTRUCTION" --recipe "$RECIPE" --model "$MODEL"
```

The SDK accepts `SessionConfig(robot=robot, backend=backend, env_url=url, instruction=instruction)`.
A robot run with a different instruction from the prepared task preserves the scene verdict as evidence.
Its task outcome is unverified unless a matching evaluation is available.

### Launch a user-configured MuJoCo scene

In Studio, switch to **真机调试 → 仿真试跑**, pick a robot and task from the
dropdowns, and click **开始试跑**. The Studio host starts a fresh loopback
service with the profile's interpreter. The ordinary agent sees camera
observations and uses its selected tools. The run directory contains
`service.log`, native artifacts under `environment/`, and the supervisor and
deployment records. Stopping the run also stops its service. Docker benchmarks
live in the separate **标准评测集** tab. For an operator-managed robot or manual
simulator service, switch to **真机调试 → 连接真机**.

Install profiles in `~/.config/evoab/robots/<id>.toml` on the simulation host
(`$EVOAB_CONFIG_DIR/robots` when set). Refresh Studio after editing a profile.
The filename stem must match its ID. The web client only selects installed
profiles and tasks. Install evaluator scripts and configure runtime environment
variables as the host operator. Relative filenames resolve beside the TOML.
The interpreter needs this version of EvoAB, its HTTP service dependencies,
MuJoCo and working offscreen rendering.

**OpenArm example.** Prepare the official pedestal assets described in the
next section on your simulation host. Copy the example and its evaluator,
then set `runtime.python` and both `scene_xml` entries to your installation.

```bash
mkdir -p ~/.config/evoab/robots
cp examples/robot_sim/{openarm_debug.toml,eval_hooks.py} ~/.config/evoab/robots/
evoab run --robot-sim openarm_debug --task reach_left --model "$MODEL"
```

| Profile binding | Asset contract |
|---|---|
| `robot_model.arms.<name>` | One or two fixed-base serial arms. List bounded hinge joints in base-to-wrist order and their direct, unit-gear position actuators in the same order. Joint and control ranges must overlap. Poses use metres, world coordinates and radians. |
| `ee_site` | End-effector control site on the last link. Use `grasp_site_description` to describe its offset from the pinch point. |
| Gripper | List the driven finger joint first, then any fingers coupled at the same coordinate. One bounded position actuator drives the first joint. Opening is normalized between the common range endpoints, with the endpoint nearest zero closed. Set `gripper_closed` and `gripper_open` when the physical endpoints differ. |
| Cameras | Map the required `scene` camera and optional wrist cameras to named MJCF cameras. Set viewpoint and field of view to match the physical installation. `calibrated` publishes the simulated intrinsics and camera transforms. |
| Initialization | Define the named keyframe (default `home`) with joint positions and actuator controls. Choose a control period that is an integer multiple of the physics timestep. Optional `hardware_config` imports IK guards and per-arm workspace limits. |
| `tasks` | Each ID has a title, complete scene XML, instruction and optional control-step budget. MJCF includes may share the robot and meshes. For contact tasks, supply collision geometry, mass, friction, initial object poses and a camera view that lets the agent distinguish the objects and goal. The scene and keyframe determine the initial state. |

To use a physical success criterion, set `evaluator = "eval_hooks.py:check_lift"`.
At finalization the host calls `check_lift(model, data, step)` at most once; keep
the hook read-only with respect to `model` and `data` (no side effects), and return
a boolean or a dictionary with a boolean `task_success` and JSON-compatible
measurements. If the hook raises or returns an invalid value, finalization fails
and subsequent finish attempts re-raise the cached error instead of re-running
the hook. A scene without a hook records an unknown native verdict. By default EvoAB uses
the selected vision model to verify that run. Set `--verifier-model none` for
manual replay review. An overridden instruction preserves the native scene
verdict as evidence for the original task.

### OpenArm 2.0 in MuJoCo

Select `--robot openarm --backend mujoco` to run Enactic's OpenArm 2.0 on its fixed pedestal.
The `v2/pedestal/pedestal.xml` scene includes the base plate, column, chest cover
and camera mount of the official [OpenArm URDF](https://github.com/enactic/openarm_description/blob/8e9e367e9313b7752be4308a7ebd5a528dfa7d8a/assets/robot/openarm_v2.0/urdf/example/v2.urdf).
The backend loads the official bimanual MJCF, its home keyframe, seven position
drives per arm and two mirrored grippers. Both arms speak EvoAB's normal
`move` and read-only `check_move_feasibility` tools. Wrist poses use the
MJCF control sites in world metres. `capture_scene` returns synchronized,
calibrated RGB from the head (`scene`) and both wrist cameras.

On the remote Linux simulation host, prepare the model and launch one episode.
Use a new output directory and run ID for each episode.

```bash
python -m pip install -e '.[agent]' mujoco==3.3.7
git clone --no-checkout https://github.com/enactic/openarm_mujoco.git ../openarm_mujoco
git -C ../openarm_mujoco checkout --detach d06b67e74840637e1024dbeaf84336eba79aa547
MUJOCO_GL=egl python -m evoab.embody.openarm.mujoco_sim \
  --native-root ../openarm_mujoco --task stack_blocks --seed 0 --run-id openarm-stack-001 \
  --output-dir runs/openarm-stack-001-env --port 18792
```

From another terminal on that host, inspect the prepared service and run the
same built-in vision-and-tools agent used for R1 Lite. Set `MODEL` to your
configured vision model preset.
In Studio, connect to `openarm / mujoco` at `http://127.0.0.1:18792`. Choose the
vision model preset and the unified agent tool selection. The built-in agent
attaches initial camera views by default. Custom recipes control this with
roles.main.initial_observation.

Both MuJoCo backends accept `--hardware-config FILE` for `[kinematics.guards]`
and per-arm `[workspace.left]` or `[workspace.right]` bounds (`lower_m`,
`upper_m` in the arm's declared control frame). Both preview and execution require every configured
arm, including a held arm, to start inside its workspace. Use `--calibrated` or
`--no-calibrated` to select camera calibration. OpenArm includes calibration
by default, and R1 Lite defaults to RGB only.

```bash
evoab robots probe --robot openarm --backend mujoco --env-url http://127.0.0.1:18792
evoab run --robot openarm --backend mujoco --env-url http://127.0.0.1:18792 \
  --recipe agent --model "$MODEL" --set roles.main.initial_observation=true
```

With `stack_blocks`, the pedestal is fixed and the two 46 mm cubes rest on a
0.38 m table. The seed varies their initial positions. The OpenArm and R1 Lite
tasks share the same evaluator: the red cube must touch only the blue cube,
both cubes must be upright and nearly still, and the blue cube must rest at
table height. Both simulations require 10 consecutive stable control steps at
10 Hz (one simulated second). OpenArm
defaults to 1200 steps for stacking and 160 for the wrist reach tasks.

The first agent turn receives the head and both wrist images. The model uses
the shared observation and motion tools to select targets, operate the gripper
and inspect the result. The native environment supplies camera measurements,
executes commands and scores the released stack independently. Both robots
use the same 10 Hz stacking limits and guarded serial-arm IK. At 20 Hz, the
OpenArm reach task halves the allowed pose increment to preserve the speed bound.

The `reach_left` and `reach_right` tasks ask the selected wrist to rise 4 cm along world +Z while
keeping its orientation. At finish the native evaluator checks the measured
site against the goal within 5 mm and 0.05 rad. Both grippers start closed in the official home keyframe.
They report 0 closed and 1 open on either side. The kinematic preview solves the requested
waypoints within the model's joint and actuator ranges. The simulation uses
Enactic's [OpenArm MuJoCo 3.0.0 assets](https://github.com/enactic/openarm_mujoco/tree/d06b67e74840637e1024dbeaf84336eba79aa547/v2).

For a left-wrist reach check, start a fresh `reach_left` episode and exercise
the same tools with the SDK example. It measures the wrist lift
and both gripper endpoints and writes a normal EvoAB run record.

```bash
python examples/sdk/openarm_reach.py --env-url http://127.0.0.1:18792 --side left
```


### Zerith H1 in MuJoCo

The `zerith_h1` robot has a `mujoco` backend built from the H1 **Pro** model.
On the Linux simulation host, install EvoAB and MuJoCo and check out the pinned
[PhyAgentOS model and meshes](https://github.com/PhyAgentOS/adapter-robot-zerith-h1-pro/tree/caa04ebd32a4cfb8460a1426bf34d6ce08e8a78a/assets/mjcf).
The adapter adds a mobile chassis with tire and caster contacts, collision
proxies, and a table with a graspable block. No vendor hardware SDK is required.

```bash
python -m pip install -e . mujoco==3.11.0
git clone --filter=blob:none --no-checkout https://github.com/PhyAgentOS/adapter-robot-zerith-h1-pro.git ../zerith-h1-model
git -C ../zerith-h1-model sparse-checkout set --no-cone '/assets/mjcf/' '/assets/urdf/Zerith_H1_PRO.urdf'
git -C ../zerith-h1-model checkout --detach caa04ebd32a4cfb8460a1426bf34d6ce08e8a78a
MUJOCO_GL=egl python -m evoab.embody.zerith_h1.mujoco_sim \
  --native-root ../zerith-h1-model --task pick_block --run-id h1-01 \
  --output-dir ./runs/h1-01 --port 18792 --depth
```

Connect using `--robot zerith_h1 --backend mujoco --env-url http://127.0.0.1:18792`
(add that URL to `EVOAB_STUDIO_ROBOT_URLS` when using Studio). An arm move uses
the existing world-frame `targets`. To turn or drive, pass e.g.
`{"base":{"turn_rad":0.2,"forward_m":0.08}}` to `move`; positive turns are
counterclockwise and travel follows the new heading. Each call accepts up to
1.5 m of signed travel and half a turn in either direction. A torso target such
as `{"torso":{"lift_m":0.30,"pitch_rad":0.04,"yaw_rad":0.06}}` specifies absolute
joint positions. The model permits 0 to 0.8 m of lift, −0.05236 to 1.309 rad of
pitch and ±1.0472 rad of yaw. Omitted torso axes hold their measured position
within these limits. If a joint settles just past a soft limit, its hold target
is the nearest limit. Both preflight and execution check the path from the
actual measured position. Each call addresses one group. Both arms can
cooperate within the arm group.

`check_move_feasibility` accepts the same targets, samples the swept robot
collision proxies and identifies a colliding pair or violated limit. For a base
collision it reports the turn or drive phase and the fraction reached. A check leaves the
live episode untouched. `get_robot_status` reads the drive axle centre and
heading in the world frame, torso joints, and world-frame hand poses. Moving
cameras publish extrinsics at capture time. The `pick_block` task succeeds
when a gripper holds the red block at least 5 cm above its starting position.

### Galaxea R1 Lite in MuJoCo

The [R1 Lite MuJoCo adapter](../evoab/embody/r1_lite/mujoco_sim.py) serves a
prepared episode for the robot’s `mujoco` backend. It uses Galaxea's R1 Lite
URDF and meshes and fixes the base and torso. The simulator publishes three RGB
views: `scene` from the left head camera and `left_wrist` and `right_wrist` from
the D405 mounts. The cameras use the nominal head and wrist fields of view
([Galaxea hardware specifications](https://docs.galaxea-ai.com/Guide/R1Lite/R1Lite_Hardware_Introduction/)).
An unfiltered capture returns all three. A move returns the head view and the
participating arm's wrist view. Both backends report each arm's six joint
angles, end-effector pose in its declared control frame, and measured opening.
It models the end-effector at each gripper link. Real pose coordinates come
from the SDK in the frame verified for that installation. Both accept native
pose, hold and gripper commands. Neither publishes depth, camera calibration
or object poses. The episode runs until explicit finish or its step limit.
At finish, the `stack_blocks` evaluator checks whether the released red block
has rested on the blue block for the last ten control steps. A different robot
instruction keeps that score in `scene_outcome` and leaves `task_success` unverified.

Both backends support the same optional read-only `check_move_feasibility`.
Enable it in MuJoCo with `--pose-path-ik` when testing a hardware setup with
`[kinematics]` configured as described below. Leave it off when the hardware
bridge has no verified model. Pass the same hardware TOML with
`--hardware-config FILE` to apply its kinematic guards and controller joint
limits to the simulator's robot model. The check uses measured arm joints
and the nominal `move` waypoints.

On the remote Linux simulation runner, install Python 3.11 or newer and an
offscreen OpenGL provider. For example, use `libosmesa6` on Debian or Ubuntu.
From the EvoAB checkout, run the following in a dedicated Python environment.

```bash
python -m pip install -e '.[agent]' mujoco==3.3.7
git clone --filter=blob:none --sparse https://github.com/OpenGalaxea/GalaxeaManipSim.git ../GalaxeaManipSim
git -C ../GalaxeaManipSim sparse-checkout set galaxea_sim/assets/r1_lite
git -C ../GalaxeaManipSim checkout --detach abe7f5161eeaa150e6eaffdf443af5df7f23f356
MUJOCO_GL=osmesa python -m evoab.embody.r1_lite.mujoco_sim \
  --native-root ../GalaxeaManipSim --task stack_blocks --seed 0 \
  --run-id r1-lite-seed-0 --output-dir /tmp/r1-lite-seed-0 --port 18790
```

From a second terminal on the runner, connect EvoAB to the prepared episode.
Use a fresh episode ID and output directory for each run.

```bash
evoab run --robot r1_lite --backend mujoco --env-url http://127.0.0.1:18790 \
  --run-id r1-lite-seed-0 --task stack_blocks --recipe agent --model MODEL_PRESET
```

For acceptance, restart a fresh episode with the same seed and compare its
initial joint state and scene image. Use the environment client to send one
native pose step from a measured pose, for example a 1 cm translation with the
same orientation. Hold the other arm. Keep the step within 0.025 m and 0.15 rad,
check its receipt and compare the measured pose before and after the step.
Then complete a stacking episode and verify the service archives
the RGB observations and reports native `task_success: true`.

### Read-only R1 Lite kinematics

The MuJoCo pose-path check includes sampled same-arm capsule clearance. The
profile covers the arm base, six rigid arm links, and gripper body. Each
arm is checked separately. Neighbouring links and the link4–link6 wrist
pair with overlapping home-pose envelopes are excluded. Inter-arm and world collisions, gripper fingers,
wrist cameras, and carried objects are outside this profile.

Use the MuJoCo backend’s `kinematics_check` task to test reachability from an all-zero joint state.
It loads the R1 Lite model with grasp sites between the fingertips, with the base and torso fixed
and both arm and gripper joint positions set to zero. The scene contains only
the robot. Each `check_move_feasibility` call starts from that zero state and reports
whether the nominal pose waypoints have an IK solution. The service offers
state and RGB observations and accepts no motion commands.

Use the Python environment and pinned Galaxea assets from the preceding simulation setup. Start a
separate service and connect to it as an R1 Lite robot target.

```bash
MUJOCO_GL=osmesa python -m evoab.embody.r1_lite.mujoco_sim \
  --native-root ../GalaxeaManipSim --task kinematics_check \
  --run-id r1-lite-ik --output-dir /tmp/r1-lite-ik --port 18791
```

Leave the service running and start the client in a second terminal.

```bash
evoab run --robot r1_lite --backend mujoco --env-url http://127.0.0.1:18791 \
  --run-id r1-lite-ik --task kinematics_check --recipe agent --model MODEL_PRESET
```

Give the session a pose target in world coordinates. Each check keeps the
robot in the zero state for the next query.

### Galaxea R1 Lite hardware

The [R1 Lite hardware adapter](../evoab/embody/r1_lite/adapter.py) uses Galaxea's
ROS 2 Humble pose controller, arm and gripper feedback, and compressed RGB
cameras. In a prepared episode, the EvoAB `move` tool controls arm pose and
supports grasping, releasing, and holding in place. It uses the
SDK's end-effector origin in one fixed control frame. Keep the torso and
chassis fixed. See Galaxea's [motion control interface](https://docs.galaxea-dynamics.com/R1Lite/en/docs/2026/software_interface/r1lite_motion_control/)
and [driver interface](https://docs.galaxea-dynamics.com/R1Lite/en/docs/2026/software_interface/r1lite_driver/).

Run the service on the SDK host. Install EvoAB in its Python 3.11+ environment
and source the ROS 2 Humble and installed Galaxea SDK overlays in the same
shell. The service starts a local child under the SDK's Python 3.10 to use
`rclpy`. Pass `--ros-python` if the sourced SDK uses a different interpreter.
Bring up the official **pose** controller in SDK target-topic mode and make
sure it is the controller for both arms. Verify the robot has one command
source and that the operator can stop it through the hardware controls.

Create a TOML file with the installed `sdk_version` and fixed `frame_id`.
To limit an arm's end-effector position, add `[workspace.left]` or
`[workspace.right]` with both `lower_m` and `upper_m` XYZ arrays in meters
in `frame_id`. Omit the section for each arm that needs no EvoAB XYZ limit.
Before dispatch, the adapter checks each configured arm's measured and target
positions, including the measured position of an arm holding still. The
per-step translation and rotation limits apply to both arms in every configuration.

Set `feedback_frame_id` if the SDK uses a different header label
for that **same** frame, including an empty label when the frame has been
verified separately. Override `scene_topic` if the compressed head RGB topic
differs on the installed SDK. For installed wrist cameras, add their RGB topics
under `[wrist_topics]`. Omit sides without a camera. Run the read-only probe
to check that the configured views and the robot state arrive together.

```toml
[wrist_topics]
left = "/hdas/camera_wrist_left/color/image_raw/compressed"
right = "/hdas/camera_wrist_right/color/image_raw/compressed"
```

To enable per-step IK and expose `check_move_feasibility` on hardware, add the
installed robot's calibrated, expanded URDF to the hardware configuration.
EvoAB reads the arm geometry and joint limits directly from the URDF and
checks waypoints using NumPy, which is included in the base installation.
The path is relative to the TOML file unless absolute.

```toml
[kinematics]
urdf = "r1-installed.urdf"
base_link = "sdk_reference_link"
tip_links = { left = "left_sdk_tip", right = "right_sdk_tip" }

[kinematics.guards]
max_joint_delta_rad = 0.35
min_jacobian_ratio = 0.01
```

Use the URDF link aligned with `frame_id` and the two links at the origins
reported by the SDK's end-effector pose topics. Each chain from that base
must contain the six SDK arm joints in feedback order, named
`left_arm_joint1` through `left_arm_joint6` and their right-arm counterparts,
with calibrated joint limits. Model shared mounts as fixed at their measured
deployment pose. The hardware probe checks that forward kinematics agrees with
measured SDK poses to within 5 mm and 0.05 rad. The service repeats that
comparison before each check and rejects a start that drifts by more than
1 mm or 0.01 rad in pose, or 0.01 rad in any arm joint.

The values above are the default software thresholds. Set controller position
limits under `[kinematics.guards.controller_joint_limits_rad]`, keyed by SDK
joint name with a `[lower, upper]` array in radians for each override. EvoAB
intersects these ranges with the URDF and rejects probes or launches with
unknown joints or empty intersections. A measured joint outside its configured
controller range blocks the step.

The read-only tool accepts the same arguments as `move` and reports the first
failing arm and zero-based waypoint. Each moving waypoint must have an IK
solution within the effective limits and within `max_joint_delta_rad` of its
seed on every joint. The solver checks the smallest-to-largest singular-value
ratio of its Jacobian at the start and solution, with angular rows scaled by
0.2 m/rad. A ratio below `min_jacobian_ratio`, or a change of determinant
sign between the two configurations, rejects the transition. A stationary
hold can retain its pose at a singularity.

With calibrated kinematics, hardware `move` also checks each individual step
from fresh measured joints before publishing either arm or gripper target.
A refusal returns `accepted=false` and `execution_outcome="none"` for that
step. Earlier accepted steps may already have moved the robot. The actor can
request a whole-path preview separately. Galaxea still chooses the executed
joint trajectory for each accepted pose.

On hardware with the stock R1 Lite link geometry, set
`capsule_self_collision = true` in `[kinematics]` to enable the same capsule
profile for `check_move_feasibility`. The calibrated URDF must provide the
arm base, six moving links, and gripper body frames on each chain. A sampled
overlap is reported with `self_collision`, the link pair, signed clearance,
and the fraction of the failed waypoint segment. The hardware execution
check continues to use its existing kinematic guards.


```bash
python -m evoab.embody.r1_lite.server --hardware-config r1-lite.toml --probe
```

After verifying the measured pose, gripper and RGB feedback and the work
area, an operator can start a supervised episode.

```bash
python -m evoab.embody.r1_lite.server --hardware-config r1-lite.toml --enable-motion \
  --instruction "Your tabletop task" --run-id r1-episode-1 --output-dir runs/r1-episode-1
```

Leave the service running and start the client in a second terminal.

```bash
evoab run --robot r1_lite --backend hardware --env-url http://127.0.0.1:18790 \
  --run-id r1-episode-1 --recipe agent --model MODEL_PRESET
```

A successful step receipt confirms publication and fresh measured feedback.
Higher-level motion tools check pose arrival against that feedback. If
publication might have occurred and feedback fails, the service reports
uncertain execution and blocks subsequent motion for the episode. Resolve
that state at the robot before starting a new episode. SDK topics do not give
this adapter per-command acknowledgements or a confirmed stop. The adapter
leaves native task success unknown until an evaluator is provided.

### OpenArm 2.0 + FW-mini mobile manipulation in MuJoCo

The ROS-free mobile-manipulation MuJoCo backend (`openarm_mobile / mujoco`)
mounts the bimanual OpenArm 2.0 arms on a planar FW-mini chassis with a
calibrated head ZED RGB-D camera (`scene`) and dual wrist RGB cameras
(`left_wrist`, `right_wrist`), coexisting alongside the fixed-pedestal
`openarm / mujoco` backend. Point `--assets-root` (or `OPENARM_ASSETS_ROOT`)
at a directory containing `openarm_v2.0/`:

```bash
python -m evoab.embody.openarm.mobile_mujoco_sim \
  --assets-root /path/to/assets \
  --task approach_and_stack \
  --run-id openarm-mobile-sim-1 \
  --output-dir runs/openarm-mobile-sim-1
```

Available tasks are `approach_and_stack`, `tabletop_manipulation`, `reach_left`,
and `reach_right`. Connect via Studio (**Connect external robot service…** →
`openarm_mobile` / `mujoco`) or the CLI (`evoab run --robot openarm_mobile
--backend mujoco --env-url http://127.0.0.1:18795 ...`).

### OpenArm 2.0 + FW-mini physical chassis hardware

The physical chassis backend (`openarm / hardware`) drives the YHS FW-mini
omnidirectional base directly over Linux SocketCAN with pure Python (no ROS 2
required). It supports `GEAR_FOUR_WHEEL_STEER` (6) for forward/turn motion,
`GEAR_CRAB` (8) for lateral motion with automatic `GEAR_PARK` (1) transitions,
and passive decoding of `ctrl_fb` (`0x18C4D1EF`), `io_fb` (`0x18C4DAEF`),
wheel steering angles (`0x18C4DCEF`/`0x18C4DDEF`), and BMS voltage/SOC
(`0x18C4E1EF`/`0x18C4E2EF`). Arms remain disabled (`arms=[]`) and isolated from
`openarm_l` / `openarm_r`.

**1. Bring up the chassis SocketCAN interface (CAN 2.0B, 500 kbps):**

```bash
sudo ip link set can0 type can bitrate 500000
sudo ip link set can0 up
timeout 2 candump -n 10 can0   # Expect 18C4D1EF / 18C4DAEF frames
```

**2. Prepare a local TOML config** from
`evoab/embody/openarm/hardware.example.toml` (keep machine-local files
untracked). Set `can_interface = "can0"`, start with conservative velocity
limits (for example `max_linear_mps = 0.05`, `max_angular_radps = 0.436`), keep
`stall_timeout_s = 4.0` so the four steering wheels have time to unpark from
`±54.4°`, and choose `[camera].backend`:
- `"none"` for chassis-only `move_base` testing (`capture_scene` and depth
  navigation tools are hidden automatically);
- `"opencv"` for USB RGB preview (`device_index` accepts an integer index or a
  `/dev/v4l/by-id/...` path; requires `opencv-python-headless`);
- `"zed"` for calibrated Stereolabs ZED RGB-D (`get_base_clearance` and
  `navigate_to`; requires USB 3.0 and `pyzed`).

**3. Physical pre-flight checklist and read-only `--probe`:**
- Clear 1–2 m around the chassis and keep cables away from the wheels.
- **Unplug the manual charger** (`chassis_charger_connected: false`; FW-mini
  locks wheel motion while the charger is connected).
- Release E-stop (`chassis_estop: false`) and switch RC toggle 5 down to
  **Command mode** (`chassis_rc_mode: false`), keeping the RC transmitter in
  hand to flip toggle 5 up for immediate manual override.

```bash
python -m evoab.embody.openarm.hardware \
  --hardware-config hardware.local.toml --probe
```

**4. Start a supervised episode (`--enable-motion`) and connect Studio:**

```bash
# Terminal 1 (robot host): start one supervised episode (Ctrl+C sends GEAR_PARK)
python -m evoab.embody.openarm.hardware \
  --hardware-config hardware.local.toml \
  --enable-motion \
  --host 127.0.0.1 --port 18791 \
  --run-id openarm-hw-1 \
  --output-dir /tmp/openarm_hw_1

# Terminal 2 (robot host): start loopback Studio (requires evoab[agent])
evoab studio --host 127.0.0.1 --port 8080
```

For remote operators, open an authenticated loopback tunnel from your local
machine (`ssh -L 8080:127.0.0.1:8080 user@<robot-host>`) and open
`http://127.0.0.1:8080/`. In Studio, connect `openarm` / `hardware` at
`http://127.0.0.1:18791`, probe the service, and run a bounded instruction
(for example `Use move_base with dx_m=0.10, profile="standard", max_steps=80 to
move forward 10 cm, verify reached=true and stop_confirmed=true, then call
finish.`). Each `--enable-motion` server owns one episode: after `finish`, press
`Ctrl+C` in Terminal 1 and start a fresh server before probing again in Studio.

Run the offline hardware protocol and safety regressions without touching real
hardware:

```bash
python -m unittest scripts/validation/openarm_hardware.py -v
```

## Methods and recipes

Everything in EvoAB is a tool inside one unified agent session. The single
built-in method `agent` (`evoab/methods/agent/method.yaml` + `CARD.md`) enables
all default capabilities (`scene`, `gripper`, `code`, `episode`).
Narrowing its tools produces every classic robotics paradigm directly, as shown
in [`examples/recipes/`](../examples/recipes/):

| Pattern | Enabled tools | What the model does |
|---|---|---|
| Unified agent (`agent`) | `scene`, `gripper` (`move`, `move_chunk`), `code` (`write_code`, `run_code`), `episode` (`finish`) | Freely mixes visual perception, pose targets, action chunks and persistent Python programs |
| Direct control (`examples/recipes/direct.yaml`) | `move_chunk` only (or `move` only) | Emits action chunks directly; Step 0 camera images are auto-attached and the episode stops cleanly on `state.ended` |
| Continuous code (`examples/recipes/code.yaml`) | `write_code`, `run_code`, `finish` | Incrementally writes/edits scripts in `<run_dir>/scratch/` (`main.py`) and runs them in one persistent Python session connected to `robot.tools.*` |
| Policy (`examples/recipes/policy.yaml`) | `scene`, `hybrid` (`actor_act`), `episode` | Delegates subtasks to a VLA/WAM actor service as a tool |

A recipe has **inputs**, one or more **roles** and the **loop** connecting them.

```yaml
id: tools_and_policy
label: Tools and a VLA policy
inputs: {depth: false}                 # optional; null keeps the environment's default
roles:
  main:
    capabilities:
      - {id: scene, tools: [view_env_state, capture_scene], options: {segmentation: false}}
      - {id: hybrid, tools: [actor_act], options: {review: false}}
      - episode
    max_turns: 0
loop: {entry: main}
execution: {return_mode: immediate}
```

| Part | Settings |
|---|---|
| `inputs` | `depth` (applied when EvoAB starts the environment) |
| Role `capabilities` | Tool modules, optionally narrowed (`tools`) and configured (`options`); `{id: X, optional: true}` is skipped where missing. `gripper` provides `move`, `move_chunk` (`chunk_representation`: `abs_eef`\|`delta_eef`\|`joint_abs`, `chunk_horizon`, `chunk_step_limits`) and optional `check_move_feasibility`; `code` provides `write_code` and `run_code`; `scene` has `segmentation` (SAM3 for `locate`); `hybrid` has `binding` and `review` |
| Role `prompt`, `max_turns`, `brain`, `initial_observation` | Method instructions, turn budget, optional model preset/effort, and whether Step 0 visual observation is injected into turn 1 (auto-enabled when no observation or code tool is exposed) |
| `loop` | Entry role; `episodes.repeat`, `carry: [programs]`, `keep: success\|always` |
| `execution` | Return mode, resource scheduling, replanning ([architecture](architecture.md#scheduling)) |

Change any value in a copy of the YAML, or for one run with `--set` and the
value's dotted path; capabilities are addressed by id and values are read as YAML:

```bash
--set 'roles.main.capabilities.gripper.options.chunk_representation=delta_eef'
--set 'roles.main.capabilities.gripper.options.chunk_horizon=[8,16]'
--set 'roles.main.capabilities.gripper.tools=[move_chunk]'
--set inputs.depth=false
```

**Your own tools.** A Python function marked `@tool` is an agent tool: the
docstring is the description the model sees, type hints are the arguments, and
the first parameter, `robot`, calls the episode's other tools. Select the file
with the `user_tools` capability; it works with any environment and tool set.

```python
from evoab import tool
from evoab.envs.protocol.pose import quaternion_to_rpy

@tool
def lift_by(robot, arm: str, height_m: float = 0.05) -> str:
    """Raise one arm's grasp site straight up by height_m metres, keeping its orientation."""
    pose = robot.view_env_state()["state"]["arms"][arm]["control_pose"]   # position + wxyz quaternion
    x, y, z = pose["position"]
    robot.move(targets=[{"arm": arm, "pose": [x, y, z + height_m, *quaternion_to_rpy(pose["quaternion"])]}])
    return "lifted"
```

```yaml
capabilities: [scene, gripper, episode, {id: user_tools, options: {file: my_tools.py}}]
```

A tool returns text, a dict, a PIL image or `(text, [images])`; a failing inner
call reaches the model as this tool's error. See `examples/tools/lift.py`.

`delegate` exposes other roles as `delegate_<role>(instruction)`: the role runs
with its own brain and tools against the same episode and returns a
report. Validation is offline and strict: unknown fields, unreachable roles and
missing capabilities fail before anything starts.

```bash
evoab methods list --benchmark calvin         # ids and where each method.yaml lives
evoab methods components --benchmark calvin
evoab methods validate ./my_method.yaml --benchmark calvin
```

**Add a method**: copy `evoab/methods/agent/method.yaml` or an example recipe,
choose capabilities and tools, put instructions in `prompt.append`, record the
paper in `references`, validate against every target benchmark, run one episode
and check `recipe.json`, `effective_prompt.md`, and `prompt_sections.json`. Run
it with `--recipe ./my_method.yaml` or add a root with `EVOAB_METHODS_DIR`. If
it needs something missing, add a capability
([architecture](architecture.md#extend-evoab)), never special-case the method.

For a prepared episode that supports live robot state, the `scene` capability
exposes `get_robot_status`. It reads named joint angles in radians, end-effector
poses with their control frames, normalized gripper openings, and a measurement
timestamp. It captures no images and advances no action steps. LIBERO,
LIBERO-PRO, CALVIN, and R1 Lite support the tool. Hardware feedback that fails
the configured freshness checks returns an error. Use `view_env_state` to read
a saved record. Generic Gym manifests currently expose recorded observations.

The `move` tool also supports stationary arm and gripper operations. To hold all
arms, call `move` with optional `steps` and no targets. To grasp or release,
provide `targets` with the arm name and `gripper: "close"` or
`gripper: "open"`, leaving out the pose. For example,
`{"targets":[{"arm":"left","gripper":"open"}],"steps":6}` opens the left
gripper while holding both arms. The controller resolves held poses at dispatch
on the R1 Lite hardware service. Existing recipes and SDK calls should replace
standalone `grasp`, `release`, and `hold` calls with these `move` arguments.

## Results

Runs default to `$EVOAB_RUNS_ROOT` or `~/evoab-runs`. Studio, the CLI and
the verifier use this root. If you choose another root with `--output-dir`,
start the verifier with the same `--runs-root` or set `EVOAB_RUNS_ROOT` for
both processes. Episodes that carry experience reserve their experience
directory until they finish. Choose separate `--experience-dir` paths when
running them in parallel.

The append-only
`trajectory.jsonl` holds run events, the native outcome, execution timing, and the verification verdict.
Read token counts from the run's `llm_calls.jsonl`. Each provider attempt
writes one row, including retries, compaction, Direct action inference,
delegated roles, chunk review, observation prompts and later verifier calls.
If an OpenAI-compatible endpoint rejects Responses and the client falls back to
Chat Completions, the rejected request and successful request each have their own timing.
The global nanobot usage store continues to record the final result of the negotiated call.
`RunResult.usage`, the CLI and Studio derive current totals from these rows.
OpenAI-compatible Chat Completions and Responses retain explicitly reported reasoning tokens,
including streamed responses. Other transports use the breakdown exposed by their adapter. An unexplained difference
between the total and the reported parts remains unclassified. Studio groups
usage by the model that handled each attempt, including delegated work.
The ledger's `preset` and the SDK's `usage_by_role_preset` identify the preset
selected for the role. When a fallback serves a request, its tokens stay in
that entry-preset group. The ledger's `provider` and `model`, and Studio's
per-model breakdown, identify the provider and model that actually served it.
Model timings sum physical attempt durations for each model, role, or phase.
Across overlapping calls, the overall `llm_s` counts wall time once. The
`other_s` field is active episode time outside measured model, tool and
available telemetry intervals.
Group by `role` or `phase` to separate execution costs from verification.
Accounting assumes a trusted run directory. Processes with write access can change these files.
New call ledgers are owner-writable. Run the verifier as the episode's service account
or grant it read and write access to both the ledger and trajectory. If the ledger
does not exist yet, the verifier also needs permission to create it in the run
directory, or the episode owner can create it first and grant that access.
A verifier whose ledger write fails attempts to record a receipt ID in the sealed trajectory.
Its verdict also identifies writes still pending at completion.
The totals stay marked incomplete until the corresponding calls become readable.
If neither file can accept a write and the verifier process exits, the archive cannot
report that lost attempt. An ordinary model call still pending in memory when
the runner exits can also be absent without a receipt. Finish pending verifications before rolling back to a
version that does not recognize post-seal accounting receipts.
Each `agent/rounds.jsonl` entry records iteration, model, tool and queue
timings. If a scheduler event is missing, the corresponding per-tool duration
is unknown (`null`). Overall tool and queue totals cover the measured intervals.
`tool_timing_complete` reports whether both were available for every recorded tool.
Repeated recipes write a sequence summary of the outcomes, usage
and timing observed at completion. Each sequence keeps its own copy under
`.sequences/` in the runs directory. The root-level `sequence_summary.json`
contains the most recently completed sequence.
Each new record begins with a readable
English `label`, such as `Tool · move · Receipt` or `Verification Result`.
The `type` field identifies the event schema. For `AgentActivity`, the original
activity title is stored as `activity_label` in new records. Older runs may
store it in `label`. The directory also contains `recipe.json`,
`effective_prompt.md`, `prompt_sections.json`, `tools.json`, and
`initial_observation.json` (the three-layer static prompt, registered tools,
and Step 0 observation), `scratch/` for continuous `write_code`/`run_code`
workspace scripts, content-addressed `images/` and
`artifacts/` when the harness persists artifacts (managed simulation camera
samples live under `environment/images/` and `environment/artifacts/`), and
`roles/NNN_<role>/` for delegations. `evoab replay "${EVOAB_RUNS_ROOT:-$HOME/evoab-runs}"`
replays saved runs in the browser without a model.

To exercise the verifier transport, start the stub in a separate terminal with
a shared directory containing the session files and environment image archive.

```bash
python -m evoab.servers.verifier.server --port 18780
```

Add `--verifier-url http://127.0.0.1:18780` to `evoab run`, or set
`SessionConfig.verifier_url` in the Python SDK. This option uses the EvoAB
Session lifecycle. Use the same absolute filesystem paths on the service hosts.
Restart the benchmark container after updating the mounted EvoAB checkout so
its environment service publishes recorded image paths. For a wheel-based
runtime, rebuild with the updated wheel. Each `observation_sampled` row in `trajectory.jsonl` identifies its
native step, capture time, snapshot manifest and per-camera PNG paths.

The stub exercises queueing, file access, durable append and completion
acknowledgement. Its `verification.backend` is `stub` and its placeholder
verdict is `insufficient_evidence`. The native evaluator supplies the task
score. `--verifier-timeout-s` defaults to 30 seconds. When completion cannot
be confirmed, the run reports a nonzero exit code. Inspect `trajectory.jsonl` for
the latest persisted verification status. A queued job can finish after the
request times out.

For visual verification, configure a preset for a hosted model API that accepts
text and image inputs. The worker uses the provider URL, model ID and credentials
from EvoAB's model configuration. Install the agent extra in the worker's
environment. For a preset named `verifier-api`, start the worker as follows.
See [Models](#models) for provider and preset setup.

```bash
python -m evoab.servers.verifier.server --model-preset verifier-api
```

The worker sends the API the task, native outcome summary, up to 32 execution
events, and every PNG from every recorded camera group in native-step order.
The approximately 400 ms cadence comes from the simulation environment. For
long episodes the worker carries cited observations from one request into the
next. The final request produces the verdict. By default each request carries
up to four groups and twelve images. Adjust the per-request limits with
`--max-camera-groups` and `--images-per-request`. The worker splits large
groups across requests so every view is included.
It appends the verdict and cited event references to `trajectory.jsonl`.
The model can return an empty list of event citations. The worker still records
the diagnosis with a reference to the native verdict and acknowledges completion.
A boolean native verdict determines the score. When `task_success` is null or
absent, the worker skips model analysis and records `backend: skipped` and
`result: insufficient_evidence` in the completed verification.
Set the Session's `--verifier-timeout-s` to cover queueing and the API response time.

## Python SDK

```python
from evoab import AgentConfig, SessionConfig, run

result = run(SessionConfig(
    benchmark="calvin", env_url="http://127.0.0.1:18760",
    recipe="agent",
    recipe_overrides={"roles.main.capabilities.gripper.options.chunk_representation": "delta_eef"},
    agent=AgentConfig(model="my-model"),
))
print(result.task_success, result.usage, result.timing)
```

`Session(SessionConfig(...))` gives direct access to the episode's tools;
`pull_image(ImageConfig(benchmark=...))` and `deploy(DeploymentConfig(...))` pull a benchmark image and start its container. Examples are in
[`examples/sdk/`](../examples/sdk/).
