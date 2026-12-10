<div align="center">

<h1>EvoAB</h1>

<b>Evolving Agents with Bodies</b><br>
An open framework for building, reproducing and composing robot-use agents

[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue)](pyproject.toml)
[![Status: pre-alpha](https://img.shields.io/badge/status-pre--alpha-orange)](https://github.com/Elvin-yk/EvoAB/issues/34)
[![Docs](https://img.shields.io/badge/docs-guide-green)](docs/guide.md)
[![Task board](https://img.shields.io/badge/tasks-open%20board-purple)](https://github.com/Elvin-yk/EvoAB/issues/11)

</div>

> The `stable` branch focuses on functional stability and architectural design.
> Use a tagged issue to propose bringing a change from `main` to `stable`.
> Maintainers review and merge pull requests to `main`.

**EvoAB turns any LLM-agent robotics method into a short YAML recipe** that runs
on any model, in any supported simulator, and composes freely
with other methods. What [StarVLA](https://github.com/starVLA/starVLA) is for
VLAs, EvoAB aims to be for robot agents.

Robot-use agents keep a frozen general-purpose model and differ in the harness
around it. EvoAB makes that harness out of shared parts:

- **Everything is a tool.** Motion (`move`), direct action chunks (`move_chunk`),
  continuous code authoring & persistent execution (`write_code`, `run_code`),
  perception (`locate`), VLA/WAM policies (`actor_act`), and your own Python
  functions (`@tool`) all live inside one unified agent session. Turning off
  all other tools and keeping only `move_chunk` (or `move`) yields direct control
  automatically; keeping `write_code` + `run_code` yields continuous Code as Policies.
- **Clean 3-layer static prompt.** After environment deployment, EvoAB assembles
  a static system prompt across three layers (**Benchmark**, **Embodiment**,
  **Sensors**, plus concise notes scoped only to enabled tools) before capturing
  the Step 0 visual observation. User messages carry only the user instruction.
- **The recipe is the method.** Inputs, roles, capabilities, enabled tools,
  budgets and experience across episodes live in one YAML file; the command line
  only picks the run.
- **Same environments for everyone.** Benchmarks run in their published Docker
  images with native scoring; EvoAB's code is mounted, never baked in, and the
  agent never sees the verdict.

```mermaid
flowchart LR
    R["recipe<br/>unified tool selection"] --> A["Built-in agent<br/>+ model preset"]
    A -- "tool calls" --> T["Tools<br/>move · move_chunk · write_code/run_code · perception · policy · @tool"]
    T --> E["Environment<br/>Docker simulator"]
```

## News

- **2026/12** Everything is a tool: merged `tools`, `code` and `action` into one unified `agent` method (`move_chunk` for direct control, continuous `write_code` + persistent `run_code` for code policies) with a clean 3-layer static prompt assembled before Step 0 observation.
- **2026/11** One agent: every method runs on the built-in agent over your model presets.
- **2026/11** Your own tools: decorate a Python function with `@tool` and select it in a recipe.
- **2026/11** Benchmarks run in published images only (LIBERO, LIBERO-PRO, CALVIN); code changes never rebuild an image.

## Quickstart

Linux, [uv](https://docs.astral.sh/uv/), Docker and an NVIDIA GPU with the NVIDIA Container Toolkit.

```bash
git clone https://github.com/Elvin-yk/EvoAB.git && cd EvoAB
uv venv -p 3.11 && source .venv/bin/activate          # uv fetches Python 3.11 if missing
uv pip install -e '.[agent]'

export MY_API_KEY=...                                  # any OpenAI-compatible endpoint
evoab models add-provider "My API" --base-url https://host/v1 --key-env MY_API_KEY
evoab models add-preset my-model --provider my_api --model MODEL_ID

evoab images pull libero                              # AllenAI's LIBERO image + EvoAB's dependencies, once
evoab benchmarks tasks libero                         # 5 suites, 130 tasks: what each suite tests
evoab benchmarks tasks libero --suite libero_spatial  # its 10 task IDs (SUITE/TASK)
evoab run --benchmark libero --recipe agent --model my-model \
  --task libero_spatial/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate
evoab replay "${EVOAB_RUNS_ROOT:-$HOME/evoab-runs}"                              # step through what the agent saw, did and spent
```

Or paste this into a coding agent on the target machine:
*Install EvoAB by following the "Install" section of https://github.com/Elvin-yk/EvoAB/blob/main/docs/guide.md; ask me before any sudo.*

## Try these

| Command | What it does |
|---|---|
| `evoab run --benchmark calvin --task open_drawer --recipe agent --model my-model` | Unified agent with all default robot, perception and code tools |
| `… --recipe examples/recipes/code.yaml` | Continuous code authoring (`write_code`) and persistent execution (`run_code`) |
| `… --recipe examples/recipes/direct.yaml` | Direct action-chunk control (`move_chunk` only, auto Step 0 observation) |
| `… --set 'roles.main.capabilities.gripper.options.chunk_representation=delta_eef'` | Switch `move_chunk` to stepwise delta-EEF representation |
| `… --set inputs.depth=false` | Same method, RGB-only observations |
| `… --recipe examples/recipes/policy.yaml` | A VLA policy as one more tool (`actor_act`) |
| `evoab benchmarks tasks calvin` | Tasks with their instruction and step limit |
| `evoab methods list` | Built-in and custom methods and where each `method.yaml` lives |

## Methods

EvoAB ships one unified built-in method (`agent`, `evoab/methods/agent/method.yaml`)
where every capability is a toggleable tool. Narrowing its tool list produces
classic robotics paradigms directly—no separate loops or method branches:

| Pattern | Enabled tools | What the model does |
|---|---|---|
| Full agent (`agent`) | `scene`, `gripper`, `code`, `episode` | Freely combines perception, pose moves, action chunks and persistent Python code |
| Direct control ([`direct.yaml`](examples/recipes/direct.yaml)) | `move_chunk` only (or `move` only) | Emits action chunks directly from Step 0 + returned camera images |
| Continuous code ([`code.yaml`](examples/recipes/code.yaml)) | `write_code`, `run_code`, `finish` | Incrementally builds scripts in one episode workspace and runs them in one persistent Python session |
| Policy / RAX / minimal | [`policy.yaml`](examples/recipes/policy.yaml), [`code_iterate.yaml`](examples/recipes/code_iterate.yaml), [`clean.yaml`](examples/recipes/clean.yaml) | VLA policy tool (`actor_act`), cross-episode program memory, or minimal observation + motion |

## Environments

| Environment | Robot | Notes |
|---|---|---|
| LIBERO · LIBERO-PRO | Panda, MuJoCo | Standard and robustness suites; policy tool (StarVLA) on LIBERO |
| CALVIN | Panda, PyBullet | One task per episode; policy tool (StarVLA) |
| Your own | Any | Name your Docker image in a manifest |

Policy and SAM3 services are yours to start; pass `--action-model-url` or `--sam3-url`.
Preparing each environment: [benchmarks](docs/benchmarks.md).

## Documentation

[Guide](docs/guide.md) (install, models, running, recipes, results, SDK) ·
[Architecture](docs/architecture.md) (how it is built and extended) ·
[Benchmarks](docs/benchmarks.md) (preparing environments) ·
[AGENTS.md](AGENTS.md) (rules for contributors and coding agents)

## Contributing

Work is posted as issues on the [task board](https://github.com/Elvin-yk/EvoAB/issues/11);
anyone can claim one. Decisions are collected in
[#42](https://github.com/Elvin-yk/EvoAB/issues/42). Read [AGENTS.md](AGENTS.md),
develop with `uv pip install -e '.[dev,agent]'`, and open pull requests against
`main` that link their issue.

## License

MIT. Third-party code, assets and models keep their own licenses; each
benchmark package's `container.toml` and `deployment.toml` pin its upstream images and sources.
