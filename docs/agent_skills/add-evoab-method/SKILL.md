---
name: add-evoab-method
description: Add or reproduce an agent method in EvoAB as a recipe selecting capabilities and tools. Use when asked to implement, reproduce or compose a robot-agent method (tool orchestration, direct action chunks, continuous code as policy, multi-role delegation, cross-episode iteration) in this repository.
---

# Add an EvoAB method

Everything in EvoAB is a tool inside one unified agent session. `evoab/methods/`
holds only the unified built-in `agent` method; paper reproductions and custom
configurations are recipe files (see `examples/recipes/`). Read the
"Methods and recipes" section of `docs/guide.md` and the "Components" section
of `docs/architecture.md` before starting.

## Steps

1. Map the paper onto recipe axes. For each agent role decide:
   - capabilities and tools: `skills`, `scene`, `gripper` (`move`, `move_chunk`,
     optional `check_move_feasibility`), `code` (`write_code`, `run_code`),
     `hybrid` (`actor_act`), `episode` (`finish`), `user_tools`, `delegate`,
     `observation` (`evoab methods components --benchmark X`);
   - direct control is expressed by keeping only `move_chunk` (or `move`) and
     setting `gripper.options.chunk_representation` (`abs_eef`, `delta_eef`,
     `joint_abs`); continuous code policies use `code` (`write_code` + `run_code`);
   - brain: an optional model preset and effort per role (every role runs on
     EvoAB's built-in agent).
   Multiple agents become roles connected with `delegate`. Cross-episode learning
   becomes `loop.episodes` with `carry: [programs]` or `[skills]`.
2. Copy `evoab/methods/agent/method.yaml` or the closest example recipe into a new file.
3. Write method instructions in `prompt.append` or `prompts/*.md`. Do not edit
   integration prompts for a method.
4. Validate: `evoab methods validate <file> --benchmark <each target>`.
5. Check the composition offline:
   `PYTHONPATH=. python scripts/validation/recipe_composition.py` and
   `PYTHONPATH=. python scripts/validation/tool_composition.py`.
6. Record the paper and code links in `references`, and the paper's setting,
   what is reproduced and known differences as comments in the recipe.

## When the recipe cannot express the method

- New robot operation → a tool family in `evoab/tools/<family>/` and a
  `ToolModule` published by the integrations that support it.
- New action chunk format → a `Representation` in `evoab/tools/gripper/chunks.py`.
- New loop structure → extend `evoab/recipe/` (schema, compiler) and the
  session's role runner with tests; do not special-case a method id anywhere.

Never put credentials or machine paths in recipes.
