"""CPU checks for recipes: validation, multi-role delegation, move_chunk, continuous code, experience and graphs.

Run from a checkout with PYTHONPATH=. python scripts/validation/recipe_composition.py.
No robot, model or perception services are started; environments and models are fixtures.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tool_composition import assembled, config, surface  # noqa: E402

from evoab.recipe.compiler import compile_recipe  # noqa: E402
from evoab.recipe.graph import annotate_with_trace, recipe_graph  # noqa: E402
from evoab.recipe.methods import get_method, list_methods  # noqa: E402
from evoab.recipe.schema import Recipe, read_recipe_file, with_overrides  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "recipes"
from evoab.envs import load_integration  # noqa: E402


def recipe(**roles) -> dict:
    return {"id": "fixture", "label": "Fixture", "roles": roles, "loop": {"entry": next(iter(roles))}}


def delegation_recipe() -> Recipe:
    data = recipe(
        planner={
            "capabilities": [
                {"id": "scene", "tools": ["view_env_state", "capture_scene"]},
                "episode",
                {"id": "delegate", "options": {"roles": ["controller"]}},
            ],
            "prompt": {"append": "Split the task into sub-goals and hand them to the controller."},
        },
        controller={
            "capabilities": [{"id": "gripper", "tools": ["move_chunk"]}],
            "initial_observation": True,
            "max_turns": 6,
        },
    )
    data["execution"] = {"return_mode": "immediate"}
    return Recipe.model_validate(data)


class RecipeValidation(unittest.TestCase):
    def test_structure_errors(self):
        cases = {
            "not reachable": recipe(main={"capabilities": ["scene"]}, spare={}),
            "unknown role": recipe(main={"capabilities": [{"id": "delegate", "options": {"roles": ["ghost"]}}]}),
            "back to the loop entry": recipe(
                main={"capabilities": [{"id": "delegate", "options": {"roles": ["sub"]}}]},
                sub={"capabilities": [{"id": "delegate", "options": {"roles": ["main"]}}]},
            ),
            "at most once": recipe(main={"capabilities": ["scene", "scene"]}),
        }
        for message, data in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                Recipe.model_validate(data)
        data = recipe(main={"capabilities": ["scene"]})
        data["loop"]["episodes"] = {"carry": ["programs"]}
        with self.assertRaisesRegex(ValueError, "entry role's code capability"):
            Recipe.model_validate(data)
        data["loop"]["episodes"] = {"carry": ["skills"]}
        with self.assertRaisesRegex(ValueError, "programs"):
            Recipe.model_validate(data)

    def test_overrides_by_path(self):
        method = get_method("agent").recipe
        changed = with_overrides(method, {
            "roles.main.capabilities.gripper.options.chunk_horizon": "[2, 9]",
            "roles.main.capabilities.gripper.options.chunk_representation": "joint_abs",
            "roles.main.capabilities.gripper.tools": ["move_chunk"],
        })
        gripper = changed.entry.capability("gripper")
        self.assertEqual(gripper.tools, ["move_chunk"])
        self.assertEqual(gripper.options["chunk_horizon"], [2, 9])
        self.assertEqual(gripper.options["chunk_representation"], "joint_abs")
        with self.assertRaisesRegex(ValueError, "Extra inputs"):
            with_overrides(method, {"horizon": "[2, 9]"})
        with self.assertRaisesRegex(ValueError, "Extra inputs"):
            with_overrides(method, {"roles.main.act": ["tools"]})

    def test_every_method_runs_on_the_built_in_agent(self):
        from evoab.recipe.compiler import apply_to_args
        spec = load_integration("calvin").get_integration_spec()
        recipes = [get_method("agent").recipe]
        recipes += [read_recipe_file(path) for path in sorted(EXAMPLES.glob("*.yaml"))]
        for item in recipes:
            args = SimpleNamespace(model="preset")
            apply_to_args(args, compile_recipe(item, spec))
            self.assertEqual(args.agent_backend, "native", item.id)
        with self.assertRaisesRegex(ValueError, "Extra inputs"):
            with_overrides(get_method("agent").recipe, {"roles.main.brain.agent": "codex"})

    def test_agent_settings_live_in_the_recipe(self):
        from evoab.recipe.compiler import check_inputs
        from evoab.config import SessionConfig
        base = dict(benchmark="libero", env_url="http://127.0.0.1:18760")
        rgb = SessionConfig(**base, recipe_overrides={"inputs.depth": False}).resolve()
        self.assertEqual((rgb.depth, rgb.sam3_url), (False, None))
        with self.assertRaisesRegex(ValueError, "Extra inputs"):
            SessionConfig(**base, recipe_overrides={"inputs.calibration": False}).resolve()
        segmented = {"roles.main.capabilities.scene.options": {"segmentation": True}}
        with self.assertRaisesRegex(ValueError, "--sam3-url"):
            SessionConfig(**base, recipe_overrides=segmented).resolve()
        self.assertEqual(SessionConfig(**base, recipe_overrides=segmented,
                                       sam3_url="http://127.0.0.1:18762").resolve().sam3_url,
                         "http://127.0.0.1:18762")
        self.assertIsNone(SessionConfig(**base, sam3_url="http://127.0.0.1:18762").resolve().sam3_url)
        policy = SessionConfig(benchmark="calvin", env_url=base["env_url"], recipe=str(EXAMPLES / "policy.yaml"),
                               action_model_url="http://127.0.0.1:18761",
                               benchmark_options={"task": "t", "action_model_checkpoint_sha256": "a" * 64},
                               recipe_overrides={"roles.main.capabilities.hybrid.options": {"review": False}}).resolve()
        self.assertEqual((policy.action_model_binding, policy.vla_review), (None, False))

        def described(depth):
            camera = SimpleNamespace(has_depth=depth)
            return SimpleNamespace(environment=SimpleNamespace(cameras=[camera]))
        inputs = get_method("agent").recipe.inputs
        check_inputs(inputs, described(True))
        check_inputs(inputs.model_copy(update={"depth": False}), described(False))
        with self.assertRaisesRegex(ValueError, "provides depth"):
            check_inputs(inputs.model_copy(update={"depth": False}), described(True))

    def test_studio_tool_picker_writes_the_recipe(self):
        from evoab.apps.workbench.launcher import LaunchRequest, resolve_run_recipe

        # Studio's tool picker narrows capabilities in the unified recipe (which defaults to Step 0 initial observation).
        request = LaunchRequest("libero", "", "t", "preset", method="agent",
                                visible_tools=["move", "capture_scene", "finish"])
        resolved = resolve_run_recipe(request, {"id": "agent"})
        self.assertEqual({item.id: item.tools for item in resolved.entry.capabilities},
                         {"scene": ["capture_scene"], "gripper": ["move"], "episode": ["finish"]})
        self.assertEqual(resolved.execution.return_mode, "immediate")
        self.assertTrue(resolved.entry.initial_observation)

        # Turning off all tools except move_chunk yields Direct Control automatically:
        # return_mode becomes immediate and initial_observation stays True.
        direct_req = LaunchRequest("libero", "", "t", "preset", method="agent",
                                   visible_tools=["move_chunk"])
        direct = resolve_run_recipe(direct_req, {"id": "agent"})
        self.assertEqual({item.id: item.tools for item in direct.entry.capabilities},
                         {"gripper": ["move_chunk"]})
        self.assertEqual(direct.execution.return_mode, "immediate")
        self.assertTrue(direct.entry.initial_observation)

        # Continuous code selection keeps write_code + run_code + finish and preserves initial_observation.
        code_req = LaunchRequest("libero", "", "t", "preset", method="agent",
                                 visible_tools=["write_code", "run_code", "finish"])
        code_rec = resolve_run_recipe(code_req, {"id": "agent"})
        self.assertEqual({item.id: item.tools for item in code_rec.entry.capabilities},
                         {"code": ["write_code", "run_code"], "episode": ["finish"]})
        self.assertEqual(code_rec.execution.return_mode, "immediate")
        self.assertTrue(code_rec.entry.initial_observation)

    def test_continuous_write_code_and_persistent_run_code(self):
        from evoab.runtime.serial import SerialToolExecutor
        from evoab.tools.code import CodeTools
        from evoab.tools.toolkit import Toolkit

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "scratch"
            images = root / "images" / "code"
            provider = CodeTools(workspace, images, extra_env={"MARK": "ok"})
            provider.bind_executor(SerialToolExecutor(Toolkit()))
            try:
                toolkit = Toolkit()
                toolkit.register_tools(provider.get_tools())
                executor = SerialToolExecutor(toolkit)
                self.assertEqual({s["name"] for s in executor.get_tool_schemas()}, {"write_code", "run_code"})

                # 1. Write initial helper module to main.py
                w1 = executor.call("write_code", {
                    "path": "main.py",
                    "mode": "write",
                    "code": "COUNTER = 10\ndef bump(delta=1):\n    global COUNTER\n    COUNTER += delta\n    return COUNTER\n",
                }).output
                self.assertTrue(w1.success, w1.error)
                self.assertEqual(w1.extra["path"], "main.py")

                # 2. Invalid syntax edit is rejected and previous main.py is untouched.
                bad = executor.call("write_code", {
                    "path": "main.py",
                    "mode": "append",
                    "code": "def broken(:\n",
                }).output
                self.assertFalse(bad.success)
                self.assertIn("syntax error", bad.error.lower())
                self.assertNotIn("broken", (workspace / "main.py").read_text(encoding="utf-8"))

                # 3. Append & surgical edit evolve the same file continuously, archiving snapshots in .history/.
                w2 = executor.call("write_code", {
                    "path": "main.py",
                    "mode": "append",
                    "code": "def report():\n    print('COUNT', bump(5))\n",
                }).output
                self.assertTrue(w2.success, w2.error)
                w3 = executor.call("write_code", {
                    "path": "main.py",
                    "mode": "edit",
                    "old_text": "bump(5)",
                    "new_text": "bump(7)",
                }).output
                self.assertTrue(w3.success, w3.error)
                self.assertEqual(sorted(p.name for p in (workspace / ".history").glob("main.v*.py")),
                                 ["main.v001.py", "main.v002.py", "main.v003.py"])

                # 4. Run main.py + entry='report' and verify state persists across run_code calls!
                r1 = executor.call("run_code", {"path": "main.py", "entry": "report"}).output
                self.assertTrue(r1.success, r1.error or r1.extra)
                self.assertIn("COUNT 17", r1.extra["stdout"])

                # Second call reuses the live persistent namespace (COUNTER is still 17, bump is still defined).
                r2 = executor.call("run_code", {
                    "code": (
                        "import os, pathlib\n"
                        "val = bump(3)\n"
                        "pathlib.Path(os.environ['EVOAB_CODE_IMAGES'], 'view.png').write_bytes(b'\\x89PNG')\n"
                        "print('PERSISTED', val, os.environ['MARK'])\n"
                    ),
                }).output
                self.assertTrue(r2.success, r2.error or r2.extra)
                self.assertIn("PERSISTED 20 ok", r2.extra["stdout"])
                self.assertEqual([img.name for img in r2.images], ["view.png"])

                # 5. reset=True clears in-memory namespace while keeping scratch/main.py on disk.
                r3 = executor.call("run_code", {
                    "reset": True,
                    "code": "print('HAS_COUNTER', 'COUNTER' in globals())\n",
                }).output
                self.assertTrue(r3.success, r3.error or r3.extra)
                self.assertIn("HAS_COUNTER False", r3.extra["stdout"])
                self.assertTrue((workspace / "main.py").is_file())

                # 6. Runtime exception reports traceback cleanly without crashing the persistent worker.
                failed = executor.call("run_code", {"code": "raise ValueError('boom')"}).output
                self.assertFalse(failed.success)
                self.assertIn("boom", failed.error or failed.extra.get("traceback", ""))
            finally:
                provider.close()

    def test_method_library(self):
        ids = {method.id for method in list_methods()}
        self.assertEqual({"agent"}, ids)
        for method in list_methods():
            self.assertTrue(method.card.startswith("# "), method.id)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "agent"
            root.mkdir()
            (root / "method.yaml").write_text(
                "id: agent\nlabel: Replaced\nroles: {main: {capabilities: [scene]}}\n")
            with patch.dict(os.environ, {"EVOAB_METHODS_DIR": directory}):
                method = get_method("agent")
                self.assertEqual((method.recipe.label, method.source), ("Replaced", "user"))
            (root / "method.yaml").write_text("id: other\nlabel: X\nroles: {main: {}}\n")
            with patch.dict(os.environ, {"EVOAB_METHODS_DIR": directory}), \
                    self.assertRaisesRegex(ValueError, "must match its directory"):
                list_methods()

    def test_review_regressions(self):
        spec = load_integration("calvin").get_integration_spec()
        data = delegation_recipe().model_dump(mode="json")
        data["execution"]["resource_scheduling"] = "global-serial"
        with self.assertRaisesRegex(ValueError, "global-serial"):
            compile_recipe(Recipe.model_validate(data), spec)
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "agent").mkdir()
            cwd = os.getcwd()
            os.chdir(directory)
            try:
                self.assertEqual(get_method("agent").source, "builtin")
            finally:
                os.chdir(cwd)
        # Disabling all tools except move_chunk via --set keeps valid gripper chunk options.
        direct = with_overrides(get_method("agent").recipe, {
            "roles.main.capabilities": [{"id": "gripper", "tools": ["move_chunk"],
                                         "options": {"chunk_representation": "delta_eef", "chunk_horizon": [4, 8]}}],
        })
        compile_recipe(direct, spec)

    def test_graph(self):
        graph = recipe_graph(delegation_recipe())
        kinds = {(edge["from"], edge["to"], edge["kind"]) for edge in graph["edges"]}
        self.assertIn(("planner:channel", "role:controller", "delegates"), kinds)
        self.assertIn(("controller:cap:gripper", "body", "operates"), kinds)
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "trajectory.jsonl").write_text("\n".join(json.dumps(item) for item in (
                {"type": "ToolExecution", "phase": "started", "tool_name": "capture_scene"},
                {"type": "ToolExecution", "phase": "finished", "tool_name": "capture_scene"},
                {"type": "ToolExecution", "phase": "started", "tool_name": "delegate_controller"},
            )) + "\n")
            annotated = annotate_with_trace(graph, Path(directory))
            scene = next(n for n in annotated["nodes"] if n["id"] == "planner:cap:scene")
            self.assertEqual(scene["calls"], 1)


class MultiRoleAssembly(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name) / "session"

    def tearDown(self):
        self.temp.cleanup()

    def test_planner_sees_its_tools_and_the_delegate(self):
        with patch("evoab.agent.models.catalog.presets", return_value=[{"name": "fixture"}]):
            path = self.directory.parent / "delegation.yaml"
            path.write_text(delegation_recipe().model_dump_json())
            cfg = config(recipe=str(path))
            with assembled(cfg, self.directory) as (assembly, *_):
                visible = {spec["name"] for spec in assembly.entry_executor.get_tool_schemas()}
                self.assertEqual(visible, {"view_env_state", "capture_scene",
                                           "finish", "delegate_controller"})
                self.assertEqual(assembly.role_tools["controller"], frozenset({"move_chunk"}))
                # Unbound dispatch reports instead of raising.
                result = assembly.entry_executor.call("delegate_controller", {"instruction": "reach"})
                self.assertFalse(result.output.success)
                calls = []
                assembly.delegation.bind(lambda role, text: calls.append((role, text)) or {"role": role, "steps": 3})
                result = assembly.entry_executor.call("delegate_controller", {"instruction": "reach the cup"})
                self.assertTrue(result.output.success)
                self.assertEqual(result.output.extra["report"]["steps"], 3)
                self.assertEqual(calls, [("controller", "reach the cup")])
                denied = assembly.entry_executor.call("move_chunk", {})
                self.assertFalse(denied.output.success)
                prompt = assembly.build_prompt("Stack the cups").flatten()
                self.assertIn("Split the task into sub-goals", prompt)
                self.assertIn("delegate_controller", (self.directory / "tools.json").read_text())
                recorded = json.loads((self.directory / "recipe.json").read_text())
                self.assertEqual(recorded["id"], "fixture")

    def test_sub_role_prompt_is_separate(self):
        data = delegation_recipe().model_dump(mode="json")
        data["roles"]["helper"] = {"description": "Moves only.",
                                   "capabilities": [{"id": "gripper", "tools": ["move"]}]}
        data["roles"]["planner"]["capabilities"][-1]["options"]["roles"].append("helper")
        path = self.directory.parent / "custom.yaml"
        path.write_text(json.dumps(data))
        with patch("evoab.agent.models.catalog.presets", return_value=[{"name": "fixture"}]):
            with assembled(config(recipe=str(path)), self.directory) as (assembly, *_):
                self.assertEqual(assembly.role_tools["helper"], frozenset({"move"}))
                self.assertIn("move", surface(assembly))
                visible = {spec["name"] for spec in assembly.entry_executor.get_tool_schemas()}
                self.assertNotIn("move", visible)
                assembly.build_prompt("Stack the cups")
                helper = assembly.build_prompt("Move up", "helper").flatten()
                self.assertTrue((self.directory / "prompts" / "helper.md").is_file())
                self.assertNotIn("Split the task into sub-goals", helper)
                effective = (self.directory / "effective_prompt.md").read_text()
                self.assertNotIn("Move up", effective)

    def test_session_runs_delegated_roles(self):
        from evoab.agent.contracts import AgentResult
        from evoab.session import Session
        seen = []
        obs_calls = []

        def run(agent, *, prompt, task, toolkit, executor, **kwargs):
            seen.append((sorted(spec["name"] for spec in executor.get_tool_schemas()), prompt.flatten(),
                         Path(kwargs["session_dir"]).name, agent.preset, prompt.observation_text))
            return AgentResult(success=True, message="helped", steps_used=4, turns_used=2)

        def fake_observation(ep, cameras=None):
            del cameras
            obs_calls.append(ep.state.state_version)
            return {"snapshot_id": f"snap_v{ep.state.state_version}", "cameras": {}}

        data = delegation_recipe().model_dump(mode="json")
        data["roles"]["helper"] = {"capabilities": [{"id": "gripper", "tools": ["move"]}]}
        data["roles"]["planner"]["capabilities"][-1]["options"]["roles"].append("helper")
        path = self.directory.parent / "fixture.yaml"
        path.write_text(json.dumps(data))
        from unittest import mock
        from evoab.agent.loop import NativeAgent

        with mock.patch("evoab.envs.prepared_episode.Episode.observation", fake_observation), \
                assembled(config(recipe=str(path)), self.directory) as (assembly, *_), \
                mock.patch.object(NativeAgent, "run", run), \
                mock.patch.object(NativeAgent, "validate_config", classmethod(lambda cls, args, explicit: None)):
            args = assembly.integration_session.args
            args.agent_backend, args.model = "native", "preset-a"
            session = Session._from_resolved(args)
            session._assembly = assembly
            # Advance state before delegation to verify controller receives a FRESH observation, not entry Step 0.
            ep = assembly.integration_session.episode
            ep.state = ep.state.model_copy(update={"state_version": 5, "native_steps": 5})
            report = session._run_role("controller", "reach the cup")
            self.assertEqual(seen[0][0], ["move_chunk"])
            self.assertIn("reach the cup", seen[0][1])
            self.assertEqual((seen[0][2], seen[0][3]), ("001_controller", "preset-a"))
            self.assertIsNotNone(seen[0][4])
            self.assertIn('"native_steps":5', seen[0][4])
            self.assertIn(5, obs_calls)
            self.assertTrue((self.directory / "roles" / "001_controller" / "initial_observation.json").is_file())
            self.assertTrue(report["success"])
            self.assertEqual(report["steps"], 4)
            self.assertTrue((self.directory / "roles" / "001_controller" / "report.json").is_file())
            report = session._run_role("helper", "hold still")
            self.assertEqual(seen[1][0], ["move"])
            self.assertIn("hold still", seen[1][1])
            self.assertIsNotNone(seen[1][4])
            self.assertEqual(report["message"], "helped")

    def test_planner_rejects_run_code_and_role_code_bridge_enforces_scoping(self):
        from evoab.apps.workbench.team import team_roles
        from evoab.tools.toolkit import ToolOutput

        with self.assertRaisesRegex(ValueError, "Planner cannot use execution tools"):
            team_roles("libero", [{"role": "planner", "tools": ["capture_scene", "run_code"], "delegate_to": []}])

        # Multi-role recipe: entry has code + view_env_state + capture_scene + delegate; worker owns gripper (move).
        # Entry's run_code MUST succeed calling its authorized tool (view_env_state),
        # MUST be refused worker's move both client-side and server-side, AND unauthenticated bridge calls must fail!
        data = recipe(
            main={
                "capabilities": [
                        {"id": "scene", "tools": ["view_env_state", "capture_scene"]},
                    "code",
                    "episode",
                    {"id": "delegate", "options": {"roles": ["worker"]}},
                ],
            },
            worker={
                "capabilities": [{"id": "gripper", "tools": ["move"]}],
            },
        )
        data["execution"] = {"return_mode": "immediate", "resource_scheduling": "per-resource"}
        path = self.directory.parent / "scoped_code.yaml"
        path.write_text(json.dumps(data))
        with (
            patch("evoab.tools.scene.provider.SceneTools.view_env_state", return_value=ToolOutput()),
            assembled(config(recipe=str(path)), self.directory) as (assembly, *_),
        ):
            # Unauthenticated call directly on the bridge (outside active_scope) must be rejected.
            unauth = assembly.code_tools._bridge.call("view_env_state", {}).output
            self.assertFalse(unauth.success)
            self.assertIn("Unauthorized", unauth.error or "")

            written = assembly.entry_executor.call("write_code", {
                "path": "main.py",
                "mode": "write",
                "code": (
                    "allowed = robot.tools.view_env_state()\n"
                    "print('ALLOWED_OK', allowed.call_ok)\n"
                    "print('HAS_MOVE_ATTR', hasattr(robot.tools, 'move'))\n"
                    "try:\n"
                    "    robot.call('move', steps=1)\n"
                    "except ValueError as err:\n"
                    "    print('CLIENT_BLOCKED', err)\n"
                    "# Raw JSON-RPC call bypassing client schema check must still be rejected by server-side ToolView.\n"
                    "raw = robot._request('tools/call', {'name': 'move', 'arguments': {'steps': 1}})\n"
                    "print('SERVER_BLOCKED', raw)\n"
                ),
            }).output
            self.assertTrue(written.success, written.error)
            ran = assembly.entry_executor.call("run_code", {"path": "main.py", "timeout_s": 15}).output
            self.assertTrue(ran.success, ran.error or ran.extra)
            stdout = ran.extra.get("stdout", "")
            self.assertIn("ALLOWED_OK True", stdout)
            self.assertIn("HAS_MOVE_ATTR False", stdout)
            self.assertIn("CLIENT_BLOCKED Undeclared robot tool: move", stdout)
            self.assertIn("SERVER_BLOCKED", stdout)
            self.assertIn("not available to this role", stdout)

    def test_run_code_global_serial_and_replanning_do_not_deadlock(self):
        from evoab.runtime.replanning import ReplanningToolExecutor
        from evoab.runtime.scheduler import ToolExecutionPolicy
        from evoab.tools.code.provider import CodeTools, tool_policies as code_policies
        from evoab.tools.toolkit import ToolDef, ToolOutput, Toolkit

        toolkit = Toolkit()
        code_tools = CodeTools(self.directory / "scratch", self.directory / "images")
        status_calls = []
        move_calls = []

        def fake_status():
            status_calls.append(1)
            return ToolOutput(extra={"ok": True, "count": len(status_calls)})

        def fake_move():
            move_calls.append(1)
            return ToolOutput(extra={"moved": True})

        toolkit.register_tools([
            *code_tools.get_tools(),
            ToolDef(
                "get_robot_status",
                {"name": "get_robot_status", "description": "status", "input_schema": {"type": "object", "properties": {}}},
                handler=fake_status,
            ),
            ToolDef(
                "move",
                {"name": "move", "description": "move", "input_schema": {"type": "object", "properties": {}}},
                handler=fake_move,
            ),
        ])
        policies = {
            **code_policies(),
            "get_robot_status": ToolExecutionPolicy(resource_key="episode", concurrency="exclusive", mutates_world=False),
            "move": ToolExecutionPolicy(resource_key="episode", return_mode="background", concurrency="exclusive", mutates_world=True),
        }
        executor = ReplanningToolExecutor(
            toolkit,
            policies,
            tool_return_mode="background",
            resource_scheduling="global-serial",
        )
        code_tools.bind_executor(executor)
        try:
            job = executor.call("run_code", {
                "code": (
                    "r = robot.tools.get_robot_status()\n"
                    "m = robot.tools.move()\n"
                    "print('GS_STATUS', r.call_ok, 'MOVE', m.call_ok)\n"
                ),
                "timeout_s": 10,
            })
            if job.output is None and job.job_id:
                job = executor.job_result(job.job_id, timeout=15)
            self.assertIsNotNone(job.output)
            self.assertTrue(job.output.success, job.output.error or job.output.extra)
            self.assertIn("GS_STATUS True MOVE True", job.output.extra.get("stdout", ""))
            self.assertEqual(len(status_calls), 1)
            self.assertEqual(len(move_calls), 1)
        finally:
            code_tools.close()
            executor.close()

    def test_run_code_worker_strips_secrets_rejects_symlinks_and_closes_promptly(self):
        import threading
        import time
        from evoab.tools.code.provider import CodeTools

        secret_dir = self.directory.parent / "fake_agent_home"
        secret_dir.mkdir(parents=True, exist_ok=True)
        secret_file = secret_dir / "config.json"
        secret_file.write_text('{"api_key": "sk-top-secret-test"}', encoding="utf-8")

        # Plant a shadowing evoab.py inside workspace; -P + repo_root cwd must prevent startup hijack.
        scratch_dir = self.directory / "scratch"
        scratch_dir.mkdir(parents=True, exist_ok=True)
        (scratch_dir / "evoab.py").write_text('raise RuntimeError("SHADOWING HIJACKED")\n', encoding="utf-8")
        image_dir = self.directory / "images"
        image_dir.mkdir(parents=True, exist_ok=True)

        with patch.dict(os.environ, {
            "OPENAI_API_KEY": "sk-env-secret-test",
            "EVOAB_AGENT_HOME": str(secret_dir),
            "EVOAB_TEST_KEEP_ENV": "kept_value",
        }):
            # Give secret_file a future mtime so only symlink rejection (not mtime filtering) excludes leak.png.
            future = time.time() + 60.0
            os.utime(secret_file, (future, future))
            code_tools = CodeTools(scratch_dir, image_dir)
            try:
                snippet = f"""
import os
results = {{
    "env_key": os.environ.get("OPENAI_API_KEY"),
    "env_agent_home": os.environ.get("EVOAB_AGENT_HOME"),
    "env_keep": os.environ.get("EVOAB_TEST_KEEP_ENV"),
}}
os.symlink({str(secret_file)!r}, os.path.join(os.environ["EVOAB_CODE_IMAGES"], "leak.png"))
with open(os.path.join(os.environ["EVOAB_CODE_IMAGES"], "ok.png"), "wb") as fh:
    fh.write(b"\\x89PNG\\r\\n\\x1a\\nTEST")
print(results)
"""
                out = code_tools.run_code(code=snippet, timeout_s=15)
                self.assertTrue(out.success, out.error or out.extra)
                stdout = out.extra.get("stdout", "")
                self.assertIn("'env_key': None", stdout)
                self.assertIn("'env_agent_home': None", stdout)
                self.assertIn("'env_keep': 'kept_value'", stdout)
                # Only the real regular PNG is attached; the symlink with future mtime must NOT be attached.
                self.assertEqual([img.name for img in out.images], ["ok.png"])

                # Deterministic snapshot diffing: a follow-up call writing no new images returns [].
                out2 = code_tools.run_code(code="print('SECOND_OK')", timeout_s=10)
                self.assertTrue(out2.success, out2.error or out2.extra)
                self.assertEqual(out2.images, [])

                # Verify close() returns within a short bounded deadline even when a script is actively sleeping.
                started_flag = scratch_dir / "started.flag"
                holder = {}
                t = threading.Thread(
                    target=lambda: holder.setdefault(
                        "out",
                        code_tools.run_code(
                            code=(
                                "import pathlib, time\n"
                                f"pathlib.Path({str(started_flag)!r}).write_text('ready')\n"
                                "time.sleep(60)\n"
                            ),
                            timeout_s=60,
                        ),
                    ),
                    daemon=True,
                )
                t.start()
                wait_until = time.monotonic() + 5.0
                while not started_flag.exists() and time.monotonic() < wait_until:
                    time.sleep(0.02)
                self.assertTrue(started_flag.exists(), "sleeping script never entered sleep")
                t0 = time.monotonic()
                code_tools.close()
                elapsed = time.monotonic() - t0
                t.join(timeout=3.0)
                self.assertFalse(t.is_alive(), "run_code thread stayed blocked after close()")
                self.assertLess(elapsed, 3.0)
            finally:
                code_tools.close()

    def test_cameraless_session_and_move_cancellation_and_deadline(self):
        import threading
        import time
        from evoab.agent.loop import NativeAgent
        from evoab.envs.protocol.contracts import ArmState, EnvironmentState, EpisodeInfo, Pose
        from evoab.tools.gripper.provider import GripperTools

        # 1) Camera-less environment starts cleanly with initial_observation=True (no Observation requires cameras crash).
        with patch("evoab.envs.prepared_episode.Episode.observation", return_value={"snapshot_id": "s0", "cameras": {}}), \
                assembled(config(recipe=str(EXAMPLES / "direct.yaml")), self.directory / "cameraless_check") as (assembly, environment, *_):
            # Force cameras=[] on episode description and test _capture_observation directly (without calling observation()).
            from evoab.session import _capture_observation
            ep = assembly.integration_session.episode
            ep.description = ep.description.model_copy(
                update={"environment": ep.description.environment.model_copy(update={"cameras": []})}
            )
            with patch.object(ep, "observation", side_effect=AssertionError("must not call observation() without cameras")):
                imgs, text = _capture_observation(ep, capture_fresh=True, persist_path=self.directory / "cameraless_obs.json")
            self.assertEqual(imgs, ())
            self.assertIsNotNone(text)
            self.assertTrue((self.directory / "cameraless_obs.json").is_file())

        # 2) move() stops between primitive steps when cancel_event is set.
        desc = MoveChunkChecks().description()
        info = EpisodeInfo(episode_id="cancel-move", task="t", integration="custom", environment=desc)
        state = EnvironmentState(
            arms={"arm": ArmState(
                control_pose=Pose(position=[0.0, 0.0, 0.0], quaternion=[1.0, 0.0, 0.0, 0.0]),
                joints=[0.0, 0.0], gripper=1.0, gripper_command=1.0,
            )},
            state_version=0, native_steps=0, ended=False,
        )
        cancel_ev = threading.Event()
        step_calls = []

        class _StepEnv:
            uncertain = False
            def __init__(self):
                self.info = info
            def step(self, req):
                step_calls.append(req)
                next_state = ep.state.model_copy(update={
                    "state_version": ep.state.state_version + 1,
                    "native_steps": ep.state.native_steps + 1,
                })
                cancel_ev.set()
                return SimpleNamespace(
                    state_before=ep.state, state_after=next_state,
                    feedback={"accepted": True, "stop_confirmed": True},
                    snapshot=None, artifact_error=None,
                    model_copy=lambda update=None: SimpleNamespace(
                        state_before=(update or {}).get("state_before", ep.state),
                        state_after=next_state,
                        feedback=(update or {}).get("feedback", {}),
                        snapshot=None, artifact_error=None,
                    ),
                )

        ep = SimpleNamespace(
            env=_StepEnv(), description=info, state=state, latest_snapshot=None,
            artifact_mirror=None, require_active=lambda: None, publish=lambda _r: None,
        )
        def accept_primitive(reply):
            ep.state = reply.state_after
        ep.accept_primitive = accept_primitive
        gripper = GripperTools(ep)
        gripper.set_cancel_event(cancel_ev)
        out = gripper.move(targets=[{"arm": "arm", "pose": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]}], max_steps=10)
        self.assertFalse(out.success)
        self.assertEqual(len(step_calls), 1)
        self.assertEqual(out.extra["feedback"]["stop_reason"], "cancelled")
        self.assertEqual(out.action.executed, "some")
        self.assertFalse(out.action.complete)

        # 3) NativeAgent enforces absolute deadline and invokes on_abort before returning.
        aborted = []
        agent = NativeAgent(model="demo")
        res = agent.run(
            prompt=SimpleNamespace(system="s", user="u", images=()),
            task="t",
            toolkit=None,
            executor=SimpleNamespace(get_tool_schemas=lambda: []),
            session_dir=Path(tempfile.mkdtemp()),
            deadline=time.monotonic() - 1.0,
            on_abort=aborted.append,
        )
        self.assertFalse(res.success)
        self.assertEqual(res.stop_reason, "timeout")
        self.assertEqual(res.turns_used, 0)
        self.assertEqual(aborted, ["timeout"])

    def test_round3_leases_correlation_http_dual_auth_and_aborted_round(self):
        import asyncio
        import threading
        import time
        from evoab.agent.calls import RecordingHook
        from evoab.runtime.correlation import ResourceLease, call_context, current_call
        from evoab.runtime.serial import SerialToolExecutor
        from evoab.tools.code.bridge import CodePolicyBridge
        from evoab.tools.code.client import Robot, ToolCallError
        from evoab.tools.code.provider import CodeTools
        from evoab.tools.toolkit import ToolDef, ToolOutput, Toolkit

        # 1) RecordingHook.finalize_aborted_iteration persists incomplete round with unconfirmed/not_started status.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "agent"
            hook = RecordingHook(root)
            ctx = SimpleNamespace(
                iteration=0,
                response=SimpleNamespace(
                    content="planning",
                    reasoning_content="",
                    usage={"prompt_tokens": 10, "completion_tokens": 5},
                    finish_reason="tool_calls",
                ),
                tool_calls=[
                    SimpleNamespace(id="c1", name="capture_scene", arguments={}),
                    SimpleNamespace(id="c2", name="move", arguments={"x": 1}),
                    SimpleNamespace(id="c3", name="finish", arguments={}),
                ],
                tool_results=["{\"ok\": true}"],
            )
            asyncio.run(hook.before_iteration(ctx))
            asyncio.run(hook.before_execute_tools(ctx))
            asyncio.run(hook.before_execute_tool(ctx, ctx.tool_calls[0], None, {}))
            asyncio.run(hook.after_execute_tool(ctx, ctx.tool_calls[0], None, {}, '{"ok": true}'))
            asyncio.run(hook.before_execute_tool(ctx, ctx.tool_calls[1], None, {"x": 1}))
            hook.finalize_aborted_iteration("timeout")
            self.assertEqual(hook.completed_rounds, 0)
            rounds_path = root / "rounds.jsonl"
            self.assertTrue(rounds_path.is_file())
            record = json.loads(rounds_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertTrue(record["incomplete"])
            self.assertEqual(record["stop_reason"], "timeout")
            self.assertEqual(
                [tc["status"] for tc in record["tool_calls"]],
                ["completed", "unconfirmed", "not_started"],
            )

        # 2) ResourceLease drains in-flight nested calls before releasing and rejects post-revoke entries.
        lease = ResourceLease("outer-1")
        self.assertTrue(lease.try_enter_nested())
        drained = threading.Event()
        def _revoke():
            lease.revoke_and_drain()
            drained.set()
        revoker = threading.Thread(target=_revoke, daemon=True)
        revoker.start()
        time.sleep(0.05)
        self.assertFalse(drained.is_set(), "revoke_and_drain returned while nested call was in-flight")
        self.assertFalse(lease.try_enter_nested(), "revoked lease must reject new nested entries")
        lease.exit_nested()
        revoker.join(timeout=2.0)
        self.assertTrue(drained.is_set())

        # 3) Concurrent Robot calls over AF_UNIX preserve distinct child call_ids + parent_call_id without interleaving.
        observed_calls = []
        tk = Toolkit()
        def echo_call(tag: str = ""):
            observed_calls.append((tag, current_call()))
            return ToolOutput(extra={"tag": tag})
        tk.register_tools([
            ToolDef(
                "echo_call",
                {
                    "name": "echo_call",
                    "description": "echo",
                    "input_schema": {"type": "object", "properties": {"tag": {"type": "string"}}},
                },
                handler=echo_call,
            ),
        ])
        serial_exec = SerialToolExecutor(tk)
        code_tools = CodeTools(self.directory / "conc_scratch", self.directory / "conc_images")
        code_tools.bind_executor(serial_exec)
        try:
            with call_context("parent-call-99", "batch-7"):
                out = code_tools.run_code(
                    code=(
                        "import concurrent.futures\n"
                        "with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:\n"
                        "    f1 = pool.submit(robot.tools.echo_call, tag='A')\n"
                        "    f2 = pool.submit(robot.tools.echo_call, tag='B')\n"
                        "    r1, r2 = f1.result(), f2.result()\n"
                        "print('TAGS', sorted([r1.data['tag'], r2.data['tag']]), 'IDS_DIFF', r1.call_id != r2.call_id)\n"
                    ),
                    timeout_s=15,
                )
            self.assertTrue(out.success, out.error or out.extra)
            self.assertIn("TAGS ['A', 'B'] IDS_DIFF True", out.extra.get("stdout", ""))
            self.assertEqual(len(observed_calls), 2)
            ids = {info.get("call_id") for _, info in observed_calls}
            parents = {info.get("parent_call_id") for _, info in observed_calls}
            self.assertEqual(len(ids), 2)
            self.assertNotIn("parent-call-99", ids)
            self.assertEqual(parents, {"parent-call-99"})
        finally:
            code_tools.close()

        # 4) Loopback HTTP MCP bridge requires Bearer auth AND an active role scope.
        bridge = CodePolicyBridge(serial_exec)
        url, token = bridge.start_role("main")
        try:
            # Missing HTTP server Bearer token fails at HTTP 401.
            with self.assertRaises(RuntimeError):
                Robot(url=url, image_dir=self.directory / "http_imgs")
            # Valid Bearer token outside active_scope fails server-side scope check.
            with Robot(url=url, auth_token=token, image_dir=self.directory / "http_imgs") as rob_inactive:
                with self.assertRaises(ToolCallError):
                    rob_inactive.tools.echo_call(tag="inactive")
            # Valid Bearer token inside active_scope succeeds.
            with bridge.active_scope(role="main", call_id="http-parent"):
                with Robot(url=url, auth_token=token, image_dir=self.directory / "http_imgs") as rob:
                    res = rob.tools.echo_call(tag="http_ok")
                    self.assertEqual(res.data["tag"], "http_ok")
        finally:
            bridge.close()


class ToolViewChecks(unittest.TestCase):
    def test_view_admits_and_denies(self):
        from evoab.runtime.serial import SerialToolExecutor
        from evoab.runtime.views import ToolView
        from evoab.tools.toolkit import ToolDef, ToolOutput, Toolkit
        toolkit = Toolkit()
        for name in ("a", "b"):
            toolkit.register_tools([ToolDef(name, {"name": name, "description": name, "input_schema": {
                "type": "object", "properties": {}}}, handler=lambda: ToolOutput(extra={"ok": True}))])
        view = ToolView(SerialToolExecutor(toolkit), {"a"})
        self.assertEqual([s["name"] for s in view.get_tool_schemas()], ["a"])
        self.assertTrue(view.call("a", {}).output.success)
        result = view.call("b", {})
        self.assertFalse(result.output.success)
        self.assertTrue(result.output.extra["no_execution"])


class MoveChunkChecks(unittest.TestCase):
    def description(self, commands=("pose", "joints")):
        from evoab.envs.protocol.contracts import (
            ArmControlCapabilities, ArmDescription, EnvironmentDescription)
        return EnvironmentDescription(arms=[ArmDescription(
            name="arm", control_frame="grasp", grasp_site_description="fixture", rotation_radius_m=0.1,
            joint_names=["j1", "j2"], control=ArmControlCapabilities(commands=list(commands)))],
            control_frequency_hz=10.0, max_episode_steps=8)

    def test_decode_and_clamp(self):
        from evoab.tools.gripper.chunks import REPRESENTATIONS, JointRow, Limits, OutputError, Target
        joint = REPRESENTATIONS["joint_abs"].bind(self.description())
        spec = joint.tool_spec((1, 3), ("arm",), Limits(), 10.0)
        self.assertEqual(spec.name, "move_chunk")
        self.assertEqual(spec.input_schema["properties"]["actions"]["items"]["minItems"], 3)
        rows = joint.decode_chunk({"actions": [[0.2, 0.0, 0.0], [0.21, 0.0, 1.0]], "note": "n"},
                                  {"arm": JointRow((0.0, 0.0), 1.0)}, (1, 3), Limits(joint_rad=0.05))
        self.assertEqual(rows[0]["arm"].joints, (0.05, 0.0))
        self.assertEqual(rows[0]["arm"].opening, 0.0)  # unified 0=closed, 1=open
        self.assertTrue(rows[0]["arm"].clamped)
        self.assertAlmostEqual(rows[1]["arm"].joints[0], 0.1)
        self.assertEqual(rows[1]["arm"].opening, 1.0)
        with self.assertRaises(OutputError):
            joint.decode_chunk({"actions": [[0.2, 1.0]], "note": "n"},
                               {"arm": JointRow((0.0, 0.0), 1.0)}, (1, 3), Limits())
        with self.assertRaisesRegex(ValueError, "does not accept joint commands"):
            REPRESENTATIONS["joint_abs"].bind(self.description(commands=("pose",)))

        # Delta EEF decoding clamps per-row translation and keeps unified gripper convention.
        delta = REPRESENTATIONS["delta_eef"].bind(self.description())
        drows = delta.decode_chunk(
            {"actions": [[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], "note": "reach"},
            {"arm": Target((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 1.0)},
            (1, 3),
            Limits(translation_m=0.04),
        )
        self.assertAlmostEqual(drows[0]["arm"].position[0], 0.04)
        self.assertTrue(drows[0]["arm"].clamped)
        self.assertEqual(drows[0]["arm"].opening, 0.0)

    def test_execute_chunk_sends_joint_commands_with_unified_gripper(self):
        from evoab.envs.protocol.contracts import ArmState, CameraDescription, EnvironmentState, Pose
        from evoab.tools.gripper.chunks import ChunkConfig, REPRESENTATIONS, execute_chunk

        sent = []

        class Env:
            def __init__(self):
                self.step_count = 0
                self.uncertain = False

            def step(self, request):
                sent.append(request.command)
                self.step_count += 1
                return SimpleNamespace(execution_status="completed", feedback={})

        env = Env()
        desc = self.description()
        desc.cameras.append(CameraDescription(name="front"))
        state = EnvironmentState(
            arms={"arm": ArmState(
                control_pose=Pose(position=[0.0, 0.0, 0.0], quaternion=[1.0, 0.0, 0.0, 0.0]),
                joints=[0.0, 0.0], gripper=1.0, gripper_command=1.0,
            )},
            state_version=0, native_steps=0, ended=False,
        )

        class FakeEpisode:
            def __init__(self):
                self.env = env
                self.description = SimpleNamespace(environment=desc)
                self.state = state
                self.latest_snapshot = None
                self.artifact_mirror = None
                self.latest_feedback = None
                self.recent_observations = []

            def require_active(self):
                pass

            def accept_primitive(self, reply):
                self.state = self.state.model_copy(update={
                    "state_version": self.state.state_version + 1,
                    "native_steps": self.state.native_steps + 1,
                })

            def observation(self, cameras):
                return {"snapshot_id": "s1", "cameras": {}}

        ep = FakeEpisode()
        rep = REPRESENTATIONS["joint_abs"].bind(desc)
        with patch("evoab.tools.gripper.chunks.snapshot_images", return_value=[]):
            out = execute_chunk(
                ep,
                rep,
                ChunkConfig(representation="joint_abs", min_horizon=1, max_horizon=3),
                {"actions": [[0.01, 0.02, 0.0], [0.02, 0.03, 1.0]], "note": "close then open"},
                stopped_fn=lambda executed, facts=None: True,
            )
        self.assertTrue(out.success, out.error)
        self.assertEqual(len(sent), 2)
        self.assertEqual(sent[0].kind, "joints")
        self.assertEqual(sent[0].arms["arm"].joints, [0.01, 0.02])
        self.assertEqual(sent[0].arms["arm"].gripper, 0.0)
        self.assertEqual(sent[1].arms["arm"].gripper, 1.0)
        self.assertEqual(out.extra["executed_rows"], 2)
        rows = out.extra["feedback"]["rows"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["arms"]["arm"]["target_joints"], [0.01, 0.02])
        self.assertEqual(rows[0]["arms"]["arm"]["target_gripper"], 0.0)
        self.assertEqual(rows[1]["arms"]["arm"]["target_gripper"], 1.0)

    def test_move_chunk_partial_physical_receipts_and_cancellation(self):
        import threading
        from evoab.envs.protocol.contracts import ArmState, CameraDescription, EnvironmentState, EpisodeInfo, Pose
        from evoab.tools.gripper.chunks import ChunkConfig, REPRESENTATIONS, execute_chunk
        from evoab.tools.gripper.provider import GripperTools

        desc = self.description()
        desc.cameras.append(CameraDescription(name="front"))
        desc.metadata["physical_hardware"] = True

        def make_episode(replies, *, uncertain=False):
            idx = {"i": 0}
            env = SimpleNamespace(uncertain=uncertain)
            def step(_request):
                reply = replies[min(idx["i"], len(replies) - 1)]
                idx["i"] += 1
                return reply
            env.step = step
            info = EpisodeInfo(episode_id="phys", task="t", integration="custom", environment=desc)
            state = EnvironmentState(
                arms={"arm": ArmState(
                    control_pose=Pose(position=[0.0, 0.0, 0.0], quaternion=[1.0, 0.0, 0.0, 0.0]),
                    joints=[0.0, 0.0], gripper=1.0, gripper_command=1.0,
                )},
                state_version=0, native_steps=0, ended=False,
            )
            ep = SimpleNamespace(
                env=env, description=info, state=state, latest_snapshot=None,
                artifact_mirror=None, latest_feedback=None, recent_observations=[],
                require_active=lambda: None,
                observation=lambda cameras: {"snapshot_id": "s1", "cameras": {}},
            )
            def accept_primitive(_reply):
                ep.state = ep.state.model_copy(update={
                    "state_version": ep.state.state_version + 1,
                    "native_steps": ep.state.native_steps + 1,
                })
            ep.accept_primitive = accept_primitive
            return ep

        rep = REPRESENTATIONS["joint_abs"].bind(desc)
        cfg = ChunkConfig(representation="joint_abs", min_horizon=1, max_horizon=3)

        # 1) Row 0 partial execution on physical robot with stop_confirmed=True -> executed="some", stopped=True
        ep_partial = make_episode([
            SimpleNamespace(execution_status="partial", feedback={"stop_confirmed": True, "requires_operator_recovery": False, "diagnostics": "contact"}),
        ])
        gripper_partial = GripperTools(ep_partial, chunk_config=cfg)
        with patch("evoab.tools.gripper.chunks.snapshot_images", return_value=[]):
            out = execute_chunk(ep_partial, rep, cfg, {"actions": [[0.01, 0.02, 0.0], [0.02, 0.03, 0.0]]}, stopped_fn=gripper_partial._stopped)
        self.assertFalse(out.success)
        self.assertEqual(out.extra["executed_rows"], 0)
        self.assertEqual(out.action.executed, "some")
        self.assertIs(out.action.stopped, True)
        self.assertFalse(out.action.operator_required)

        # 2) Physical robot requires operator recovery -> operator_required=True, stopped=None
        ep_op = make_episode([
            SimpleNamespace(execution_status="partial", feedback={"stop_confirmed": True, "requires_operator_recovery": True, "diagnostics": "estop"}),
        ])
        gripper_op = GripperTools(ep_op, chunk_config=cfg)
        with patch("evoab.tools.gripper.chunks.snapshot_images", return_value=[]):
            out = execute_chunk(ep_op, rep, cfg, {"actions": [[0.01, 0.02, 0.0]]}, stopped_fn=gripper_op._stopped)
        self.assertIs(out.action.stopped, None)
        self.assertTrue(out.action.operator_required)

        # 3) Uncertain execution -> executed="unknown", stopped MUST be None even if stop_confirmed=True
        ep_unc = make_episode([
            SimpleNamespace(execution_status="partial", feedback={"execution_outcome": "unknown", "stop_confirmed": True}),
        ], uncertain=True)
        gripper_unc = GripperTools(ep_unc, chunk_config=cfg)
        with patch("evoab.tools.gripper.chunks.snapshot_images", return_value=[]):
            out = execute_chunk(ep_unc, rep, cfg, {"actions": [[0.01, 0.02, 0.0]]}, stopped_fn=gripper_unc._stopped)
        self.assertEqual(out.action.executed, "unknown")
        self.assertIs(out.action.stopped, None)

        # 4) Cancel between rows preserves accepted step 0 and does not execute row 1
        cancel = threading.Event()
        ep_cancel = make_episode([SimpleNamespace(execution_status="completed", feedback={"stop_confirmed": True})])
        orig_accept = ep_cancel.accept_primitive
        def accept_and_cancel(reply):
            orig_accept(reply)
            cancel.set()
        ep_cancel.accept_primitive = accept_and_cancel
        gripper_cancel = GripperTools(ep_cancel, chunk_config=cfg)
        with patch("evoab.tools.gripper.chunks.snapshot_images", return_value=[]):
            out = execute_chunk(
                ep_cancel, rep, cfg,
                {"actions": [[0.01, 0.02, 0.0], [0.02, 0.03, 0.0]]},
                stopped_fn=gripper_cancel._stopped,
                cancel_event=cancel,
            )
        self.assertFalse(out.success)
        self.assertEqual(out.extra["executed_rows"], 1)
        self.assertEqual(out.extra["feedback"]["stop_reason"], "cancelled")
        self.assertEqual(out.action.executed, "some")
        self.assertFalse(out.action.complete)

    def test_native_agent_cancel_propagates_to_running_loop(self):
        import asyncio
        import threading
        from evoab.agent.loop import NativeAgent
        from evoab.agent.calls import RecordingHook

        agent = NativeAgent(model="demo")
        agent.cancel("interrupted")
        res = agent.run(
            prompt=SimpleNamespace(system="s", user="u", images=()),
            task="t",
            toolkit=None,
            executor=SimpleNamespace(get_tool_schemas=lambda: []),
            session_dir=Path(tempfile.mkdtemp()),
        )
        self.assertFalse(res.success)
        self.assertEqual(res.stop_reason, "cancelled")
        self.assertEqual(res.turns_used, 0)

        # RecordingHook also aborts before_iteration / before_model_request / before_execute_tools when cancelled.
        cancelled = threading.Event()
        cancelled.set()
        with tempfile.TemporaryDirectory() as td:
            hook = RecordingHook(Path(td) / "agent", is_cancelled=cancelled.is_set)
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(hook.before_model_request())
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(hook.before_execute_tools(SimpleNamespace(response=None, tool_calls=[])))


class Experience(unittest.TestCase):
    def test_programs_promoted_only_after_success(self):
        from evoab.agent.memory import experience
        method = read_recipe_file(EXAMPLES / "code_iterate.yaml")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(experience_dir=str(root / "exp"), recipe=method)
            for index, success in enumerate((False, True, None)):
                run = root / f"run{index}"
                (run / "scratch").mkdir(parents=True)
                experience.prepare(args, run)
                programs = Path(args.programs_dir)
                (programs / f"attempt{index}.py").write_text("print(1)\n")
                experience.persist(args, run, success)
            kept = sorted(p.name for p in (root / "exp" / "programs").iterdir())
            self.assertEqual(kept, ["attempt1.py"])
            log = [json.loads(line) for line in (root / "exp" / "episodes.jsonl").read_text().splitlines()]
            self.assertEqual([entry["kept"] for entry in log], [[], ["programs"], []])

    def test_replace_preserves_previous_programs_on_swap_failure_and_recovers_backup(self):
        from evoab.agent.memory import experience
        method = read_recipe_file(EXAMPLES / "code_iterate.yaml")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exp_root = root / "exp"
            target = exp_root / "programs"
            target.mkdir(parents=True)
            (target / "good.py").write_text("v1 = True\n", encoding="utf-8")

            incoming_src = root / "new_programs"
            incoming_src.mkdir()
            (incoming_src / "good.py").write_text("v2 = True\n", encoding="utf-8")

            # Simulate rename failure when moving .incoming into target -> original programs/ must be restored.
            orig_rename = Path.rename
            def failing_rename(self_path: Path, dst: Path):
                if self_path.name == "programs.incoming":
                    raise OSError("simulated rename failure")
                return orig_rename(self_path, dst)

            with patch.object(Path, "rename", failing_rename):
                with self.assertRaisesRegex(OSError, "simulated rename failure"):
                    experience._replace(incoming_src, target)
            self.assertTrue(target.is_dir())
            self.assertEqual((target / "good.py").read_text(encoding="utf-8"), "v1 = True\n")
            self.assertFalse((exp_root / "programs.previous").exists())
            self.assertFalse((exp_root / "programs.incoming").exists())

            # Simulate crash right after target -> programs.previous before incoming rename -> prepare recovers it.
            target.rename(exp_root / "programs.previous")
            (exp_root / "programs.incoming").mkdir()
            run_dir = root / "run_recover"
            (run_dir / "scratch").mkdir(parents=True)
            args = SimpleNamespace(experience_dir=str(exp_root), recipe=method)
            experience.prepare(args, run_dir)
            self.assertTrue(target.is_dir())
            self.assertEqual((target / "good.py").read_text(encoding="utf-8"), "v1 = True\n")
            self.assertEqual((Path(args.programs_dir) / "good.py").read_text(encoding="utf-8"), "v1 = True\n")
            self.assertFalse((exp_root / "programs.previous").exists())
            self.assertFalse((exp_root / "programs.incoming").exists())

class HarnessEfficiencyTests(unittest.TestCase):
    def test_default_agent_uses_immediate_return_mode(self):
        from evoab.apps.workbench.launcher import tool_groups

        method = get_method("agent").recipe
        self.assertEqual(method.execution.return_mode, "immediate")
        groups = tool_groups("libero", "agent")
        self.assertNotIn("jobs", groups)

    def test_motion_profiles_and_in_place_rotation_waypoint(self):
        import math
        import numpy as np
        from evoab.envs.protocol.contracts import (
            ArmCommand,
            ArmDescription,
            ArmState,
            EnvironmentDescription,
            EnvironmentState,
            PathCommand,
            Pose,
            PosePathCheckRequest,
            StateMeasurement,
        )
        from evoab.tools.gripper.contracts import MOTION_PROFILES, MoveRequest
        from evoab.tools.gripper.motion import nominal_pose_path
        from evoab.envs.protocol.pose import quaternion_distance, rpy_to_quaternion
        from evoab.tools.gripper.pose import pose_waypoint

        self.assertLessEqual(MOTION_PROFILES["approach"].position_tolerance_m, 0.01)
        self.assertLessEqual(MOTION_PROFILES["precision"].position_tolerance_m, 0.005)
        req = MoveRequest(targets=[{"arm": "arm", "pose": [0, 0, 1, 0, 0, 0]}], max_steps=48)
        self.assertEqual(req.max_steps, 48)
        path_cmd = PathCommand(
            arms={"arm": ArmCommand(pose=Pose(position=[0.0, 0.0, 1.0], quaternion=[1.0, 0.0, 0.0, 0.0]), gripper=1.0)},
            max_segments=req.max_steps,
            segment_m=0.04,
        )
        self.assertEqual(path_cmd.max_segments, 48)

        # nominal_pose_path outputs up to 32 (default) and 48 (max) waypoints must validate in PosePathCheckRequest.
        env_desc = EnvironmentDescription(
            arms=[ArmDescription(name="arm", control_frame="world", grasp_site_description="tip", rotation_radius_m=0.15)],
            cameras=[],
            control_frequency_hz=20.0,
            max_episode_steps=200,
        )
        start_state = EnvironmentState(
            arms={"arm": ArmState(control_pose=Pose(position=[0.0, 0.0, 0.5], quaternion=[1.0, 0.0, 0.0, 0.0]),
                                  gripper=1.0, gripper_command=1.0)},
            state_version=0,
            native_steps=0,
        )
        start_meas = StateMeasurement(state=start_state, measured_at=1.0)
        for budget in (32, 48):
            long_req = MoveRequest(
                targets=[{"arm": "arm", "pose": [5.0, 0.0, 0.5, 0.0, 0.0, 0.0]}],
                profile="precision",
                max_steps=budget,
            )
            waypoints, reaches_goal = nominal_pose_path(env_desc, start_state, long_req)
            self.assertEqual(len(waypoints), budget)
            self.assertFalse(reaches_goal)
            check_req = PosePathCheckRequest(waypoints=waypoints, start=start_meas)
            self.assertEqual(len(check_req.waypoints), budget)

        # In-place 90 deg rotation uses full max_step_m budget (2x faster than half-budget cap).
        q0 = rpy_to_quaternion([math.pi, 0.0, 0.0])
        q1 = rpy_to_quaternion([math.pi, 0.0, math.pi / 2])
        cur = np.concatenate(([0.0, 0.0, 1.0], q0))
        wp = pose_waypoint(cur, [0.0, 0.0, 1.0], q1, max_step_m=0.04, rotation_radius_m=0.15)
        rot_step = quaternion_distance(q0, wp[3:])
        self.assertGreater(rot_step, 0.25)
        self.assertLessEqual(2 * 0.15 * math.sin(rot_step / 2), 0.04 + 1e-9)

        # Pure translation + rotation stays within total max_step_m displacement.
        wp_both = pose_waypoint(cur, [0.2, 0.0, 1.0], q1, max_step_m=0.04, rotation_radius_m=0.15)
        rot_both = 2 * 0.15 * math.sin(quaternion_distance(q0, wp_both[3:]) / 2)
        trans_both = float(np.linalg.norm(wp_both[:3] - cur[:3]))
        self.assertLessEqual(rot_both + trans_both, 0.04 + 1e-9)

    def test_libero_osc_closing_axis_local(self):
        import numpy as np
        from scipy.spatial.transform import Rotation
        from evoab.envs.libero.osc import LiberoOSC

        osc = object.__new__(LiberoOSC)
        rot = Rotation.from_euler("xyz", [np.pi, 0.0, 0.3])
        # Pads separated along gripper's local X axis in world frame.
        left_world = rot.apply(np.array([-0.04, 0.0, 0.0]))
        right_world = rot.apply(np.array([0.04, 0.0, 0.0]))
        osc.site = 0
        osc.pads = [[0], [1]]
        osc.data = SimpleNamespace(
            geom_xpos=np.vstack([left_world, right_world]),
            site_xmat=np.array([rot.as_matrix().ravel()]),
        )
        axis_name, vec = osc.closing_axis_local()
        self.assertEqual(axis_name, "local X")
        self.assertEqual(vec, [1.0, 0.0, 0.0])


class RuntimeAbortAndReplanningRegressions(unittest.TestCase):
    def test_timeout_abort_does_not_mark_user_cancelled(self):
        import threading
        from evoab.session import Session

        session = object.__new__(Session)
        session._closed = False
        session._assembly = None
        session._agent = None
        session._role_agents = set()
        session._role_lock = threading.Lock()
        session._cancel_event = threading.Event()
        session._user_cancelled = threading.Event()

        session._abort_active_work("timeout")
        self.assertTrue(session._cancel_event.is_set())
        self.assertFalse(session._user_cancelled.is_set())

        session.cancel()
        self.assertTrue(session._user_cancelled.is_set())

    def test_scheduler_close_cancels_queued_jobs_without_executing_them(self):
        import threading
        import time
        from evoab.runtime.scheduler import JobRegistry, ResourceScheduler, ToolExecutionPolicy

        registry = JobRegistry()
        scheduler = ResourceScheduler(registry)
        started = threading.Event()
        release = threading.Event()
        executed = []

        def first():
            executed.append("first")
            started.set()
            release.wait(timeout=5.0)
            return "first_done"

        def second():
            executed.append("second")
            return "second_done"

        j1 = registry.create("move", {}, "episode")
        scheduler.submit(j1, first, concurrency="exclusive")
        self.assertTrue(started.wait(timeout=2.0))
        j2 = registry.create("move", {}, "episode")
        scheduler.submit(j2, second, concurrency="exclusive")
        self.assertEqual(registry.get(j2.job_id).status, "queued")

        close_thread = threading.Thread(target=scheduler.close, kwargs={"drain_timeout": 5.0})
        close_thread.start()
        time.sleep(0.05)
        release.set()
        close_thread.join(timeout=5.0)

        self.assertEqual(executed, ["first"])
        self.assertEqual(registry.get(j1.job_id).status, "succeeded")
        self.assertEqual(registry.get(j2.job_id).status, "cancelled")

    def test_replanning_does_not_brick_move_chunk_run_code_or_actor_act(self):
        from evoab.runtime.replanning import ReplanningToolExecutor
        from evoab.tools.gripper.provider import MOVE_CHUNK, tool_policies as gripper_policies
        from evoab.tools.hybrid.provider import HybridTools, tool_policies as hybrid_policies
        from evoab.tools.code.provider import CodeTools, RUN_CODE, tool_policies as code_policies
        from evoab.tools.toolkit import ActionOutcome, ToolOutput, ToolProvider, ToolSpec, Toolkit, bind_tools, schema

        # 1) MOVE_CHUNK must not declare contradictory replan_observation=True.
        self.assertFalse(gripper_policies()[MOVE_CHUNK].replan_observation)

        # 2) run_code Python runtime error must not brick future run_code calls into operator_required.
        with tempfile.TemporaryDirectory() as tmp:
            code_tools = CodeTools(workspace_dir=Path(tmp) / "scratch", image_dir=Path(tmp) / "images")
            try:
                tk = Toolkit()
                tk.register_tools(code_tools.get_tools())
                executor = ReplanningToolExecutor(tk, code_policies(), tool_return_mode="immediate")
                try:
                    r1 = executor.call(RUN_CODE, {"code": "raise ValueError('typo')"})
                    self.assertFalse(r1.output.success)
                    self.assertNotIn("replan", r1.output.extra)
                    r2 = executor.call(RUN_CODE, {"code": "print('recovered')"})
                    self.assertTrue(r2.output.success, r2.output.error)
                    self.assertIn("recovered", r2.output.extra["stdout"])
                finally:
                    executor.close()
            finally:
                code_tools.close()

        # 3) actor_act zero-execution failure must not lock episode into operator_required.
        class _DummyActorProvider(ToolProvider):
            provider_id = "hybrid"

            def __init__(self):
                self.calls = 0

            def get_tools(self):
                return bind_tools(
                    [ToolSpec("actor_act", "dummy", schema({}))],
                    provider_id=self.provider_id,
                    handlers={"actor_act": self.act},
                )

            def act(self):
                self.calls += 1
                if self.calls == 1:
                    return ToolOutput(
                        success=False,
                        error="actor offline",
                        extra={"no_execution": True},
                        action=ActionOutcome(complete=False, executed="none", stopped=True),
                    )
                return ToolOutput(
                    success=True,
                    extra={},
                    action=ActionOutcome(complete=True, executed="full", stopped=True),
                )

        tk2 = Toolkit()
        tk2.register_tools(_DummyActorProvider().get_tools())
        exec2 = ReplanningToolExecutor(tk2, hybrid_policies(), tool_return_mode="immediate")
        try:
            a1 = exec2.call("actor_act", {})
            self.assertFalse(a1.output.success)
            self.assertNotIn("replan", a1.output.extra)
            a2 = exec2.call("actor_act", {})
            self.assertTrue(a2.output.success, a2.output.error)
        finally:
            exec2.close()

        # Verify HybridTools.actor_act emits explicit ActionOutcome + top-level no_execution on failure.
        fake_episode = SimpleNamespace(
            latest_snapshot=None,
            description=SimpleNamespace(environment=SimpleNamespace(cameras=[])),
            state=SimpleNamespace(model_dump=lambda mode="json": {"step": 0, "arms": {}, "metadata": {}}),
            artifact_mirror=None,
            env=None,
        )
        ht = HybridTools(fake_episode, actor=object(), binding=object(), reviewer=None)
        ht.runner = SimpleNamespace(
            run=lambda **_: {
                "chunks": [],
                "acknowledged_commands": 0,
                "execution_uncertain": False,
                "execution_started": False,
                "executed_actions": 0,
                "chunks_executed": 0,
                "duration_s": 0.01,
                "stop_reason": "actor_error",
                "error": "actor unavailable",
                "error_stage": "predict",
                "artifact_error": None,
            }
        )
        out = ht.actor_act(instruction="x", active_groups=["arm"])
        self.assertIsNotNone(out.action)
        self.assertEqual(out.action.executed, "none")
        self.assertTrue(out.extra.get("no_execution"))

    def test_code_worker_isolates_fd1_and_large_stderr_and_strips_service_urls(self):
        import os
        from evoab.tools.code.provider import CodeTools

        with tempfile.TemporaryDirectory() as tmp:
            old_env = os.environ.get("EVOAB_ENV_URL")
            os.environ["EVOAB_ENV_URL"] = "http://127.0.0.1:9999"
            try:
                ct = CodeTools(workspace_dir=Path(tmp) / "scratch", image_dir=Path(tmp) / "images")
                try:
                    # Direct fd 1 write + >128KB fd 2 write must neither corrupt RPC nor deadlock.
                    res1 = ct.run_code(
                        code=(
                            "import os, subprocess, sys\n"
                            "os.write(1, b'raw-fd1-noise\\n')\n"
                            "subprocess.run([sys.executable, '-c', "
                            "'import sys; sys.stdout.write(\"subproc-noise\" + chr(10)); sys.stderr.write(\"E\" * 131072)'], check=True)\n"
                            "print('clean-stdout')\n"
                            "print('ENV_LEAK=', os.environ.get('EVOAB_ENV_URL'))\n"
                        ),
                        timeout_s=15.0,
                    )
                    self.assertTrue(res1.success, res1.error)
                    self.assertIn("clean-stdout", res1.extra["stdout"])
                    self.assertIn("ENV_LEAK= None", res1.extra["stdout"])
                    # Worker must remain synchronized for subsequent calls.
                    res2 = ct.run_code(code="print('still-in-sync')", timeout_s=10.0)
                    self.assertTrue(res2.success, res2.error)
                    self.assertIn("still-in-sync", res2.extra["stdout"])
                finally:
                    ct.close()
            finally:
                if old_env is None:
                    os.environ.pop("EVOAB_ENV_URL", None)
                else:
                    os.environ["EVOAB_ENV_URL"] = old_env

    def test_robot_tool_refuses_mid_batch_call_after_episode_ended(self):
        import asyncio
        from evoab.agent.calls import ImageInbox, RecordingHook, RobotTool

        with tempfile.TemporaryDirectory() as tmp:
            ended = False
            called = []

            class _FakeExecutor:
                def call(self, name, kwargs):
                    called.append(name)
                    raise AssertionError("Should not execute once episode ended")

            hook = RecordingHook(Path(tmp), should_stop=lambda: ended)
            tool = RobotTool(
                {"name": "move", "description": "m", "input_schema": {}},
                _FakeExecutor(),
                ImageInbox(),
                hook=hook,
            )
            ended = True
            res = asyncio.run(tool.execute())
            self.assertEqual(called, [])
            self.assertTrue(hook.stopped_by_episode)
            self.assertIn("episode_ended", str(res))

    def test_run_code_mid_script_failure_propagates_inner_execution_outcome(self):
        from evoab.runtime.replanning import ReplanningToolExecutor
        from evoab.runtime.scheduler import ToolExecutionPolicy
        from evoab.tools.code.bridge import CodePolicyBridge
        from evoab.tools.code.provider import CodeTools, RUN_CODE, tool_policies as code_policies
        from evoab.tools.toolkit import ActionOutcome, ToolOutput, ToolProvider, ToolSpec, Toolkit, bind_tools, schema

        with tempfile.TemporaryDirectory() as tmp:
            state = {"moves": 0, "obs": 0}

            class _WorldProvider(ToolProvider):
                provider_id = "fake_world"

                def get_tools(self):
                    return bind_tools(
                        [
                            ToolSpec("ping", "read-only ping", schema({})),
                            ToolSpec("bump", "mutating action", schema({"uncertain": {"type": "boolean"}})),
                            ToolSpec("get_image", "observation", schema({})),
                        ],
                        provider_id=self.provider_id,
                        handlers={
                            "ping": lambda: ToolOutput(success=True, extra={"moves": state["moves"]}),
                            "bump": self._bump,
                            "get_image": self._obs,
                        },
                    )

                def _bump(self, uncertain: bool = False):
                    state["moves"] += 1
                    if uncertain:
                        return ToolOutput(
                            success=False,
                            error="lost ack",
                            extra={"execution_uncertain": True},
                            action=ActionOutcome(complete=False, executed="unknown", stopped=None),
                        )
                    return ToolOutput(success=True, extra={"moves": state["moves"]})

                def _obs(self):
                    state["obs"] += 1
                    return ToolOutput(success=True, extra={"snapshot_id": f"snap-{state['obs']}"})

            code_tools = CodeTools(workspace_dir=Path(tmp) / "scratch", image_dir=Path(tmp) / "images")
            try:
                tk = Toolkit()
                tk.register_tools(_WorldProvider().get_tools())
                tk.register_tools(code_tools.get_tools())
                policies = {
                    **code_policies(),
                    "ping": ToolExecutionPolicy(resource_key="obs", concurrency="parallel", mutates_world=False),
                    "bump": ToolExecutionPolicy(resource_key="arm", concurrency="exclusive", mutates_world=True),
                    "get_image": ToolExecutionPolicy(
                        resource_key="obs", concurrency="parallel", mutates_world=False, replan_observation=True
                    ),
                }
                executor = ReplanningToolExecutor(tk, policies, tool_return_mode="immediate")
                code_tools.bind_executor(executor)
                try:
                    # 1) Read-only inner call followed by script exception -> executed="none", no replan.
                    r_ro = executor.call(RUN_CODE, {"code": "robot.call('ping')\nraise ValueError('read-only crash')"})
                    self.assertFalse(r_ro.output.success)
                    self.assertEqual(r_ro.output.action.executed, "none")
                    self.assertNotIn("replan", r_ro.output.extra)

                    # 2) Mutating inner call succeeds, then script crashes -> executed="partial", triggers replan!
                    r_part = executor.call(RUN_CODE, {"code": "robot.call('bump')\nraise RuntimeError('mid-script crash')"})
                    self.assertEqual(state["moves"], 1)
                    self.assertFalse(r_part.output.success)
                    self.assertEqual(r_part.output.action.executed, "partial")
                    self.assertTrue(r_part.output.action.stopped)
                    self.assertEqual(r_part.output.extra["replan"]["phase"], "observation_required")

                    # Next run_code must be refused until a fresh observation clears the replan.
                    r_blocked = executor.call(RUN_CODE, {"code": "print('should be blocked')"})
                    self.assertFalse(r_blocked.output.success)
                    self.assertEqual(r_blocked.output.extra.get("reason"), "replan_required")

                    obs = executor.call("get_image", {})
                    self.assertTrue(obs.output.success)
                    self.assertEqual(obs.output.extra["replan"]["phase"], "ready_to_replan")

                    # 3) Uncertain inner call -> executed="unknown", execution_uncertain=True, operator_required.
                    r_unk = executor.call(RUN_CODE, {"code": "robot.call('bump', uncertain=True)"})
                    self.assertFalse(r_unk.output.success)
                    self.assertEqual(r_unk.output.action.executed, "unknown")
                    self.assertTrue(r_unk.output.extra.get("execution_uncertain"))
                    self.assertEqual(r_unk.output.extra["replan"]["phase"], "operator_required")
                finally:
                    executor.close()
            finally:
                code_tools.close()

    def test_pr149_review_timeout_category_worker_crash_fd_cleanup_and_hybrid_uncertain(self):
        import os
        import time
        from evoab.agent.contracts import AgentResult
        from evoab.envs.prepared_episode import PreparedEpisodeSession
        from evoab.tools.code.provider import CodeTools, RUN_CODE
        from evoab.tools.hybrid.provider import HybridTools

        # 1) PreparedEpisodeSession.finalize preserves stop_reason='timeout' over 'agent_error'.
        prep = object.__new__(PreparedEpisodeSession)
        prep.result = None
        prep.episode = SimpleNamespace(
            env=SimpleNamespace(uncertain=False),
            task_success=False,
            storage_errors={},
            finalize=lambda *, reason: {"reason": reason, "task_success": False},
        )
        outcome = prep.finalize(
            agent_result=AgentResult(success=False, error="Episode timeout budget exhausted", stop_reason="timeout"),
            error=None,
        )
        self.assertEqual(outcome.failure_category, "timeout")
        self.assertEqual(outcome.metadata["reason"], "timeout")

        # 2) Worker crash (os._exit(1)) marks execution_uncertain=True and ActionOutcome(executed="unknown", stopped=None).
        # 3) Non-inheritable EVOAB_CODE_RPC_FD + post-exit killpg: background child spawned via os.system
        #    neither hangs execute() nor survives after worker exit/crash.
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "child.pid"
            ct = CodeTools(workspace_dir=Path(tmp) / "scratch", image_dir=Path(tmp) / "images")
            try:
                t0 = time.monotonic()
                res = ct.run_code(
                    code=(
                        "import os, subprocess, sys\n"
                        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
                        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
                        "os._exit(1)\n"
                    ),
                    timeout_s=5.0,
                )
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 3.0, f"execute() hung waiting on inherited RPC FD ({elapsed:.2f}s)")
                self.assertFalse(res.success)
                self.assertTrue(res.extra.get("execution_uncertain"))
                self.assertEqual(res.action.executed, "unknown")
                self.assertIsNone(res.action.stopped)
                if pid_file.is_file():
                    child_pid = int(pid_file.read_text().strip())
                    # Give kernel a brief moment to reap the SIGKILLed process group member.
                    alive = True
                    for _ in range(20):
                        try:
                            os.kill(child_pid, 0)
                            time.sleep(0.05)
                        except ProcessLookupError:
                            alive = False
                            break
                    self.assertFalse(alive, f"orphaned child process {child_pid} survived worker exit")
            finally:
                ct.close()

        # 4) HybridTools.actor_act with execution_uncertain=True and error=None reports success=False.
        fake_episode = SimpleNamespace(
            latest_snapshot=None,
            description=SimpleNamespace(environment=SimpleNamespace(cameras=[])),
            state=SimpleNamespace(model_dump=lambda mode="json": {"step": 0, "arms": {}, "metadata": {}}),
            artifact_mirror=None,
            env=None,
        )
        ht = HybridTools(fake_episode, actor=object(), binding=object(), reviewer=None)
        ht.runner = SimpleNamespace(
            run=lambda **_: {
                "chunks": [],
                "acknowledged_commands": 1,
                "execution_uncertain": True,
                "execution_started": True,
                "executed_actions": 1,
                "chunks_executed": 1,
                "duration_s": 0.01,
                "stop_reason": "uncertain",
                "error": None,
                "error_stage": None,
                "artifact_error": None,
            }
        )
        out = ht.actor_act(instruction="x", active_groups=["arm"])
        self.assertFalse(out.success)
        self.assertEqual(out.action.executed, "unknown")
        self.assertIsNone(out.action.stopped)


if __name__ == "__main__":
    unittest.main(verbosity=2)
