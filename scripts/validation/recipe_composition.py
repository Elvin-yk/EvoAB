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
                "skills",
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
        with self.assertRaisesRegex(ValueError, "write: true"):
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

        # Opting into background mode with a job tool preserves background return mode.
        request = LaunchRequest("libero", "", "t", "preset", method="agent",
                                params={"execution.return_mode": "background"},
                                visible_tools=["move", "capture_scene", "finish", "wait_for_tool"])
        resolved = resolve_run_recipe(request, {"id": "agent"})
        self.assertEqual({item.id: item.tools for item in resolved.entry.capabilities},
                         {"scene": ["capture_scene"], "gripper": ["move"], "episode": ["finish"]})
        self.assertEqual(resolved.entry.job_tools, ["wait_for_tool"])
        self.assertEqual(resolved.execution.return_mode, "background")
        self.assertFalse(resolved.entry.initial_observation)

        # Turning off all tools except move_chunk yields Direct Control automatically:
        # return_mode becomes immediate and initial_observation becomes True.
        direct_req = LaunchRequest("libero", "", "t", "preset", method="agent",
                                   visible_tools=["move_chunk"])
        direct = resolve_run_recipe(direct_req, {"id": "agent"})
        self.assertEqual({item.id: item.tools for item in direct.entry.capabilities},
                         {"gripper": ["move_chunk"]})
        self.assertEqual(direct.execution.return_mode, "immediate")
        self.assertTrue(direct.entry.initial_observation)

        # Continuous code selection keeps write_code + run_code + finish without forcing initial_observation.
        code_req = LaunchRequest("libero", "", "t", "preset", method="agent",
                                 visible_tools=["write_code", "run_code", "finish"])
        code_rec = resolve_run_recipe(code_req, {"id": "agent"})
        self.assertEqual({item.id: item.tools for item in code_rec.entry.capabilities},
                         {"code": ["write_code", "run_code"], "episode": ["finish"]})
        self.assertEqual(code_rec.execution.return_mode, "immediate")
        self.assertFalse(code_rec.entry.initial_observation)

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
                self.assertEqual(visible, {"list_skills", "read_skill", "view_env_state", "capture_scene",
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

        with self.assertRaisesRegex(ValueError, "Planner cannot use execution tools"):
            team_roles("libero", [{"role": "planner", "tools": ["capture_scene", "run_code"], "delegate_to": []}])

        # Multi-role recipe: entry has code + view_env_state + capture_scene + delegate; worker owns gripper (move).
        # Entry's run_code MUST succeed calling its authorized tool (view_env_state),
        # MUST be refused worker's move both client-side and server-side, AND unauthenticated bridge calls must fail!
        data = recipe(
            main={
                "capabilities": [
                    "skills",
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
        with assembled(config(recipe=str(path)), self.directory) as (assembly, *_):
            # Unauthenticated call directly on the bridge (outside active_scope) must be rejected.
            unauth = assembly.code_tools._bridge.call("list_skills", {}).output
            self.assertFalse(unauth.success)
            self.assertIn("Unauthorized", unauth.error or "")

            written = assembly.entry_executor.call("write_code", {
                "path": "main.py",
                "mode": "write",
                "code": (
                    "allowed = robot.tools.list_skills()\n"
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
        view = ToolView(SerialToolExecutor(toolkit), {"a"}, registered=toolkit.get_tool_names())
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

    def test_skills_are_staged_and_seeded(self):
        from evoab.agent.memory import experience
        data = get_method("agent").recipe.model_dump(mode="json")
        data["roles"]["main"]["capabilities"][0] = {"id": "skills", "options": {"write": True}}
        data["loop"]["episodes"] = {"carry": ["skills"], "keep": "always"}
        method = Recipe.model_validate(data)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(experience_dir=str(root / "exp"), recipe=method)
            run = root / "run"
            (run / "scratch").mkdir(parents=True)
            experience.prepare(args, run)
            staged = Path(args.skills_root)
            self.assertTrue((staged / "general").is_dir())
            (staged / "libero").mkdir(exist_ok=True)
            (staged / "libero" / "learned.md").write_text("lesson\n")
            experience.persist(args, run, False)
            self.assertEqual((root / "exp" / "skills" / "libero" / "learned.md").read_text(), "lesson\n")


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
        from evoab.tools.gripper.pose import pose_waypoint, quaternion_distance, rpy_to_quaternion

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

    def test_prune_stale_images_batches_and_preserves_text(self):
        from evoab.agent.calls import prune_stale_images

        def img_msg(tag: str) -> dict:
            return {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"obs {tag}"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{tag}"}},
                ],
            }

        messages = [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": [{"type": "text", "text": "pick pan"}, {"type": "image_url", "image_url": {"url": "data:0"}}]},
            {"role": "assistant", "content": "ok"},
            img_msg("1"),
            img_msg("2"),
            img_msg("3"),
        ]
        # 4 image messages == threshold: must NOT mutate yet (preserves KV prefix cache).
        self.assertEqual(prune_stale_images(messages, keep_recent=2, prune_threshold=4), 0)

        # 5th image message crosses threshold: prunes oldest 3 down to newest 2 while keeping len(messages) & text.
        messages.append(img_msg("4"))
        pruned = prune_stale_images(messages, keep_recent=2, prune_threshold=4)
        self.assertEqual(pruned, 3)
        self.assertEqual(len(messages), 7)
        # Instruction text in message 1 preserved; image stripped.
        self.assertTrue(any(p.get("text") == "pick pan" for p in messages[1]["content"]))
        self.assertFalse(any(p.get("type") == "image_url" for p in messages[1]["content"]))
        # Newest 2 image messages keep their images intact.
        self.assertTrue(any(p.get("type") == "image_url" for p in messages[-2]["content"]))
        self.assertTrue(any(p.get("type") == "image_url" for p in messages[-1]["content"]))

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


class AsyncSnapshotAndFeedbackTests(unittest.TestCase):
    def _make_backend(self, *, physical_hardware: bool = False, stride: int | None = 1,
                      action_interval: int | None = None, step_lag: bool = False):
        import time as _time
        import numpy as np
        from evoab.envs.protocol.contracts import (
            ArmDescription, ArmState, CameraDescription, EnvironmentDescription,
            EnvironmentState, Pose, StateMeasurement, StepReceipt,
        )
        from evoab.envs.protocol.snapshots import CameraFrame, CapturedObservation

        class FakeBackend:
            def __init__(self):
                self.steps = 0
                self.position = [0.0, 0.0, 0.5]
                self.settled_position = [0.0, 0.0, 0.5]
                self.capture_calls = 0
                self.measure_calls = 0
                self.dispatched_targets: list[list[float]] = []
                metadata = {"physical_hardware": physical_hardware}
                if stride is not None:
                    metadata["image_recording_stride"] = stride
                if action_interval is not None:
                    metadata["action_snapshot_interval_steps"] = action_interval
                if physical_hardware:
                    metadata["motion_profiles"] = {
                        "standard": {"max_step_m": 0.02, "position_tolerance_m": 0.01, "orientation_tolerance_rad": 0.1},
                        "approach": {"max_step_m": 0.015, "position_tolerance_m": 0.008, "orientation_tolerance_rad": 0.08},
                        "precision": {"max_step_m": 0.006, "position_tolerance_m": 0.004, "orientation_tolerance_rad": 0.05},
                    }
                self.description = EnvironmentDescription(
                    arms=[ArmDescription(name="arm", control_frame="world", grasp_site_description="tip", rotation_radius_m=0.15)],
                    cameras=[CameraDescription(name="scene", role="scene", has_depth=False, has_calibration=False)],
                    control_frequency_hz=10.0,
                    max_episode_steps=100,
                    metadata=metadata,
                )

            def _state_from(self, pos):
                return EnvironmentState(
                    arms={"arm": ArmState(
                        control_pose=Pose(position=list(pos), quaternion=[1.0, 0.0, 0.0, 0.0]),
                        gripper=1.0, gripper_command=1.0,
                    )},
                    state_version=self.steps,
                    native_steps=self.steps,
                    ended=False,
                )

            def read_state(self):
                return self._state_from(self.position)

            def measure_state(self):
                self.measure_calls += 1
                self.position = list(self.settled_position)
                return StateMeasurement(state=self._state_from(self.position), measured_at=_time.time())

            def step_pose(self, command):
                target = list(command.arms["arm"].pose.position)
                self.dispatched_targets.append(target)
                if step_lag:
                    # Immediate post-dispatch receipt reports tiny initial motion (like real hardware at +0.1s),
                    # while the arm finishes moving toward the target before the next live measurement.
                    self.position = [
                        cur + 0.012 * (dst - cur) for cur, dst in zip(self.position, target)
                    ]
                    self.settled_position = [
                        cur + 0.94 * (dst - cur) for cur, dst in zip(self.position, target)
                    ]
                else:
                    self.position = list(target)
                    self.settled_position = list(target)
                self.steps += 1
                return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"executed_steps": 1})

            def capture(self, cameras=None, *, high_resolution=False):
                self.capture_calls += 1
                step_val = self.steps
                rgb = np.full((16, 16, 3), step_val % 256, dtype=np.uint8)
                state = self.read_state()
                return CapturedObservation(
                    "ep-105", state.state_version, _time.time(),
                    state.model_dump(mode="json"),
                    {"scene": CameraFrame(rgb)},
                )

            def finish(self, reason, status=None):
                return {"task_success": True, "native_steps": self.steps, "reason": reason}

            def close(self):
                return None

        return FakeBackend()

    def test_slow_png_encoding_does_not_delay_steps_or_captures_and_preserves_step_order(self):
        import time as _time
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from PIL import Image
        import numpy as np
        from evoab.envs.protocol.client import EnvironmentClient
        from evoab.envs.protocol.contracts import (
            ArmCommand, CaptureRequest, EpisodeInfo, FinishRequest, Pose, PoseCommand, StepRequest,
        )
        from evoab.envs.protocol.routes import build_router
        from evoab.envs.protocol.service import EnvironmentService
        from evoab.records.artifacts.store import ArtifactStore
        from evoab.servers.hosting import HttpServer, create_app

        orig_save = Image.Image.save

        def slow_save(img, fp, *args, **kwargs):
            # Simulate heavy PNG encoding on background step frames (steps 1..6), keeping init (0) fast.
            pixel = int(np.asarray(img)[0, 0, 0])
            if 1 <= pixel <= 6:
                _time.sleep(0.12)
            return orig_save(img, fp, *args, **kwargs)

        with TemporaryDirectory() as tmp:
            backend = self._make_backend(physical_hardware=False, stride=1, action_interval=1)
            info = EpisodeInfo(episode_id="ep-105", task="t", integration="custom", environment=backend.description)
            artifacts = ArtifactStore(Path(tmp) / "env")
            service = EnvironmentService(backend, info, artifacts)
            service.initialize()
            server = HttpServer(create_app(build_router(service)), host="127.0.0.1", port=0)
            url = server.start_background()
            client = EnvironmentClient(url)
            try:
                client.connect()
                with patch.object(Image.Image, "save", slow_save):
                    t0 = _time.perf_counter()
                    for idx in range(1, 7):
                        reply = client.step(StepRequest(
                            command=PoseCommand(arms={"arm": ArmCommand(
                                pose=Pose(position=[0.02 * idx, 0.0, 0.5], quaternion=[1.0, 0.0, 0.0, 0.0]),
                                gripper=1.0,
                            )}),
                            expected_state_version=idx - 1,
                        ))
                        self.assertIsNone(reply.snapshot)
                        self.assertEqual(reply.state_after.state_version, idx)
                    steps_elapsed = _time.perf_counter() - t0
                    # 6 steps * 0.12s = 0.72s if synchronous; async must return well before background finishes.
                    self.assertLess(steps_elapsed, 0.45)

                    # Synchronous POST /captures must encode only its own frame without waiting behind queued steps.
                    t_cap = _time.perf_counter()
                    cap = client.capture(CaptureRequest(cameras=["scene"]))
                    cap_elapsed = _time.perf_counter() - t_cap
                    self.assertEqual(cap["state_version"], 6)
                    self.assertLess(cap_elapsed, 0.35)
                    self.assertEqual(client.latest_snapshot()["state_version"], 6)

                    # finish() drains all queued step encodes before returning.
                    client.finish(FinishRequest(reason="done"))

                samples = client.sampled_images(0)
                self.assertEqual([item["native_step"] for item in samples], [0, 1, 2, 3, 4, 5, 6])
                for item in samples:
                    img = np.asarray(Image.open(item["image_paths"]["scene"]))
                    self.assertEqual(int(img[0, 0, 0]), item["native_step"])
                for idx in range(7):
                    self.assertEqual(client.record(idx)["state_version"], idx)
                self.assertEqual(client.record(-1)["state_version"], 6)
            finally:
                client.close()
                server.stop()
                service.close()

    def test_hardware_move_uses_fresh_live_feedback_and_sim_skips_extra_state_reads(self):
        import time as _time
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from PIL import Image
        import numpy as np
        from evoab.envs.protocol.client import EnvironmentClient
        from evoab.envs.protocol.contracts import EpisodeInfo
        from evoab.envs.protocol.routes import build_router
        from evoab.envs.protocol.service import EnvironmentService
        from evoab.records.artifacts.store import ArtifactStore
        from evoab.servers.hosting import HttpServer, create_app
        from evoab.tools.gripper.contracts import MoveRequest
        from evoab.tools.gripper.motion import ClientPrimitiveBackend, MotionExecutor

        orig_save = Image.Image.save

        def slow_save(img, fp, *args, **kwargs):
            if int(np.asarray(img)[0, 0, 0]) > 0:
                _time.sleep(0.10)
            return orig_save(img, fp, *args, **kwargs)

        # 1. Hardware backend with stale receipt + settled live state + slow PNG encoding.
        with TemporaryDirectory() as tmp:
            backend = self._make_backend(physical_hardware=True, stride=None, action_interval=1, step_lag=True)
            info = EpisodeInfo(episode_id="ep-hw", task="t", integration="r1_lite", environment=backend.description)
            artifacts = ArtifactStore(Path(tmp) / "env")
            service = EnvironmentService(backend, info, artifacts)
            service.initialize()
            server = HttpServer(create_app(build_router(service)), host="127.0.0.1", port=0)
            url = server.start_background()
            client = EnvironmentClient(url)
            try:
                client.connect()
                adapter = ClientPrimitiveBackend(client)
                with patch.object(Image.Image, "save", slow_save):
                    t0 = _time.perf_counter()
                    feedback = MotionExecutor(adapter).move(MoveRequest(
                        targets=[{"arm": "arm", "pose": [0.15, 0.0, 0.5, 0.0, 0.0, 0.0]}],
                        profile="standard",
                        max_steps=20,
                    ))
                    elapsed = _time.perf_counter() - t0
                self.assertTrue(feedback["pose_reached"])
                self.assertEqual(feedback["stop_reason"], "pose_reached")
                self.assertGreaterEqual(len(backend.dispatched_targets), 2)
                # Waypoint 1 commands +20mm; waypoint 2 must advance from live settled ~18.8mm to ~38.8mm
                # (NOT duplicate ~20.2mm from stale receipt).
                self.assertAlmostEqual(backend.dispatched_targets[0][0], 0.02, places=3)
                self.assertGreater(backend.dispatched_targets[1][0], 0.035)
                # 8 steps * 0.10s = 0.80s if PNG encoding blocked /steps; async move finishes well below that.
                self.assertLess(elapsed, 0.55)
                self.assertGreater(backend.measure_calls, 1)
            finally:
                client.close()
                server.stop()
                service.close()

        # 2. Simulated backend (physical_hardware=False) incurs zero extra GET /state calls.
        with TemporaryDirectory() as tmp:
            sim_backend = self._make_backend(physical_hardware=False, stride=8, action_interval=8, step_lag=False)
            info = EpisodeInfo(episode_id="ep-sim", task="t", integration="custom", environment=sim_backend.description)
            artifacts = ArtifactStore(Path(tmp) / "env")
            service = EnvironmentService(sim_backend, info, artifacts)
            service.initialize()
            server = HttpServer(create_app(build_router(service)), host="127.0.0.1", port=0)
            url = server.start_background()
            client = EnvironmentClient(url)
            try:
                client.connect()
                adapter = ClientPrimitiveBackend(client)
                feedback = MotionExecutor(adapter).move(MoveRequest(
                    targets=[{"arm": "arm", "pose": [0.16, 0.0, 0.5, 0.0, 0.0, 0.0]}],
                    profile="standard",
                    max_steps=16,
                ))
                self.assertTrue(feedback["pose_reached"])
                self.assertEqual(sim_backend.measure_calls, 0)
            finally:
                client.close()
                server.stop()
                service.close()

    def test_snapshot_queue_full_and_async_error_do_not_block_or_stall_records(self):
        import threading as _threading
        from tempfile import TemporaryDirectory
        import numpy as np
        from evoab.envs.protocol.contracts import (
            ArmCommand, EpisodeInfo, Pose, PoseCommand, RequestIdentity, StepRequest,
        )
        from evoab.envs.protocol.service import EnvironmentService
        from evoab.envs.protocol.snapshots import SnapshotStore
        from evoab.records.artifacts.store import ArtifactStore

        gate = _threading.Event()
        entered = _threading.Event()

        with TemporaryDirectory() as tmp:
            backend = self._make_backend(physical_hardware=False, stride=None, action_interval=1)
            info = EpisodeInfo(episode_id="ep-q", task="t", integration="custom", environment=backend.description)
            artifacts = ArtifactStore(Path(tmp) / "env")
            snapshots = SnapshotStore(artifacts, max_pending=1)
            orig_encode = snapshots._encode_and_store
            calls = {"n": 0}

            def gated_encode(obs, *, retain, sampled_step):
                calls["n"] += 1
                if obs.state_version == 1:
                    entered.set()
                    gate.wait(timeout=5.0)
                    raise RuntimeError("simulated encoder failure")
                return orig_encode(obs, retain=retain, sampled_step=sampled_step)

            snapshots._encode_and_store = gated_encode
            service = EnvironmentService(backend, info, artifacts, snapshots=snapshots)
            service.initialize()
            try:
                def do_step(seq: int):
                    return service.step(
                        RequestIdentity(episode_id="ep-q", request_id=f"req-{seq}", sequence=seq),
                        StepRequest(
                            command=PoseCommand(arms={"arm": ArmCommand(
                                pose=Pose(position=[0.01 * seq, 0.0, 0.5], quaternion=[1.0, 0.0, 0.0, 0.0]),
                                gripper=1.0,
                            )}),
                            expected_state_version=seq - 1,
                        ),
                    )

                r1 = do_step(1)
                self.assertEqual(r1["execution_status"], "completed")
                self.assertTrue(entered.wait(timeout=2.0))
                # Queue already has 1 pending item (step 1 in-flight); step 2 hits SnapshotQueueFull
                # without blocking or failing physical execution.
                r2 = do_step(2)
                self.assertEqual(r2["execution_status"], "completed")
                self.assertIn("SnapshotQueueFull", r2["artifact_error"])

                # Release step 1 (which fails in worker), then step 3 must publish and record(-1) must not stall.
                gate.set()
                snapshots.flush()
                self.assertIn("simulated encoder failure", service.latest_snapshot()["publication_error"])

                r3 = do_step(3)
                self.assertEqual(r3["execution_status"], "completed")
                self.assertEqual(service.record(-1)["state_version"], 3)
                self.assertEqual(service.latest_snapshot()["state_version"], 3)
            finally:
                gate.set()
                service.close()

    def test_simulation_stride_skips_discarded_intermediate_captures(self):
        from tempfile import TemporaryDirectory
        from evoab.envs.protocol.contracts import (
            ArmCommand, EpisodeInfo, FinishRequest, Pose, PoseCommand, RequestIdentity, StepRequest,
        )
        from evoab.envs.protocol.service import EnvironmentService
        from evoab.records.artifacts.store import ArtifactStore

        with TemporaryDirectory() as tmp:
            backend = self._make_backend(physical_hardware=False, stride=8, action_interval=8)
            info = EpisodeInfo(episode_id="ep-stride", task="t", integration="libero", environment=backend.description)
            artifacts = ArtifactStore(Path(tmp) / "env")
            service = EnvironmentService(backend, info, artifacts)
            service.initialize()
            try:
                for seq in range(1, 17):
                    service.step(
                        RequestIdentity(episode_id="ep-stride", request_id=f"r-{seq}", sequence=seq),
                        StepRequest(
                            command=PoseCommand(arms={"arm": ArmCommand(
                                pose=Pose(position=[0.005 * seq, 0.0, 0.5], quaternion=[1.0, 0.0, 0.0, 0.0]),
                                gripper=1.0,
                            )}),
                            expected_state_version=seq - 1,
                        ),
                    )
                service.finish(
                    RequestIdentity(episode_id="ep-stride", request_id="r-fin", sequence=17),
                    FinishRequest(reason="done"),
                )
                # Only steps 0, 8, and 16 should trigger capture (3 instead of 17).
                self.assertEqual(backend.capture_calls, 3)
                samples = service.snapshots.sampled_images(0)
                self.assertEqual([item["native_step"] for item in samples], [0, 8, 16])
            finally:
                service.close()

    def test_episode_gripper_move_returns_final_images_and_drains_samples_on_finalize(self):
        from tempfile import TemporaryDirectory
        from evoab.envs.prepared_episode import Episode
        from evoab.envs.protocol.client import EnvironmentClient
        from evoab.envs.protocol.contracts import EpisodeInfo
        from evoab.envs.protocol.routes import build_router
        from evoab.envs.protocol.service import EnvironmentService
        from evoab.records.artifacts.store import ArtifactStore
        from evoab.records.events.core import ObservationSampled
        from evoab.servers.hosting import HttpServer, create_app
        from evoab.tools.gripper.provider import GripperTools

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            backend = self._make_backend(physical_hardware=True, stride=1, action_interval=1, step_lag=True)
            info = EpisodeInfo(episode_id="ep-e2e", task="t", integration="r1_lite", environment=backend.description)
            service = EnvironmentService(backend, info, ArtifactStore(root / "env"))
            service.initialize()
            server = HttpServer(create_app(build_router(service)), host="127.0.0.1", port=0)
            url = server.start_background()
            client = EnvironmentClient(url)
            ep_artifacts = ArtifactStore(root / "session")
            events = []
            try:
                connected = client.connect()
                episode = Episode(client, connected, root / "session", artifacts=ep_artifacts)
                episode.bind_events(events.append)
                tools = GripperTools(episode)
                out = tools.move(
                    targets=[{"arm": "arm", "pose": [0.06, 0.0, 0.5, 0.0, 0.0, 0.0]}],
                    profile="standard",
                    max_steps=10,
                )
                self.assertTrue(out.success)
                self.assertTrue(out.extra["feedback"]["pose_reached"])
                self.assertEqual(len(out.images), 1)
                self.assertIsNotNone(out.extra["snapshot_id"])
                episode.finalize(reason="done")
                sampled_steps = [e.native_step for e in events if isinstance(e, ObservationSampled)]
                expected_steps = list(range(backend.steps + 1))
                self.assertEqual(sampled_steps, expected_steps)
            finally:
                ep_artifacts.close()
                client.close()
                server.stop()
                service.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
