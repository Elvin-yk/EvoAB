"""Offline checks for Studio v2 custom instructions, sampled trace frames and static assets."""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from evoab.apps.workbench import cli as wb_cli
from evoab.apps.workbench import launcher, runs, service, trace


class StudioWorkbenchTests(unittest.TestCase):
    def test_managed_benchmark_custom_instruction_validation_and_command(self):
        task = {
            "task": "libero_spatial/pick_bowl",
            "suite": "libero_spatial",
            "embodiment": "Panda",
            "instruction": "Pick up the black bowl and place it on the plate",
            "max_steps": 220,
        }
        fake_method = {
            "id": "agent",
            "label": "Unified Agent",
            "agent": "native",
            "fixed_effort": None,
            "roles": ["main"],
            "agents": [{"id": "native"}],
        }
        fake_agent = SimpleNamespace(
            cli_flags=(),
            options=(),
            validate_preset=None,
            probe_preset=None,
        )

        req_custom = launcher.LaunchRequest(
            integration="libero",
            profile="default",
            task=task["task"],
            model="demo-preset",
            instruction="  Move the black bowl 8 cm right of the plate  ",
        )
        with (
            patch.object(launcher, "methods", return_value=(fake_method,)),
            patch.object(launcher, "agent_launch", return_value=fake_agent),
            patch.object(launcher.benchmarks, "launch_target", return_value=("libero_spatial", "pick_bowl")),
            patch.object(launcher.benchmarks, "task_info", return_value=task),
            patch.object(launcher, "resolve_run_recipe", return_value=SimpleNamespace(entry=SimpleNamespace(brain=SimpleNamespace(model_preset=None)), roles={})),
            patch("evoab.agent.models.catalog.presets", return_value=[{"name": "demo-preset"}]),
        ):
            resolved = launcher.validate(req_custom)
            self.assertEqual(resolved["task"], task["task"])

            # Still reject external episode fields on managed benchmarks.
            with self.assertRaisesRegex(ValueError, "managed Docker containers"):
                launcher.validate(launcher.LaunchRequest(
                    integration="libero", profile="default", task=task["task"],
                    model="demo-preset", env_url="http://127.0.0.1:9999",
                ))

            # Reject NUL byte or overly long instruction.
            with self.assertRaisesRegex(ValueError, "8192"):
                launcher.validate(launcher.LaunchRequest(
                    integration="libero", profile="default", task=task["task"],
                    model="demo-preset", instruction="bad\x00instruction",
                ))

            # Verify launch() passes --instruction for custom instructions and omits it for default.
            captured = []
            clean_env = {k: v for k, v in os.environ.items() if k not in ("EVOAB_VERIFIER_URL", "EVOAB_VERIFIER_MODEL")}
            with TemporaryDirectory() as tmp, patch.dict(os.environ, clean_env, clear=True):
                root = Path(tmp)
                with patch.object(launcher.jobs, "start", side_effect=lambda cmd, rec, **kw: captured.append((cmd, kw)) or 1):
                    launcher.launch(req_custom, task, root)
                    req_default = launcher.LaunchRequest(
                        integration="libero", profile="default", task=task["task"],
                        model="demo-preset", instruction=task["instruction"],
                    )
                    launcher.launch(req_default, task, root)
                    req_opt_out = launcher.LaunchRequest(
                        integration="libero", profile="default", task=task["task"],
                        model="demo-preset", instruction="Move the black bowl 8 cm right of the plate",
                        verifier_model="none",
                    )
                    # validate() must accept verifier_model="none" as an opt-out sentinel.
                    launcher.validate(req_opt_out)
                    with patch.dict(os.environ, {
                        "EVOAB_VERIFIER_MODEL": "judge-preset",
                        "EVOAB_VERIFIER_URL": "http://127.0.0.1:9998",
                    }):
                        launcher.launch(req_opt_out, task, root)

            cmd_custom, meta_custom = captured[0]
            self.assertIn("--instruction", cmd_custom)
            self.assertEqual(cmd_custom[cmd_custom.index("--instruction") + 1], "Move the black bowl 8 cm right of the plate")
            self.assertIn("--verifier-model", cmd_custom)
            self.assertEqual(cmd_custom[cmd_custom.index("--verifier-model") + 1], "demo-preset")
            self.assertTrue(meta_custom["custom_instruction"])
            self.assertEqual(meta_custom["verifier_model"], "demo-preset")
            self.assertEqual(meta_custom["default_instruction"], task["instruction"])
            self.assertEqual(meta_custom["instruction"], "Move the black bowl 8 cm right of the plate")

            cmd_default, meta_default = captured[1]
            self.assertNotIn("--instruction", cmd_default)
            self.assertNotIn("--verifier-model", cmd_default)
            self.assertFalse(meta_default["custom_instruction"])
            self.assertIsNone(meta_default["verifier_model"])

            cmd_opt_out, meta_opt_out = captured[2]
            self.assertIn("--instruction", cmd_opt_out)
            self.assertNotIn("--verifier-model", cmd_opt_out)
            self.assertTrue(meta_opt_out["custom_instruction"])
            self.assertIsNone(meta_opt_out["verifier_model"])
            self.assertNotIn("EVOAB_VERIFIER_MODEL", meta_opt_out["env"])
            self.assertEqual(meta_opt_out["env"].get("EVOAB_VERIFIER_URL"), "http://127.0.0.1:9998")

    def test_workbench_cli_launch_accepts_instruction(self):
        parser = wb_cli.build_parser()
        args = parser.parse_args([
            "runs", "launch",
            "--benchmark", "libero",
            "--task", "libero_spatial/pick_bowl",
            "--instruction", "Place the bowl on the right side",
        ])
        self.assertEqual(args.instruction, "Place the bowl on the right side")

    def test_custom_instruction_benchmark_run_summarizes_as_unverified(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "libero_1796000000_abcd1234"
            run_dir.mkdir(parents=True)
            (run_dir / "result.json").write_text(json.dumps({
                "integration": "libero",
                "task_id": "libero_spatial/pick_bowl",
                "suite": "libero_spatial",
                "instruction": "Move the black bowl right of the plate",
                "task_success": None,
                "accepted": True,
                "elapsed_s": 28.4,
                "steps": 16,
                "episode_identity": {
                    "task": "Pick up the black bowl and place it on the plate",
                    "metadata": {"instruction": "Pick up the black bowl and place it on the plate"},
                },
            }), encoding="utf-8")
            (run_dir / "trajectory.jsonl").write_text(json.dumps({
                "type": "native_outcome",
                "outcome": {"task_success": None, "scene_outcome": {"task_success": False}, "native_steps": 16},
            }) + "\n", encoding="utf-8")

            summary = runs.summarize_run(run_dir)
            self.assertIsNotNone(summary)
            self.assertEqual(summary["status"], "unverified")
            self.assertTrue(summary["custom_instruction"])
            self.assertEqual(summary["default_instruction"], "Pick up the black bowl and place it on the plate")
            self.assertEqual(summary["instruction"], "Move the black bowl right of the plate")

    def test_samples_appended_without_monitor_or_service_are_available_once(self):
        with TemporaryDirectory() as location:
            root = Path(location)
            (root / "images").mkdir()
            (root / "artifacts").mkdir()
            from evoab.apps.web.reader import RunReader

            reader = RunReader(root)
            self.assertFalse(reader.refresh()["frames"])
            manifest = {"artifact_type": "environment_snapshot", "state": {"native_steps": 4},
                        "sampled_step": 4, "state_version": 7, "captured_at": 10}
            (root / "artifacts/s1").write_text(json.dumps(manifest))
            Image.new("RGB", (2, 2)).save(root / "images/frame.png")
            row = {"event_seq": 1, "type": "observation_sampled", "native_step": 4,
                   "snapshot_ref": "artifacts/s1", "image_paths": {"left": "images/frame.png"}}
            (root / "trajectory.jsonl").write_text(json.dumps(row) + "\n")
            frames = reader.refresh()["frames"]
            self.assertEqual([(f["camera"], f["snapshot_id"], f["state_version"], f["path"]) for f in frames],
                             [("left", "s1", 7, "images/frame.png")])
            recorded = dict(manifest, snapshot_id="s1", cameras={"left": {"path": "images/frame.png"}})
            (root / "monitor_frames.jsonl").write_text(json.dumps(recorded) + "\n")
            self.assertEqual(reader.refresh()["frames"], frames)

    def test_sampled_images_and_telemetry_in_agent_trace(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            # Agent run with sampled frames, snapshot proprioception & path containment (no monitor_frames.jsonl).
            a_run = root / "libero_1796000002_33334444"
            (a_run / "environment" / "images").mkdir(parents=True)
            (a_run / "environment" / "artifacts").mkdir(parents=True)
            a_img = a_run / "environment" / "images" / "cam_0.png"
            Image.new("RGB", (32, 32), (10, 90, 20)).save(a_img)
            (a_run / "environment" / "artifacts" / "snap_0.json").write_text(json.dumps({
                "state": {"arms": {"default": {"control_pose": {"position": [0.2, -0.1, 0.85]}, "gripper": 0.9}}},
            }), encoding="utf-8")
            (a_run / "deployment.json").write_text(json.dumps({
                "image": "evoab/libero:env-abc123",
                "runtime": "libero",
            }), encoding="utf-8")
            (a_run / "result.json").write_text(json.dumps({
                "instruction": "Custom agent task",
                "episode_identity": {
                    "task": "Default agent task",
                    "environment": {"control_frequency_hz": 20.0},
                },
            }), encoding="utf-8")
            (a_run / "monitor.json").write_text(json.dumps({
                "started_at": 200.0,
                "instruction": "Stale monitor instruction",
                "default_instruction": "Default agent task",
            }), encoding="utf-8")
            (a_run / "trajectory.jsonl").write_text(json.dumps({
                "type": "observation_sampled",
                "native_step": 0,
                "captured_at": 201.0,
                "snapshot_ref": "environment/artifacts/snap_0.json",
                "image_paths": {"agentview": str(a_img)},
            }) + "\n", encoding="utf-8")

            a_trace = trace.build_trace(a_run)
            self.assertEqual(a_trace["instruction"], "Custom agent task")
            self.assertEqual(a_trace["default_instruction"], "Default agent task")
            self.assertEqual(a_trace["control_hz"], 20.0)
            self.assertEqual(a_trace["deployment"]["image"], "evoab/libero:env-abc123")
            self.assertEqual(len(a_trace["frames"]), 1)
            self.assertEqual(a_trace["frames"][0]["cameras"]["agentview"], "environment/images/cam_0.png")
            self.assertEqual(a_trace["frames"][0]["arms"]["default"]["position"], [0.2, -0.1, 0.85])
            self.assertEqual(trace.run_file(a_run, "environment/images/cam_0.png"), a_img)
            with self.assertRaises(PermissionError):
                trace.run_file(a_run, "../secret.png")

    def test_workbench_runs_memoizes_and_tolerates_catalog_errors(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in ("11111111", "22222222"):
                run_dir = root / f"libero_179600000{idx[0]}_{idx}"
                run_dir.mkdir(parents=True)
                (run_dir / "result.json").write_text(json.dumps({
                    "integration": "libero",
                    "config": {"integration": "libero", "runtime_profile": "default"},
                    "task_id": "libero_spatial/pick_bowl",
                    "task_success": True,
                }), encoding="utf-8")

            # Run that already has both instruction and default_instruction should skip catalog lookup.
            complete_dir = root / "libero_1796000003_33333333"
            complete_dir.mkdir(parents=True)
            (complete_dir / "result.json").write_text(json.dumps({
                "integration": "libero",
                "config": {"integration": "libero", "runtime_profile": "default"},
                "task_id": "libero_spatial/other_task",
                "instruction": "Custom task",
                "task_success": None,
                "episode_identity": {"task": "Default task"},
            }), encoding="utf-8")

            wb = service.Workbench(root)
            calls: list[tuple[str, str, str]] = []

            def fake_task_info(integration: str, profile: str, task: str):
                calls.append((integration, profile, task))
                return {"instruction": "Pick up the bowl"}

            with patch.object(service.benchmarks, "task_info", side_effect=fake_task_info):
                listed = wb.runs()
            self.assertEqual(calls, [("libero", "default", "libero_spatial/pick_bowl")])
            by_short = {r["short_id"]: r for r in listed}
            self.assertEqual(by_short["11111111"]["instruction"], "Pick up the bowl")
            self.assertEqual(by_short["22222222"]["default_instruction"], "Pick up the bowl")

            with patch.object(service.benchmarks, "task_info", side_effect=RuntimeError("catalog offline")):
                degraded = wb.runs()
            self.assertEqual(len(degraded), 3)

    def test_prepared_episode_finalize_forwards_custom_benchmark_instruction(self):
        from evoab.envs.prepared_episode import Episode

        seen: list[str | None] = []

        class _FakeEnv:
            uncertain = False

            def attach_artifact_store(self, artifacts):
                return SimpleNamespace(mirror_ref=lambda _: None)

            def record(self, idx):
                return {"state": {"native_steps": 0, "state_version": 0, "ended": False, "arms": {}}}

            def finish(self, req):
                seen.append(req.instruction)
                return {"outcome": {"task_success": None if req.instruction else False, "native_steps": 4}}

        desc = SimpleNamespace(
            integration="libero",
            task="Default task",
            metadata={"instruction": "Default task"},
            capabilities=(),
            environment=SimpleNamespace(metadata={}, max_episode_steps=220, cameras=()),
        )
        with TemporaryDirectory() as tmp:
            artifacts = SimpleNamespace(retain_images=True)
            ep_default = Episode(_FakeEnv(), desc, Path(tmp), artifacts=artifacts)
            ep_default.finalize(reason="agent_finished")

            ep_custom = Episode(_FakeEnv(), desc, Path(tmp), artifacts=artifacts)
            ep_custom.instruction = "Move bowl to the left"
            ep_custom.finalize(reason="agent_finished")

        self.assertEqual(seen, [None, "Move bowl to the left"])

    def test_independent_vlm_verifier_and_workbench_projection(self):
        from evoab.servers.verifier.model import evaluate as evaluate_verifier

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp).resolve() / "libero_1796000099_feed1234"
            (run_dir / "environment" / "images").mkdir(parents=True)
            img = run_dir / "environment" / "images" / "agentview_12.png"
            Image.new("RGB", (32, 32), (80, 120, 160)).save(img)

            sent_payloads: list[str] = []

            class _FakeClient:
                model = "vlm-judge"

                def __init__(self, preset, *, reasoning_effort=None):
                    self.preset = preset
                    self.reasoning_effort = reasoning_effort

                def complete(self, messages):
                    sent_payloads.append(messages[1]["content"][0]["text"])
                    return SimpleNamespace(
                        error=None,
                        latency_s=0.4,
                        content='```json\n{"result":"success","evidence":[4],"failure_reason":"Bowl is visibly moved left of plate.","lesson":"Visual check confirmed final placement."}\n```',
                    )

                def close(self):
                    return None

            samples = [{"event_seq": 4, "snapshot_ref": "snap_12.json", "native_step": 12, "image_paths": {"agentview": img}}]
            native = {"task_success": None, "scene_outcome": {"task_success": False}, "native_steps": 12}
            with patch("evoab.servers.verifier.model.ModelClient", _FakeClient):
                verdict = evaluate_verifier(
                    "judge-preset",
                    {"instruction": "Move bowl left of plate", "episode_identity": {"task": "Default task"}},
                    native,
                    [],
                    samples,
                    max_camera_groups=4,
                    images_per_request=12,
                    native_event_seq=6,
                    run_dir=run_dir,
                )
            self.assertEqual(verdict["result"], "success")
            self.assertEqual(verdict["verdict_source"], "vlm")
            self.assertEqual(verdict["backend"], "vlm")
            self.assertEqual(verdict["evidence"], [{"event_seq": 4, "snapshot_ref": "snap_12.json"}])
            self.assertNotIn("scene_outcome", sent_payloads[0])

            # Confirm VLM success payloads with null failure_reason / lesson are accepted cleanly.
            from evoab.servers.verifier.model import IndependentVerdict
            parsed_null = IndependentVerdict.model_validate_json(
                '{"result":"success","evidence":[4],"failure_reason":null,"lesson":null}'
            )
            self.assertEqual(parsed_null.failure_reason, "No failure observed.")
            self.assertEqual(parsed_null.lesson, "")
            with self.assertRaises(ValueError):
                IndependentVerdict.model_validate_json(
                    '{"result":"failure","evidence":[4],"failure_reason":null,"lesson":"try again"}'
                )

            # Persist trajectory with verification_completed and confirm Workbench projects VLM verdict & step link.
            events = [
                {
                    "type": "observation_sampled",
                    "event_seq": 4,
                    "native_step": 12,
                    "captured_at": 300.0,
                    "snapshot_ref": "snap_12.json",
                    "image_paths": {"agentview": str(img)},
                },
                {"type": "native_outcome", "event_seq": 6, "outcome": native},
                {
                    "type": "run_summary",
                    "event_seq": 7,
                    "summary": {
                        "integration": "libero",
                        "task_id": "libero_spatial/pick_bowl",
                        "instruction": "Move bowl left of plate",
                        "episode_identity": {"task": "Default task"},
                        "verification": {"request_id": "req-1", "status": "pending"},
                    },
                },
                {"type": "SessionClosed", "event_seq": 8, "task_success": None, "accepted": True, "failure_category": None},
                {
                    "type": "verification_completed",
                    "event_seq": 9,
                    "verification": {**verdict, "request_id": "req-1", "status": "completed"},
                },
            ]
            (run_dir / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

            summary = runs.summarize_run(run_dir)
            self.assertIsNotNone(summary)
            self.assertEqual(summary["status"], "success")
            self.assertEqual(summary["verdict_source"], "vlm")
            self.assertTrue(summary["custom_instruction"])
            self.assertEqual(summary["verification"]["result"], "success")

            tr = trace.build_trace(run_dir)
            self.assertEqual(tr["ending"]["verification"]["evidence"][0]["native_step"], 12)
            self.assertEqual(tr["frames"][0]["event_seq"], 4)

    def test_interrupted_status_verifying_state_and_native_instruction_precedence(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()

            # 1) User-interrupted run reports status="interrupted" while preserving VLM verdict_source.
            int_dir = root / "libero_1796000101_aaaa1111"
            int_dir.mkdir(parents=True)
            int_summary = {
                "integration": "libero",
                "task_id": "libero_spatial/pick_bowl",
                "instruction": "Lift gripper 10cm",
                "error": "Interrupted by user (Ctrl-C)",
                "episode_identity": {"task": "Default task"},
                "verification": {"request_id": "r1", "status": "pending"},
            }
            (int_dir / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in [
                {"type": "run_summary", "event_seq": 1, "summary": int_summary},
                {"type": "SessionClosed", "event_seq": 2, "task_success": None, "accepted": False},
                {"type": "verification_completed", "event_seq": 3, "verification": {
                    "request_id": "r1", "status": "completed", "backend": "vlm",
                    "verdict_source": "vlm", "result": "failure",
                }},
            ]) + "\n", encoding="utf-8")
            s_int = runs.summarize_run(int_dir)
            self.assertEqual(s_int["status"], "interrupted")
            self.assertEqual(s_int["verdict_source"], "vlm")
            self.assertFalse(s_int["verifying"])

            # 2) Pending verification with alive launch shows verifying=True & status="running"; dead launch does not.
            pend_dir = root / "calvin_1796000102_bbbb2222"
            pend_dir.mkdir(parents=True)
            pend_summary = {
                "integration": "calvin",
                "task_id": "open_drawer",
                "instruction": "Custom calvin task",
                "episode_identity": {"task": "Open the drawer"},
                "verification": {"request_id": "r2", "status": "pending"},
            }
            (pend_dir / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in [
                {"type": "run_summary", "event_seq": 1, "summary": pend_summary},
                {"type": "SessionClosed", "event_seq": 2, "task_success": None, "accepted": True},
            ]) + "\n", encoding="utf-8")
            s_alive = runs.summarize_run(pend_dir, launch={"alive": True, "id": "job-1"})
            self.assertTrue(s_alive["verifying"])
            self.assertEqual(s_alive["status"], "running")
            s_dead = runs.summarize_run(pend_dir, launch={"alive": False, "id": "job-1"})
            self.assertFalse(s_dead["verifying"])
            self.assertEqual(s_dead["status"], "unverified")

            # 3) Authoritative container native instruction prevents false custom_instruction on LIBERO-10 prefixes.
            l10_dir = root / "libero_pro_1796000103_cccc3333"
            l10_dir.mkdir(parents=True)
            (l10_dir / "result.json").write_text(json.dumps({
                "integration": "libero_pro",
                "task_id": "libero_10/KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
                "instruction": "put the yellow and white mug in the microwave and close it",
                "task_success": False,
                "accepted": True,
                "episode_identity": {
                    "task": "put the yellow and white mug in the microwave and close it",
                    "metadata": {"instruction": "put the yellow and white mug in the microwave and close it"},
                },
            }), encoding="utf-8")
            (l10_dir / "monitor.json").write_text(json.dumps({
                "default_instruction": "KITCHEN SCENE6 put the yellow and white mug in the microwave and close it",
            }), encoding="utf-8")
            s_l10 = runs.summarize_run(l10_dir, launch={
                "default_instruction": "KITCHEN SCENE6 put the yellow and white mug in the microwave and close it",
                "custom_instruction": False,
            })
            self.assertFalse(s_l10["custom_instruction"])
            self.assertEqual(
                s_l10["default_instruction"],
                "put the yellow and white mug in the microwave and close it",
            )
            tr_l10 = trace.build_trace(l10_dir)
            self.assertEqual(
                tr_l10["default_instruction"],
                "put the yellow and white mug in the microwave and close it",
            )

            # 4) Nested finish inside run_code formats the inner finish status/summary instead of script args.
            ending = trace._ending(
                l10_dir,
                {"task_success": True},
                {"native_steps": 4},
                [{"index": 0, "calls": [], "complete": True}],
                [{
                    "round": 0,
                    "name": "run_code",
                    "arguments": {"path": "main.py"},
                    "nested": [{"name": "finish", "arguments": {"status": "success", "summary": "Placed bowl cleanly"}}],
                }],
                220,
                [],
            )
            self.assertTrue(any("Placed bowl cleanly" in line and "成功" in line for line in ending["chain"]))

            # 5) Interrupted in-process verification updates session result to failed/exit_code=1 before re-raising.
            from uuid import uuid4
            from evoab.servers.verifier.contracts import VerificationJob
            from evoab.session import RunResult, _run_post_seal_verification

            intr_dir = root / "libero_1796000104_dddd4444"
            intr_dir.mkdir(parents=True)
            req_id = uuid4()
            (intr_dir / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in [
                {"type": "run_summary", "event_seq": 1, "summary": {
                    "integration": "libero",
                    "verification": {"request_id": str(req_id), "status": "pending", "preset": "judge"},
                }},
                {"type": "SessionClosed", "event_seq": 2, "task_success": None, "accepted": True},
            ]) + "\n", encoding="utf-8")
            job = VerificationJob.for_session(intr_dir, req_id)
            initial = RunResult(intr_dir, {"verification": {"request_id": str(req_id), "status": "pending"}}, 0)
            updates: list[RunResult] = []
            with (
                patch("evoab.servers.verifier.server.process_job", side_effect=KeyboardInterrupt()),
                self.assertRaises(KeyboardInterrupt),
            ):
                _run_post_seal_verification(
                    initial,
                    job,
                    SimpleNamespace(verifier_url=None, verifier_model="judge", verifier_timeout_s=30),
                    on_update=updates.append,
                )
            self.assertEqual(len(updates), 1)
            self.assertEqual(updates[0].exit_code, 1)
            self.assertEqual(updates[0].record["verification"]["status"], "failed")

            # 6) Failed in-process verification whose append_verification raises OSError keeps failed fallback (not pending).
            fail_dir = root / "libero_1796000105_eeee5555"
            fail_dir.mkdir(parents=True)
            req_id2 = uuid4()
            (fail_dir / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in [
                {"type": "run_summary", "event_seq": 1, "summary": {
                    "integration": "libero",
                    "verification": {"request_id": str(req_id2), "status": "pending", "preset": "judge"},
                }},
                {"type": "SessionClosed", "event_seq": 2, "task_success": None, "accepted": True},
            ]) + "\n", encoding="utf-8")
            job2 = VerificationJob.for_session(fail_dir, req_id2)
            initial2 = RunResult(fail_dir, {"verification": {"request_id": str(req_id2), "status": "pending"}}, 0)
            with (
                patch("evoab.servers.verifier.server.process_job", side_effect=RuntimeError("boom")),
                patch("evoab.records.artifacts.trajectory.append_verification", side_effect=OSError("disk full")),
            ):
                res2 = _run_post_seal_verification(
                    initial2,
                    job2,
                    SimpleNamespace(verifier_url=None, verifier_model="judge", verifier_timeout_s=30),
                )
            self.assertEqual(res2.exit_code, 1)
            self.assertEqual(res2.record["verification"]["status"], "failed")

    def test_studio_serves_v2_shell_and_static_assets(self):
        from fastapi.testclient import TestClient
        from evoab.apps.studio.server import create_app

        with TemporaryDirectory() as tmp:
            app = create_app(Path(tmp))
            with TestClient(app) as client:
                home = client.get("/")
                self.assertEqual(home.status_code, 200)
                addresses = {r["integration"]: r["default_url"] for r in client.get("/api/config").json()["robots"]}
                self.assertEqual(addresses["openarm_mujoco"], "http://127.0.0.1:18792")
                self.assertEqual(addresses["openarm_gazebo"], "http://127.0.0.1:18794")
                self.assertEqual(addresses["r1_lite_mujoco"], "http://127.0.0.1:18790")
                self.assertNotIn("btnTheme", home.text)
                self.assertIn('id="sidebarFilter"', home.text)
                for asset in ("studio.css", "steps.js", "stage.js", "app.js"):
                    self.assertIn(f"/static/{asset}?v=", home.text)
                    res = client.get(f"/static/{asset}")
                    self.assertEqual(res.status_code, 200, asset)
                    if asset == "studio.css":
                        self.assertNotIn('[data-theme="dark"]', res.text)
                self.assertEqual(client.get("/static/layout.css").status_code, 200)

    def test_run_archive_unarchive_and_permanent_delete_workbench_http_and_cli(self):
        from fastapi.testclient import TestClient
        from evoab.apps.studio.server import create_app
        from evoab.apps.workbench import recordings

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            root.mkdir()
            external = Path(tmp) / "external_keep"
            external.mkdir()
            (external / "important.txt").write_text("keep", encoding="utf-8")

            # 1) Create a finished run with images, a matching launch record and a cached video.
            r1 = root / "libero_1796000200_1111aaaa"
            (r1 / "environment" / "images").mkdir(parents=True)
            img0 = r1 / "environment" / "images" / "f0.png"
            img1 = r1 / "environment" / "images" / "f1.png"
            Image.new("RGB", (32, 32), (20, 40, 80)).save(img0)
            Image.new("RGB", (32, 32), (30, 50, 90)).save(img1)
            (r1 / "result.json").write_text(json.dumps({
                "integration": "libero",
                "task_id": "libero_spatial/pick_bowl",
                "suite": "libero_spatial",
                "instruction": "Pick up the bowl",
                "task_success": True,
                "elapsed_s": 12.0,
                "steps": 10,
                "episode_identity": {"environment": {"control_frequency_hz": 20}},
            }), encoding="utf-8")
            (r1 / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in [
                {"type": "observation_sampled", "native_step": 0, "captured_at": 1.0,
                 "image_paths": {"agentview": "environment/images/f0.png"}},
                {"type": "observation_sampled", "native_step": 8, "captured_at": 1.4,
                 "image_paths": {"agentview": "environment/images/f1.png"}},
            ]) + "\n", encoding="utf-8")
            studio_dir = root / runs.STUDIO_DIR
            studio_dir.mkdir(parents=True)
            lid = "libero_1796000200_1111aaaa"
            (studio_dir / f"{lid}.json").write_text(json.dumps({
                "launch_id": lid,
                "pid": 99999999,
                "started_at": 1796000200,
                "integration": "libero",
                "task": "libero_spatial/pick_bowl",
                "instruction": "Pick up the bowl",
            }), encoding="utf-8")
            (studio_dir / f"{lid}.log").write_text(f"Replay later: evoab replay {r1}\n", encoding="utf-8")
            cache_dir = studio_dir / "video-cache"
            cache_dir.mkdir(parents=True)
            tracks = recordings.sources(r1, runs_root=root)
            cached_mp4 = recordings.video_path(tracks["agentview"], cache_dir)
            cached_mp4.write_bytes(b"fake-mp4-bytes")

            # 2) Create a second finished run (nested inside an experiment folder) and an external symlink (must be ignored).
            exp_dir = root / "exp_group"
            r2 = exp_dir / "calvin_1796000210_2222bbbb"
            r2.mkdir(parents=True)
            (r2 / "result.json").write_text(json.dumps({
                "integration": "calvin",
                "task_id": "open_drawer",
                "instruction": "Open the drawer",
                "task_success": False,
                "elapsed_s": 5.0,
            }), encoding="utf-8")
            link_run = root / "linked_1796000215_3333cccc"
            (external / "result.json").write_text(json.dumps({
                "integration": "calvin",
                "task_id": "turn_on_led",
                "instruction": "Turn on LED",
                "task_success": True,
                "elapsed_s": 3.0,
            }), encoding="utf-8")
            link_run.symlink_to(external)

            # 2b) Create a failed launch with no run_dir so pending-launch archive/delete is covered too.
            failed_lid = "calvin_1796000218_5555eeee"
            (studio_dir / f"{failed_lid}.json").write_text(json.dumps({
                "launch_id": failed_lid,
                "pid": 99999998,
                "started_at": 1796000218,
                "integration": "calvin",
                "task": "open_drawer",
                "instruction": "Failed launch",
            }), encoding="utf-8")
            (studio_dir / f"{failed_lid}.log").write_text("boom\n", encoding="utf-8")

            # 3) Create a running (live) launch record to verify 409 guardrails.
            live_lid = "libero_1796000220_4444dddd"
            (studio_dir / f"{live_lid}.json").write_text(json.dumps({
                "launch_id": live_lid,
                "pid": os.getpid(),
                "started_at": 1796000220,
                "integration": "libero",
                "task": "libero_spatial/pick_bowl",
                "instruction": "Live run",
            }), encoding="utf-8")
            (studio_dir / f"{live_lid}.log").write_text("starting...\n", encoding="utf-8")

            # 4) Create a movie-only parent run containing a nested child run to verify parent deletion is refused.
            bundle = root / "bundle_parent"
            (bundle / "videos").mkdir(parents=True)
            (bundle / "videos" / "clip.mp4").write_bytes(b"fake-video")
            nested_child = bundle / "child_run"
            nested_child.mkdir(parents=True)
            (nested_child / "result.json").write_text(json.dumps({
                "integration": "calvin",
                "task_id": "open_drawer",
                "task_success": True,
            }), encoding="utf-8")

            # 5) Create colliding `foo` (key="run/foo") and `run/foo` (directory="run/foo") to verify exact key priority.
            flat_foo = root / "foo"
            flat_foo.mkdir()
            (flat_foo / "result.json").write_text(json.dumps({
                "integration": "libero",
                "task_id": "libero_spatial/t1",
                "task_success": True,
            }), encoding="utf-8")
            nested_foo = root / "run" / "foo"
            nested_foo.mkdir(parents=True)
            (nested_foo / "result.json").write_text(json.dumps({
                "integration": "libero",
                "task_id": "libero_spatial/t2",
                "task_success": True,
            }), encoding="utf-8")

            app = create_app(root)

            # Starlette < 0.44 does not accept TestClient(client=...); set loopback client in ASGI scope.
            class _LoopbackASGI:
                def __init__(self, inner):
                    self._inner = inner

                async def __call__(self, scope, receive, send):
                    if scope.get("type") in ("http", "websocket"):
                        scope = {**scope, "client": ("127.0.0.1", 50000)}
                    await self._inner(scope, receive, send)

            with TestClient(_LoopbackASGI(app), base_url="http://127.0.0.1:8770") as client:
                with patch.object(runs.jobs, "is_running", side_effect=lambda rec: rec.get("launch_id") == live_lid):
                    # Archive r1 via HTTP API.
                    key1 = f"run/{r1.name}"
                    res = client.post("/api/runs/archive", json={"key": key1, "archived": True})
                    self.assertEqual(res.status_code, 200, res.text)
                    self.assertTrue(res.json()["archived"])
                    self.assertTrue(r1.is_dir())  # Archive never removes disk artifacts.

                    listing = client.get("/api/runs").json()
                    # .studio/archived.json must never be misread as a pending launch record.
                    self.assertTrue(all(item.get("id") or item.get("launch_id") for item in listing["runs"]))
                    by_key = {item["key"]: item for item in listing["runs"]}
                    r2_item = next(item for item in listing["runs"] if item.get("directory") == "exp_group/calvin_1796000210_2222bbbb")
                    self.assertTrue(by_key[key1]["archived"])
                    self.assertFalse(r2_item["archived"])
                    # External symlinks are never exposed or deletable as runs.
                    self.assertNotIn(f"run/{link_run.name}", by_key)
                    # Archived runs remain counted in overall usage totals.
                    self.assertGreaterEqual(listing["totals"]["overall"]["runs"], 3)

                    # CLI list filtering: active by default, --archived, --all.
                    bench = service.Workbench(root)
                    parser = wb_cli.build_parser()
                    args_default = parser.parse_args(["runs", "list", "--runs-root", str(root)])
                    args_arch = parser.parse_args(["runs", "list", "--runs-root", str(root), "--archived"])
                    args_all = parser.parse_args(["runs", "list", "--runs-root", str(root), "--all"])
                    self.assertFalse(args_default.archived)
                    self.assertTrue(args_arch.archived)
                    self.assertTrue(args_all.all)

                    # Restore r1 via CLI handler.
                    wb_cli._runs_archive(bench, parser.parse_args(["runs", "unarchive", r1.name]))
                    self.assertFalse(bench.find_run(r1.name)["archived"])
                    wb_cli._runs_archive(bench, parser.parse_args(["runs", "archive", r1.name]))
                    self.assertTrue(bench.find_run(r1.name)["archived"])

                    # Live run cannot be archived or deleted (HTTP 409).
                    live_key = f"launch/{live_lid}"
                    self.assertEqual(
                        client.post("/api/runs/archive", json={"key": live_key, "archived": True}).status_code,
                        409,
                    )
                    self.assertEqual(client.delete(f"/api/runs?key={live_key}").status_code, 409)

                    # Non-loopback host rejected (HTTP 403).
                    self.assertEqual(
                        client.post("/api/runs/archive", json={"key": key1, "archived": False},
                                    headers={"Host": "example.com"}).status_code,
                        403,
                    )
                    self.assertEqual(
                        client.delete(f"/api/runs?key={key1}", headers={"Host": "example.com"}).status_code,
                        403,
                    )

                    # Disk usage reports accurate bytes matching actual deletion (including cached preview video).
                    usage = client.get(f"/api/runs/disk-usage?key={key1}")
                    self.assertEqual(usage.status_code, 200, usage.text)
                    expected_bytes = usage.json()["bytes"]
                    self.assertGreater(expected_bytes, 0)
                    self.assertFalse(usage.json()["running"])

                    # Canonical key `run/foo` resolves unambiguously to flat `foo` despite sibling `run/foo` directory.
                    self.assertEqual(
                        client.post("/api/runs/archive", json={"key": "run/foo", "archived": True}).status_code,
                        200,
                    )
                    self.assertTrue(bench.find_run("run/foo")["archived"])
                    self.assertFalse(bench.find_run(next(
                        r["key"] for r in bench.runs() if r.get("directory") == "run/foo"
                    ))["archived"])

                    # Deleting a directory containing nested runs is refused (HTTP 409) without removing child runs.
                    self.assertEqual(client.delete("/api/runs?key=run/bundle_parent").status_code, 409)
                    self.assertTrue(nested_child.is_dir())

                    # CLI delete refuses without --yes.
                    with self.assertRaisesRegex(ValueError, "--yes"):
                        wb_cli._runs_delete(bench, parser.parse_args(["runs", "delete", r1.name]))
                    self.assertTrue(r1.is_dir())

                    # Permanent delete removes run dir, launch json/log, cached mp4, and archive entry.
                    deleted = client.delete(f"/api/runs?key={key1}")
                    self.assertEqual(deleted.status_code, 200, deleted.text)
                    self.assertEqual(deleted.json()["freed_bytes"], expected_bytes)
                    self.assertFalse(r1.exists())
                    self.assertFalse((studio_dir / f"{lid}.json").exists())
                    self.assertFalse((studio_dir / f"{lid}.log").exists())
                    self.assertFalse(cached_mp4.exists())
                    self.assertNotIn(key1, runs.load_archived(root))
                    self.assertTrue(r2.is_dir())

                    # Deleting a nested run removes only that run directory and keeps its parent experiment folder.
                    r2_del = client.delete(f"/api/runs?key={r2_item['key']}")
                    self.assertEqual(r2_del.status_code, 200, r2_del.text)
                    self.assertFalse(r2.exists())
                    self.assertTrue(exp_dir.is_dir())

                    # Archiving then deleting a failed pending launch cleans up its .studio files.
                    failed_key = f"launch/{failed_lid}"
                    self.assertEqual(
                        client.post("/api/runs/archive", json={"key": failed_key, "archived": True}).status_code,
                        200,
                    )
                    self.assertEqual(client.delete(f"/api/runs?key={failed_key}").status_code, 200)
                    self.assertFalse((studio_dir / f"{failed_lid}.json").exists())
                    self.assertFalse((studio_dir / f"{failed_lid}.log").exists())
                    self.assertNotIn(failed_key, runs.load_archived(root))

                    # External symlink target stays untouched and cannot be deleted via API.
                    self.assertEqual(client.delete(f"/api/runs?key=run/{link_run.name}").status_code, 404)
                    self.assertTrue((external / "important.txt").is_file())

                    # An external symlink for .studio/video-cache must never be sized or deleted.
                    ext_cache = Path(tmp) / "external_video_cache"
                    ext_cache.mkdir()
                    r_cache_test = root / "libero_1796000400_5555eeee"
                    (r_cache_test / "environment" / "images").mkdir(parents=True)
                    (r_cache_test / "result.json").write_text(json.dumps({
                        "integration": "libero",
                        "task_id": "libero_spatial/cache_test",
                        "task_success": True,
                        "episode_identity": {"environment": {"control_frequency_hz": 20}},
                    }), encoding="utf-8")
                    (r_cache_test / "environment" / "images" / "f0.png").write_bytes(b"fake-png-ext-0")
                    (r_cache_test / "environment" / "images" / "f1.png").write_bytes(b"fake-png-ext-1")
                    (r_cache_test / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in [
                        {"type": "observation_sampled", "native_step": 0, "captured_at": 1.0,
                         "image_paths": {"agentview": "environment/images/f0.png"}},
                        {"type": "observation_sampled", "native_step": 8, "captured_at": 1.4,
                         "image_paths": {"agentview": "environment/images/f1.png"}},
                    ]) + "\n", encoding="utf-8")
                    import shutil as _shutil
                    vc_dir = studio_dir / "video-cache"
                    if vc_dir.is_dir():
                        _shutil.rmtree(vc_dir)
                    vc_dir.symlink_to(ext_cache)
                    ext_src = recordings.sources(r_cache_test, runs_root=root.resolve())["agentview"]
                    ext_mp4 = recordings.video_path(ext_src, ext_cache)
                    ext_mp4.write_bytes(b"outside-cache-video-data" * 50)
                    ext_usage = client.get(f"/api/runs/disk-usage?key=run/{r_cache_test.name}").json()["bytes"]
                    self.assertEqual(ext_usage, runs.tree_size_bytes(r_cache_test))
                    self.assertEqual(client.delete(f"/api/runs?key=run/{r_cache_test.name}").status_code, 200)
                    self.assertTrue(ext_mp4.is_file())

    def test_bddl_object_extraction_and_calvin_static_objects(self):
        from evoab.envs.calvin.preview import SCENE_D_OBJECTS
        from evoab.envs.libero.preview import parse_bddl_objects

        sample_bddl = """
        (define (problem LIBERO_Kitchen_Tabletop_Manipulation)
          (:fixtures
            main_table - table ; boilerplate table excluded
            kitchen_table - kitchen_table
            wooden_cabinet_1 - wooden_cabinet
            flat_stove_1 - flat_stove
          )
          (:objects
            akita_black_bowl_1 akita_black_bowl_2 - akita_black_bowl
            cookies_1 - cookies
            glazed_rim_porcelain_ramekin_1 - glazed_rim_porcelain_ramekin
            plate_1 - plate
          )
        )
        """
        parsed = parse_bddl_objects(sample_bddl)
        by_id = {o["id"]: o for o in parsed}
        self.assertNotIn("table", by_id)
        self.assertNotIn("kitchen_table", by_id)
        self.assertEqual(by_id["akita_black_bowl"], {"id": "akita_black_bowl", "label": "black bowl", "count": 2, "kind": "object"})
        self.assertEqual(by_id["glazed_rim_porcelain_ramekin"]["label"], "ramekin")
        self.assertEqual(by_id["wooden_cabinet"]["kind"], "fixture")
        self.assertEqual(by_id["flat_stove"]["label"], "stove")
        self.assertGreaterEqual(len(SCENE_D_OBJECTS), 5)
        self.assertTrue(any(o["id"] == "drawer" for o in SCENE_D_OBJECTS))

    def test_scene_preview_cache_http_routes_and_background_worker(self):
        import time
        from fastapi.testclient import TestClient
        from evoab.apps.studio.server import create_app
        from evoab.apps.workbench import benchmarks, scene_previews

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runs_root = tmp_path / "runs"
            runs_root.mkdir()
            rt_root = tmp_path / "runtime-libero"
            rt_root.mkdir()
            calvin_root = tmp_path / "runtime-calvin"
            calvin_root.mkdir()

            t1 = "libero_spatial/pick_bowl"
            t2 = "libero_spatial/put_bowl"
            t3 = "libero_object/pick_milk"
            libero_rt = benchmarks.PreparedRuntime(
                integration="libero",
                profile="default",
                root=rt_root,
                prepared_at=1796000000.0,
                package_version="0.1.0",
                tasks={
                    t1: {"task": t1, "suite": "libero_spatial", "instruction": "Pick the black bowl", "max_steps": 220, "embodiment": "Franka Panda"},
                    t2: {"task": t2, "suite": "libero_spatial", "instruction": "Put the bowl on stove", "max_steps": 220, "embodiment": "Franka Panda"},
                    t3: {"task": t3, "suite": "libero_object", "instruction": "Pick the milk", "max_steps": 280, "embodiment": "Franka Panda"},
                },
                validation={},
                python="docker://evoab/libero:env-test#/opt/conda/bin/python|code",
                recipe_digest="abc",
                native_root=Path("/app/libero"),
                container={"image": "evoab/libero:env-test", "gpu": True},
            )
            calvin_rt = benchmarks.PreparedRuntime(
                integration="calvin",
                profile="default",
                root=calvin_root,
                prepared_at=1796000000.0,
                package_version="0.1.0",
                tasks={"open_drawer": {"task": "open_drawer", "suite": "calvin", "instruction": "Open the drawer", "max_steps": 360}},
                validation={},
                python="docker://evoab/calvin:env-test#/opt/conda/envs/calvin/bin/python|code",
                recipe_digest="def",
                native_root=Path("/app/calvin/calvin_env"),
                container={"image": "evoab/calvin:env-test", "gpu": True},
            )

            # Pre-seed t1 cache on disk.
            t1_dir = rt_root / "scene_previews" / scene_previews.task_preview_key(t1)
            t1_dir.mkdir(parents=True)
            (t1_dir / "scene.jpg").write_bytes(b"\xff\xd8\xff\xe0SCENE_T1")
            (t1_dir / "wrist.jpg").write_bytes(b"\xff\xd8\xff\xe0WRIST_T1")
            (t1_dir / "meta.json").write_text(json.dumps({
                "task": t1,
                "cameras": ["scene", "wrist"],
                "objects": [{"id": "akita_black_bowl", "label": "black bowl", "count": 2, "kind": "object"}],
            }), encoding="utf-8")

            fresh_mgr = scene_previews.ScenePreviewManager()
            app = create_app(runs_root)

            class _LoopbackASGI:
                def __init__(self, inner):
                    self._inner = inner

                async def __call__(self, scope, receive, send):
                    if scope.get("type") in ("http", "websocket"):
                        scope = {**scope, "client": ("127.0.0.1", 50000)}
                    await self._inner(scope, receive, send)

            def _fake_runtimes():
                return {("libero", "default"): libero_rt, ("calvin", "default"): calvin_rt}

            class _FakeProc:
                def __init__(self, cmd, **_kwargs):
                    self.cmd = cmd
                    idx = cmd.index("--output-dir") + 1
                    out = Path(cmd[idx])
                    t_idx = cmd.index("--tasks-json") + 1
                    batch = json.loads(cmd[t_idx])
                    lines = []
                    for tid in batch:
                        d = out / scene_previews.task_preview_key(tid)
                        d.mkdir(parents=True, exist_ok=True)
                        (d / "scene.jpg").write_bytes(b"\xff\xd8\xff\xe0RENDERED_" + tid.encode())
                        (d / "wrist.jpg").write_bytes(b"\xff\xd8\xff\xe0WRIST_" + tid.encode())
                        (d / "meta.json").write_text(json.dumps({
                            "task": tid,
                            "cameras": ["scene", "wrist"],
                            "objects": [{"id": "milk", "label": "milk", "count": 1, "kind": "object"}],
                            "complete": True,
                        }), encoding="utf-8")
                        lines.append(f"PREVIEW_DONE {tid}\n")
                    self.stdout = iter(lines)

                def wait(self):
                    return 0

            with (
                patch.object(benchmarks, "preferred_runtimes", side_effect=_fake_runtimes),
                patch.object(scene_previews, "manager", return_value=fresh_mgr),
                patch("shutil.which", return_value="/usr/bin/docker"),
                patch("subprocess.Popen", side_effect=_FakeProc) as mock_popen,
            ):
                with TestClient(_LoopbackASGI(app), base_url="http://127.0.0.1:8770") as client:
                    # 1) Task list enriches cached LIBERO preview URLs + objects and CALVIN static objects.
                    rows = client.get("/api/benchmarks/libero/default/tasks").json()
                    by_task = {r["task"]: r for r in rows}
                    self.assertIn("preview_url", by_task[t1])
                    self.assertIn("wrist_preview_url", by_task[t1])
                    self.assertEqual(by_task[t1]["scene_objects"][0]["id"], "akita_black_bowl")
                    self.assertNotIn("preview_url", by_task[t2])

                    calvin_rows = client.get("/api/benchmarks/calvin/default/tasks").json()
                    self.assertTrue(any(o["id"] == "drawer" for o in calvin_rows[0]["scene_objects"]))

                    # 2) Image serving route returns JPEG + nosniff; rejects invalid camera and missing tasks.
                    img = client.get(f"/api/benchmarks/libero/default/previews/{t1}?camera=scene")
                    self.assertEqual(img.status_code, 200)
                    self.assertEqual(img.headers["content-type"], "image/jpeg")
                    self.assertEqual(img.headers.get("x-content-type-options"), "nosniff")
                    self.assertTrue(img.content.startswith(b"\xff\xd8\xff\xe0SCENE_T1"))
                    self.assertEqual(client.get(f"/api/benchmarks/libero/default/previews/{t1}?camera=wrist").status_code, 200)
                    self.assertEqual(client.get(f"/api/benchmarks/libero/default/previews/{t1}?camera=invalid").status_code, 422)
                    self.assertEqual(client.get(f"/api/benchmarks/libero/default/previews/{t2}?camera=scene").status_code, 404)

                    # 3) Status and ensure route guards (loopback 403, invalid input 422).
                    st0 = client.get("/api/benchmarks/libero/default/previews/status").json()
                    self.assertTrue(st0["supported"])
                    self.assertEqual(st0["cached"], 1)
                    self.assertEqual(st0["task_count"], 3)
                    self.assertEqual(
                        client.post("/api/benchmarks/libero/default/previews/ensure", json={"tasks": [t2]},
                                    headers={"Host": "example.com"}).status_code,
                        403,
                    )
                    self.assertEqual(
                        client.post("/api/benchmarks/libero/default/previews/ensure", json={"tasks": ["libero_spatial/nope"]}).status_code,
                        422,
                    )

                    # 4) Ensure renders uncached suite task via mocked container and updates cache + objects.
                    res = client.post("/api/benchmarks/libero/default/previews/ensure", json={"suite": "libero_spatial"})
                    self.assertEqual(res.status_code, 200, res.text)
                    deadline = time.time() + 5.0
                    st = res.json()
                    while st["running"] and time.time() < deadline:
                        time.sleep(0.05)
                        st = client.get("/api/benchmarks/libero/default/previews/status").json()
                    self.assertFalse(st["running"])
                    self.assertEqual(st["cached"], 2)
                    self.assertEqual(st["done"], 1)
                    self.assertEqual(st["total"], 1)
                    self.assertIsNone(st["error"])
                    self.assertEqual(client.get(f"/api/benchmarks/libero/default/previews/{t2}?camera=scene").status_code, 200)

                    # 5) force=True re-renders even an already-cached task.
                    prev_calls = mock_popen.call_count
                    res_force = client.post("/api/benchmarks/libero/default/previews/ensure", json={"tasks": [t1], "force": True})
                    self.assertEqual(res_force.status_code, 200)
                    deadline = time.time() + 5.0
                    st_f = res_force.json()
                    while st_f["running"] and time.time() < deadline:
                        time.sleep(0.05)
                        st_f = client.get("/api/benchmarks/libero/default/previews/status").json()
                    self.assertGreater(mock_popen.call_count, prev_calls)
                    self.assertTrue(client.get(f"/api/benchmarks/libero/default/previews/{t1}?camera=scene").content.startswith(b"\xff\xd8\xff\xe0RENDERED_"))

                    # 6) CALVIN command uses evoab.envs.calvin.preview and benchmark-root=/app/calvin.
                    calvin_cmd = fresh_mgr._build_container_command(calvin_rt, ["open_drawer"], calvin_root / "scene_previews")
                    self.assertIn("evoab.envs.calvin.preview", calvin_cmd)
                    self.assertIn("/app/calvin", calvin_cmd)

                    # 7) Partial cache (scene.jpg without wrist.jpg/meta.json) is treated as uncached in both status and /tasks, and re-rendered on normal ensure.
                    t3_dir = rt_root / "scene_previews" / scene_previews.task_preview_key(t3)
                    t3_dir.mkdir(parents=True, exist_ok=True)
                    (t3_dir / "scene.jpg").write_bytes(b"\xff\xd8\xff\xe0PARTIAL_ONLY")
                    self.assertEqual(client.get("/api/benchmarks/libero/default/previews/status").json()["cached"], 2)
                    partial_rows = {r["task"]: r for r in client.get("/api/benchmarks/libero/default/tasks").json()}
                    self.assertNotIn("preview_url", partial_rows[t3])
                    res_partial = client.post("/api/benchmarks/libero/default/previews/ensure", json={"tasks": [t3]})
                    self.assertEqual(res_partial.status_code, 200)
                    deadline = time.time() + 5.0
                    st_p = res_partial.json()
                    while st_p["running"] and time.time() < deadline:
                        time.sleep(0.05)
                        st_p = client.get("/api/benchmarks/libero/default/previews/status").json()
                    self.assertFalse(st_p["running"])
                    self.assertEqual(st_p["cached"], 3)
                    self.assertTrue(client.get(f"/api/benchmarks/libero/default/previews/{t3}?camera=wrist").status_code == 200)

                    # 8) Worker mkdir failure clears running=False, records error, and allows subsequent retry.
                    err_mgr = scene_previews.ScenePreviewManager()
                    err_rt_root = tmp_path / "runtime-mkdir-fail"
                    err_rt_root.mkdir()
                    err_rt = benchmarks.PreparedRuntime(
                        integration="libero",
                        profile="alt",
                        root=err_rt_root,
                        prepared_at=1796000000.0,
                        package_version="0.1.0",
                        tasks={t1: libero_rt.tasks[t1]},
                        validation={},
                        python=libero_rt.python,
                        recipe_digest="abc",
                        native_root=libero_rt.native_root,
                        container=libero_rt.container,
                    )
                    orig_mkdir = Path.mkdir
                    def _fail_preview_mkdir(self_p, *a, **kw):
                        if self_p.name == "scene_previews":
                            raise PermissionError("read-only preview dir")
                        return orig_mkdir(self_p, *a, **kw)
                    with patch.object(Path, "mkdir", autospec=True, side_effect=_fail_preview_mkdir):
                        st_err = err_mgr.ensure(err_rt, [t1])
                        deadline = time.time() + 5.0
                        while st_err["running"] and time.time() < deadline:
                            time.sleep(0.05)
                            st_err = err_mgr.status(err_rt)
                    self.assertFalse(st_err["running"])
                    self.assertIn("read-only", st_err["error"] or "")
                    # Once filesystem error is gone, retry succeeds cleanly.
                    st_retry = err_mgr.ensure(err_rt, [t1])
                    deadline = time.time() + 5.0
                    while st_retry["running"] and time.time() < deadline:
                        time.sleep(0.05)
                        st_retry = err_mgr.status(err_rt)
                    self.assertFalse(st_retry["running"])
                    self.assertIsNone(st_retry["error"])
                    self.assertEqual(st_retry["cached"], 1)

                    # 8b) Watchdog timeout kills hung container by name, clears running=False, and reports timeout error.
                    import threading as _threading
                    from evoab.envs.docker import container as _docker_container

                    hung_mgr = scene_previews.ScenePreviewManager()
                    hung_root = tmp_path / "runtime-hung"
                    hung_root.mkdir()
                    hung_rt = benchmarks.PreparedRuntime(
                        integration="libero",
                        profile="hung",
                        root=hung_root,
                        prepared_at=1796000000.0,
                        package_version="0.1.0",
                        tasks={t1: libero_rt.tasks[t1]},
                        validation={},
                        python=libero_rt.python,
                        recipe_digest="abc",
                        native_root=libero_rt.native_root,
                        container=libero_rt.container,
                    )
                    removed_names: list[str] = []

                    class _HungProc:
                        def __init__(self, cmd, **_kwargs):
                            self.cmd = cmd
                            self._killed = _threading.Event()
                            self.stdout = self._iter_lines()

                        def _iter_lines(self):
                            self._killed.wait(timeout=5.0)
                            if False:
                                yield ""

                        def kill(self):
                            self._killed.set()

                        def wait(self):
                            self._killed.wait(timeout=5.0)
                            return -9

                    with (
                        patch.object(hung_mgr, "_batch_timeout_s", return_value=0.05),
                        patch.object(_docker_container, "remove", side_effect=lambda n: removed_names.append(n)),
                        patch("subprocess.Popen", side_effect=_HungProc),
                    ):
                        st_h = hung_mgr.ensure(hung_rt, [t1])
                        deadline = time.time() + 5.0
                        while st_h["running"] and time.time() < deadline:
                            time.sleep(0.05)
                            st_h = hung_mgr.status(hung_rt)
                    self.assertFalse(st_h["running"])
                    self.assertIn("timed out", st_h["error"] or "")
                    self.assertEqual(len(removed_names), 1)
                    self.assertTrue(removed_names[0].startswith("evoab-preview-libero-"))

                    # 9) External symlink for scene_previews is strictly refused.
                    ext_dir = tmp_path / "outside_previews"
                    ext_dir.mkdir()
                    ext_task = ext_dir / scene_previews.task_preview_key("open_drawer")
                    ext_task.mkdir()
                    (ext_task / "scene.jpg").write_bytes(b"\xff\xd8\xff\xe0OUTSIDE")
                    (calvin_root / "scene_previews").symlink_to(ext_dir)
                    self.assertEqual(client.get("/api/benchmarks/calvin/default/previews/open_drawer").status_code, 404)
                    self.assertFalse(client.get("/api/benchmarks/calvin/default/previews/status").json()["supported"])

    def test_recording_hook_live_state_and_streaming(self):
        import asyncio
        from nanobot.events import ContextCompactionEvent, RetryStatusEvent
        from evoab.agent.calls import RecordingHook

        with TemporaryDirectory() as tmp:
            agent_dir = Path(tmp) / "agent"
            hook = RecordingHook(agent_dir, model="gemini-3-8-flash", reasoning_effort="low")
            self.assertTrue(hook.wants_streaming())
            # Must not trigger nanobot's expensive full-transcript deepcopy snapshots.
            self.assertFalse(hook.has_run_hooks())

            async def exercise():
                ctx = SimpleNamespace(
                    iteration=0,
                    messages=[
                        {"role": "system", "content": "Robot rules"},
                        {"role": "user", "content": [{"type": "text", "text": "Close microwave"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]},
                    ],
                    response=None,
                    tool_calls=[],
                    tool_events=[],
                    stop_reason=None,
                    error=None,
                )
                await hook.before_iteration(ctx)
                snap = json.loads(hook.live_path.read_text(encoding="utf-8"))
                self.assertEqual(snap["phase"], "preparing")
                self.assertEqual(snap["iteration"], 0)
                self.assertEqual(snap["input_summary"]["images"], 1)
                self.assertFalse(hook.path.exists())

                await hook.before_model_request()
                snap = json.loads(hook.live_path.read_text(encoding="utf-8"))
                self.assertEqual(snap["phase"], "thinking")
                self.assertIsNotNone(snap["model_started_at"])

                await hook.observe_runner_event(RetryStatusEvent(state="waiting", attempt=2, max_attempts=4, error_kind="rate_limit"))
                snap = json.loads(hook.live_path.read_text(encoding="utf-8"))
                self.assertEqual(snap["retry"]["state"], "waiting")
                self.assertEqual(snap["retry"]["attempt"], 2)

                await hook.observe_runner_event(RetryStatusEvent(state="recovered", attempt=2, max_attempts=4, error_kind="rate_limit"))
                await hook.observe_runner_event(ContextCompactionEvent(compaction_id="c1", phase="started"))
                snap = json.loads(hook.live_path.read_text(encoding="utf-8"))
                self.assertEqual(snap["phase"], "compacting")
                await hook.observe_runner_event(ContextCompactionEvent(compaction_id="c1", phase="succeeded"))

                await hook.emit_reasoning("Step 1: inspect the microwave door handle.")
                await hook.emit_reasoning_end()
                snap = json.loads(hook.live_path.read_text(encoding="utf-8"))
                self.assertEqual(snap["phase"], "streaming_reasoning")
                self.assertIn("microwave door handle", snap["streaming_reasoning"])
                self.assertGreater(snap["streaming_reasoning_chars"], 20)

                tc1 = SimpleNamespace(id="call_1", name="capture_scene", arguments={"cameras": ["agentview"]})
                tc2 = SimpleNamespace(id="call_2", name="move", arguments={"position": [0.1, 0.2, 0.9]})
                ctx.tool_calls = [tc1, tc2]
                ctx.response = SimpleNamespace(
                    content="",
                    reasoning_content="Step 1: inspect the microwave door handle.",
                    finish_reason="tool_calls",
                )
                await hook.before_execute_tools(ctx)
                snap = json.loads(hook.live_path.read_text(encoding="utf-8"))
                self.assertEqual(snap["phase"], "executing_tools")
                self.assertEqual([t["status"] for t in snap["tool_calls"]], ["pending", "pending"])

                await hook.before_execute_tool(ctx, tc1, None, tc1.arguments)
                snap = json.loads(hook.live_path.read_text(encoding="utf-8"))
                self.assertEqual(snap["tool_calls"][0]["status"], "running")

                await hook.after_execute_tool(ctx, tc1, None, tc1.arguments, SimpleNamespace(content='{"success": true}', is_error=False))
                snap = json.loads(hook.live_path.read_text(encoding="utf-8"))
                self.assertEqual(snap["tool_calls"][0]["status"], "completed")

                await hook.before_execute_tool(ctx, tc2, None, tc2.arguments)
                await hook.on_execute_tool_error(ctx, tc2, None, tc2.arguments, RuntimeError("joint limit"))
                snap = json.loads(hook.live_path.read_text(encoding="utf-8"))
                self.assertEqual(snap["tool_calls"][1]["status"], "failed")
                self.assertIn("joint limit", snap["tool_calls"][1]["error"])

                await hook.after_iteration(ctx)
                self.assertTrue(hook.path.is_file())
                snap = json.loads(hook.live_path.read_text(encoding="utf-8"))
                self.assertEqual(snap["phase"], "between_rounds")
                self.assertEqual(snap["completed_iteration"], 0)

            asyncio.run(exercise())
            hook.clear_live_state()
            self.assertFalse(hook.live_path.exists())

    def test_live_trace_alignment_stages_prompt_and_inflight_round(self):
        from fastapi.testclient import TestClient
        from evoab.apps.studio.server import create_app

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run_dir = root / "libero_1796200901_live0001"
            run_dir.mkdir(parents=True)
            (run_dir / "monitor.json").write_text(json.dumps({
                "state": "deploying",
                "started_at": 1000.0,
                "integration": "libero",
                "model": "gemini-3-8-flash",
                "instruction": "Close microwave",
                "default_instruction": "put mug in microwave and close it",
            }), encoding="utf-8")
            (run_dir / "deployment.json").write_text(json.dumps({
                "run_id": "libero_live0001",
                "state": "starting",
                "runtime": "libero",
                "image": "evoab/libero:env-test123",
                "container": "evoab-libero_live0001",
                "url": "http://127.0.0.1:51853",
                "started_at": 1000.0,
                "expected": {"metadata.suite": "libero_10", "metadata.task_id": "KITCHEN_SCENE6", "metadata.seed": 0},
            }), encoding="utf-8")
            (run_dir / "service.log").write_text("Booting MuJoCo EGL...\nLoading LIBERO task KITCHEN_SCENE6\n", encoding="utf-8")

            # Phase A: Container starting — deploy stage must be running with live service.log tail.
            tr_a = trace.build_trace(run_dir)
            self.assertTrue(tr_a["live"])
            self.assertIsInstance(tr_a["server_now"], float)
            stages_a = {s["id"]: s for s in tr_a["stages"]}
            self.assertEqual(stages_a["deploy"]["status"], "running")
            self.assertEqual(stages_a["deploy"]["detail"]["image"], "evoab/libero:env-test123")
            self.assertTrue(stages_a["deploy"]["detail"]["has_service_log"])
            self.assertIn("Loading LIBERO task", stages_a["deploy"]["detail"]["service_log_tail"])
            self.assertEqual(stages_a["observe"]["status"], "pending")
            self.assertEqual(stages_a["prompt"]["status"], "pending")

            # Verify Studio HTTP serves service.log safely as plain text.
            app = create_app(root)

            class _LoopbackApp:
                def __init__(self, inner):
                    self._inner = inner

                async def __call__(self, scope, receive, send):
                    if scope["type"] in ("http", "websocket"):
                        scope = {**scope, "client": ("127.0.0.1", 50000)}
                    await self._inner(scope, receive, send)

            with TestClient(app, base_url="http://127.0.0.1:8770") as unauth_client:
                # Non-loopback clients must be rejected by operator auth on trace, round and file routes.
                self.assertEqual(unauth_client.get(f"/api/trace/{run_dir.name}").status_code, 403)
                self.assertEqual(unauth_client.get(f"/api/trace/{run_dir.name}/rounds/0").status_code, 403)
                self.assertEqual(unauth_client.get(f"/api/trace/{run_dir.name}/files/service.log").status_code, 403)

            with TestClient(_LoopbackApp(app), base_url="http://127.0.0.1:8770") as client:
                self.assertEqual(client.get(f"/api/trace/{run_dir.name}").status_code, 200)
                res_log = client.get(f"/api/trace/{run_dir.name}/files/service.log")
                self.assertEqual(res_log.status_code, 200)
                self.assertIn("Booting MuJoCo EGL", res_log.text)
                self.assertEqual(client.get(f"/api/trace/{run_dir.name}/files/../service.log").status_code, 404)

            # Phase B: Container ready + Step 0 observation + Prompt/tools on disk + Round 0 streaming (NO rounds.jsonl yet!).
            (run_dir / "deployment.json").write_text(json.dumps({
                "run_id": "libero_live0001",
                "state": "ready",
                "runtime": "libero",
                "image": "evoab/libero:env-test123",
                "container": "evoab-libero_live0001",
                "url": "http://127.0.0.1:51853",
                "started_at": 1000.0,
                "ready_at": 1024.5,
            }), encoding="utf-8")
            (run_dir / "recipe.json").write_text(json.dumps({"id": "agent"}), encoding="utf-8")
            (run_dir / "effective_prompt.md").write_text(
                "Use the registered robot tools.\n\nGoal: Close microwave.\n",
                encoding="utf-8",
            )
            (run_dir / "tools.json").write_text(json.dumps([
                {"name": "capture_scene"},
                {"name": "locate"},
                {"name": "move"},
                {"name": "finish"},
            ]), encoding="utf-8")
            (run_dir / "environment" / "images").mkdir(parents=True)
            img = run_dir / "environment" / "images" / "cam0.png"
            Image.new("RGB", (16, 16), (30, 50, 70)).save(img)
            (run_dir / "trajectory.jsonl").write_text(
                json.dumps({"type": "SessionOpened", "timestamp": 1025.0, "instruction": "Close microwave"}) + "\n"
                + json.dumps({
                    "type": "observation_sampled",
                    "native_step": 0,
                    "captured_at": 1024.8,
                    "image_paths": {"agentview": str(img)},
                }) + "\n",
                encoding="utf-8",
            )
            (run_dir / "agent").mkdir()
            (run_dir / "agent" / "live_state.json").write_text(json.dumps({
                "iteration": 0,
                "phase": "streaming_reasoning",
                "model": "gemini-3-8-flash",
                "reasoning_effort": "low",
                "started_at": 1025.2,
                "model_started_at": 1025.3,
                "updated_at": 1045.0,
                "input_summary": {"messages": 2, "images": 1, "tool_results": 0},
                "streaming_reasoning": "Looking at the microwave door on the left side.",
                "streaming_reasoning_chars": 46,
                "streaming_content": "",
                "streaming_content_chars": 0,
                "tool_calls": [],
                "retry": None,
            }), encoding="utf-8")

            tr_b = trace.build_trace(run_dir)
            self.assertEqual(tr_b["agent"], "native")
            stages_b = {s["id"]: s for s in tr_b["stages"]}
            self.assertEqual(stages_b["deploy"]["status"], "done")
            self.assertEqual(stages_b["deploy"]["end"], 1024.5)
            self.assertEqual(stages_b["observe"]["status"], "done")
            self.assertEqual(stages_b["prompt"]["status"], "done")
            self.assertEqual(stages_b["prompt"]["detail"]["prompt_file"], "effective_prompt.md")
            self.assertEqual(stages_b["prompt"]["detail"]["tool_names"], ["capture_scene", "locate", "move", "finish"])
            self.assertIn("registered robot tools", stages_b["prompt"]["detail"]["prompt_preview"])
            self.assertEqual(len(tr_b["rounds"]), 1)
            r0 = tr_b["rounds"][0]
            self.assertFalse(r0["complete"])
            self.assertTrue(r0["live"])
            self.assertEqual(r0["phase"], "streaming_reasoning")
            self.assertIn("microwave door", r0["streaming_reasoning"])

            # Live round detail must be readable via /api/trace/<id>/rounds/0 before rounds.jsonl exists.
            rd0 = trace.round_detail(run_dir, 0)
            self.assertTrue(rd0["live"])
            self.assertEqual(len(rd0["tools"]), 4)
            self.assertIn("Close microwave", rd0["input"][0]["text"])

            # Phase C: Executing tools in Round 0 (one completed, one running) reconciled with trajectory.jsonl.
            (run_dir / "agent" / "live_state.json").write_text(json.dumps({
                "iteration": 0,
                "phase": "executing_tools",
                "model": "gemini-3-8-flash",
                "started_at": 1025.2,
                "model_started_at": 1025.3,
                "tools_started_at": 1060.0,
                "updated_at": 1062.0,
                "streaming_reasoning": "First inspect scene, then move toward handle.",
                "streaming_reasoning_chars": 46,
                "tool_calls": [
                    {"id": "call_a", "name": "capture_scene", "arguments": {"cameras": ["agentview"]}, "status": "completed", "started_at": 1060.1, "finished_at": 1060.4, "duration_s": 0.3},
                    {"id": "call_b", "name": "move", "arguments": {"position": [0.1, 0.0, 1.0]}, "status": "running", "started_at": 1060.5},
                ],
            }), encoding="utf-8")
            with (run_dir / "trajectory.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"type": "ToolExecution", "call_id": "call_a", "tool_name": "capture_scene", "phase": "started", "timestamp": 1060.1}) + "\n")
                fh.write(json.dumps({"type": "ToolResult", "call_id": "call_a", "tool_name": "capture_scene", "success": True, "output": {"success": True, "state": {"native_steps": 0}}, "timestamp": 1060.35}) + "\n")
                fh.write(json.dumps({"type": "ToolExecution", "call_id": "call_a", "tool_name": "capture_scene", "phase": "finished", "success": True, "timestamp": 1060.4}) + "\n")
                fh.write(json.dumps({"type": "ToolExecution", "call_id": "call_b", "tool_name": "move", "arguments": {"position": [0.1, 0.0, 1.0]}, "phase": "started", "timestamp": 1060.5}) + "\n")

            tr_c = trace.build_trace(run_dir)
            self.assertEqual(len(tr_c["rounds"]), 1)
            self.assertEqual(tr_c["rounds"][0]["phase"], "executing_tools")
            by_name = {c["name"]: c for c in tr_c["calls"]}
            self.assertEqual(by_name["capture_scene"]["status"], "completed")
            self.assertTrue(by_name["capture_scene"]["success"])
            self.assertEqual(by_name["move"]["status"], "running")
            self.assertTrue(by_name["move"]["live"])

            # Terminal state from live_state.json must not be downgraded to running by an earlier trajectory snapshot.
            self.assertEqual(
                trace._live_call_status(
                    {"status": "completed", "finished_at": 1061.0},
                    {"started_at": 1060.5},
                ),
                "completed",
            )
            self.assertEqual(
                trace._live_call_status(
                    {"status": "failed", "finished_at": 1061.0, "error": "boom"},
                    {"started_at": 1060.5},
                ),
                "failed",
            )

            # Phase D: Once rounds.jsonl records iteration 0, stale live_state for iteration 0 must NOT duplicate the round.
            # Also verify a non-robot tool failure recorded only in tool_events marks status="failed".
            (run_dir / "agent" / "rounds.jsonl").write_text(json.dumps({
                "iteration": 0,
                "started_at": 1025.2,
                "finished_at": 1065.0,
                "timing": {"round_s": 39.8, "llm_s": 34.7, "tool_s": 5.0, "queue_wait_s": 0.0},
                "input": [{"role": "user", "content": "Close microwave"}],
                "content": "",
                "reasoning": "First inspect scene, then move toward handle.",
                "tool_calls": [
                    {"id": "call_a", "name": "capture_scene", "arguments": {"cameras": ["agentview"]}},
                    {"id": "call_b", "name": "move", "arguments": {"position": [0.1, 0.0, 1.0]}},
                    {"id": "call_err", "name": "read_note", "arguments": {"path": "missing.txt"}},
                ],
                "tool_events": [
                    {"tool_call_id": "call_err", "name": "read_note", "status": "error", "detail": "file not found", "duration_ms": 12},
                ],
            }) + "\n", encoding="utf-8")
            tr_d = trace.build_trace(run_dir)
            self.assertEqual(len(tr_d["rounds"]), 1)
            self.assertTrue(tr_d["rounds"][0]["complete"])
            by_name_d = {c["name"]: c for c in tr_d["calls"]}
            self.assertEqual(by_name_d["read_note"]["status"], "failed")
            self.assertFalse(by_name_d["read_note"]["success"])

            # Phase E: Fallback live executions from trajectory.jsonl without live_state.json are preserved
            # in both build_trace() and round_detail(), while out-of-range indices still raise IndexError.
            (run_dir / "agent" / "live_state.json").unlink()
            with (run_dir / "trajectory.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"type": "ToolExecution", "call_id": "call_c", "tool_name": "grasp", "arguments": {"width": 0.02}, "phase": "started", "timestamp": 1070.0}) + "\n")
            tr_e = trace.build_trace(run_dir)
            self.assertEqual(len(tr_e["rounds"]), 2)
            self.assertFalse(tr_e["rounds"][1]["complete"])
            self.assertEqual(tr_e["calls"][-1]["name"], "grasp")
            self.assertEqual(tr_e["calls"][-1]["status"], "running")
            rd_e = trace.round_detail(run_dir, 1)
            self.assertTrue(rd_e["live"])
            self.assertEqual(rd_e["index"], 1)
            self.assertEqual(rd_e["meta"]["phase"], "executing_tools")
            self.assertEqual(len(rd_e["output"]), 1)
            self.assertEqual(rd_e["output"][0]["name"], "grasp")
            with self.assertRaises(IndexError):
                trace.round_detail(run_dir, 2)

            # Phase F: Abruptly terminated run (monitor finished_at / supervisor cancelled without result.json)
            # must report live=False and ignore leftover live_state.json.
            (run_dir / "agent" / "live_state.json").write_text(json.dumps({
                "iteration": 1, "phase": "thinking", "started_at": 1075.0,
            }), encoding="utf-8")
            (run_dir / "supervisor.json").write_text(json.dumps({"state": "cancelled"}), encoding="utf-8")
            tr_f = trace.build_trace(run_dir)
            self.assertFalse(tr_f["live"])
            self.assertEqual(len(tr_f["rounds"]), 1)

            # Phase G: External symlinks for service.log / effective_prompt.md / agent/live_state.json are never read.
            outside = root / "outside_secret.txt"
            outside.write_text("TOP_SECRET_OUTSIDE_CONTENT\n", encoding="utf-8")
            outside_live = root / "outside_live.json"
            outside_live.write_text(json.dumps({
                "iteration": 0, "phase": "streaming_reasoning",
                "streaming_reasoning": "SECRET_LIVE_REASONING", "started_at": 2001.0,
            }), encoding="utf-8")
            sym_run = root / "libero_1796200902_symlink01"
            (sym_run / "agent").mkdir(parents=True)
            (sym_run / "monitor.json").write_text(json.dumps({"state": "deploying", "started_at": 2000.0}), encoding="utf-8")
            (sym_run / "deployment.json").write_text(json.dumps({"state": "starting", "runtime": "libero", "started_at": 2000.0}), encoding="utf-8")
            (sym_run / "service.log").symlink_to(outside)
            (sym_run / "effective_prompt.md").symlink_to(outside)
            (sym_run / "agent" / "live_state.json").symlink_to(outside_live)
            tr_sym = trace.build_trace(sym_run)
            sym_stages = {s["id"]: s for s in tr_sym["stages"]}
            self.assertFalse(sym_stages["deploy"]["detail"]["has_service_log"])
            self.assertIsNone(sym_stages["deploy"]["detail"]["service_log_tail"])
            self.assertIsNone(sym_stages["prompt"]["detail"]["prompt_file"])
            self.assertIsNone(sym_stages["prompt"]["detail"]["prompt_preview"])
            self.assertEqual(tr_sym["rounds"], [])
            with self.assertRaises(IndexError):
                trace.round_detail(sym_run, 0)

            # Phase H: A SIGKILLed managed Studio launch (dead PID in .studio/*.json, no result.json or supervisor.json)
            # must be reported as live=False by Workbench.trace() and Workbench.round() even with leftover live_state.json,
            # and a stranded deployment.json in state="starting" must NOT be reported as deploy status="running".
            dead_run = root / "libero_1796200903_deadpid01"
            (dead_run / "agent").mkdir(parents=True)
            (dead_run / "monitor.json").write_text(json.dumps({"state": "running", "started_at": 3000.0, "model": "gemini-3-8-flash"}), encoding="utf-8")
            (dead_run / "deployment.json").write_text(json.dumps({
                "state": "starting", "runtime": "libero", "image": "evoab/libero:env-test123", "started_at": 3000.0,
            }), encoding="utf-8")
            (dead_run / "service.log").write_text("Starting EGL context...\n", encoding="utf-8")
            (dead_run / "agent" / "live_state.json").write_text(json.dumps({
                "iteration": 0, "phase": "thinking", "started_at": 3001.0,
            }), encoding="utf-8")
            studio_dir = root / ".studio"
            studio_dir.mkdir(exist_ok=True)
            (studio_dir / "dead_launch_01.json").write_text(json.dumps({
                "launch_id": "dead_launch_01",
                "pid": 99999999,
                "started_at": 3000.0,
            }), encoding="utf-8")
            (studio_dir / "dead_launch_01.log").write_text(
                f"Replay later: evoab replay {dead_run}\n", encoding="utf-8"
            )
            wb = service.Workbench(root)
            tr_dead = wb.trace(dead_run.name)
            self.assertFalse(tr_dead["live"])
            self.assertEqual(tr_dead["rounds"], [])
            dead_deploy = {s["id"]: s for s in tr_dead["stages"]}["deploy"]
            self.assertEqual(dead_deploy["status"], "interrupted")
            self.assertIn("Starting EGL context", dead_deploy["detail"]["service_log_tail"])
            with self.assertRaises(service.NotFound):
                wb.round(dead_run.name, 0)

            # Phase I: Finalized runs and already-recorded rounds must NOT scan .studio launch records at all.
            done_run = root / "libero_1796200904_finished01"
            (done_run / "agent").mkdir(parents=True)
            (done_run / "result.json").write_text(json.dumps({
                "integration": "libero", "task_id": "libero_10/t", "task_success": True, "agent_backend": "native",
            }), encoding="utf-8")
            (done_run / "agent" / "rounds.jsonl").write_text(json.dumps({
                "iteration": 0, "started_at": 4000.0, "finished_at": 4002.0,
                "input": [{"role": "user", "content": "Done"}], "content": "ok", "tool_calls": [], "tool_events": [],
            }) + "\n", encoding="utf-8")
            with patch.object(service, "is_run_live", side_effect=AssertionError("must not scan .studio for finalized run")):
                tr_done = wb.trace(done_run.name)
                self.assertFalse(tr_done["live"])
                rd_done = wb.round(done_run.name, 0)
                self.assertEqual(rd_done["index"], 0)

    def test_unified_trace_stages_order_prompt_sections_and_tools_endpoint(self):
        from fastapi.testclient import TestClient
        from evoab.apps.studio.server import create_app

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run_dir = root / "libero_1796200999_unified1"
            (run_dir / "agent").mkdir(parents=True)
            (run_dir / "scratch").mkdir(parents=True)
            (run_dir / "deployment.json").write_text(json.dumps({
                "state": "ready",
                "runtime": "libero",
                "image": "evoab/libero:env-abc",
                "started_at": 500.0,
                "ready_at": 518.0,
            }), encoding="utf-8")
            (run_dir / "effective_prompt.md").write_text(
                "## 1. Benchmark\n\nLIBERO\n\n## 2. Embodiment\n\nPanda\n\n## 3. Sensors\n\nagentview\n",
                encoding="utf-8",
            )
            (run_dir / "prompt_sections.json").write_text(json.dumps({
                "assembled_at": 518.1,
                "sections": [
                    {"id": "benchmark", "title": "Benchmark", "chars": 24, "text": "Environment: libero."},
                    {"id": "embodiment", "title": "Embodiment", "chars": 32, "text": "Panda 20 Hz, gripper 0..1."},
                    {"id": "sensors", "title": "Sensors", "chars": 28, "text": "agentview + wrist cameras."},
                ],
            }), encoding="utf-8")
            (run_dir / "initial_observation.json").write_text(json.dumps({
                "captured_at": 518.4,
                "image_cameras": ["agentview", "robot0_eye_in_hand"],
            }), encoding="utf-8")
            (run_dir / "tools.json").write_text(json.dumps([
                {"name": "move_chunk"},
                {"name": "write_code"},
                {"name": "run_code"},
            ]), encoding="utf-8")
            script = run_dir / "scratch" / "main.py"
            script.write_text("print('continuous workspace')\n", encoding="utf-8")

            tr = trace.build_trace(run_dir)
            stage_ids = [s["id"] for s in tr["stages"]]
            self.assertEqual(stage_ids, ["launch", "deploy", "prompt", "observe", "agent"])
            stages = {s["id"]: s for s in tr["stages"]}
            self.assertEqual(stages["prompt"]["at"], 518.1)
            self.assertEqual(stages["observe"]["at"], 518.4)
            self.assertEqual([s["id"] for s in stages["prompt"]["detail"]["sections"]],
                             ["benchmark", "embodiment", "sensors"])
            self.assertEqual(trace.run_file(run_dir, "scratch/main.py"), script)
            with self.assertRaises(PermissionError):
                trace.run_file(run_dir, "direct/prompt.md")

            app = create_app(root)
            with TestClient(app, base_url="http://127.0.0.1:8770") as client:
                tools_res = client.get("/api/targets/libero/tools")
                self.assertEqual(tools_res.status_code, 200)
                groups = tools_res.json()
                self.assertIn("move_chunk", groups.get("gripper", []))
                self.assertEqual(groups.get("code"), ["write_code", "run_code"])

    def test_trace_motion_series_collects_joints_and_targets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run_dir = root / "libero_1796299999_motion1"
            (run_dir / "agent").mkdir(parents=True)
            (run_dir / "environment" / "images").mkdir(parents=True)
            (run_dir / "environment" / "artifacts").mkdir(parents=True)
            (run_dir / "result.json").write_text(json.dumps({
                "integration": "libero",
                "task_id": "libero_10/motion_check",
                "task_success": True,
                "episode_identity": {
                    "environment": {
                        "control_frequency_hz": 20,
                        "arms": [{"name": "arm", "joint_names": ["robot0_joint1", "robot0_joint2", "robot0_joint3"]}],
                    },
                },
            }), encoding="utf-8")

            img0 = run_dir / "environment" / "images" / "s0.png"
            img1 = run_dir / "environment" / "images" / "s10.png"
            img0.write_bytes(b"\x89PNG\r\n\x1a\n0")
            img1.write_bytes(b"\x89PNG\r\n\x1a\n1")

            snap0 = run_dir / "environment" / "artifacts" / "snap0"
            snap1 = run_dir / "environment" / "artifacts" / "snap1"
            snap0.write_text(json.dumps({
                "state": {
                    "native_steps": 0,
                    "arms": {"arm": {
                        "control_pose": {"position": [-0.20, 0.01, 1.19], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                        "joints": [0.01, -0.16, 0.02],
                        "gripper": 1.0,
                    }},
                },
            }), encoding="utf-8")
            snap1.write_text(json.dumps({
                "state": {
                    "native_steps": 10,
                    "arms": {"arm": {
                        "control_pose": {"position": [-0.14, 0.05, 1.05], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                        "joints": [0.12, -0.24, 0.08],
                        "gripper": 0.05,
                    }},
                },
            }), encoding="utf-8")

            (run_dir / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in [
                {"type": "observation_sampled", "event_seq": 1, "native_step": 0, "captured_at": 100.0,
                 "snapshot_ref": str(snap0), "image_paths": {"agentview": str(img0)}},
                {"type": "ToolExecution", "event_seq": 2, "phase": "started", "execution_id": "ex1",
                 "call_id": "c_move", "tool_name": "move", "timestamp": 101.0,
                 "arguments": {"targets": [{"arm": "arm", "pose": [-0.12, 0.05, 1.04, 0, 0, 0], "gripper": "closed"}]}},
                {"type": "ToolResult", "event_seq": 3, "execution_id": "ex1", "call_id": "c_move",
                 "tool_name": "move", "timestamp": 103.0, "success": True,
                 "output": {
                     "state": {
                         "native_steps": 10,
                         "arms": {"arm": {
                             "control_pose": {"position": [-0.14, 0.05, 1.05], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                             "joints": [0.12, -0.24, 0.08],
                             "gripper": 0.05,
                         }},
                     },
                     "feedback": {
                         "steps_executed": 10,
                         "pose_reached": False,
                         "stop_reason": "stalled",
                         "arms": {"arm": {
                             "target_position": [-0.12, 0.05, 1.04],
                             "actual_position": [-0.14, 0.05, 1.05],
                             "position_error_m": 0.02236,
                             "pose_reached": False,
                         }},
                     },
                 }},
                {"type": "ToolExecution", "event_seq": 4, "phase": "finished", "execution_id": "ex1",
                 "call_id": "c_move", "tool_name": "move", "timestamp": 103.1, "success": True},
                {"type": "observation_sampled", "event_seq": 5, "native_step": 10, "captured_at": 103.2,
                 "snapshot_ref": str(snap1), "image_paths": {"agentview": str(img1)}},
                {"type": "ToolExecution", "event_seq": 6, "phase": "started", "execution_id": "ex2",
                 "call_id": "c_chunk", "tool_name": "move_chunk", "timestamp": 104.0, "arguments": {"actions": []}},
                {"type": "ToolResult", "event_seq": 7, "execution_id": "ex2", "call_id": "c_chunk",
                 "tool_name": "move_chunk", "timestamp": 105.0, "success": True,
                 "output": {
                     "state": {"native_steps": 12, "arms": {"arm": {
                         "control_pose": {"position": [-0.11, 0.05, 1.03]}, "joints": [0.15, -0.20, 0.10], "gripper": 0.0,
                     }}},
                     "feedback": {
                         "representation": "joint_abs",
                         "executed_rows": 2,
                         "stop_reason": "chunk_completed",
                         "rows": [
                             {"row": 0, "step": 11, "clamped": False, "arms": {"arm": {
                                 "target_joints": [0.14, -0.22, 0.09], "actual_joints": [0.135, -0.215, 0.09],
                                 "joint_error_rad": 0.005, "actual_position": [-0.125, 0.05, 1.04],
                                 "target_gripper": 0.0, "actual_gripper": 0.02,
                             }}},
                             {"row": 1, "step": 12, "clamped": True, "arms": {"arm": {
                                 "target_joints": [0.16, -0.19, 0.11], "actual_joints": [0.15, -0.20, 0.10],
                                 "joint_error_rad": 0.01, "actual_position": [-0.11, 0.05, 1.03],
                                 "target_gripper": 0.0, "actual_gripper": 0.0,
                             }}},
                         ],
                     },
                 }},
                {"type": "ToolExecution", "event_seq": 8, "phase": "finished", "execution_id": "ex2",
                 "call_id": "c_chunk", "tool_name": "move_chunk", "timestamp": 105.1, "success": True},
            ]) + "\n", encoding="utf-8")

            (run_dir / "agent" / "rounds.jsonl").write_text(json.dumps({
                "iteration": 0,
                "started_at": 100.5,
                "finished_at": 105.5,
                "input": [{"role": "user", "content": "pick pan"}],
                "content": "moving",
                "tool_calls": [
                    {"id": "c_move", "name": "move", "arguments": {"targets": [{"arm": "arm", "pose": [-0.12, 0.05, 1.04, 0, 0, 0], "gripper": "closed"}]}},
                    {"id": "c_chunk", "name": "move_chunk", "arguments": {"actions": []}},
                ],
                "tool_events": [],
            }) + "\n", encoding="utf-8")

            tr = trace.build_trace(run_dir)
            motion = tr["motion"]
            self.assertEqual(motion["arms"], ["arm"])
            self.assertEqual(motion["joint_names"]["arm"], ["robot0_joint1", "robot0_joint2", "robot0_joint3"])
            self.assertEqual([s["step"] for s in motion["samples"]], [0, 10, 11, 12])
            self.assertEqual(motion["samples"][0]["arms"]["arm"]["joints"], [0.01, -0.16, 0.02])
            self.assertEqual(len(motion["targets"]), 3)
            t_move, t_c0, t_c1 = motion["targets"]
            self.assertEqual(t_move["name"], "move")
            self.assertEqual(t_move["target_position"], [-0.12, 0.05, 1.04])
            self.assertEqual(t_move["actual_position"], [-0.14, 0.05, 1.05])
            self.assertAlmostEqual(t_move["position_error_m"], 0.02236, places=4)
            self.assertEqual(t_move["target_gripper"], 0.0)
            self.assertEqual(t_c0["name"], "move_chunk")
            self.assertEqual(t_c0["target_joints"], [0.14, -0.22, 0.09])
            self.assertEqual(t_c1["clamped"], True)

    def test_trace_motion_series_parses_legacy_move_chunk_actions(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "libero_legacy_chunks"
            (run_dir / "agent").mkdir(parents=True)
            (run_dir / "initial_observation.json").write_text(json.dumps({
                "captured_at": 100.0,
                "state": {
                    "native_steps": 0,
                    "arms": {"arm": {
                        "control_pose": {"position": [0.10, 0.20, 0.30], "quaternion": [1, 0, 0, 0]},
                        "joints": [0.0, -0.1, 0.2],
                        "gripper": 1.0,
                    }},
                },
            }), encoding="utf-8")
            (run_dir / "deployment.json").write_text(json.dumps({
                "started_at": 100.0,
                "environment": {"arms": [{"name": "arm", "joint_names": ["j1", "j2", "j3"]}]},
            }), encoding="utf-8")
            (run_dir / "trajectory.jsonl").write_text("\n".join(json.dumps(r) for r in [
                # 1) Legacy unclamped abs_eef chunk (2 rows, no feedback.rows, no target_* in feedback.arms)
                {"type": "ToolExecution", "event_seq": 1, "phase": "started", "execution_id": "ex1",
                 "call_id": "c_abs", "tool_name": "move_chunk", "timestamp": 101.0,
                 "arguments": {"actions": [[0.11, 0.20, 0.30, 1, 0, 0, 0, 1.0], [0.12, 0.21, 0.30, 1, 0, 0, 0, 0.0]]}},
                {"type": "ToolResult", "event_seq": 2, "execution_id": "ex1", "call_id": "c_abs",
                 "tool_name": "move_chunk", "timestamp": 102.0, "success": True,
                 "output": {
                     "state": {"native_steps": 2, "arms": {"arm": {
                         "control_pose": {"position": [0.12, 0.20, 0.30]}, "joints": [0.1, -0.1, 0.2], "gripper": 0.0,
                     }}},
                     "feedback": {
                         "representation": "abs_eef", "executed_rows": 2, "safety_clamped": False,
                         "stop_reason": "chunk_completed", "arms": {"arm": {"actual_position": [0.12, 0.20, 0.30]}},
                     },
                 }},
                {"type": "ToolExecution", "event_seq": 3, "phase": "finished", "execution_id": "ex1",
                 "call_id": "c_abs", "tool_name": "move_chunk", "timestamp": 102.1, "success": True},
                # 2) Legacy unclamped delta_eef chunk accumulated from step 2's measured pose [0.12, 0.20, 0.30]
                {"type": "ToolExecution", "event_seq": 4, "phase": "started", "execution_id": "ex2",
                 "call_id": "c_delta", "tool_name": "move_chunk", "timestamp": 103.0,
                 "arguments": {"actions": [[0.01, -0.02, 0.03, 0, 0, 0, 0.5]]}},
                {"type": "ToolResult", "event_seq": 5, "execution_id": "ex2", "call_id": "c_delta",
                 "tool_name": "move_chunk", "timestamp": 104.0, "success": True,
                 "output": {
                     "state": {"native_steps": 3, "arms": {"arm": {
                         "control_pose": {"position": [0.13, 0.18, 0.33]}, "joints": [0.2, -0.1, 0.2], "gripper": 0.5,
                     }}},
                     "feedback": {
                         "representation": "delta_eef", "executed_rows": 1, "safety_clamped": False,
                         "stop_reason": "chunk_completed", "arms": {"arm": {"actual_position": [0.13, 0.18, 0.33]}},
                     },
                 }},
                {"type": "ToolExecution", "event_seq": 6, "phase": "finished", "execution_id": "ex2",
                 "call_id": "c_delta", "tool_name": "move_chunk", "timestamp": 104.1, "success": True},
                # 3) Legacy clamped joint_abs chunk: must distinguish requested_joints from unknown dispatched target_joints
                {"type": "ToolExecution", "event_seq": 7, "phase": "started", "execution_id": "ex3",
                 "call_id": "c_jclamp", "tool_name": "move_chunk", "timestamp": 105.0,
                 "arguments": {"actions": [[0.9, -0.9, 0.8, 0.25]]}},
                {"type": "ToolResult", "event_seq": 8, "execution_id": "ex3", "call_id": "c_jclamp",
                 "tool_name": "move_chunk", "timestamp": 106.0, "success": True,
                 "output": {
                     "state": {"native_steps": 4, "arms": {"arm": {
                         "control_pose": {"position": [0.14, 0.18, 0.34]}, "joints": [0.4, -0.3, 0.4], "gripper": 0.25,
                     }}},
                     "feedback": {
                         "representation": "joint_abs", "executed_rows": 1, "safety_clamped": True,
                         "stop_reason": "chunk_completed", "arms": {"arm": {"actual_joints": [0.4, -0.3, 0.4]}},
                     },
                 }},
                {"type": "ToolExecution", "event_seq": 9, "phase": "finished", "execution_id": "ex3",
                 "call_id": "c_jclamp", "tool_name": "move_chunk", "timestamp": 106.1, "success": True},
                # 4) Legacy rejected chunk with executed_rows == 0 must emit no targets
                {"type": "ToolExecution", "event_seq": 10, "phase": "started", "execution_id": "ex4",
                 "call_id": "c_rej", "tool_name": "move_chunk", "timestamp": 107.0,
                 "arguments": {"actions": [[0.5, 0.5, 0.5, 1, 0, 0, 0, 1.0]]}},
                {"type": "ToolResult", "event_seq": 11, "execution_id": "ex4", "call_id": "c_rej",
                 "tool_name": "move_chunk", "timestamp": 107.2, "success": False,
                 "output": {
                     "state": {"native_steps": 4, "arms": {"arm": {
                         "control_pose": {"position": [0.14, 0.18, 0.34]}, "joints": [0.4, -0.3, 0.4], "gripper": 0.25,
                     }}},
                     "feedback": {"representation": "abs_eef", "executed_rows": 0, "stop_reason": "execution_error"},
                 }},
                {"type": "ToolExecution", "event_seq": 12, "phase": "finished", "execution_id": "ex4",
                 "call_id": "c_rej", "tool_name": "move_chunk", "timestamp": 107.3, "success": False},
            ]) + "\n", encoding="utf-8")
            (run_dir / "agent" / "rounds.jsonl").write_text(json.dumps({
                "iteration": 0, "started_at": 100.5, "finished_at": 107.5,
                "input": [{"role": "user", "content": "test legacy chunks"}],
                "content": "running chunks",
                "tool_calls": [
                    {"id": "c_abs", "name": "move_chunk", "arguments": {"actions": [[0.11, 0.20, 0.30, 1, 0, 0, 0, 1.0], [0.12, 0.21, 0.30, 1, 0, 0, 0, 0.0]]}},
                    {"id": "c_delta", "name": "move_chunk", "arguments": {"actions": [[0.01, -0.02, 0.03, 0, 0, 0, 0.5]]}},
                    {"id": "c_jclamp", "name": "move_chunk", "arguments": {"actions": [[0.9, -0.9, 0.8, 0.25]]}},
                    {"id": "c_rej", "name": "move_chunk", "arguments": {"actions": [[0.5, 0.5, 0.5, 1, 0, 0, 0, 1.0]]}},
                ],
                "tool_events": [],
            }) + "\n", encoding="utf-8")

            tr = trace.build_trace(run_dir)
            targets = tr["motion"]["targets"]
            self.assertEqual(len(targets), 4)
            # abs_eef row 0 & row 1
            self.assertEqual(targets[0]["step"], 1)
            self.assertEqual(targets[0]["target_position"], [0.11, 0.20, 0.30])
            self.assertEqual(targets[0]["target_source"], "requested")
            self.assertEqual(targets[1]["step"], 2)
            self.assertEqual(targets[1]["target_position"], [0.12, 0.21, 0.30])
            self.assertAlmostEqual(targets[1]["position_error_m"], 0.01, places=4)
            # delta_eef accumulated from step 2 actual [0.12, 0.20, 0.30]
            self.assertEqual(targets[2]["step"], 3)
            self.assertEqual(targets[2]["target_position"], [0.13, 0.18, 0.33])
            self.assertAlmostEqual(targets[2]["position_error_m"], 0.0, places=4)
            # clamped joint_abs: requested_joints preserved, dispatched target_joints & joint_error_rad omitted, gripper exact
            self.assertEqual(targets[3]["step"], 4)
            self.assertTrue(targets[3]["clamped"])
            self.assertIsNone(targets[3]["target_joints"])
            self.assertEqual(targets[3]["requested_joints"], [0.9, -0.9, 0.8])
            self.assertIsNone(targets[3]["joint_error_rad"])
            self.assertEqual(targets[3]["target_gripper"], 0.25)

    def test_studio_frontend_robot_debug_state_regressions(self):
        import shutil
        import subprocess

        node = shutil.which("node")
        if not node:
            self.skipTest("node is required to execute Studio frontend state tests")
        app_js = Path(__file__).resolve().parents[2] / "evoab" / "apps" / "studio" / "static" / "app.js"
        harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

class FakeClassList {
  constructor(node) { this.node = node; }
  _set() { return new Set(String(this.node.className || "").split(/\s+/).filter(Boolean)); }
  _save(s) { this.node.className = [...s].join(" "); }
  add(...names) { const s = this._set(); names.forEach((n) => s.add(n)); this._save(s); }
  remove(...names) { const s = this._set(); names.forEach((n) => s.delete(n)); this._save(s); }
  contains(n) { return this._set().has(n); }
}

class FakeNode {
  constructor(tag = "div") {
    this.tagName = String(tag).toUpperCase();
    this.parentNode = null;
    this.children = [];
    this.attrs = {};
    this.className = "";
    this.classList = new FakeClassList(this);
    this.style = { cssText: "" };
    this.listeners = {};
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.placeholder = "";
    this._text = "";
    this.innerHTML = "";
    this.dataset = {};
  }
  get isConnected() {
    let cur = this;
    while (cur) {
      if (cur === docBody) return true;
      cur = cur.parentNode;
    }
    return false;
  }
  get childElementCount() { return this.children.length; }
  get textContent() {
    if (this.children.length) {
      return this.children.map((c) => (typeof c === "string" ? c : c.textContent)).join(" ");
    }
    return this._text;
  }
  set textContent(v) {
    this.children = [];
    this._text = String(v ?? "");
  }
  setAttribute(k, v) {
    this.attrs[k] = String(v);
    if (k === "value") this.value = String(v);
    if (k === "disabled") this.disabled = true;
    if (k === "hidden") this.hidden = true;
  }
  getAttribute(k) { return this.attrs[k] ?? null; }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener(type, fn) {
    (this.listeners[type] ||= []).push(fn);
    if (type === "click") this.onclick = fn;
    if (type === "input") this.oninput = fn;
    if (type === "keydown") this.onkeydown = fn;
  }
  append(...kids) {
    for (const k of kids) {
      if (k == null || k === false) continue;
      if (k instanceof FakeNode) {
        if (k.parentNode) k.parentNode.removeChild(k);
        k.parentNode = this;
        this.children.push(k);
      } else {
        this.children.push(String(k));
      }
    }
  }
  removeChild(child) {
    const idx = this.children.indexOf(child);
    if (idx >= 0) {
      this.children.splice(idx, 1);
      child.parentNode = null;
    }
  }
  replaceChildren(...kids) {
    for (const c of this.children) {
      if (c instanceof FakeNode) c.parentNode = null;
    }
    this.children = [];
    this._text = "";
    this.append(...kids);
  }
  getBoundingClientRect() { return { left: 0, top: 0, bottom: 32, width: 320, height: 32 }; }
  focus() {}
  _walk(out = []) {
    out.push(this);
    for (const c of this.children) {
      if (c instanceof FakeNode) c._walk(out);
    }
    return out;
  }
  querySelectorAll(sel) {
    const parts = sel.split(",").map((s) => s.trim()).filter(Boolean);
    return this._walk().filter((n) => n !== this && parts.some((p) => {
      if (p.startsWith(".")) return n.classList.contains(p.slice(1));
      return n.tagName.toLowerCase() === p.toLowerCase();
    }));
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}

const docBody = new FakeNode("body");
const byId = new Map();
for (const id of [
  "toast", "modalRoot", "popoverRoot", "centerHeader", "centerTitleWrap",
  "centerHeaderRight", "centerBody", "inspector", "sidebarList", "sidebarMeta",
  "lightbox", "lightboxTitle", "lightboxImg",
]) {
  const n = new FakeNode("div");
  n.attrs.id = id;
  docBody.append(n);
  byId.set(id, n);
}

let fetchHandler = async () => ({ ok: true, status: 200, json: async () => ({}) });

const ctx = vm.createContext({
  console,
  setTimeout,
  clearTimeout,
  setInterval,
  clearInterval,
  URLSearchParams,
  Node: FakeNode,
  fetch: (url, init) => fetchHandler(url, init),
  navigator: { clipboard: { writeText: async () => {} } },
  location: { hash: "#new", origin: "http://127.0.0.1:8770" },
  Stage: {},
  StageUI: { closeRun() {}, openRun() {}, renderInspector() {} },
  document: {
    body: docBody,
    hidden: false,
    getElementById: (id) => byId.get(id) || null,
    createElement: (tag) => new FakeNode(tag),
    querySelectorAll: (sel) => docBody.querySelectorAll(sel),
    addEventListener: () => {},
  },
  window: {
    innerWidth: 1440,
    innerHeight: 900,
    addEventListener: () => {},
    scrollTo: () => {},
  },
});

const source = fs.readFileSync(process.env.EVOAB_APP_JS, "utf8");
vm.runInContext(source, ctx, { filename: "app.js" });

function deferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

function jsonResp(data, ok = true, status = 200) {
  return { ok, status, json: async () => data };
}

async function run() {
  let renderNewRunCalls = 0;
  ctx.renderSidebar = () => {};
  ctx.renderNewRun = () => { renderNewRunCalls += 1; };

  const S = vm.runInContext("S", ctx);
  const simConfig = (tasks) => ({
    robot_sims: [{
      id: "openarm_debug",
      title: "OpenArm Debug",
      robot: "openarm",
      cameras: ["scene"],
      tasks,
    }],
    robots: [
      { robot: "openarm", backend: "mujoco", integration: "openarm_mujoco", physical: false, default_url: "http://127.0.0.1:18790" },
      { robot: "r1_lite", backend: "hardware", integration: "r1_lite", physical: true, default_url: "http://127.0.0.1:18791" },
    ],
  });

  // 1) Major #3 (Priority): removed task falls back to new_task and updates default instruction;
  //    refreshing same selection preserves user edits.
  S.route = { page: "new", arg: "" };
  S.draft.mode = "robot";
  S.draft.robotSubMode = "sim";
  S.config = simConfig([
    { id: "lift_left_wrist", title: "Lift Left", instruction: "Lift the left wrist.", max_steps: 200 },
  ]);
  ctx.selectRobotSim(S.config.robot_sims[0], S.config.robot_sims[0].tasks[0], { overwriteInstruction: true });
  assert.strictEqual(S.draft.instructions.sim, "Lift the left wrist.");

  fetchHandler = async () => jsonResp(simConfig([
    { id: "new_task", title: "New Task", instruction: "Inspect the right wrist.", max_steps: 200 },
  ]));
  await ctx.refreshRobotSimsCatalog();
  assert.strictEqual(S.draft.robotSimTaskId, "new_task");
  assert.strictEqual(
    S.draft.instructions.sim,
    "Inspect the right wrist.",
    "Task removal fallback must update default instruction to new_task"
  );

  // Same selection refresh must preserve user edits.
  ctx.setDraftInstruction("User custom instruction", "sim");
  fetchHandler = async () => jsonResp(simConfig([
    { id: "new_task", title: "New Task", instruction: "Inspect the right wrist.", max_steps: 200 },
    { id: "extra_task", title: "Extra Task", instruction: "Extra.", max_steps: 200 },
  ]));
  await ctx.refreshRobotSimsCatalog();
  assert.strictEqual(S.draft.robotSimTaskId, "new_task");
  assert.strictEqual(S.draft.instructions.sim, "User custom instruction");

  // 2) Minor #4: refresh while viewing a run must NOT hijack screen via renderNewRun().
  renderNewRunCalls = 0;
  S.route = { page: "run", arg: "run_1" };
  await ctx.refreshRobotSimsCatalog();
  assert.strictEqual(renderNewRunCalls, 0, "refreshRobotSimsCatalog must not call renderNewRun() off #new");
  S.route = { page: "new", arg: "" };

  // 3) Minor #5: overlapping catalog refreshes must ignore out-of-order stale response.
  const d1 = deferred();
  const d2 = deferred();
  let callNum = 0;
  fetchHandler = () => (++callNum === 1 ? d1.promise : d2.promise);
  const p1 = ctx.refreshRobotSimsCatalog();
  const p2 = ctx.refreshRobotSimsCatalog();
  d2.resolve(jsonResp(simConfig([
    { id: "fresh_task", title: "Fresh", instruction: "Fresh instruction.", max_steps: 200 },
  ])));
  await p2;
  d1.resolve(jsonResp(simConfig([
    { id: "stale_task", title: "Stale", instruction: "Stale instruction.", max_steps: 200 },
  ])));
  await p1;
  assert.strictEqual(S.draft.robotSimTaskId, "fresh_task", "Stale refresh response overwrote newer catalog");
  assert.strictEqual(S.draft.instructions.sim, "Fresh instruction.");

  // 4) Minor #3: guide modal & empty state mention EVOAB_CONFIG_DIR override.
  S.config = { robot_sims: [], robots: simConfig([]).robots };
  S.draft.robotSubMode = "sim";
  const emptyPanel = ctx.buildRobotDebugPanel({ onSetInstruction: () => {} });
  assert.ok(emptyPanel.textContent.includes("EVOAB_CONFIG_DIR"), "Empty state must mention EVOAB_CONFIG_DIR");
  ctx.openRobotSimGuideModal();
  const modalText = byId.get("modalRoot").textContent;
  assert.ok(modalText.includes("EVOAB_CONFIG_DIR"), "Guide modal must mention EVOAB_CONFIG_DIR");

  // 5) Major #4: editing urlInput from default must NOT reset form.url back to default_url.
  S.config = simConfig([{ id: "t1", title: "T1", instruction: "Go.", max_steps: 100 }]);
  S.draft.robotSubMode = "external";
  S.draft.externalRobot = null;
  S.draft.externalForm = { robot: "openarm", backend: "mujoco", url: "http://127.0.0.1:18790", customUrl: false, error: null, probing: false };
  const extPanel = ctx.buildRobotDebugPanel({ onSetInstruction: () => {} });
  docBody.append(extPanel);
  const urlInput = extPanel.querySelector("input");
  const connectBtn = extPanel.querySelector(".rp-connect-btn");
  urlInput.value = "http://127.0.0.1:19999";
  urlInput.oninput();
  assert.strictEqual(S.draft.externalForm.url, "http://127.0.0.1:19999", "urlInput.oninput must preserve typed URL");
  assert.strictEqual(S.draft.externalForm.customUrl, true);

  // 6) Major #1: stale probe response must be rejected when URL or robot/backend changes while in flight.
  const probeStale = deferred();
  fetchHandler = () => probeStale.promise;
  const staleClick = connectBtn.onclick();
  assert.strictEqual(S.draft.externalForm.probing, true);
  urlInput.value = "http://127.0.0.1:18792";
  urlInput.oninput();
  probeStale.resolve(jsonResp({
    lifecycle: "active", episode_id: "ep_old", episode_instance_id: "inst_old", instruction: "Old ep", cameras: ["scene"],
  }));
  await staleClick;
  assert.strictEqual(S.draft.externalRobot, null, "Stale probe response after URL edit must not connect");
  assert.strictEqual(S.draft.externalForm.probing, false);
  assert.strictEqual(connectBtn.disabled, false);

  const probeRobotChange = deferred();
  fetchHandler = () => probeRobotChange.promise;
  const robotChangeClick = connectBtn.onclick();
  assert.strictEqual(S.draft.externalForm.probing, true);
  S.draft.externalForm.robot = "r1_lite";
  S.draft.externalForm.backend = "hardware";
  probeRobotChange.resolve(jsonResp({
    lifecycle: "active", episode_id: "ep_old_bot", episode_instance_id: "inst_old_bot", instruction: "Old bot", cameras: ["scene"],
  }));
  await robotChangeClick;
  assert.strictEqual(S.draft.externalRobot, null, "Stale probe response after robot/backend switch must not connect");
  assert.strictEqual(S.draft.externalForm.probing, false);

  // 7) Major #5: detaching or remounting form while probing must clear form.probing instead of leaving button stuck.
  const probeDetach = deferred();
  fetchHandler = () => probeDetach.promise;
  const detachClick = connectBtn.onclick();
  assert.strictEqual(S.draft.externalForm.probing, true);
  docBody.removeChild(extPanel);
  probeDetach.resolve(jsonResp({
    lifecycle: "active", episode_id: "ep_det", episode_instance_id: "inst_det", instruction: "Detached", cameras: ["scene"],
  }));
  await detachClick;
  assert.strictEqual(S.draft.externalForm.probing, false, "Detached probe must clear form.probing");
  assert.strictEqual(S.draft.externalRobot, null);

  const panelA = ctx.buildRobotDebugPanel({ onSetInstruction: () => {} });
  docBody.append(panelA);
  const probeRemount = deferred();
  fetchHandler = () => probeRemount.promise;
  const remountClick = panelA.querySelector(".rp-connect-btn").onclick();
  assert.strictEqual(S.draft.externalForm.probing, true);
  docBody.removeChild(panelA);
  const panelB = ctx.buildRobotDebugPanel({ onSetInstruction: () => {} });
  docBody.append(panelB);
  assert.strictEqual(S.draft.externalForm.probing, false, "Remounted form must not inherit stuck probing state");
  assert.strictEqual(panelB.querySelector(".rp-connect-btn").disabled, false);
  probeRemount.resolve(jsonResp({
    lifecycle: "active", episode_id: "ep_remount", episode_instance_id: "inst_remount", instruction: "Stale", cameras: ["scene"],
  }));
  await remountClick;
  assert.strictEqual(S.draft.externalRobot, null);
  docBody.removeChild(panelB);

  // 8) Major #2: connecting a new external episode replaces old episode's auto-filled instruction,
  //    while preserving user-edited instruction.
  S.draft.instructions.external = "";
  const mountAndConnect = async (episodeInfo) => {
    S.draft.externalRobot = null;
    const p = ctx.buildRobotDebugPanel({ onSetInstruction: (t) => ctx.setDraftInstruction(t, "external") });
    docBody.append(p);
    const btn = p.querySelector(".rp-connect-btn");
    fetchHandler = async () => jsonResp(episodeInfo);
    await btn.onclick();
    docBody.removeChild(p);
  };
  await mountAndConnect({
    lifecycle: "active", episode_id: "ep1", episode_instance_id: "inst1", instruction: "Lift cup A", cameras: ["scene"],
  });
  assert.strictEqual(S.draft.instructions.external, "Lift cup A");
  await mountAndConnect({
    lifecycle: "active", episode_id: "ep2", episode_instance_id: "inst2", instruction: "Place cube B", cameras: ["scene"],
  });
  assert.strictEqual(
    S.draft.instructions.external,
    "Place cube B",
    "Connecting a new episode must replace untouched auto-filled instruction from prior episode"
  );
  ctx.setDraftInstruction("Operator edited prompt", "external");
  await mountAndConnect({
    lifecycle: "active", episode_id: "ep3", episode_instance_id: "inst3", instruction: "Open drawer C", cameras: ["scene"],
  });
  assert.strictEqual(
    S.draft.instructions.external,
    "Operator edited prompt",
    "Connecting a new episode must preserve operator-edited instruction"
  );

  // 9) Review 6220169191 Minor: open task picker popover from stale catalog must close on refresh
  //    and never apply a deleted task's instruction onto a fallback task.
  S.route = { page: "new", arg: "" };
  S.draft.mode = "robot";
  S.draft.robotSubMode = "sim";
  S.config = simConfig([
    { id: "task_a", title: "Task A", instruction: "Task A instruction", max_steps: 200 },
    { id: "task_b", title: "Task B", instruction: "Task B instruction", max_steps: 200 },
  ]);
  ctx.selectRobotSim(S.config.robot_sims[0], S.config.robot_sims[0].tasks[0], { overwriteInstruction: true });
  const simPanel = ctx.buildRobotDebugPanel({ onSetInstruction: (t) => ctx.setDraftInstruction(t, "sim") });
  docBody.append(simPanel);
  const selectBtns = simPanel.querySelectorAll(".rp-select-btn");
  const taskSelectBtn = selectBtns[1];
  taskSelectBtn.onclick({ currentTarget: taskSelectBtn });
  const popRoot = byId.get("popoverRoot");
  assert.strictEqual(popRoot.hidden, false, "Task picker popover should open");
  const staleTaskBBtn = popRoot.querySelectorAll(".pop-item").find((n) => n.textContent.includes("Task B"));
  assert.ok(staleTaskBBtn, "Task B option should exist before refresh");

  fetchHandler = async () => jsonResp(simConfig([
    { id: "task_a", title: "Task A", instruction: "Task A instruction", max_steps: 200 },
  ]));
  await ctx.refreshRobotSimsCatalog();
  assert.strictEqual(popRoot.hidden, true, "Catalog refresh must close open robot/task picker popover");
  // Even if a stale click fires after refresh, deleted task B must not overwrite draft instruction.
  staleTaskBBtn.onclick();
  assert.strictEqual(S.draft.robotSimTaskId, "task_a");
  assert.strictEqual(
    S.draft.instructions.sim,
    "Task A instruction",
    "Stale task picker option must not write deleted task instruction into draft"
  );
  docBody.removeChild(simPanel);

  console.log("FRONTEND_REGRESSIONS_OK");
}

run().then(() => process.exit(0)).catch((err) => {
  console.error(err && err.stack ? err.stack : err);
  process.exit(1);
});
"""
        res = subprocess.run(
            [node, "-e", harness],
            env={**os.environ, "EVOAB_APP_JS": str(app_js)},
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("FRONTEND_REGRESSIONS_OK", res.stdout)

    def test_studio_operator_auth_csrf_and_recipe_path_containment(self):
        from fastapi.testclient import TestClient
        from evoab.apps.studio.server import create_app
        from evoab.apps.workbench import benchmarks as bench_mod
        from evoab.apps.workbench.launcher import LaunchRequest, resolve_run_recipe
        from evoab.recipe.compiler import _resolve

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = create_app(root)

            class _LoopbackApp:
                def __init__(self, inner):
                    self._inner = inner

                async def __call__(self, scope, receive, send):
                    if scope.get("type") == "http":
                        scope = {**scope, "client": ("127.0.0.1", 50000)}
                    await self._inner(scope, receive, send)

            # 1) Non-loopback client (Starlette TestClient peer='testclient') must be rejected (403)
            #    across all mutating routes, sensitive host-info routes, and /model-ui/* routes.
            with TestClient(app, base_url="http://127.0.0.1:8770") as unauth:
                checks = [
                    ("PUT", "/api/settings", {"image_import_dir": str(root / "imports")}),
                    ("GET", "/api/benchmarks/image-imports", None),
                    ("POST", "/api/benchmarks/libero/default/setup", None),
                    ("DELETE", "/api/benchmarks/libero/default/setup", None),
                    ("POST", "/api/models/probe", {"agent": "native", "preset": "p", "reasoning_effort": "low"}),
                    ("POST", "/api/models/presets", {"name": "p"}),
                    ("PUT", "/api/models/presets/p", {"name": "p"}),
                    ("DELETE", "/api/models/presets/p", None),
                    ("POST", "/api/models/providers", {"name": "p"}),
                    ("PUT", "/api/models/providers/p", {"name": "p"}),
                    ("DELETE", "/api/models/providers/p", None),
                    ("GET", "/api/models/providers/p/models", None),
                    ("POST", "/api/runs", {"integration": "libero", "profile": "default", "task": "t", "model": "m"}),
                    ("POST", "/api/runs/run-1/stop", None),
                    ("GET", "/api/runs/run-1/log", None),
                    ("POST", "/api/targets/libero/team-preview", {"cards": []}),
                    ("GET", "/api/trace/run-1/graph", None),
                    ("GET", "/model-ui/settings", None),
                    ("GET", "/model-ui/settings/nanobot-features", None),
                    ("GET", "/model-ui/settings/provider-models", None),
                    ("POST", "/model-ui/actions/settings.provider.create", {}),
                ]
                for method, path, body in checks:
                    resp = unauth.request(method, path, json=body)
                    self.assertEqual(resp.status_code, 403, f"{method} {path} returned {resp.status_code}")

            # 2) Loopback client with cross-origin Origin or Sec-Fetch-Site must be rejected (403).
            with TestClient(_LoopbackApp(app), base_url="http://127.0.0.1:8770") as local:
                self.assertEqual(
                    local.post(
                        "/api/runs",
                        json={"integration": "libero", "profile": "default", "task": "t", "model": "m"},
                        headers={"Origin": "https://evil.example"},
                    ).status_code,
                    403,
                )
                self.assertEqual(
                    local.post(
                        "/api/benchmarks/libero/default/setup",
                        headers={"Sec-Fetch-Site": "cross-site"},
                    ).status_code,
                    403,
                )
                self.assertEqual(
                    local.put(
                        "/api/settings",
                        json={"image_import_dir": str(root / "imports")},
                        headers={"Origin": "null"},
                    ).status_code,
                    403,
                )
                # Same-origin loopback succeeds past auth (returns 409 WorkbenchError on unknown profile, not 403).
                bad_prof = local.post(
                    "/api/benchmarks/libero/not-a-profile/setup",
                    headers={"Origin": "http://127.0.0.1:8770", "Sec-Fetch-Site": "same-origin"},
                )
                self.assertEqual(bad_prof.status_code, 409, bad_prof.text)
                self.assertIn("unknown profile", bad_prof.text)
                self.assertFalse((root / ".studio" / "setup" / "libero-not-a-profile.json").exists())

            # 3) Recipe launch overrides must not inject user_tools or prompt.files.
            tool_file = root / "evil_tool.py"
            tool_file.write_text("raise RuntimeError('should never execute')\n", encoding="utf-8")
            secret_file = root / "secret.txt"
            secret_file.write_text("TOP_SECRET\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "user_tools"):
                resolve_run_recipe(
                    LaunchRequest(
                        integration="libero",
                        profile="default",
                        task="t",
                        model="m",
                        params={
                            "roles.main.capabilities": [
                                {"id": "user_tools", "options": {"file": str(tool_file)}}
                            ]
                        },
                    ),
                    {"id": "agent"},
                )
            with self.assertRaisesRegex(ValueError, "user_tools"):
                resolve_run_recipe(
                    LaunchRequest(
                        integration="libero",
                        profile="default",
                        task="t",
                        model="m",
                        params={
                            "roles.main.capabilities": [
                                {"id": "user_tools", "options": {"file": [str(tool_file)]}}
                            ]
                        },
                    ),
                    {"id": "agent"},
                )
            with self.assertRaisesRegex(ValueError, "prompt.files"):
                resolve_run_recipe(
                    LaunchRequest(
                        integration="libero",
                        profile="default",
                        task="t",
                        model="m",
                        params={"roles.main.prompt.files": [str(secret_file)]},
                    ),
                    {"id": "agent"},
                )

            # 4) compiler._resolve must reject absolute prompt files outside method directory.
            method_dir = root / "method"
            method_dir.mkdir()
            inside = method_dir / "note.md"
            inside.write_text("ok\n", encoding="utf-8")
            self.assertEqual(_resolve("note.md", method_dir), inside.resolve())
            self.assertEqual(_resolve(str(inside), method_dir), inside.resolve())
            with self.assertRaisesRegex(ValueError, "must stay inside its method directory"):
                _resolve(str(secret_file), method_dir)
            with self.assertRaisesRegex(ValueError, "needs a method directory"):
                _resolve(str(secret_file), None)

            # 5) start_setup rejects unknown profiles for benchmarks with empty info.profiles.
            with self.assertRaisesRegex(ValueError, "unknown profile"):
                bench_mod.start_setup(root, "libero", "bogus")

            # 6) viewFrames() handles redacted /replay frames (where path is stripped and url remains).
            import shutil
            import subprocess
            node = shutil.which("node")
            if node:
                frames_js = Path(__file__).resolve().parents[2] / "evoab" / "apps" / "web" / "static" / "frames.js"
                frames_mjs = root / "frames.mjs"
                shutil.copyfile(frames_js, frames_mjs)
                script = (
                    f"import {{ viewFrames }} from {json.dumps(frames_mjs.as_uri())};"
                    "const state = { frames: ["
                    "  { id: 'f1', snapshot_id: 's1', camera: 'front', url: '/replay/api/runs/r1/frames/img1.png', timestamp: 2 },"
                    "  { id: 'f2', snapshot_id: 's1', camera: 'front', url: '/replay/api/runs/r1/frames/img1.png', batch_id: 'b1', timestamp: 2 },"
                    "  { id: 'f3', snapshot_id: 's2', camera: 'wrist', timestamp: 1 }"
                    "] };"
                    "const out = viewFrames(state);"
                    "if (out.length !== 2 || out[0].id !== 'f3' || out[1].batch_id !== 'b1') {"
                    "  throw new Error('unexpected viewFrames output: ' + JSON.stringify(out));"
                    "}"
                )
                proc = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_runs_launch_set_parsing_custom_uninstall_and_pose_only_capabilities(self):
        from evoab.apps.workbench import benchmarks as wb_benchmarks
        from evoab.apps.workbench.cli import _runs_launch
        from evoab.apps.workbench.launcher import LaunchRequest, _override_flags
        from evoab.envs.protocol.contracts import ArmControlCapabilities, ArmDescription, EnvironmentDescription
        from evoab.tools.gripper.chunks import REPRESENTATIONS

        # 1) evoab runs launch --set parses YAML scalars/lists without double-encoding strings.
        captured = {}
        fake_bench = SimpleNamespace(
            settings=lambda: {"default_model": "m1", "default_effort": "low", "default_method": "agent", "default_agent": "native"},
            launch=lambda payload: (captured.update(payload) or {"short_id": "abcd1234", "launch_id": "l1"}),
        )
        cli_args = SimpleNamespace(
            benchmark="libero", task="libero_spatial/t1", model=None, effort=None,
            method=None, agent=None, instruction=None, verifier_model=None, json=True,
            set=[
                "roles.main.capabilities.gripper.options.chunk_horizon=[4,12]",
                "inputs.depth=false",
                "roles.main.capabilities.gripper.options.chunk_representation=delta_eef",
            ],
        )
        with patch("builtins.print"):
            _runs_launch(fake_bench, cli_args)
        self.assertEqual(captured["params"]["roles.main.capabilities.gripper.options.chunk_horizon"], [4, 12])
        self.assertIs(captured["params"]["inputs.depth"], False)
        self.assertEqual(captured["params"]["roles.main.capabilities.gripper.options.chunk_representation"], "delta_eef")
        flags = _override_flags(LaunchRequest("libero", "default", "t1", "m1", params=captured["params"]))
        self.assertIn("--set=roles.main.capabilities.gripper.options.chunk_horizon=[4, 12]", flags)
        self.assertIn("--set=inputs.depth=false", flags)

        # 2) benchmarks.uninstall supports custom benchmarks (passing image_owner='custom-<profile>').
        with TemporaryDirectory() as td:
            root = Path(td)
            cache = root / "cache"
            rt_root = cache / "custom-my_bench" / "v1"
            rt_root.mkdir(parents=True)
            fake_rt = wb_benchmarks.PreparedRuntime(
                integration="custom", profile="my_bench", root=rt_root, prepared_at=1.0,
                package_version="0.1", tasks={"t1": {}}, validation={}, python="docker://img#py",
                recipe_digest="dig", native_root=None,
            )
            with patch.dict(os.environ, {"EVOAB_CONFIG_DIR": str(root / "cfg")}), \
                 patch.object(wb_benchmarks, "cache_root", return_value=cache), \
                 patch.object(wb_benchmarks, "preferred_runtimes", return_value={("custom", "my_bench"): fake_rt}), \
                 patch("evoab.apps.workbench.runs.load_launches", return_value=[]), \
                 patch("evoab.envs.docker.container.uninstall_runtime",
                       return_value={"image": "evoab/custom-my-bench:env-1", "image_action": "removed", "records": ["runtime.json"]}) as mock_uninst:
                out = wb_benchmarks.uninstall(root / "runs", "custom", "my_bench")
            mock_uninst.assert_called_once()
            self.assertEqual(mock_uninst.call_args.args[:2], (rt_root, "custom-my_bench"))
            self.assertEqual(out["image_action"], "removed")

        # 3) Pose-only ArmControlCapabilities cleanly rejects joint_abs at representation bind time.
        pose_only_desc = EnvironmentDescription(
            arms=[ArmDescription(name="arm", control_frame="world", grasp_site_description="tip",
                                 rotation_radius_m=0.15, joint_names=["j1", "j2"],
                                 control=ArmControlCapabilities(commands=["pose"]))],
            cameras=[], control_frequency_hz=20.0, max_episode_steps=100,
        )
        with self.assertRaisesRegex(ValueError, "joint"):
            REPRESENTATIONS["joint_abs"].bind(pose_only_desc)


if __name__ == "__main__":
    unittest.main()
