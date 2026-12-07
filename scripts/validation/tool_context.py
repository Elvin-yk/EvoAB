"""Verify bounded tool-turn context and maintained robot_state/located_objects slots."""
from __future__ import annotations

import asyncio
import io
import json
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import numpy as np
from nanobot.config.schema import Config
from nanobot.providers.base import LLMProvider
from nanobot.providers.openai_compat_provider import OpenAICompatProvider
from openai import AsyncOpenAI
from PIL import Image

from tool_composition import Environment, config
from evoab import AgentConfig, Session
from evoab.agent.context.tool_turn import latest_located_objects, latest_robot_state, latest_tool_turn
from evoab.apps.workbench.trace import build_trace
from evoab.envs.protocol.client import EnvironmentClient
from evoab.envs.protocol.contracts import CameraDescription, EnvironmentDescription, EnvironmentState
from evoab.records.artifacts.mirror import RemoteArtifactMirror
from evoab.records.artifacts.store import ArtifactStore
from evoab.tools.scene.perception import locate as run_locate
from evoab.tools.scene.provider import tool_specs

FINISH = ("finish", {"status": "success", "summary": "The cup is on the tray."})
MOVE = ("move", {"steps": 1})


class EpisodeWire:
    """Minimal protocol v4 fixture supporting captures, depth snapshots, steps, and finish."""

    def __init__(self, *, depth: bool = False):
        fixture = Environment("libero")
        self.info, self.initial = fixture.info, fixture.initial
        self.initial["state"] = EnvironmentState.model_validate(self.initial["state"]).model_dump(mode="json")
        self.info.environment.cameras[0].has_calibration = depth
        self.info.environment.cameras[0].has_depth = depth
        self.artifacts = ArtifactStore(root=None)
        png = io.BytesIO()
        Image.new("RGB", (8, 8)).save(png, format="PNG")
        rgb = self.artifacts.put_bytes(png.getvalue(), "image/png")
        cam_entry = {"rgb": rgb, "image_size": [8, 8]}
        if depth:
            depth_buf = io.BytesIO()
            np.save(depth_buf, np.full((8, 8), 0.5, dtype=np.float32))
            cam_entry.update(
                depth_m=self.artifacts.put_bytes(depth_buf.getvalue(), "application/x-npy"),
                intrinsic_K=[[100.0, 0.0, 4.0], [0.0, 100.0, 4.0], [0.0, 0.0, 1.0]],
                T_world_from_optical=np.eye(4).tolist(),
                calibration={"status": "valid"},
            )
        self.initial.update(captured_at=0.0, cameras={"front": cam_entry})
        self.initial["manifest"] = self.artifacts.put_json(self.initial)
        self.snapshots = {"0": self.initial}
        self.steps = []
        self.finishes = []

    def request(self, method, path, body=None, **kwargs):
        if path == "info":
            result = self.info.model_dump(mode="json")
        elif path.startswith("records?"):
            result = self.initial
        elif path.startswith("snapshots/"):
            sid = path.removeprefix("snapshots/")
            result = self.snapshots[sid]
        elif path == "captures":
            state = self.steps[-1]["state_after"] if self.steps else self.initial["state"]
            sid = str(state["state_version"])
            result = dict(self.initial, state=state, state_version=state["state_version"],
                          snapshot_id=sid, captured_at=time.time())
            result["manifest"] = self.artifacts.put_json(result)
            self.snapshots[sid] = result
        elif path.startswith("artifacts/"):
            return self.artifacts.read_bytes(path.removeprefix("artifacts/"))
        elif path == "steps":
            identity = json.loads(body)["identity"]
            before = len(self.steps)
            state = self.initial["state"]
            reply = {
                "identity": identity,
                "feedback": {"accepted": True},
                "state_before": dict(state, native_steps=before, state_version=before),
                "state_after": dict(state, native_steps=before + 1, state_version=before + 1, ended=False),
            }
            self.steps.append(reply)
            self.info.next_sequence += 1
            result = reply
        elif path == "finish":
            payload = json.loads(body)["payload"]
            self.finishes.append(payload)
            result = {"outcome": {"task_success": False, "stop_reason": "fixture_verdict"}}
        else:
            raise AssertionError(f"Unexpected {method} {path}")
        return json.dumps(result).encode()


def tool_response(*calls):
    items = [{"type": "function_call", "id": f"fc_{key}", "call_id": key,
              "name": name, "arguments": json.dumps(args), "status": "completed"}
             for key, (name, args) in calls]
    events = [{"type": "response.output_item.done", "output_index": i, "item": item}
              for i, item in enumerate(items)]
    events.append({"type": "response.completed", "response": {
        "id": f"resp_{calls[0][0]}", "status": "completed", "output": items,
        "usage": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}}})
    return httpx.Response(200, headers={"content-type": "text/event-stream"},
                          content="".join(f"data: {json.dumps(event)}\n\n" for event in events))


def _maintained_slots(body):
    found = []
    for item in body["input"]:
        content = item.get("content")
        blocks = [content] if isinstance(content, str) else [
            b.get("text") for b in content if isinstance(b, dict)
        ] if isinstance(content, list) else []
        for text in blocks:
            if isinstance(text, str) and (text.startswith('{"robot_state":') or text.startswith('{"located_objects":')):
                found.append(json.loads(text))
    return found


class ToolContextTests(unittest.TestCase):
    def test_preserves_initial_reference_and_pending_recovery(self):
        task = {"role": "user", "content": [{"type": "text", "text": "Return to this pose"},
                                            {"type": "image_url", "image_url": {"url": "reference"}}]}
        initial = [task]
        correction = {"role": "user", "content": "Correct the tool arguments"}
        self.assertEqual(latest_tool_turn(initial, [task, correction]), [task, correction])
        action = {"role": "assistant", "tool_calls": [{"id": "latest"}], "content": "Check the pose"}
        receipt = {"role": "tool", "tool_call_id": "latest", "content": "pose"}
        old = {"role": "assistant", "tool_calls": [{"id": "previous"}]}
        before = [task, old, {"role": "tool", "tool_call_id": "previous"}, action, receipt, correction]
        self.assertEqual(latest_tool_turn(initial, before), [task, action, receipt, correction])
        self.assertEqual(len(before), 6)

    def test_robot_state_embodiments_monotonic_update_and_persistence(self):
        task = {"role": "user", "content": "Pick up the mint green scissors by 10 cm."}
        initial = [task]
        self.assertIsNone(latest_robot_state(initial))
        self.assertEqual(latest_tool_turn(initial, initial), initial)

        move_receipt = {
            "role": "tool", "tool_call_id": "c1", "name": "move",
            "content": json.dumps({
                "call_ok": True,
                "state": {
                    "arms": {
                        "left": {
                            "control_pose": {"position": [-0.3, -0.2, 0.92], "quaternion": [0.707, 0.0, 0.0, 0.707]},
                            "joints": [0.0] * 6, "gripper": 1.0, "gripper_command": 1.0,
                            "metadata": {"gripper_opening_m": 0.08881, "T_world_from_root": [[1, 0, 0, 0]]},
                        },
                        "right": {
                            "control_pose": {"position": [0.39, -0.02, 0.81], "quaternion": [0.64, -0.36, 0.44, 0.52]},
                            "joints": [-0.2, 1.9, 1.4, -0.6, 0.0, 0.0], "gripper": 0.52, "gripper_command": 0.59,
                            "metadata": {"gripper_opening_m": 0.04624},
                        },
                    },
                    "native_steps": 12, "state_version": 12, "ended": False,
                },
            }) + "\n2 image(s) from this call are attached in the next user message.",
        }
        old_view_receipt = {
            "role": "tool", "tool_call_id": "c2", "name": "view_env_state",
            "content": json.dumps({
                "call_ok": True,
                "state": {
                    "arms": {
                        "left": {"control_pose": {"position": [-0.3, -0.2, 0.92], "quaternion": [0.707, 0, 0, 0.707]},
                                 "joints": [0.0] * 6, "gripper": 1.0, "gripper_command": 1.0, "metadata": {}},
                        "right": {"control_pose": {"position": [0.3, -0.2, 0.92], "quaternion": [0.707, 0, 0, 0.707]},
                                  "joints": [0.0] * 6, "gripper": 1.0, "gripper_command": 1.0, "metadata": {}},
                    },
                    "native_steps": 0, "state_version": 0, "ended": False,
                },
            }),
        }
        locate_call = {"role": "assistant", "tool_calls": [{"id": "c3"}]}
        locate_receipt = {
            "role": "tool", "tool_call_id": "c3", "name": "locate",
            "content": json.dumps({"call_ok": True, "method": "pixels", "geometry": {"valid_count": 4}}),
        }
        failed_view = {
            "role": "tool", "tool_call_id": "c4", "name": "view_env_state",
            "content": json.dumps({"call_ok": False, "error": "Requested cameras must be distinct"}),
        }
        frames = {"left": "x5_grasp_site", "right": "x5_grasp_site"}
        transcript = [
            task,
            {"role": "assistant", "tool_calls": [{"id": "c1"}]}, move_receipt,
            {"role": "assistant", "tool_calls": [{"id": "c2"}]}, old_view_receipt,
            locate_call, locate_receipt, failed_view,
        ]
        window = latest_tool_turn(initial, transcript, arm_control_frames=frames)
        self.assertEqual(len(window), 5)
        slot = json.loads(window[1]["content"])["robot_state"]
        self.assertEqual((slot["frame"], slot["step"], slot["state_version"], slot["source"]),
                         ("world", 12, 12, "move"))
        self.assertNotIn("base", slot)
        self.assertNotIn("torso", slot)
        self.assertEqual(slot["arms"]["right"]["control_frame"], "x5_grasp_site")
        self.assertEqual(slot["arms"]["right"]["gripper"]["opening_m"], 0.04624)
        self.assertNotIn("T_world_from_root", slot["arms"]["left"])

        # Mobile humanoid embodiment with base, torso, and live get_robot_status.
        humanoid = [{
            "role": "tool", "tool_call_id": "h1", "name": "get_robot_status",
            "content": json.dumps({
                "call_ok": True, "measured_at": 123.45,
                "arms": {"left": {
                    "control_frame": "left_grasp_site",
                    "control_pose": {"position": [-0.2, 0.3, 1.0], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                    "joint_angles_rad": {"j1": 0.1, "j2": -0.2}, "gripper_opening": 0.9,
                }},
                "base": {"x_m": 0.5, "y_m": -0.1, "yaw_rad": 0.25},
                "torso": {"lift_m": 0.15, "pitch_rad": 0.05, "yaw_rad": 0.0},
            }),
        }]
        humanoid_state = latest_robot_state(humanoid)
        self.assertEqual(humanoid_state["arms"]["left"]["joints_rad"], [0.1, -0.2])
        self.assertEqual(humanoid_state["base"], {"x_m": 0.5, "y_m": -0.1, "yaw_rad": 0.25})
        self.assertEqual(humanoid_state["torso"], {"lift_m": 0.15, "pitch_rad": 0.05, "yaw_rad": 0.0})

    def test_located_objects_add_update_anti_rollback_and_schema(self):
        pixels_only = next(s for s in tool_specs(["head"], segmentation_enabled=False) if s.name == "locate")
        self.assertIn("target", pixels_only.input_schema["properties"])
        self.assertIn("target", pixels_only.input_schema["required"])
        with_seg = next(s for s in tool_specs(["head"], segmentation_enabled=True) if s.name == "locate")
        self.assertIn("target", with_seg.input_schema["properties"])
        self.assertNotIn("target", with_seg.input_schema["required"])

        task = {"role": "user", "content": "Pick up the mint green scissors by 10 cm."}
        self.assertEqual(latest_located_objects([task]), {})

        first_scissors = {
            "role": "tool", "tool_call_id": "l1", "name": "locate",
            "content": json.dumps({
                "call_ok": True, "method": "pixels", "camera": "right_wrist",
                "target": "Mint Green Scissors", "snapshot_id": "snap-0", "state_version": 0,
                "geometry": {
                    "valid_count": 1, "points_xyz": [[0.39, -0.05, 0.777]], "median_xyz": [0.39, -0.05, 0.777],
                },
            }),
        }
        updated_scissors = {
            "role": "tool", "tool_call_id": "l2", "name": "locate",
            "content": json.dumps({
                "call_ok": True, "method": "pixels", "camera": "right_wrist",
                "target": "  mint   green scissors ", "snapshot_id": "snap-12", "state_version": 12,
                "geometry": {
                    "valid_count": 1, "points_xyz": [[0.394, -0.021, 0.875]], "median_xyz": [0.394, -0.021, 0.875],
                },
            }),
        }
        stale_scissors = {
            "role": "tool", "tool_call_id": "l3", "name": "locate",
            "content": json.dumps({
                "call_ok": True, "method": "pixels", "camera": "head",
                "target": "mint green scissors", "snapshot_id": "snap-0", "state_version": 0,
                "geometry": {"valid_count": 1, "points_xyz": [[0.0, 0.0, 0.0]], "median_xyz": [0.0, 0.0, 0.0]},
            }),
        }
        baseball = {
            "role": "tool", "tool_call_id": "l4", "name": "locate",
            "content": json.dumps({
                "call_ok": True, "method": "triangulate",
                "target": "baseball", "snapshot_id": "snap-0", "state_version": 0,
                "observations": [{"camera": "head", "pixel": [10, 20]}, {"camera": "right_wrist", "pixel": [30, 40]}],
                "geometry": {"valid": True, "point_xyz": [0.15, 0.02, 0.80]},
            }),
        }
        objs = latest_located_objects([first_scissors, updated_scissors, stale_scissors, baseball])
        self.assertEqual(set(objs), {"mint green scissors", "baseball"})
        self.assertEqual(objs["mint green scissors"]["state_version"], 12)
        self.assertEqual(objs["mint green scissors"]["position_m"], [0.394, -0.021, 0.875])
        self.assertEqual(objs["baseball"]["position_m"], [0.15, 0.02, 0.80])

    def test_locate_tool_echoes_target_into_located_objects(self):
        store = ArtifactStore(root=None)
        self.addCleanup(store.close)
        png = io.BytesIO()
        Image.new("RGB", (4, 4), color=(10, 200, 120)).save(png, format="PNG")
        rgb_ref = store.put_bytes(png.getvalue(), "image/png")
        depth_buf = io.BytesIO()
        np.save(depth_buf, np.full((4, 4), 0.5, dtype=np.float32))
        depth_ref = store.put_bytes(depth_buf.getvalue(), "application/x-npy")
        manifest = {
            "snapshot_id": "snap-e2e", "state_version": 7,
            "cameras": {"head": {
                "rgb": rgb_ref, "depth_m": depth_ref,
                "intrinsic_K": [[100.0, 0.0, 2.0], [0.0, 100.0, 2.0], [0.0, 0.0, 1.0]],
                "T_world_from_optical": np.eye(4).tolist(), "calibration": {"status": "valid"},
            }},
        }
        env_client = SimpleNamespace(snapshot=lambda sid: manifest, artifact_bytes=lambda aid: store.read_bytes(aid))
        desc = SimpleNamespace(environment=EnvironmentDescription(
            arms=[{"name": "arm", "control_frame": "grasp_site", "grasp_site_description": "tip", "rotation_radius_m": 0.0}],
            cameras=[CameraDescription(name="head", has_depth=True, has_calibration=True)],
            control_frequency_hz=20, max_episode_steps=10,
        ))
        episode = SimpleNamespace(
            description=desc, env=env_client, artifacts=store,
            artifact_mirror=RemoteArtifactMirror(env_client, store),
        )
        out = run_locate(
            episode, perception=None, method="pixels", snapshot_id="snap-e2e",
            camera="head", target="mint green scissors", points=[[2, 2]],
        )
        self.assertEqual(out.extra["target"], "mint green scissors")
        tool_msg = {"role": "tool", "tool_call_id": "e2e", "name": "locate", "content": out.model_json()}
        objs = latest_located_objects([tool_msg])
        self.assertEqual(objs["mint green scissors"]["state_version"], 7)
        self.assertEqual(objs["mint green scissors"]["position_m"], [0.0, 0.0, 0.5])

    def test_wire_retry_multi_tool_images_and_compacted_persistence(self):
        cfg = Config.model_validate({
            "providers": {"wire": {"api_key": "fixture", "api_base": "http://fixture.invalid/v1",
                                   "api": {"supported_apis": ["responses"], "preferred_api": "responses"}}},
            "model_presets": {"fixture": {"model": "fixture", "provider": "wire", "max_tokens": 512}}})
        replies = iter((
            tool_response(("cap0", ("capture_scene", {}))),
            tool_response(("loc_a", ("locate", {"method": "pixels", "snapshot_id": "0", "camera": "front",
                                                "target": "object a", "points": [[2, 2]]}))),
            tool_response(("mv1", MOVE)),
            httpx.ReadTimeout("fixture timeout"),
            tool_response(("mv2", MOVE)),
            tool_response(("bad1", ("move", {"steps": "invalid"}))),
            tool_response(("bad2", ("move", {"steps": "invalid"}))),
            tool_response(("end", FINISH)),
        ))
        sent = []

        async def respond(request):
            self.assertEqual(request.url.path, "/v1/responses")
            sent.append(json.loads(request.content))
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            wire = EpisodeWire(depth=True)
            stack.callback(wire.artifacts.close)
            sdk = AsyncOpenAI(api_key="fixture", base_url="http://fixture.invalid/v1", max_retries=0,
                              http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))
            stack.callback(lambda: asyncio.run(sdk.close()))
            stack.enter_context(patch.object(EnvironmentClient, "_request", side_effect=wire.request))
            stack.enter_context(patch("evoab.agent.models.catalog.presets", return_value=[{"name": "fixture"}]))
            stack.enter_context(patch("evoab.agent.models.catalog.load_config", return_value=cfg))
            stack.enter_context(patch("nanobot.llm_usage.service.record_llm_call"))
            stack.enter_context(patch.object(OpenAICompatProvider, "_ensure_client", return_value=sdk))
            stack.enter_context(patch.object(LLMProvider, "_CHAT_RETRY_DELAYS", (0,)))
            session = Session(config(agent=AgentConfig(model="fixture"), output_dir=root, telemetry="off"))
            stack.callback(session.close)
            run = session.start().run_agent()

            self.assertEqual((len(wire.steps), len(wire.finishes)), (2, 1))
            self.assertEqual(len(sent), 8)
            # Timeout retry must send byte-for-byte identical request.
            self.assertEqual(sent[3], sent[4])
            # Turn 1 has no maintained slot yet.
            self.assertEqual(_maintained_slots(sent[0]), [])
            # Turn 2 after capture_scene has robot_state only.
            self.assertEqual(len(_maintained_slots(sent[1])), 1)
            self.assertIn("robot_state", _maintained_slots(sent[1])[0])
            self.assertNotIn("located_objects", _maintained_slots(sent[1])[0])
            # Every request from Turn 3 onward carries exactly ONE maintained block with both slots.
            for idx in range(2, 8):
                slots = _maintained_slots(sent[idx])
                self.assertEqual(len(slots), 1)
                self.assertIn("robot_state", slots[0])
                self.assertIn("object a", slots[0].get("located_objects", {}))
            final_slot = _maintained_slots(sent[7])[0]
            self.assertEqual(final_slot["robot_state"]["state_version"], 2)
            self.assertEqual(final_slot["located_objects"]["object a"]["position_m"], [-0.01, -0.01, 0.5])

            def images(body):
                return [block for item in body["input"] if isinstance(item.get("content"), list)
                        for block in item["content"] if block.get("type") == "input_image"]

            # Bounded images: failed move turns drop previous images completely.
            self.assertEqual(images(sent[6]), images(sent[0]))
            self.assertEqual(images(sent[7]), images(sent[0]))
            trace = build_trace(run.session_dir)
            self.assertEqual(len(trace["rounds"]), 7)


if __name__ == "__main__":
    unittest.main()
