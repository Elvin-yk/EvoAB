"""Verify bounded tool-turn context and maintained robot_state/located_objects/working_memory slots."""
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
from evoab.agent.context.tool_turn import (
    format_robot_state_snapshot,
    latest_located_objects,
    latest_robot_state,
    latest_tool_turn,
    latest_working_memory,
)
from evoab.apps.workbench.trace import build_trace
from evoab.envs.protocol.client import EnvironmentClient
from evoab.envs.protocol.contracts import (
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    RequestRejected,
    StateMeasurement,
)
from evoab.records.artifacts.mirror import RemoteArtifactMirror
from evoab.records.artifacts.store import ArtifactStore
from evoab.tools.clean import result_view
from evoab.tools.scene.perception import locate as run_locate
from evoab.tools.scene.provider import SceneTools, tool_specs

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
            if not isinstance(text, str):
                continue
            stripped = text.strip()
            if not stripped.startswith("{") or not stripped.endswith("}"):
                continue
            try:
                parsed = json.loads(stripped)
            except ValueError:
                continue
            if isinstance(parsed, dict) and parsed and set(parsed) <= {"robot_state", "located_objects", "working_memory"}:
                found.append(parsed)
    return found


class ToolContextTests(unittest.TestCase):
    def test_preserves_initial_reference_and_pending_recovery(self):
        task = {"role": "user", "content": [{"type": "text", "text": "Return to this pose"},
                                            {"type": "image_url", "image_url": {"url": "reference"}}]}
        initial = [task]
        correction = {"role": "user", "content": "Correct the tool arguments"}
        self.assertEqual(latest_tool_turn(initial, [task, correction]), [task, correction])
        action = {"role": "assistant", "tool_calls": [{"id": "latest", "name": "capture_scene"}], "content": "Check the pose"}
        receipt = {"role": "tool", "tool_call_id": "latest", "name": "capture_scene", "content": '{"call_ok": true}'}
        old = {"role": "assistant", "tool_calls": [{"id": "previous", "name": "capture_scene"}]}
        before = [
            task,
            old,
            {"role": "tool", "tool_call_id": "previous", "name": "capture_scene", "content": '{"call_ok": true}'},
            action,
            receipt,
            correction,
        ]
        self.assertEqual(latest_tool_turn(initial, before), [task, action, receipt, correction])
        self.assertEqual(len(before), 6)

    def test_robot_state_embodiments_monotonic_update_and_no_world_frame_override(self):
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
        frames = {"left": "base_link", "right": "arm_origin"}
        transcript = [
            task,
            {"role": "assistant", "tool_calls": [{"id": "c1"}]}, move_receipt,
            {"role": "assistant", "tool_calls": [{"id": "c2"}]}, old_view_receipt,
            locate_call, locate_receipt, failed_view,
        ]
        window = latest_tool_turn(initial, transcript, arm_control_frames=frames)
        self.assertEqual(len(window), 5)
        maintained = json.loads(window[1]["content"])
        rs = maintained["robot_state"]
        self.assertEqual(set(rs), {"initial_pose", "now_pose"})
        init_pose, now_pose = rs["initial_pose"], rs["now_pose"]
        # Step-0 view_env_state populates initial_pose while never rolling back now_pose (step 12).
        self.assertEqual((init_pose["step"], init_pose["state_version"], init_pose["source"]), (0, 0, "view_env_state"))
        self.assertNotIn("frame", init_pose)
        self.assertNotIn("frame", now_pose)
        self.assertEqual((now_pose["step"], now_pose["state_version"], now_pose["source"]), (12, 12, "move"))
        self.assertNotIn("base", now_pose)
        self.assertNotIn("torso", now_pose)
        self.assertEqual(now_pose["arms"]["left"]["control_frame"], "base_link")
        self.assertEqual(now_pose["arms"]["right"]["control_frame"], "arm_origin")
        self.assertEqual(now_pose["arms"]["right"]["gripper"]["opening_m"], 0.04624)
        self.assertNotIn("T_world_from_root", now_pose["arms"]["left"])
        # Failed view_env_state is captured in working_memory.recent_notes without rolling back robot_state.
        self.assertEqual(maintained["working_memory"]["recent_notes"][0]["tool"], "view_env_state")
        self.assertFalse(maintained["working_memory"]["recent_notes"][0]["ok"])

        # Delegated mid-episode role starts with Episode Step-0 initial_pose and live Step-12 now_pose.
        step0 = format_robot_state_snapshot(
            {
                "arms": {"right": {"control_pose": {"position": [0.3, -0.2, 0.92], "quaternion": [1, 0, 0, 0]}, "joints": [0.0] * 6, "gripper": 1.0}},
                "native_steps": 0, "state_version": 0,
            },
            arm_control_frames={"right": "x5_grasp_site"},
            source="initial",
        )
        step12 = format_robot_state_snapshot(
            {
                "arms": {"right": {"control_pose": {"position": [0.39, -0.02, 0.81], "quaternion": [1, 0, 0, 0]}, "joints": [0.1] * 6, "gripper": 0.5}},
                "native_steps": 12, "state_version": 12,
            },
            arm_control_frames={"right": "x5_grasp_site"},
            source="delegation_start",
        )
        deleg_window = latest_tool_turn(initial, initial, initial_robot_state=step0, current_robot_state=step12)
        deleg_rs = json.loads(deleg_window[1]["content"])["robot_state"]
        self.assertEqual(deleg_rs["initial_pose"]["step"], 0)
        self.assertEqual(deleg_rs["initial_pose"]["source"], "initial")
        self.assertEqual(deleg_rs["now_pose"]["step"], 12)
        self.assertEqual(deleg_rs["now_pose"]["source"], "delegation_start")

        # Mobile humanoid embodiment with base, torso, and live get_robot_status.
        humanoid = [{
            "role": "tool", "tool_call_id": "h1", "name": "get_robot_status",
            "content": json.dumps({
                "call_ok": True, "measured_at": 123.45, "state_version": 8, "step": 8,
                "arms": {"left": {
                    "control_frame": "base_link",
                    "control_pose": {"position": [-0.2, 0.3, 1.0], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                    "joint_angles_rad": {"j1": 0.1, "j2": -0.2}, "gripper_opening": 0.9,
                }},
                "base": {"x_m": 0.5, "y_m": -0.1, "yaw_rad": 0.25},
                "torso": {"lift_m": 0.15, "pitch_rad": 0.05, "yaw_rad": 0.0},
            }),
        }]
        humanoid_state = latest_robot_state(humanoid)["now_pose"]
        self.assertNotIn("frame", humanoid_state)
        self.assertEqual(humanoid_state["state_version"], 8)
        self.assertEqual(humanoid_state["step"], 8)
        self.assertEqual(humanoid_state["arms"]["left"]["control_frame"], "base_link")
        self.assertEqual(humanoid_state["arms"]["left"]["joints_rad"], [0.1, -0.2])
        self.assertEqual(humanoid_state["base"], {"x_m": 0.5, "y_m": -0.1, "yaw_rad": 0.25})
        self.assertEqual(humanoid_state["torso"], {"lift_m": 0.15, "pitch_rad": 0.05, "yaw_rad": 0.0})

    def test_compact_result_view_preserves_pose_opening_and_anti_rollback(self):
        # Verify style: compact (result_view / state_view) preserves 6-DoF pose, opening_m, and observation.state_version.
        raw_v5 = {
            "call_ok": True,
            "state_version": 5,
            "image_state_version": 5,
            "captured_at": 10.0,
            "observation_path": "/tmp/obs5.json",
            "camera_calibration": {"front": {"image_size": [64, 64], "image_path": "/tmp/f5.png"}},
            "state": {
                "arms": {
                    "right": {
                        "control_pose": {"position": [0.35, -0.05, 0.85], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                        "joints": [0.1, 0.2, 0.3],
                        "gripper": 0.6,
                        "gripper_command": 0.5,
                        "metadata": {"gripper_opening_m": 0.052},
                    },
                },
                "native_steps": 5,
                "state_version": 5,
            },
        }
        raw_v0 = {
            "call_ok": True,
            "state_version": 0,
            "image_state_version": 0,
            "captured_at": 1.0,
            "observation_path": "/tmp/obs0.json",
            "camera_calibration": {"front": {"image_size": [64, 64], "image_path": "/tmp/f0.png"}},
            "state": {
                "arms": {
                    "right": {
                        "control_pose": {"position": [0.0, 0.0, 0.0], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                        "joints": [0.0, 0.0, 0.0],
                        "gripper": 1.0,
                        "gripper_command": 1.0,
                        "metadata": {"gripper_opening_m": 0.088},
                    },
                },
                "native_steps": 0,
                "state_version": 0,
            },
        }
        compact_v5 = result_view(raw_v5)
        compact_v0 = result_view(raw_v0)
        self.assertNotIn("state_version", compact_v5["state"])
        self.assertEqual(compact_v5["observation"]["state_version"], 5)
        self.assertIn("pose", compact_v5["state"]["arms"]["right"])
        self.assertEqual(compact_v5["state"]["arms"]["right"]["gripper_opening_m"], 0.052)

        msgs = [
            {"role": "tool", "tool_call_id": "m5", "name": "move", "content": json.dumps(compact_v5)},
            {"role": "tool", "tool_call_id": "v0", "name": "view_env_state", "content": json.dumps(compact_v0)},
        ]
        rs = latest_robot_state(msgs, arm_control_frames={"right": "x5_grasp_site"})
        state = rs["now_pose"]
        self.assertEqual(rs["initial_pose"]["state_version"], 0)
        self.assertEqual(state["state_version"], 5)
        self.assertEqual(state["step"], 5)
        self.assertEqual(state["source"], "move")
        self.assertEqual(state["arms"]["right"]["pose"]["position_m"], [0.35, -0.05, 0.85])
        self.assertEqual(state["arms"]["right"]["pose"]["rpy_rad"], [0.0, 0.0, 0.0])
        self.assertEqual(state["arms"]["right"]["gripper"]["opening_m"], 0.052)

    def test_mixed_get_robot_status_and_view_env_state_anti_rollback(self):
        # SceneTools.get_robot_status must emit state_version and step from measure_state().
        fixture = Environment("libero")
        initial_state = EnvironmentState.model_validate({**fixture.initial["state"], "state_version": 9, "native_steps": 9})
        measurement = StateMeasurement(state=initial_state, measured_at=200.5)
        episode = SimpleNamespace(
            description=fixture.info,
            env=SimpleNamespace(measure_state=lambda: measurement),
            artifact_mirror=None,
            robot_resources=lambda: {},
            invoke=lambda name, handler, kwargs: handler(**kwargs),
        )
        status_out = SceneTools(episode).get_robot_status()
        self.assertEqual(status_out.extra["state_version"], 9)
        self.assertEqual(status_out.extra["step"], 9)

        # Case 1: get_robot_status(v=9) followed by view_env_state(step=0, v=0) must NOT roll back.
        old_view = {
            "role": "tool", "tool_call_id": "v0", "name": "view_env_state",
            "content": json.dumps({
                "call_ok": True,
                "state": {
                    "arms": {"arm": {"control_pose": {"position": [0, 0, 0], "quaternion": [1, 0, 0, 0]}, "joints": [0.0]}},
                    "native_steps": 0, "state_version": 0,
                },
            }),
        }
        status_msg = {"role": "tool", "tool_call_id": "s9", "name": "get_robot_status", "content": status_out.model_json()}
        merged = latest_robot_state([status_msg, old_view])["now_pose"]
        self.assertEqual(merged["state_version"], 9)
        self.assertEqual(merged["source"], "get_robot_status")

        # Case 2: Older measured_at at the same state_version must NOT overwrite newer measured_at.
        older_status = {
            "role": "tool", "tool_call_id": "s9_old", "name": "get_robot_status",
            "content": json.dumps({**status_out.extra, "call_ok": True, "measured_at": 150.0}),
        }
        merged_same_v = latest_robot_state([status_msg, older_status])["now_pose"]
        self.assertEqual(merged_same_v["measured_at"], 200.5)

        # Case 3: Legacy unversioned get_robot_status followed by view_env_state(step=0) must NOT roll back.
        legacy_status = {
            "role": "tool", "tool_call_id": "s_legacy", "name": "get_robot_status",
            "content": json.dumps({
                "call_ok": True, "measured_at": 300.0,
                "arms": {"arm": {"control_pose": {"position": [0.4, 0.1, 0.9], "quaternion": [1, 0, 0, 0]}}},
            }),
        }
        merged_legacy = latest_robot_state([legacy_status, old_view])["now_pose"]
        self.assertEqual(merged_legacy["source"], "get_robot_status")
        self.assertEqual(merged_legacy["measured_at"], 300.0)

        # Case 4: Same-version unmeasured snapshot must NOT overwrite live get_robot_status,
        # and advancing state_version resets max_measured_at cleanly.
        same_v_view = {
            "role": "tool", "tool_call_id": "v9", "name": "view_env_state",
            "content": json.dumps({
                "call_ok": True,
                "state": {
                    "arms": {"arm": {"control_pose": {"position": [0.1, 0.1, 0.1], "quaternion": [1, 0, 0, 0]}, "joints": [0.0]}},
                    "native_steps": 9, "state_version": 9,
                },
            }),
        }
        merged_keep_live = latest_robot_state([status_msg, same_v_view])
        self.assertEqual(merged_keep_live["source"], "get_robot_status")
        self.assertEqual(merged_keep_live["measured_at"], 200.5)

        next_move = {
            "role": "tool", "tool_call_id": "m10", "name": "move",
            "content": json.dumps({
                "call_ok": True,
                "state": {
                    "arms": {"arm": {"control_pose": {"position": [0.2, 0.2, 0.2], "quaternion": [1, 0, 0, 0]}, "joints": [0.0]}},
                    "native_steps": 10, "state_version": 10,
                },
            }),
        }
        next_view = {
            "role": "tool", "tool_call_id": "v10", "name": "view_env_state",
            "content": json.dumps({
                "call_ok": True,
                "state": {
                    "arms": {"arm": {"control_pose": {"position": [0.25, 0.25, 0.25], "quaternion": [1, 0, 0, 0]}, "joints": [0.0]}},
                    "native_steps": 10, "state_version": 10,
                },
            }),
        }
        merged_next = latest_robot_state([status_msg, next_move, next_view])
        self.assertEqual(merged_next["state_version"], 10)
        self.assertEqual(merged_next["source"], "view_env_state")

    def test_located_objects_add_update_anti_rollback_and_unversioned_guard(self):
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
        # Unversioned locate payload must NEVER overwrite an already-versioned key.
        unversioned_scissors = {
            "role": "tool", "tool_call_id": "l3b", "name": "locate",
            "content": json.dumps({
                "call_ok": True, "method": "pixels", "camera": "head",
                "target": "mint green scissors", "snapshot_id": "snap-old",
                "geometry": {"valid_count": 1, "points_xyz": [[9.0, 9.0, 9.0]], "median_xyz": [9.0, 9.0, 9.0]},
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
        objs = latest_located_objects([first_scissors, updated_scissors, stale_scissors, unversioned_scissors, baseball])
        self.assertEqual(set(objs), {"mint green scissors", "baseball"})
        self.assertEqual(objs["mint green scissors"]["state_version"], 12)
        self.assertEqual(objs["mint green scissors"]["position_m"], [0.394, -0.021, 0.875])
        self.assertEqual(objs["baseball"]["position_m"], [0.15, 0.02, 0.80])

        # located_objects is LRU-bounded to 24 entries.
        many = [
            {
                "role": "tool", "tool_call_id": f"m{i}", "name": "locate",
                "content": json.dumps({
                    "call_ok": True, "method": "pixels", "camera": "head",
                    "target": f"item {i}", "snapshot_id": f"snap-{i}", "state_version": i,
                    "geometry": {"valid_count": 1, "points_xyz": [[float(i), 0.0, 0.5]], "median_xyz": [float(i), 0.0, 0.5]},
                }),
            }
            for i in range(30)
        ]
        bounded = latest_located_objects(many)
        self.assertEqual(len(bounded), 24)
        self.assertNotIn("item 0", bounded)
        self.assertIn("item 29", bounded)

    def test_locate_enforces_target_for_pixels_and_triangulate_even_with_segmentation(self):
        store = ArtifactStore(root=None)
        self.addCleanup(store.close)
        png = io.BytesIO()
        Image.new("RGB", (4, 4), color=(10, 200, 120)).save(png, format="PNG")
        rgb_ref = store.put_bytes(png.getvalue(), "image/png")
        depth_buf = io.BytesIO()
        np.save(depth_buf, np.full((4, 4), 0.5, dtype=np.float32))
        depth_ref = store.put_bytes(depth_buf.getvalue(), "application/x-npy")
        cam_entry = {
            "rgb": rgb_ref, "depth_m": depth_ref,
            "intrinsic_K": [[100.0, 0.0, 2.0], [0.0, 100.0, 2.0], [0.0, 0.0, 1.0]],
            "T_world_from_optical": np.eye(4).tolist(), "calibration": {"status": "valid"},
        }
        manifest = {"snapshot_id": "snap-e2e", "state_version": 7, "cameras": {"head": cam_entry, "wrist": cam_entry}}
        env_client = SimpleNamespace(snapshot=lambda sid: manifest, artifact_bytes=lambda aid: store.read_bytes(aid))
        desc = SimpleNamespace(environment=EnvironmentDescription(
            arms=[{"name": "arm", "control_frame": "grasp_site", "grasp_site_description": "tip", "rotation_radius_m": 0.0}],
            cameras=[
                CameraDescription(name="head", has_depth=True, has_calibration=True),
                CameraDescription(name="wrist", has_depth=True, has_calibration=True),
            ],
            control_frequency_hz=20, max_episode_steps=10,
        ))
        episode = SimpleNamespace(
            description=desc, env=env_client, artifacts=store,
            artifact_mirror=RemoteArtifactMirror(env_client, store),
        )
        fake_perception = SimpleNamespace()
        # Even when segmentation (perception) is enabled, pixels and triangulate require target.
        with self.assertRaises(RequestRejected):
            run_locate(episode, perception=fake_perception, method="pixels", snapshot_id="snap-e2e",
                       camera="head", points=[[2, 2]])
        with self.assertRaises(RequestRejected):
            run_locate(episode, perception=fake_perception, method="triangulate", snapshot_id="snap-e2e",
                       observations=[{"camera": "head", "pixel": [2, 2]}, {"camera": "wrist", "pixel": [2, 2]}])

        out = run_locate(
            episode, perception=fake_perception, method="pixels", snapshot_id="snap-e2e",
            camera="head", target="mint green scissors", points=[[2, 2]],
        )
        self.assertEqual(out.extra["target"], "mint green scissors")
        tool_msg = {"role": "tool", "tool_call_id": "e2e", "name": "locate", "content": out.model_json()}
        objs = latest_located_objects([tool_msg])
        self.assertEqual(objs["mint green scissors"]["state_version"], 7)
        self.assertEqual(objs["mint green scissors"]["position_m"], [0.0, 0.0, 0.5])

    def test_working_memory_retains_skills_code_delegation_feasibility_and_custom_tools_across_compaction(self):
        task = {"role": "user", "content": "Solve the manipulation task using code, skills, and delegation."}
        initial = [task]
        # Pure visual/motion tools produce no working_memory.
        self.assertEqual(latest_working_memory(initial), {})

        # Turn 1: read_skill -> write_code -> run_code -> delegate_actor -> check_move_feasibility -> custom @tool
        t1_asst = {
            "role": "assistant",
            "tool_calls": [
                {"id": "sk1", "function": {"name": "read_skill", "arguments": json.dumps({"name": "grasp_thin"})}},
                {"id": "wc1", "function": {"name": "write_code", "arguments": json.dumps({"path": "plan.py"})}},
                {"id": "rc1", "function": {"name": "run_code", "arguments": json.dumps({"path": "plan.py"})}},
                {"id": "dg1", "function": {"name": "delegate_actor", "arguments": json.dumps({"instruction": "Pick up the scissors"})}},
                {"id": "cf1", "function": {"name": "check_move_feasibility", "arguments": json.dumps({"arm": "right"})}},
                {"id": "ut1", "function": {"name": "estimate_grasp", "arguments": json.dumps({"object": "scissors"})}},
            ],
        }
        t1_tools = [
            {
                "role": "tool", "tool_call_id": "sk1", "name": "read_skill",
                "content": json.dumps({"call_ok": True, "name": "grasp_thin", "content": "Approach vertically at z+0.06m."}),
            },
            {
                "role": "tool", "tool_call_id": "wc1", "name": "write_code",
                "content": json.dumps({
                    "call_ok": True, "path": "plan.py", "mode": "write", "version": 1,
                    "total_lines": 5, "files": ["plan.py"], "preview": "   1 | def run(): return 42",
                }),
            },
            {
                "role": "tool", "tool_call_id": "rc1", "name": "run_code",
                "content": json.dumps({
                    "call_ok": True, "path": "plan.py", "exit_code": 0,
                    "stdout": "computed_target=[0.39, -0.02, 0.80]", "stderr": "",
                    "defined_names": ["run"], "workspace_files": ["plan.py"], "images": ["plot.png"],
                }) + "\n1 image(s) from this call are attached in the next user message.",
            },
            {
                "role": "tool", "tool_call_id": "dg1", "name": "delegate_actor",
                "content": json.dumps({
                    "call_ok": True, "role": "actor",
                    "report": {"success": True, "turns": 3, "steps": 7, "message": "Grasped scissors handle cleanly."},
                }),
            },
            {
                "role": "tool", "tool_call_id": "cf1", "name": "check_move_feasibility",
                "content": json.dumps({
                    "call_ok": True, "kinematically_feasible": False, "state_version": 4,
                    "solved_waypoints": 2, "failure": {"reason": "self_collision", "clearance_m": -0.01},
                }),
            },
            {
                "role": "tool", "tool_call_id": "ut1", "name": "estimate_grasp",
                "content": json.dumps({"call_ok": True, "yaw_rad": 0.42, "width_m": 0.03}),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Images returned by the previous tool calls:"},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,OLDPLOT"}},
                ],
            },
        ]

        # Compacted window after Turn 1 (simulated AgentRunner accepted_messages).
        window1 = latest_tool_turn(initial, [task, t1_asst, *t1_tools])
        slot1 = json.loads(window1[1]["content"])
        wm1 = slot1["working_memory"]
        self.assertEqual(wm1["skills"]["grasp_thin"], "Approach vertically at z+0.06m.")
        self.assertEqual(wm1["code_workspace"]["files"]["plan.py"]["version"], 1)
        self.assertEqual(wm1["code_workspace"]["last_run"]["stdout"], "computed_target=[0.39, -0.02, 0.80]")
        self.assertEqual(wm1["code_workspace"]["last_run"]["images"], ["plot.png"])
        self.assertEqual(len(wm1["delegations"]), 1)
        self.assertEqual(wm1["delegations"][0]["instruction"], "Pick up the scissors")
        self.assertEqual(wm1["delegations"][0]["report"]["turns"], 3)
        self.assertEqual(wm1["delegations"][0]["report"]["steps"], 7)
        self.assertEqual(wm1["delegations"][0]["report"]["message"], "Grasped scissors handle cleanly.")
        self.assertEqual([n["tool"] for n in wm1["recent_notes"]], ["check_move_feasibility", "estimate_grasp"])
        self.assertFalse(wm1["recent_notes"][0]["kinematically_feasible"])

        # Turn 2: capture_scene drops Turn 1's messages and old image, while working_memory survives WITHOUT duplicating!
        t2_asst = {"role": "assistant", "tool_calls": [{"id": "cap2", "function": {"name": "capture_scene", "arguments": "{}"}}]}
        t2_tool = {
            "role": "tool", "tool_call_id": "cap2", "name": "capture_scene",
            "content": json.dumps({
                "call_ok": True,
                "state": {"arms": {"right": {"control_pose": {"position": [0.3, 0.0, 0.9], "quaternion": [1, 0, 0, 0]}}},
                          "native_steps": 5, "state_version": 5},
            }),
        }
        window2 = latest_tool_turn(initial, [*window1, t2_asst, t2_tool])
        # Old plot image from Turn 1 is completely gone.
        self.assertFalse(any(
            isinstance(m.get("content"), list)
            and any(b.get("type") == "image_url" for b in m["content"])
            for m in window2
        ))
        slot2 = json.loads(window2[1]["content"])
        self.assertEqual(slot2["robot_state"]["now_pose"]["state_version"], 5)
        wm2 = slot2["working_memory"]
        # Idempotent across compaction: counts did NOT double even though window1 contained both slot1 and t1_tools!
        self.assertEqual(wm2["skills"]["grasp_thin"], "Approach vertically at z+0.06m.")
        self.assertEqual(wm2["code_workspace"]["files"]["plan.py"]["version"], 1)
        self.assertEqual(wm2["code_workspace"]["last_run"]["stdout"], "computed_target=[0.39, -0.02, 0.80]")
        self.assertEqual(len(wm2["delegations"]), 1)
        self.assertEqual(len(wm2["recent_notes"]), 2)

        # Turn 3: another move further compacts past Turn 2; working_memory still persists intact.
        t3_asst = {"role": "assistant", "tool_calls": [{"id": "mv3", "function": {"name": "move", "arguments": "{}"}}]}
        t3_tool = {
            "role": "tool", "tool_call_id": "mv3", "name": "move",
            "content": json.dumps({
                "call_ok": True,
                "state": {"arms": {"right": {"control_pose": {"position": [0.35, 0.0, 0.85], "quaternion": [1, 0, 0, 0]}}},
                          "native_steps": 6, "state_version": 6},
            }),
        }
        window3 = latest_tool_turn(initial, [*window2, t3_asst, t3_tool])
        slot3 = json.loads(window3[1]["content"])
        self.assertEqual(slot3["robot_state"]["initial_pose"]["state_version"], 5)
        self.assertEqual(slot3["robot_state"]["now_pose"]["state_version"], 6)
        self.assertEqual(slot3["working_memory"], wm2)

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
            # Turn 1 ALREADY carries required robot_state with Step-0 initial_pose and now_pose.
            turn1_slots = _maintained_slots(sent[0])
            self.assertEqual(len(turn1_slots), 1)
            self.assertEqual(set(turn1_slots[0]["robot_state"]), {"initial_pose", "now_pose"})
            self.assertEqual(turn1_slots[0]["robot_state"]["initial_pose"]["step"], 0)
            self.assertEqual(turn1_slots[0]["robot_state"]["initial_pose"]["source"], "initial")
            self.assertEqual(turn1_slots[0]["robot_state"]["now_pose"]["step"], 0)
            self.assertNotIn("located_objects", turn1_slots[0])
            self.assertNotIn("working_memory", turn1_slots[0])
            # Turn 2 after capture_scene keeps Step-0 initial_pose and updates now_pose.
            self.assertEqual(len(_maintained_slots(sent[1])), 1)
            self.assertEqual(_maintained_slots(sent[1])[0]["robot_state"]["initial_pose"]["source"], "initial")
            self.assertEqual(_maintained_slots(sent[1])[0]["robot_state"]["now_pose"]["source"], "capture_scene")
            self.assertNotIn("located_objects", _maintained_slots(sent[1])[0])
            self.assertNotIn("working_memory", _maintained_slots(sent[1])[0])
            # Clean turns 3..6 omit working_memory while retaining robot_state + located_objects.
            for idx in range(2, 6):
                slots = _maintained_slots(sent[idx])
                self.assertEqual(len(slots), 1)
                self.assertEqual(set(slots[0]["robot_state"]), {"initial_pose", "now_pose"})
                self.assertEqual(slots[0]["robot_state"]["initial_pose"]["step"], 0)
                self.assertIn("object a", slots[0].get("located_objects", {}))
                self.assertNotIn("working_memory", slots[0])
            # Failed move turns record failure diagnostics in working_memory while preserving robot_state + located_objects.
            for idx in range(6, 8):
                slots = _maintained_slots(sent[idx])
                self.assertEqual(len(slots), 1)
                self.assertEqual(set(slots[0]["robot_state"]), {"initial_pose", "now_pose"})
                self.assertIn("object a", slots[0].get("located_objects", {}))
                self.assertIn("recent_notes", slots[0].get("working_memory", {}))
            final_slot = _maintained_slots(sent[7])[0]
            self.assertEqual(final_slot["robot_state"]["initial_pose"]["state_version"], 0)
            self.assertEqual(final_slot["robot_state"]["initial_pose"]["source"], "initial")
            self.assertEqual(final_slot["robot_state"]["now_pose"]["state_version"], 2)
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
