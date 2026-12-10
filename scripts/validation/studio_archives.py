"""Offline checks for relocated Studio launches and frame-only recordings."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from evoab.apps.workbench.recordings import encode_video, sources, video_path
from evoab.apps.workbench.runs import _match_launches
from evoab.apps.workbench.service import Workbench


class ArchiveTests(unittest.TestCase):
    def test_archived_movie_without_a_result_is_listed_and_playable(self):
        import av

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            frames = []
            for index in range(2):
                path = root / f"sample{index}.png"
                Image.new("RGB", (16, 16), (index * 30, 0, 0)).save(path)
                frames.append((index / 5, path))
            source = video_path(frames, root / ".studio/video-cache")
            encode_video(frames, source)
            movie = root / "old-run/videos/front.mp4"
            movie.parent.mkdir(parents=True)
            movie.write_bytes(source.read_bytes())

            bench = Workbench(root)
            run, = bench.runs()
            self.assertEqual((run["id"], run["status"]), ("old-run", "unverified"))
            self.assertFalse(bench.trace(run["id"])["live"])
            track = sources(bench.run_dir(run["id"]), runs_root=root)["videos/front.mp4"]
            with av.open(str(track)) as video:
                self.assertEqual(len(list(video.decode(video=0))), 2)

    def test_monitor_applies_its_studio_policy_to_originals(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from fastapi.testclient import TestClient
        from evoab.apps.web.server import create_monitor_app

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "camera.png"
            Image.new("RGB", (640, 400), (20, 50, 80)).save(path)
            reader = SimpleNamespace(root=root, refresh=lambda: {"frames": [{"path": path.name}]},
                                     preview_image=lambda _: None, archive=SimpleNamespace(path=lambda _: None))
            collection = SimpleNamespace(reader=lambda _: reader)
            policy = Mock()
            route = "/api/runs/r/media/camera.png"
            with TestClient(create_monitor_app(collection, authorize_original=policy)) as client:
                preview = client.get(route, params={"width": 320})
                self.assertEqual((preview.status_code, preview.headers["content-type"]), (200, "image/jpeg"))
                policy.assert_not_called()
                self.assertEqual(client.get(route).content, path.read_bytes())
                policy.assert_called_once()
            with TestClient(create_monitor_app(collection)) as standalone:
                self.assertEqual(standalone.get(route).content, path.read_bytes())

    def test_monitor_redacts_state_and_sse_for_non_operators(self):
        from fastapi import HTTPException
        from fastapi.testclient import TestClient
        from evoab.apps.web.server import Collection, create_monitor_app

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            run = root / "episode_secret"
            (run / "images").mkdir(parents=True)
            Image.new("RGB", (64, 64), (10, 20, 30)).save(run / "images/cam.png")
            (run / "monitor.json").write_text(json.dumps({
                "task": "open_drawer",
                "integration": "calvin",
                "model": "test-model",
                "instruction": "SECRET_PROMPT_TEXT",
                "state": "finished",
            }))
            (run / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in [
                {"type": "ToolCallBatch", "event_seq": 1, "batch_id": "b1", "timestamp": 10.0,
                 "tool_calls": [{"call_id": "c1", "name": "move", "arguments": {"secret_arg": "PRIVATE_ARG"}}]},
                {"type": "ToolResult", "event_seq": 2, "call_id": "c1", "tool_name": "move", "success": True,
                 "timestamp": 11.0, "output": {"secret_result": "PRIVATE_OUTPUT"},
                 "images": [{"name": "front", "path": "images/cam.png"}]},
                {"type": "AssistantText", "event_seq": 3, "timestamp": 12.0, "text": "PRIVATE_ASSISTANT_MSG"},
            ]) + "\n")
            (run / "result.json").write_text(json.dumps({
                "task": "open_drawer",
                "integration": "calvin",
                "model": "test-model",
                "instruction": "SECRET_PROMPT_TEXT",
                "task_success": True,
                "error": "PRIVATE_ERROR_DETAIL",
                "steps": 3,
            }))

            collection = Collection([run])
            run_id = next(iter(collection.readers))

            def deny(_request):
                raise HTTPException(403, "operator only")

            def allow(_request):
                return None

            with TestClient(create_monitor_app(collection, authorize_original=deny)) as viewer:
                overview = viewer.get("/api/runs").json()
                self.assertEqual(len(overview), 1)
                self.assertEqual(overview[0]["directory"], "")
                self.assertNotIn("call_id", overview[0]["frame"])
                self.assertEqual(overview[0]["frame"]["url"], f"/api/runs/{run_id}/media/images/cam.png")

                state = viewer.get(f"/api/runs/{run_id}").json()
                self.assertEqual(state["task"], "open_drawer")
                self.assertEqual(state["status"], "success")
                self.assertEqual(state["instruction"], "")
                self.assertEqual(state["directory"], "")
                self.assertIsNone(state["error"])
                self.assertEqual(state["calls"], [])
                self.assertEqual(state["batches"], [])
                self.assertEqual(state["models"], [])
                self.assertEqual(state["messages"], [])
                self.assertEqual(state["queue"], {})
                self.assertEqual(len(state["frames"]), 1)
                self.assertNotIn("call_id", state["frames"][0])
                self.assertNotIn("PRIVATE_ARG", json.dumps(state))
                self.assertNotIn("PRIVATE_OUTPUT", json.dumps(state))
                self.assertNotIn("PRIVATE_ASSISTANT_MSG", json.dumps(state))
                self.assertNotIn("SECRET_PROMPT_TEXT", json.dumps(state))

                collection.closing.set()
                sse_text = viewer.get(f"/api/runs/{run_id}/events").text
                self.assertIn("event: state", sse_text)
                self.assertNotIn("PRIVATE_ARG", sse_text)
                self.assertNotIn("PRIVATE_OUTPUT", sse_text)
                self.assertNotIn("PRIVATE_ASSISTANT_MSG", sse_text)
                self.assertNotIn("SECRET_PROMPT_TEXT", sse_text)
                self.assertNotIn(str(run), sse_text)

            collection.closing.clear()
            with TestClient(create_monitor_app(collection, authorize_original=allow)) as operator:
                full_state = operator.get(f"/api/runs/{run_id}").json()
                self.assertEqual(full_state["instruction"], "SECRET_PROMPT_TEXT")
                self.assertEqual(len(full_state["calls"]), 1)
                self.assertIn("PRIVATE_ARG", full_state["calls"][0]["arguments"])
                self.assertEqual(len(full_state["messages"]), 1)
                self.assertEqual(full_state["directory"], str(run))

    def test_a_root_name_can_also_be_a_nested_run_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            flat, nested = root / "r", root / "runs/r"
            flat.mkdir()
            nested.mkdir(parents=True)
            directories = {"flat": flat, "nested": nested}
            launch = {"launch_id": "L", "run_dir": "/old/runs/r"}
            matched, pending = _match_launches(root, directories, [launch])
            self.assertEqual((matched, pending), ({}, []))
            anchored = {**launch, "output_root": "/old/runs"}
            self.assertEqual(_match_launches(root, directories, [anchored]), ({flat: anchored}, []))
            current = {**launch, "run_dir": str(nested)}
            self.assertEqual(_match_launches(root, directories, [current]), ({nested: current}, []))

    def test_play_a_finalized_run_with_only_camera_frames(self):
        import av

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            run = root / "episode"
            images = run / "images"
            images.mkdir(parents=True)
            (run / "result.json").write_text('{"task_success":true}')
            with (run / "monitor_frames.jsonl").open("w") as stream:
                for step in range(3):
                    path = images / f"frame-{step}.png"
                    Image.new("RGB", (32, 24), (step * 30, 0, 0)).save(path)
                    stream.write(json.dumps({
                        "captured_at": 100.0 + step * 0.1,
                        "cameras": {"front": {"path": str(path.relative_to(run))}},
                    }) + "\n")
            frames = sources(run, runs_root=root)["front"]
            self.assertEqual([round(at, 2) for at, _ in frames], [100.0, 100.1, 100.2])
            output = video_path(frames, root / "cache")
            encode_video(frames, output)
            with av.open(str(output)) as movie:
                self.assertEqual(len(list(movie.decode(video=0))), 3)


if __name__ == "__main__":
    unittest.main()
