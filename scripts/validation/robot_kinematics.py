"""CPU-only checks of the fixed-base solver, pose bounds and sampled evidence."""

from pathlib import Path
import sys
import subprocess
import os
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evoab.embody.kinematics import IKGuards, KinematicArm, PosePathIK
from evoab.embody.pose_control import pose_step_limits
from evoab.envs.protocol.contracts import Pose
from evoab.envs.protocol.snapshots import CameraFrame, CapturedObservation, SnapshotStore
from evoab.records.artifacts.mirror import RemoteArtifactMirror
from evoab.records.artifacts.store import ArtifactStore
from evoab.envs.prepared_episode import Episode


def solver(n, *, singular=False, guards=None):
    axes = [[0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]]
    anchors = [[0, 0, 0], [0, 0, .1], [.15, 0, .25], [.25, 0, .25],
               [.3, 0, .27], [.35, 0, .3], [.37, .01, .32]]
    arm = KinematicArm.from_reference(np.arange(n), np.tile([-3., 3.], (n, 1)), anchors[:n],
                                      [[0, 0, 1]] * n if singular else axes[:n], [.4, 0, .35],
                                      [1., 0., 0., 0.], joint_names=tuple(f"j{i}" for i in range(n)))
    return PosePathIK(np.zeros(n), {"arm": arm}, guards)


class RobotChecks(unittest.TestCase):
    def test_client_registry_and_shared_controls_need_no_mujoco(self):
        program = """
import importlib.abc
import importlib
import sys
class NoMuJoCo(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "mujoco":
            raise AssertionError("Client or shared controls imported MuJoCo")
sys.meta_path.insert(0, NoMuJoCo())
from evoab.embody import ROBOT_BACKENDS
from evoab.envs import load_integration
assert {"openarm_mujoco", "openarm_gazebo", "r1_lite", "r1_lite_mujoco", "zerith_h1_mujoco"} <= ROBOT_BACKENDS.keys()
for name in ROBOT_BACKENDS:
    load_integration(name).get_integration_spec()
for name in ("evoab.embody.kinematics", "evoab.embody.pose_control",
             "evoab.envs.protocol.pose", "evoab.embody.r1_lite.adapter",
             "evoab.embody.mujoco.adapter"):
    importlib.import_module(name)
assert "mujoco" not in sys.modules
"""
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]),
                   PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run([sys.executable, "-B", "-c", program], env=env,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_6_and_7_joint_paths_and_guards(self):
        for n in (6, 7):
            with self.subTest(dof=n):
                seed = np.array([.2, -.4, .6, .2, .6, -.3, .1][:n])
                target = seed.copy()
                target[0] += .05
                ik = solver(n)
                start, goal = ik.poses(seed), ik.poses(target)
                self.assertIsNone(ik.check_path([start, goal], seed, start))
                strict = solver(n, guards=IKGuards(max_joint_delta_rad=.001))
                failure = strict.check_path([start, goal], seed, start)
                self.assertEqual((failure.reason, failure.waypoint_index), ("joint_jump_rejected", 1))
                limited = solver(n, guards=IKGuards(controller_joint_limits_rad={"j0": (-.1, .1)}))
                self.assertEqual(limited.check_path([start], seed, start).reason, "joint_limits")
                flat = solver(n, singular=True)
                current = flat.poses(seed)
                pose = current["arm"]
                lifted = Pose(position=np.asarray(pose.position) + [0, 0, .005], quaternion=pose.quaternion)
                self.assertEqual(flat.check_path([{"arm": lifted}], seed, current).reason, "singular_configuration")

    def test_reach_and_stack_speed(self):
        for hz in (10, 20):
            linear, angular = pose_step_limits(hz)
            self.assertAlmostEqual(linear * hz, .25)
            self.assertAlmostEqual(angular * hz, 1.5)

    def test_sample_index_survives_external_service_shutdown(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            server = ArtifactStore(root / "external")
            local = ArtifactStore(root / "client")
            self.addCleanup(local.close)
            try:
                snapshots = SnapshotStore(server)
                frame = CameraFrame(np.zeros((5, 8, 3), dtype=np.uint8))
                state = {"arms": {}, "state_version": 0, "native_steps": 0}
                snapshots.publish(CapturedObservation("episode", 0, 1., state, {"scene": frame}), record=True, sampled_step=0)
                ref = snapshots.sampled_images(0)[0]
                client = Mock(artifact_bytes=server.read_bytes, sampled_images=snapshots.sampled_images)
                mirror = RemoteArtifactMirror(client, local)
                client.attach_artifact_store.return_value = mirror
                client.record.side_effect = snapshots.record
                description = SimpleNamespace(environment=SimpleNamespace(metadata={"image_recording_stride": 4}),
                                              capabilities=["sampled_artifact_index"], metadata={}, task="fixture")
                episode = Episode(client, description, local.root, artifacts=local)
                rgb = server.read_json(ref["artifact_id"])["cameras"]["scene"]["rgb"]
                self.assertTrue(mirror.mirror_ref(rgb)["temporary"])
                events = []
                episode.bind_events(events.append)
                episode._sync_samples()
                self.assertEqual(episode.storage_errors, {})
                self.assertEqual(len(events), 1)
            finally:
                server.close()
            event = events[0]
            self.assertFalse(Path(event.image_paths["scene"]).is_absolute())
            self.assertTrue((local.root / event.image_paths["scene"]).is_file())
            self.assertTrue((local.root / event.snapshot_ref).is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
