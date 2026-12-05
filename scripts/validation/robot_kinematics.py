"""CPU-only checks of the fixed-base solver, pose bounds and sampled evidence."""

from pathlib import Path
import sys
import subprocess
import os
import tempfile
import unittest
from unittest.mock import Mock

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

    def test_public_offline_pose_path_facade(self):
        from evoab.embody.feasibility import check_pose_path
        for n in (6, 7):
            with self.subTest(dof=n):
                ik = solver(n)
                seed = np.array([.2, -.4, .6, .2, .6, -.3, .1][:n])
                joints = {"arm": seed.tolist()}
                result = check_pose_path(ik, joints, [ik.poses(seed)])
                self.assertTrue(result.kinematically_feasible)
                self.assertEqual(result.solved_waypoints, 1)

    def test_offline_pose_path_validates_measured_joints(self):
        from evoab.embody.feasibility import check_pose_path
        ik = solver(7)
        pose = ik.poses(np.zeros(7))
        for joints in ({}, {"other": [0.] * 7}, {"arm": [0.] * 6},
                       {"arm": [float("nan")] + [0.] * 6},
                       {"arm": [float("inf")] + [0.] * 6}):
            with self.subTest(joints=joints), self.assertRaises(ValueError):
                check_pose_path(ik, joints, [pose])

    def test_pose_path_checks_the_measured_workspace_of_a_held_arm(self):
        from evoab.embody.mujoco.adapter import FixedBaseMuJoCoAdapter
        from evoab.embody.pose_control import Workspace
        from evoab.envs.protocol.contracts import (
            ArmState, EnvironmentState, PosePathCheckRequest, RequestRejected, StateMeasurement,
        )

        pose = Pose(position=(0, 0, 0), quaternion=(1, 0, 0, 0))
        arm = ArmState(control_pose=pose, joints=[0.0], gripper=1, gripper_command=1)
        state = EnvironmentState(arms={"left": arm, "right": arm}, state_version=0, native_steps=0)
        request = PosePathCheckRequest(start=StateMeasurement(state=state, measured_at=0),
                                       waypoints=[{"left": pose}])
        adapter = FixedBaseMuJoCoAdapter()
        adapter.read_state = Mock(return_value=state)
        adapter.ik = Mock()
        adapter.ik.check_path.return_value = None
        adapter.workspace = {"right": Workspace(lower_m=(-1, -1, .001), upper_m=(1, 1, 1))}
        with self.assertRaisesRegex(RequestRejected, "right measured pose is outside"):
            adapter._check_pose_path_impl(request)
        adapter.ik.check_path.assert_not_called()
        adapter.workspace["right"] = Workspace(lower_m=(-1, -1, 0), upper_m=(1, 1, 1))
        self.assertIsNone(adapter._check_pose_path_impl(request))
        adapter.ik.check_path.assert_called_once()

    def test_simulation_accepts_hardware_collision_config(self):
        from evoab.embody.mujoco.adapter import load_mujoco_hardware_config
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hardware.toml"
            for enabled in ("true", "false"):
                path.write_text(
                    '[kinematics]\nurdf = "robot.urdf"\nbase_link = "base"\n'
                    'tip_links = { left = "left_tip", right = "right_tip" }\n'
                    f'capsule_self_collision = {enabled}\n'
                    '[kinematics.guards]\nmax_joint_delta_rad = 0.12\n')
                guards, workspace = load_mujoco_hardware_config(path, ("left", "right"))
                self.assertEqual(guards.max_joint_delta_rad, .12)
                self.assertEqual(workspace, {})
            path.write_text('[kinematics]\ncapsule_self_collission = true\n')
            with self.assertRaisesRegex(ValueError, "Invalid"):
                load_mujoco_hardware_config(path, ("left", "right"))

    def test_robot_motion_profile_tolerances_are_preserved(self):
        from evoab.embody.pose_control import bounded_motion_profiles
        from evoab.embody.r1_lite.interface import robot_description
        description = robot_description(frame="world", period_s=.1, max_steps=16,
                                        max_step_m=.025, max_step_rad=.15,
                                        physical_hardware=False, cameras=("scene",))
        actual = description.metadata["motion_profiles"]
        for name, value in (("standard", .02), ("approach", .015), ("precision", .005)):
            self.assertEqual(actual[name]["position_tolerance_m"], value)
        defaults = bounded_motion_profiles(.025)
        for name, value in (("standard", .015), ("approach", .008), ("precision", .004)):
            self.assertEqual(defaults[name]["position_tolerance_m"], value)

    def test_reach_and_stack_speed(self):
        for hz in (10, 20):
            linear, angular = pose_step_limits(hz)
            self.assertAlmostEqual(linear * hz, .25)
            self.assertAlmostEqual(angular * hz, 1.5)


    def test_sample_mirroring_recovers_after_storage_failure(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        for failed_write in ("manifest", "manifest_metadata", "rgb"):
            with self.subTest(failed_write=failed_write), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                server = ArtifactStore(root / "external")
                local = ArtifactStore(root / "client")
                try:
                    snapshots = SnapshotStore(server)
                    state = {"arms": {}, "state_version": 0, "native_steps": 0}
                    for step in (0, 4):
                        frame = CameraFrame(np.full((5, 8, 3), step, dtype=np.uint8))
                        snapshots.publish(CapturedObservation("episode", step, float(step), state,
                                                              {"scene": frame}), record=True, sampled_step=step)
                    client = Mock(artifact_bytes=server.read_bytes, sampled_images=snapshots.sampled_images)
                    client.attach_artifact_store.return_value = RemoteArtifactMirror(client, local)
                    client.record.side_effect = snapshots.record
                    description = SimpleNamespace(
                        environment=SimpleNamespace(metadata={"image_recording_stride": 4}),
                        capabilities=["sampled_artifact_index"], metadata={}, task="fixture")
                    episode = Episode(client, description, local.root, artifacts=local)
                    events = []
                    original_write = local._atomic_write
                    failed = False

                    def write(path, data):
                        nonlocal failed
                        kind = ("rgb" if path.parent.name == "images" else
                                "manifest_metadata" if path.suffix == ".json" else "manifest")
                        if not failed and kind == failed_write:
                            failed = True
                            raise OSError("storage temporarily unavailable")
                        original_write(path, data)

                    with patch.object(local, "_atomic_write", write):
                        episode.bind_events(events.append)
                    self.assertTrue(failed)
                    self.assertEqual(events, [])
                    self.assertIn("sample_index", episode.storage_errors)
                    episode._sync_samples()
                    self.assertEqual(episode.storage_errors, {})
                    self.assertEqual([event.native_step for event in events], [0, 4])
                    for event in events:
                        self.assertTrue((local.root / event.snapshot_ref).is_file())
                        self.assertTrue((local.root / event.image_paths["scene"]).is_file())
                finally:
                    local.close()
                    server.close()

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
