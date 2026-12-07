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

    def test_robot_sim_bind_arm_rejects_actuator_dynamics(self):
        import importlib
        import types
        from unittest.mock import patch
        from evoab.embody.mujoco.manifest import ArmMapping

        fake_mujoco = types.ModuleType("mujoco")
        fake_mujoco.MjModel = object
        fake_mujoco.mjtTrn = types.SimpleNamespace(mjTRN_JOINT=0)
        fake_mujoco.mjtGain = types.SimpleNamespace(mjGAIN_FIXED=0)
        fake_mujoco.mjtBias = types.SimpleNamespace(mjBIAS_AFFINE=1)
        fake_mujoco.mjtDyn = types.SimpleNamespace(
            mjDYN_NONE=0, mjDYN_INTEGRATOR=1, mjDYN_FILTER=2, mjDYN_FILTEREXACT=3,
        )
        fake_mujoco.mjtJoint = types.SimpleNamespace(mjJNT_SLIDE=2, mjJNT_HINGE=3)

        class FakeModel:
            def __init__(self, dyntypes):
                self._joints = {"j0": 0, "f0": 1}
                self._joint_names = {0: "j0", 1: "f0"}
                self._actuators = {"a0": 0, "g0": 1}
                self._actuator_names = {0: "a0", 1: "g0"}
                self.body_jntadr = np.array([0, 0])
                self.body_jntnum = np.array([0, 1])
                self.body_parentid = np.array([0, 0])
                self.actuator_trntype = np.array([0, 0])
                self.actuator_trnid = np.array([[0, -1], [1, -1]])
                self.actuator_gear = np.array([[1.0, 0, 0, 0, 0, 0], [1.0, 0, 0, 0, 0, 0]])
                self.actuator_gaintype = np.array([0, 0])
                self.actuator_biastype = np.array([1, 1])
                self.actuator_dyntype = np.array(dyntypes)
                self.actuator_gainprm = np.array([[100.0, 0, 0], [50.0, 0, 0]])
                self.actuator_biasprm = np.array([[0.0, -100.0, 0], [0.0, -50.0, 0]])
                self.actuator_ctrllimited = np.array([1, 1])
                self.actuator_ctrlrange = np.array([[-1.0, 1.0], [0.0, 0.04]])
                self.jnt_limited = np.array([1, 1])
                self.jnt_range = np.array([[-1.0, 1.0], [0.0, 0.04]])
                self.jnt_type = np.array([3, 2])
                self.jnt_qposadr = np.array([0, 1])
                self.jnt_dofadr = np.array([0, 1])

            def joint(self, key):
                if isinstance(key, str):
                    return types.SimpleNamespace(id=self._joints[key], name=key)
                return types.SimpleNamespace(id=int(key), name=self._joint_names[int(key)])

            def actuator(self, key):
                if isinstance(key, str):
                    return types.SimpleNamespace(id=self._actuators[key], name=key)
                return types.SimpleNamespace(id=int(key), name=self._actuator_names[int(key)])

            def site(self, name):
                return types.SimpleNamespace(id=0, name=name, bodyid=np.array([1]))

        spec = ArmMapping(
            joints=["j0"], actuators=["a0"], ee_site="ee",
            gripper_joints=["f0"], gripper_actuator="g0",
        )
        saved_runner = sys.modules.pop("evoab.embody.mujoco.runner", None)
        try:
            with patch.dict(sys.modules, {"mujoco": fake_mujoco}):
                runner = importlib.import_module("evoab.embody.mujoco.runner")
                arm = runner.bind_arm(FakeModel([0, 0]), spec)
                self.assertEqual(arm.gripper_drive, 1)
                with self.assertRaisesRegex(ValueError, "bounded direct position actuator"):
                    runner.bind_arm(FakeModel([3, 0]), spec)
                with self.assertRaisesRegex(ValueError, "bounded direct position actuator"):
                    runner.bind_arm(FakeModel([0, 1]), spec)
        finally:
            sys.modules.pop("evoab.embody.mujoco.runner", None)
            if saved_runner is not None:
                sys.modules["evoab.embody.mujoco.runner"] = saved_runner

    def test_robot_sim_deployment_preserves_failed_state_on_close(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        from evoab.embody.mujoco.deployment import RobotSimDeployment

        fake_profile = SimpleNamespace(
            id="demo_bot",
            runtime=SimpleNamespace(python=Path(sys.executable), env={}),
            task=lambda task_id: SimpleNamespace(id=task_id),
            model_dump_json=lambda: "{}",
        )

        class FakeOwnedProcess:
            def __init__(self, *, wait_outcome):
                self.process = SimpleNamespace(pid=4242, returncode=1)
                self.forced = False
                self._wait_outcome = wait_outcome
                self.closed_calls = 0

            def start(self, *, input_data=None):
                return self

            def wait_ready(self, url, expected, timeout=60):
                if isinstance(self._wait_outcome, BaseException):
                    raise self._wait_outcome
                return self._wait_outcome

            def close(self):
                self.closed_calls += 1

        # 1) Startup failure records state="failed" + error details and is preserved across close().
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = SimpleNamespace(robot_sim="demo_bot", task="t1", seed=0, startup_timeout_s=5, shutdown_timeout_s=2)
            proc = FakeOwnedProcess(wait_outcome=RuntimeError("runner crashed during init"))
            dep = RobotSimDeployment(args, out, "run_fail")
            with (
                patch("evoab.embody.mujoco.deployment.load_profile", return_value=fake_profile),
                patch("evoab.embody.mujoco.deployment.free_port", return_value=19991),
                patch("evoab.embody.mujoco.deployment.OwnedProcess", return_value=proc),
            ):
                with self.assertRaisesRegex(RuntimeError, "runner crashed during init"):
                    dep.start()
            dep.close()
            rec = json.loads((out / "deployment.json").read_text(encoding="utf-8"))
            self.assertEqual(rec["state"], "failed")
            self.assertEqual(rec["error"], "runner crashed during init")
            self.assertEqual(rec["error_type"], "RuntimeError")
            self.assertTrue(rec["closed"])
            self.assertIn("started_at", rec)
            self.assertIn("failed_at", rec)
            self.assertEqual(proc.closed_calls, 1)

        # 2) Ready deployment keeps state="ready" after close() instead of overwriting to "closed".
        with tempfile.TemporaryDirectory() as tmp:
            from evoab.envs.protocol.contracts import (
                ArmControlCapabilities, ArmDescription, CameraDescription, EnvironmentDescription, EpisodeInfo,
            )

            out = Path(tmp)
            args = SimpleNamespace(robot_sim="demo_bot", task="t1", seed=0, startup_timeout_s=5, shutdown_timeout_s=2)
            instance_id = "a" * 32
            valid_info = EpisodeInfo(
                integration="robot_sim",
                episode_id="run_ok",
                task="Lift wrist",
                metadata={"episode_instance_id": instance_id},
                environment=EnvironmentDescription(
                    arms=[ArmDescription(
                        name="left", control_frame="world", rotation_radius_m=0.1,
                        grasp_site_description="ee", joint_names=["j1"],
                        control=ArmControlCapabilities(commands=["pose"]),
                    )],
                    cameras=[CameraDescription(name="scene", role="scene", has_depth=False, has_calibration=True)],
                    control_frequency_hz=20,
                    max_episode_steps=100,
                    metadata={"physical_hardware": False},
                ),
            ).model_dump()
            proc = FakeOwnedProcess(wait_outcome=valid_info)
            proc.process.returncode = 0
            dep = RobotSimDeployment(args, out, "run_ok")
            with (
                patch("evoab.embody.mujoco.deployment.load_profile", return_value=fake_profile),
                patch("evoab.embody.mujoco.deployment.free_port", return_value=19992),
                patch("evoab.embody.mujoco.deployment.OwnedProcess", return_value=proc),
            ):
                dep.start()
            dep.close()
            rec = json.loads((out / "deployment.json").read_text(encoding="utf-8"))
            self.assertEqual(rec["state"], "ready")
            self.assertTrue(rec["closed"])
            self.assertIn("ready_at", rec)
            self.assertEqual(rec["episode_instance_id"], instance_id)

        # 3) Interrupted startup preserves state="starting" so trace classifies it as interrupted.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = SimpleNamespace(robot_sim="demo_bot", task="t1", seed=0, startup_timeout_s=5, shutdown_timeout_s=2)
            proc = FakeOwnedProcess(wait_outcome=KeyboardInterrupt())
            dep = RobotSimDeployment(args, out, "run_int")
            with (
                patch("evoab.embody.mujoco.deployment.load_profile", return_value=fake_profile),
                patch("evoab.embody.mujoco.deployment.free_port", return_value=19993),
                patch("evoab.embody.mujoco.deployment.OwnedProcess", return_value=proc),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    dep.start()
            dep.close()
            rec = json.loads((out / "deployment.json").read_text(encoding="utf-8"))
            self.assertEqual(rec["state"], "starting")
            self.assertTrue(rec["closed"])

    def test_run_evaluation_cleanup_completes_under_repeated_sigint(self):
        import json
        import signal
        import time

        repo_root = str(Path(__file__).resolve().parents[2])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ready_file = root / "ready.txt"
            service_pid_file = root / "service.pid"
            child_pid_file = root / "child.pid"
            child_closing_file = root / "child_closing.txt"
            sigint2_sent_file = root / "sigint2_sent.txt"
            handshake2_file = root / "handshake2.txt"
            service_closing_file = root / "service_closing.txt"
            sigint3_sent_file = root / "sigint3_sent.txt"
            handshake3_file = root / "handshake3.txt"
            supervisor_script = f"""
import os, sys, time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from evoab.envs.docker import manager
from evoab.envs.docker.process import OwnedProcess
from evoab.records.artifacts.run import write_json_atomic

SERVICE_CODE = '''
import os, signal, sys, time
from pathlib import Path
stop = False
def on_term(signum, frame):
    global stop
    stop = True
signal.signal(signal.SIGTERM, on_term)
Path(sys.argv[1]).write_text(str(os.getpid()))
while not stop:
    time.sleep(0.02)
time.sleep(0.05)
'''

CHILD_CODE = '''
import os, signal, sys, time
from pathlib import Path
stop = False
def on_int(signum, frame):
    global stop
    stop = True
signal.signal(signal.SIGINT, on_int)
Path(sys.argv[2]).write_text(str(os.getpid()))
Path(sys.argv[1]).write_text("ready")
while not stop:
    time.sleep(0.02)
time.sleep(0.05)
sys.exit(130)
'''

class DummyService:
    def __init__(self, args, output, run_id):
        self.output = output
        self.process = None
        self.url = "http://127.0.0.1:1"
        self.info = {{"episode_id": run_id}}
        self.record = {{"owned": True, "runtime": "mujoco", "state": "starting"}}

    def start(self):
        self.process = OwnedProcess(
            [sys.executable, "-c", SERVICE_CODE, {str(service_pid_file)!r}],
            log_path=self.output / "service.log",
            shutdown_timeout=5,
        )
        self.process.start()
        self.record["state"] = "ready"
        write_json_atomic(self.output / "deployment.json", self.record)

    def close(self):
        Path({str(service_closing_file)!r}).write_text("closing")
        deadline = time.monotonic() + 5
        while not Path({str(sigint3_sent_file)!r}).is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        Path({str(handshake3_file)!r}).write_text("ok" if Path({str(sigint3_sent_file)!r}).is_file() else "timeout")
        if self.process is not None:
            self.process.close()
        self.record["closed"] = True
        write_json_atomic(self.output / "deployment.json", self.record)

RealOwnedProcess = OwnedProcess
class TestOwnedProcess(RealOwnedProcess):
    def __init__(self, command, **kwargs):
        self._is_eval_child = len(command) >= 3 and "evaluator_entry" in str(command[2])
        if self._is_eval_child:
            command = [sys.executable, "-c", CHILD_CODE, {str(ready_file)!r}, {str(child_pid_file)!r}]
        super().__init__(command, **kwargs)

    def close(self, *, sig=None):
        if self._is_eval_child:
            Path({str(child_closing_file)!r}).write_text("closing")
            deadline = time.monotonic() + 5
            while not Path({str(sigint2_sent_file)!r}).is_file() and time.monotonic() < deadline:
                time.sleep(0.02)
            Path({str(handshake2_file)!r}).write_text("ok" if Path({str(sigint2_sent_file)!r}).is_file() else "timeout")
        if sig is None:
            return super().close()
        return super().close(sig=sig)

args = SimpleNamespace(
    integration="robot_sim",
    deploy="none",
    output_dir={str(root / "runs")!r},
    monitor=False,
    obs_pipeline=None,
    shutdown_timeout_s=5,
    episode_timeout_s=30,
    run_id="sigint_test",
)
with patch.object(manager, "OwnedProcess", TestOwnedProcess), patch("evoab.recipe.compiler.portable_args", return_value={{}}):
    code = manager.run_evaluation(args, service_factory=DummyService)
sys.exit(code)
"""
            env = dict(os.environ, PYTHONPATH=repo_root, PYTHONDONTWRITEBYTECODE="1")
            proc = subprocess.Popen(
                [sys.executable, "-B", "-c", supervisor_script],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )

            def _cleanup_processes():
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
                for pid_file in (service_pid_file, child_pid_file):
                    if pid_file.is_file():
                        try:
                            os.killpg(int(pid_file.read_text().strip()), signal.SIGKILL)
                        except (OSError, ValueError):
                            pass

            def _wait_file(marker, label):
                deadline = time.monotonic() + 8
                while not marker.is_file():
                    if proc.poll() is not None:
                        out, err = proc.communicate(timeout=5)
                        self.fail(f"Supervisor exited early while waiting for {label} ({proc.returncode}): stdout={out!r} stderr={err!r}")
                    self.assertLess(time.monotonic(), deadline, f"Timed out waiting for {label}")
                    time.sleep(0.02)

            try:
                _wait_file(ready_file, "evaluator ready")
                _wait_file(service_pid_file, "service pid")
                _wait_file(child_pid_file, "evaluator pid")

                service_pid = int(service_pid_file.read_text().strip())
                # Send SIGINT #1 to enter cleanup, then send SIGINT #2 inside child.close() and #3 inside service.close().
                proc.send_signal(signal.SIGINT)
                _wait_file(child_closing_file, "child.close() entry")
                proc.send_signal(signal.SIGINT)
                sigint2_sent_file.write_text("sent")
                _wait_file(service_closing_file, "service.close() entry")
                proc.send_signal(signal.SIGINT)
                sigint3_sent_file.write_text("sent")

                stdout, stderr = proc.communicate(timeout=10)
                self.assertEqual(proc.returncode, 130, f"Unexpected exit {proc.returncode}: stdout={stdout!r} stderr={stderr!r}")
                self.assertEqual(handshake2_file.read_text().strip(), "ok", "SIGINT #2 handshake timed out")
                self.assertEqual(handshake3_file.read_text().strip(), "ok", "SIGINT #3 handshake timed out")

                run_dirs = list((root / "runs").iterdir())
                self.assertEqual(len(run_dirs), 1)
                run_dir = run_dirs[0]
                self.assertTrue((run_dir / "supervisor.json").is_file(), f"Missing supervisor.json; stderr={stderr!r}")
                sup = json.loads((run_dir / "supervisor.json").read_text(encoding="utf-8"))
                self.assertEqual(sup["state"], "cancelled")
                self.assertEqual(sup["episode_exit_code"], 130)
                dep = json.loads((run_dir / "deployment.json").read_text(encoding="utf-8"))
                self.assertTrue(dep.get("closed"))
                with self.assertRaises(ProcessLookupError):
                    os.killpg(service_pid, 0)
            finally:
                _cleanup_processes()

    def test_robot_sim_deployment_startup_failure_cleanup_defers_sigint(self):
        import json
        import signal
        import time

        repo_root = str(Path(__file__).resolve().parents[2])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cleanup_entered_file = root / "cleanup_entered.txt"
            signal_sent_file = root / "signal_sent.txt"
            handshake_status_file = root / "handshake_status.txt"
            service_pid_file = root / "service.pid"
            supervisor_script = f"""
import os, sys, time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from evoab.embody.mujoco.deployment import RobotSimDeployment
from evoab.envs.docker import manager
from evoab.envs.docker.process import OwnedProcess

SERVICE_CODE = '''
import os, signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, lambda *_: None)
Path(sys.argv[1]).write_text(str(os.getpid()))
while True:
    time.sleep(0.05)
'''

class SlowCloseProcess(OwnedProcess):
    def __init__(self, command, **kwargs):
        super().__init__([sys.executable, "-c", SERVICE_CODE, {str(service_pid_file)!r}],
                         log_path=kwargs.get("log_path"), shutdown_timeout=0.45)

    def wait_ready(self, url, expected, timeout=60):
        deadline = time.monotonic() + 5
        while not Path({str(service_pid_file)!r}).is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        raise TimeoutError("readiness timed out")

    def close(self, *, sig=None):
        Path({str(cleanup_entered_file)!r}).write_text("entered")
        deadline = time.monotonic() + 5
        while not Path({str(signal_sent_file)!r}).is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        Path({str(handshake_status_file)!r}).write_text(
            "ok" if Path({str(signal_sent_file)!r}).is_file() else "timeout"
        )
        if sig is None:
            return super().close()
        return super().close(sig=sig)

fake_profile = SimpleNamespace(
    id="demo_bot",
    runtime=SimpleNamespace(python=Path(sys.executable), env={{}}),
    task=lambda task_id: SimpleNamespace(id=task_id),
    model_dump_json=lambda: "{{}}",
)
args = SimpleNamespace(
    integration="robot_sim",
    deploy="none",
    robot_sim="demo_bot",
    task="t1",
    seed=0,
    output_dir={str(root / "runs")!r},
    monitor=False,
    obs_pipeline=None,
    startup_timeout_s=5,
    shutdown_timeout_s=1,
    episode_timeout_s=30,
    run_id="startup_fail_sigint",
)
with (
    patch("evoab.embody.mujoco.deployment.load_profile", return_value=fake_profile),
    patch("evoab.embody.mujoco.deployment.free_port", return_value=19995),
    patch("evoab.embody.mujoco.deployment.OwnedProcess", SlowCloseProcess),
):
    code = manager.run_evaluation(args, service_factory=RobotSimDeployment)
sys.exit(code)
"""
            env = dict(os.environ, PYTHONPATH=repo_root, PYTHONDONTWRITEBYTECODE="1")
            proc = subprocess.Popen(
                [sys.executable, "-B", "-c", supervisor_script],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )

            def _cleanup_processes():
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
                if service_pid_file.is_file():
                    try:
                        os.killpg(int(service_pid_file.read_text().strip()), signal.SIGKILL)
                    except (OSError, ValueError):
                        pass

            try:
                deadline = time.monotonic() + 8
                while not (cleanup_entered_file.is_file() and service_pid_file.is_file()):
                    if proc.poll() is not None:
                        out, err = proc.communicate(timeout=5)
                        self.fail(f"Supervisor exited early ({proc.returncode}): stdout={out!r} stderr={err!r}")
                    self.assertLess(time.monotonic(), deadline, "Timed out waiting for startup failure cleanup entry")
                    time.sleep(0.02)

                service_pid = int(service_pid_file.read_text().strip())
                # Send the FIRST SIGINT strictly after SlowCloseProcess.close() has entered, then acknowledge.
                proc.send_signal(signal.SIGINT)
                signal_sent_file.write_text("sent")

                stdout, stderr = proc.communicate(timeout=10)
                self.assertEqual(proc.returncode, 1, f"Expected deployment_failed exit 1: rc={proc.returncode} err={stderr!r}")
                self.assertEqual(handshake_status_file.read_text().strip(), "ok", "Cleanup SIGINT handshake timed out")

                run_dirs = list((root / "runs").iterdir())
                self.assertEqual(len(run_dirs), 1)
                run_dir = run_dirs[0]
                sup = json.loads((run_dir / "supervisor.json").read_text(encoding="utf-8"))
                self.assertEqual(sup["state"], "deployment_failed")
                self.assertIn("readiness timed out", sup["error"])
                dep = json.loads((run_dir / "deployment.json").read_text(encoding="utf-8"))
                self.assertEqual(dep["state"], "failed")
                self.assertTrue(dep["closed"])
                self.assertEqual(dep["error"], "readiness timed out")
                with self.assertRaises(ProcessLookupError):
                    os.killpg(service_pid, 0)
            finally:
                _cleanup_processes()

    def test_owned_process_and_deployment_report_cleanup_failure_without_suppressing_retry(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        from evoab.embody.mujoco.deployment import RobotSimDeployment
        from evoab.envs.docker import manager
        from evoab.envs.docker.process import OwnedProcess

        # A) OwnedProcess.close() must raise and remain retryable when process group never exits.
        proc = OwnedProcess([sys.executable, "-c", "pass"], shutdown_timeout=0)
        proc.process = SimpleNamespace(
            pid=987654, returncode=0,
            poll=lambda: 0,
            wait=lambda timeout=None: 0,
        )
        proc._reap_group = lambda: None
        proc.send_signal = lambda sig: None

        ticks = iter([0.0, 0.0, 1.0, 10.0, 20.0])
        with (
            patch("evoab.envs.docker.process.os.killpg", return_value=None),
            patch("evoab.envs.docker.process.time.monotonic", side_effect=lambda: next(ticks, 100.0)),
            patch("evoab.envs.docker.process.time.sleep", return_value=None),
        ):
            with self.assertRaisesRegex(RuntimeError, "remained active"):
                proc.close()
        self.assertFalse(proc._closed)

        # Retry succeeds once killpg reports ProcessLookupError.
        with patch("evoab.envs.docker.process.os.killpg", side_effect=ProcessLookupError):
            proc.close()
        self.assertTrue(proc._closed)

        # B) RobotSimDeployment.close() records closed=False + cleanup_error on failure and retries cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = SimpleNamespace(robot_sim="demo_bot", task="t1", seed=0, startup_timeout_s=5, shutdown_timeout_s=1)
            dep = RobotSimDeployment(args, out, "run_cleanup_fail")
            attempts = {"n": 0}

            class FlakyClose:
                def __init__(self):
                    self.process = SimpleNamespace(pid=4321, returncode=None)
                    self.forced = True

                def close(self):
                    attempts["n"] += 1
                    if attempts["n"] == 1:
                        raise RuntimeError("Process group 4321 remained active after SIGKILL")
                    self.process.returncode = -9

            dep.process = FlakyClose()
            with self.assertRaisesRegex(RuntimeError, "remained active"):
                dep.close()
            rec = json.loads((out / "deployment.json").read_text(encoding="utf-8"))
            self.assertFalse(rec["closed"])
            self.assertIn("remained active", rec["cleanup_error"])
            self.assertFalse(dep._closed)

            # Retry closes cleanly and clears cleanup_error.
            dep.close()
            rec2 = json.loads((out / "deployment.json").read_text(encoding="utf-8"))
            self.assertTrue(rec2["closed"])
            self.assertNotIn("cleanup_error", rec2)
            self.assertTrue(dep._closed)

        # C) run_evaluation() records state="cleanup_failed" and returns non-zero when deployment.close() fails.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            class FailingCloseService:
                def __init__(self, args, output, run_id):
                    self.output = output
                    self.url = "http://127.0.0.1:1"
                    self.info = {"episode_id": run_id}
                    self.record = {"owned": True, "runtime": "mujoco", "state": "ready"}
                    self.process = SimpleNamespace(process=SimpleNamespace(poll=lambda: None))

                def start(self):
                    pass

                def close(self):
                    raise RuntimeError("Process group 5555 remained active after SIGKILL")

            class ImmediateChild:
                def __init__(self, command, **kwargs):
                    self.process = SimpleNamespace(wait=lambda timeout=None: 0)

                def start(self, *, input_data=None):
                    return self

                def close(self, *, sig=None):
                    pass

            args = SimpleNamespace(
                integration="robot_sim",
                deploy="none",
                output_dir=str(root / "runs"),
                monitor=False,
                obs_pipeline=None,
                shutdown_timeout_s=1,
                episode_timeout_s=10,
                run_id="cleanup_fail_sup",
            )
            with (
                patch.object(manager, "OwnedProcess", ImmediateChild),
                patch("evoab.recipe.compiler.portable_args", return_value={}),
            ):
                code = manager.run_evaluation(args, service_factory=FailingCloseService)
            self.assertNotEqual(code, 0)
            run_dir = next((root / "runs").iterdir())
            sup = json.loads((run_dir / "supervisor.json").read_text(encoding="utf-8"))
            self.assertEqual(sup["state"], "cleanup_failed")
            self.assertEqual(sup["run_state"], "finished")
            self.assertEqual(sup["episode_exit_code"], 0)
            self.assertIn("remained active", sup["cleanup_error"])

        # D) Docker Deployment.close() still attempts container remove/hand_back when OwnedProcess.close() raises,
        #    while preserving the process-group failure and keeping Deployment retryable.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            dep = manager.Deployment(SimpleNamespace(), SimpleNamespace(), out, "docker_cleanup_fail")
            dep.container = "evoab-test-container"
            dep.container_python = "python3"
            dep.process = SimpleNamespace(
                process=SimpleNamespace(pid=7777, returncode=None),
                forced=True,
                close=Mock(side_effect=RuntimeError("Process group 7777 remained active after SIGKILL")),
            )
            with (
                patch("evoab.envs.docker.container.remove") as mock_remove,
                patch("evoab.envs.docker.container.hand_back") as mock_hand_back,
            ):
                with self.assertRaisesRegex(RuntimeError, "remained active"):
                    dep.close()
                mock_remove.assert_called_once_with("evoab-test-container")
                mock_hand_back.assert_called_once_with("python3", out)
            rec = json.loads((out / "deployment.json").read_text(encoding="utf-8"))
            self.assertFalse(rec["closed"])
            self.assertIn("remained active", rec["cleanup_error"])
            self.assertFalse(dep._closed)

        # E) Docker Deployment.close() retry after pre-process container cleanup failure sets closed=True.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            dep = manager.Deployment(SimpleNamespace(), SimpleNamespace(), out, "docker_retry_closed")
            dep.container = "evoab-preproc-container"
            dep.container_python = "python3"
            dep.process = None
            attempts = {"n": 0}

            def flaky_remove(name):
                attempts["n"] += 1
                if attempts["n"] == 1:
                    raise RuntimeError("docker rm timed out")

            with (
                patch("evoab.envs.docker.container.remove", side_effect=flaky_remove),
                patch("evoab.envs.docker.container.hand_back"),
            ):
                with self.assertRaisesRegex(RuntimeError, "docker rm timed out"):
                    dep.close()
                rec1 = json.loads((out / "deployment.json").read_text(encoding="utf-8"))
                self.assertFalse(rec1["closed"])
                self.assertFalse(dep._closed)

                dep.close()
                rec2 = json.loads((out / "deployment.json").read_text(encoding="utf-8"))
                self.assertTrue(rec2["closed"])
                self.assertNotIn("cleanup_error", rec2)
                self.assertTrue(dep._closed)

    def test_robot_sim_manifest_missing_file_omits_resolved_host_path(self):
        from unittest.mock import patch
        from evoab.embody.mujoco import manifest

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "secret_host_cfg"
            robots = cfg / "robots"
            robots.mkdir(parents=True)
            (robots / "broken_bot.toml").write_text(
                f'id = "broken_bot"\n'
                f'title = "Broken Bot"\n'
                f'simulator = "mujoco"\n'
                f'robot = "openarm"\n'
                f'[runtime]\npython = "{sys.executable}"\n'
                f'[robot_model]\ncameras = {{ scene = "main" }}\n'
                f'[robot_model.arms.left]\njoints = ["j1"]\nactuators = ["a1"]\nee_site = "ee"\n'
                f'gripper_joints = ["f1"]\ngripper_actuator = "g1"\n'
                f'[[tasks]]\nid = "t1"\ntitle = "Task 1"\nscene_xml = "scenes/does_not_exist.xml"\n'
                f'instruction = "Do task"\n',
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"EVOAB_CONFIG_DIR": str(cfg)}):
                rows = manifest.catalog()
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["id"], "broken_bot")
                self.assertIn("scenes/does_not_exist.xml", rows[0]["error"])
                self.assertNotIn("secret_host_cfg", rows[0]["error"])
                with self.assertRaises(ValueError) as ctx:
                    manifest.load_profile("missing_profile")
                self.assertNotIn("secret_host_cfg", str(ctx.exception))

    def test_robot_sim_finish_evaluator_runs_at_most_once(self):
        import importlib
        import types
        from unittest.mock import patch

        fake_mujoco = types.ModuleType("mujoco")
        fake_mujoco.MjModel = object
        saved_runner = sys.modules.pop("evoab.embody.mujoco.runner", None)
        try:
            with patch.dict(sys.modules, {"mujoco": fake_mujoco}):
                runner = importlib.import_module("evoab.embody.mujoco.runner")

                def make_sim(hook):
                    sim = object.__new__(runner.RobotSimulation)
                    sim.model = object()
                    sim.data = object()
                    sim.steps = 7
                    sim.outcome = None
                    sim._finish_error = None
                    sim.evaluator = hook
                    return sim

                # 1) Raising hook is called once; retry re-raises the cached error without re-invoking hook.
                calls = {"n": 0}

                def boom(model, data, steps):
                    calls["n"] += 1
                    raise RuntimeError("hook failed")

                sim = make_sim(boom)
                with self.assertRaisesRegex(RuntimeError, "hook failed"):
                    sim.finish("done")
                with self.assertRaisesRegex(RuntimeError, "hook failed"):
                    sim.finish("server_shutdown")
                self.assertEqual(calls["n"], 1)

                # 2) Invalid return value is cached as ValueError; retry does not re-invoke hook.
                calls["n"] = 0

                def bad_return(model, data, steps):
                    calls["n"] += 1
                    return "not-a-bool"

                sim2 = make_sim(bad_return)
                with self.assertRaisesRegex(ValueError, "boolean task_success"):
                    sim2.finish("done")
                with self.assertRaisesRegex(ValueError, "boolean task_success"):
                    sim2.finish("server_shutdown")
                self.assertEqual(calls["n"], 1)

                # 3) Valid return value is cached and reused without re-invoking hook.
                calls["n"] = 0

                def ok_hook(model, data, steps):
                    calls["n"] += 1
                    return {"task_success": True, "score": 1.0}

                sim3 = make_sim(ok_hook)
                first = sim3.finish("done")
                second = sim3.finish("server_shutdown")
                self.assertEqual(first, second)
                self.assertTrue(first["task_success"])
                self.assertEqual(calls["n"], 1)

                # 4) Non-JSON measurement value (set) is rejected and cached without re-invoking hook.
                calls["n"] = 0

                def bad_set_hook(model, data, steps):
                    calls["n"] += 1
                    return {"task_success": True, "contact_ids": {1, 2}}

                sim4 = make_sim(bad_set_hook)
                with self.assertRaises(TypeError):
                    sim4.finish("done")
                with self.assertRaises(TypeError):
                    sim4.finish("server_shutdown")
                self.assertEqual(calls["n"], 1)
                self.assertIsNone(sim4.outcome)

                # 5) Non-finite JSON value (NaN / Inf / -Inf) is rejected and cached without re-invoking hook.
                for bad_num in (float("nan"), float("inf"), float("-inf")):
                    calls["n"] = 0

                    def bad_float_hook(model, data, steps, val=bad_num):
                        calls["n"] += 1
                        return {"task_success": True, "error_m": val}

                    sim5 = make_sim(bad_float_hook)
                    with self.assertRaises(ValueError):
                        sim5.finish("done")
                    with self.assertRaises(ValueError):
                        sim5.finish("server_shutdown")
                    self.assertEqual(calls["n"], 1)
                    self.assertIsNone(sim5.outcome)

                # 6) Mixed non-string dict keys that fail sorted JSON archival are rejected and cached.
                calls["n"] = 0

                def bad_key_hook(model, data, steps):
                    calls["n"] += 1
                    return {"task_success": True, 1: "x"}

                sim6 = make_sim(bad_key_hook)
                with self.assertRaises(TypeError):
                    sim6.finish("done")
                with self.assertRaises(TypeError):
                    sim6.finish("server_shutdown")
                self.assertEqual(calls["n"], 1)
                self.assertIsNone(sim6.outcome)
        finally:
            sys.modules.pop("evoab.embody.mujoco.runner", None)
            if saved_runner is not None:
                sys.modules["evoab.embody.mujoco.runner"] = saved_runner

    def test_defer_cancellation_signals_blocks_sigint_during_handler_swap(self):
        import signal
        from unittest.mock import patch
        from evoab.envs.docker import process as proc_mod

        real_signal = signal.signal
        injected = {"done": False}

        def swap_with_mid_sigint(sig, handler):
            prev = real_signal(sig, handler)
            if sig == signal.SIGTERM and not injected["done"]:
                injected["done"] = True
                # First SIGINT arrives after SIGTERM swap but before SIGINT swap completes.
                os.kill(os.getpid(), signal.SIGINT)
            return prev

        with proc_mod.cancellation_signals():
            with patch.object(proc_mod.signal, "signal", side_effect=swap_with_mid_sigint):
                with proc_mod.defer_cancellation_signals():
                    pass
        self.assertTrue(injected["done"])
        self.assertEqual(proc_mod._deferred_signals, 0)

    def test_environment_service_close_drains_artifacts_on_cleanup_failures(self):
        import json
        import threading
        from unittest.mock import patch
        from evoab.envs.protocol.contracts import (
            ArmDescription,
            EnvironmentDescription,
            EpisodeInfo,
            FinishRequest,
            RequestIdentity,
        )
        from evoab.envs.protocol.service import EnvironmentService, ServiceError

        def make_info() -> EpisodeInfo:
            return EpisodeInfo(
                episode_id="ep_shutdown",
                task="fixture task",
                integration="robot_sim",
                environment=EnvironmentDescription(
                    arms=[ArmDescription(name="left", control_frame="base_link",
                                         grasp_site_description="ee", rotation_radius_m=0.05)],
                    control_frequency_hz=20.0,
                    max_episode_steps=100,
                ),
            )

        for mode in (
            "finish_raises_cached_evaluator_error",
            "finish_and_backend_close_both_raise",
            "snapshot_publisher_close_raises",
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                artifacts = ArtifactStore(root / "env")
                write_gate = threading.Event()
                orig_atomic_write = artifacts._atomic_write

                def gated_write(path, data):
                    write_gate.wait(timeout=5)
                    return orig_atomic_write(path, data)

                artifacts._atomic_write = gated_write
                retained_ref = artifacts.put_json({"step": 1, "marker": "must_reach_disk"})
                artifacts.put_bytes(b"ephemeral", "application/octet-stream", retain=False)
                self.assertIsNotNone(artifacts._temporary)
                temp_dir = Path(artifacts._temporary.name)
                self.assertTrue(temp_dir.is_dir())
                retained_path = artifacts.root / artifacts.relative_path(retained_ref["artifact_id"])
                self.assertFalse(retained_path.exists())
                self.assertGreaterEqual(artifacts.status()["pending"], 1)

                state = {"hook_calls": 0, "close_calls": 0, "cached_error": None}

                class FakeBackend:
                    def finish(self, reason, status=None):
                        if mode == "snapshot_publisher_close_raises":
                            state["hook_calls"] += 1
                            return {"task_success": False, "reason": reason}
                        if state["cached_error"] is not None:
                            raise state["cached_error"]
                        state["hook_calls"] += 1
                        err = (
                            ValueError("invalid evaluator json")
                            if mode == "finish_raises_cached_evaluator_error"
                            else RuntimeError("evaluator boom")
                        )
                        state["cached_error"] = err
                        raise err

                    def close(self):
                        state["close_calls"] += 1
                        write_gate.set()
                        if mode == "finish_and_backend_close_both_raise":
                            raise RuntimeError("native close boom")

                service = EnvironmentService(FakeBackend(), make_info(), artifacts)
                real_pub_close = service._snapshot_publisher.close
                try:
                    if mode == "finish_raises_cached_evaluator_error":
                        with self.assertRaisesRegex(ValueError, "invalid evaluator json"):
                            service.finish(
                                RequestIdentity(episode_id="ep_shutdown", request_id="fin1", sequence=1),
                                FinishRequest(reason="done"),
                            )
                        self.assertEqual(state["hook_calls"], 1)
                        self.assertEqual(service.info().lifecycle, "failed")
                        with self.assertRaisesRegex(ValueError, "invalid evaluator json"):
                            service.close("server_shutdown")
                        self.assertEqual(state["hook_calls"], 1)
                        self.assertEqual(state["close_calls"], 1)
                        # Verify real async writer drained and temporary dir cleaned before checking lifecycle.
                        self.assertFalse(artifacts._writer._accepting, "artifacts.close() was skipped on cached finish error")
                        self.assertFalse(artifacts._writer._worker.is_alive())
                        self.assertFalse(temp_dir.exists())
                        self.assertEqual(service.info().lifecycle, "failed")
                        with self.assertRaises(ServiceError) as out_err:
                            service.outcome()
                        self.assertEqual(out_err.exception.code, "not_finished")
                        with self.assertRaises(ServiceError) as closed_err:
                            service.finish(
                                RequestIdentity(episode_id="ep_shutdown", request_id="fin2", sequence=2),
                                FinishRequest(reason="retry"),
                            )
                        self.assertEqual(closed_err.exception.code, "episode_closed")
                        self.assertEqual(state["hook_calls"], 1)
                    elif mode == "finish_and_backend_close_both_raise":
                        with self.assertRaisesRegex(RuntimeError, "evaluator boom"):
                            service.close("server_shutdown")
                        self.assertEqual(state["hook_calls"], 1)
                        self.assertEqual(state["close_calls"], 1)
                        self.assertEqual(service.info().lifecycle, "failed")
                        with self.assertRaises(ServiceError):
                            service.outcome()
                    else:
                        with patch.object(
                            service._snapshot_publisher,
                            "close",
                            side_effect=RuntimeError("snapshot close boom"),
                        ):
                            with self.assertRaisesRegex(RuntimeError, "snapshot close boom"):
                                service.close("server_shutdown")
                        self.assertEqual(state["hook_calls"], 1)
                        self.assertEqual(state["close_calls"], 1)
                        self.assertEqual(service.info().lifecycle, "finished")
                        out = service.outcome()
                        self.assertFalse(out["outcome"]["task_success"])
                        out_path = artifacts.root / artifacts.relative_path(out["artifact"]["artifact_id"])
                        self.assertTrue(out_path.is_file())

                    # Real async artifact writer must have drained to disk and cleaned temporary storage.
                    self.assertFalse(artifacts._writer._accepting)
                    self.assertFalse(artifacts._writer._worker.is_alive())
                    self.assertEqual(artifacts.status()["pending"], 0)
                    self.assertEqual(artifacts.status()["failed"], 0)
                    self.assertTrue(retained_path.is_file())
                    self.assertEqual(
                        json.loads(retained_path.read_text(encoding="utf-8")),
                        {"step": 1, "marker": "must_reach_disk"},
                    )
                    self.assertFalse(temp_dir.exists())
                finally:
                    write_gate.set()
                    real_pub_close()
                    artifacts.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
