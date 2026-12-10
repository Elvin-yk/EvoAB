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

    def test_robot_sim_manifest_discovery_and_invalid_diagnostics(self):
        from unittest.mock import patch
        from evoab.embody.mujoco import manifest

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg"
            robots = cfg / "robots"
            scenes = robots / "scenes"
            scenes.mkdir(parents=True)
            (scenes / "ok.xml").write_text("<mujoco/>", encoding="utf-8")
            (robots / "good_bot.toml").write_text(
                f'id = "good_bot"\n'
                f'title = "Good Bot"\n'
                f'simulator = "mujoco"\n'
                f'robot = "openarm"\n'
                f'[runtime]\npython = "{sys.executable}"\n'
                f'[robot_model]\ncameras = {{ scene = "main" }}\n'
                f'[robot_model.arms.left]\njoints = ["j1"]\nactuators = ["a1"]\nee_site = "ee"\n'
                f'gripper_joints = ["f1"]\ngripper_actuator = "g1"\n'
                f'[[tasks]]\nid = "t1"\ntitle = "Task 1"\nscene_xml = "scenes/ok.xml"\n'
                f'instruction = "Do task"\n',
                encoding="utf-8",
            )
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
                rows = {row["id"]: row for row in manifest.catalog()}
                self.assertEqual(set(rows), {"good_bot", "broken_bot"})
                self.assertIsNone(rows["good_bot"].get("error"))
                self.assertEqual([t["id"] for t in rows["good_bot"]["tasks"]], ["t1"])
                self.assertIn("Missing file", rows["broken_bot"]["error"])
                self.assertIn("scenes/does_not_exist.xml", rows["broken_bot"]["error"])
                profile = manifest.load_profile("good_bot")
                self.assertEqual(profile.id, "good_bot")
                self.assertEqual(profile.task("t1").scene_xml, (scenes / "ok.xml").absolute())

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

    def test_openarm_frame_capsule_guard_and_live_step_pose_rejection(self):
        import math
        from evoab.embody.openarm.self_collision import make_openarm_collision_from_frames, openarm_capsule_links
        from evoab.embody.mujoco.adapter import FixedBaseMuJoCoAdapter
        from evoab.envs.protocol.contracts import ArmCommand, ArmState, EnvironmentState, Pose, PoseCommand

        # 1) Build OpenArm left/right guards from zero-pose pedestal frames without robot_runtime or MuJoCo.
        offsets_l = np.array([
            [0.0, 0.0925, 0.697],
            [0.0, 0.06, 0.0],
            [0.0, 0.0, -0.06625],
            [0.0, 0.0, -0.15375],
            [0.0, 0.0, -0.0955],
            [0.0, 0.0, -0.1205],
            [0.0, 0.0, 0.0],
        ], dtype=float)
        axes_l = np.array([
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
        ], dtype=float)
        positions_l = [
            [0.0, 0.03, 0.697],
            [0.0, 0.0925, 0.697],
            [0.0, 0.1525, 0.697],
            [0.0, 0.1525, 0.63075],
            [0.0, 0.1525, 0.477],
            [0.0, 0.1525, 0.3815],
            [0.0, 0.1525, 0.261],
            [0.0, 0.1525, 0.261],
        ]
        frames_l = {name: (np.array(pos, dtype=float), np.eye(3)) for name, pos in zip(openarm_capsule_links("left"), positions_l, strict=True)}
        guard = make_openarm_collision_from_frames("left", offsets_l, axes_l, frames_l)
        home = [0.0, 0.0, 0.0, math.pi / 2.0, 0.0, 0.0, 0.0]
        self.assertIsNone(guard.check_segment(home, home))
        # Folded self-colliding configuration (clear start -> colliding end).
        q_start = [-0.5, -0.4, 0.0, 2.2, 0.0, 0.0, 0.0]
        q_coll = [-0.5, -0.4, 0.0, 2.6, 0.0, 0.0, 0.0]
        hit = guard.check_segment(q_start, q_coll)
        self.assertIsNotNone(hit)
        self.assertLessEqual(hit.clearance_m, 0.0)

        # Missing frame fails explicitly.
        bad_frames = dict(frames_l)
        bad_frames.pop("openarm_left_link4")
        with self.assertRaisesRegex(ValueError, "openarm_left_link4"):
            make_openarm_collision_from_frames("left", offsets_l, axes_l, bad_frames)

        # 2) FixedBaseMuJoCoAdapter.step_pose rejects colliding step BEFORE any ctrl write or mj_step.
        from types import SimpleNamespace
        fake_adapter = object.__new__(FixedBaseMuJoCoAdapter)
        fake_adapter.outcome = None
        fake_adapter.steps = 0
        fake_adapter.max_steps = 10
        fake_adapter.workspace = {}
        fake_adapter.max_step_m = 0.05
        fake_adapter.max_step_rad = 0.25
        fake_adapter.substeps = 1
        fake_adapter.arms = {
            "left": SimpleNamespace(qpos=np.arange(7), drives=np.arange(7)),
        }
        p0 = Pose(position=(0.2, 0.15, 0.4), quaternion=(1.0, 0.0, 0.0, 0.0))
        p1 = Pose(position=(0.21, 0.15, 0.4), quaternion=(1.0, 0.0, 0.0, 0.0))
        fake_state = EnvironmentState(
            arms={"left": ArmState(control_pose=p0, joints=list(q_start), gripper=0.0, gripper_command=0.0)},
            state_version=0,
            native_steps=0,
        )
        fake_adapter.read_state = lambda: fake_state
        fake_adapter.validate_commands = lambda cmds, mode: None
        fake_adapter._set_gripper_control = lambda ctrl, side, opening: None
        ctrl_buf = np.zeros(7, dtype=float)
        fake_adapter.data = SimpleNamespace(ctrl=ctrl_buf)
        fake_adapter.ik = SimpleNamespace(
            seed_from_joints=lambda j: np.array(j["left"], dtype=float),
            solve=lambda side, pose, seed: np.array(q_coll, dtype=float),
            capsule_guards={"left": guard},
        )
        # Ensure mujoco import does not fail on CPU-only host by stubbing it cleanly for step_pose.
        saved_mj = sys.modules.get("mujoco")
        sys.modules["mujoco"] = SimpleNamespace(mj_step=Mock(side_effect=AssertionError("mj_step must not run")))
        try:
            receipt = fake_adapter.step_pose(PoseCommand(arms={"left": ArmCommand(pose=p1, gripper=0.0)}))
        finally:
            if saved_mj is None:
                sys.modules.pop("mujoco", None)
            else:
                sys.modules["mujoco"] = saved_mj
        self.assertFalse(receipt.accepted)
        self.assertEqual(receipt.execution_outcome, "none")
        self.assertEqual(receipt.diagnostics["reason"], "self_collision")
        np.testing.assert_array_equal(ctrl_buf, np.zeros(7, dtype=float))

    def test_snapshot_publisher_close_timeout_unknown_lifecycle_and_async_sink_safety(self):
        import threading
        from evoab.envs.protocol.contracts import (
            ArmCommand, ArmDescription, ArmState, CameraDescription, EnvironmentDescription,
            EnvironmentState, EpisodeInfo, Pose, PoseCommand, RequestIdentity, StepReceipt, StepRequest,
        )
        from evoab.envs.protocol.service import EnvironmentService, _SnapshotPublisher
        from evoab.records.telemetry.model import MetricRecord
        from evoab.records.telemetry.sinks import AsyncSink

        # 1) _SnapshotPublisher.close(timeout_s=...) must not hang when a camera capture blocks.
        entered = threading.Event()
        release = threading.Event()
        errors: list[str | None] = []
        pub = _SnapshotPublisher(on_error=errors.append, max_pending=1)
        self.assertTrue(pub.submit(lambda: (entered.set(), release.wait(timeout=5.0))))
        self.assertTrue(entered.wait(timeout=2.0))
        # Queue is now full (1 pending) while worker is busy -> 2nd pending succeeds, 3rd returns False.
        self.assertTrue(pub.submit(lambda: None))
        self.assertFalse(pub.submit(lambda: None))
        pub.close(timeout_s=0.05)
        release.set()
        self.assertTrue(any(e and "did not stop" in e for e in errors), errors)

        # 2) EnvironmentService._run transitions lifecycle to "failed" on execution_outcome="unknown".
        p0 = Pose(position=(0.2, 0.0, 0.3), quaternion=(1.0, 0.0, 0.0, 0.0))
        st = EnvironmentState(
            arms={"arm": ArmState(control_pose=p0, joints=[0.0], gripper=0.0, gripper_command=0.0)},
            state_version=0, native_steps=0,
        )
        desc = EnvironmentDescription(
            arms=[ArmDescription(name="arm", control_frame="world", grasp_site_description="tip",
                                 rotation_radius_m=0.1, joint_names=["j1"])],
            cameras=[], control_frequency_hz=10, max_episode_steps=10,
        )

        class _UnknownBackend:
            description = desc
            def read_state(self): return st
            def step_pose(self, _cmd):
                return StepReceipt(accepted=False, state=st, execution_outcome="unknown", diagnostics={"reason": "lost_ack"})
            def step_joints(self, _cmd): raise AssertionError
            def step_native(self, _cmd): raise AssertionError
            def validate_commands(self, _cmds, _mode): return None
            def preview_joints(self, _cmds): raise AssertionError
            def capture(self, cameras=None, *, high_resolution=False): raise AssertionError
            def finish(self, reason, status=None): return {"task_success": False}
            def close(self): return None

        artifacts = Mock()
        artifacts.root = None
        artifacts.put_json.return_value = {"artifact_id": "a1", "media_type": "application/json"}
        info = EpisodeInfo(episode_id="ep-unk", task="t", integration="fake", environment=desc, capabilities=["pose"])
        svc = EnvironmentService(_UnknownBackend(), info, artifacts)
        self.addCleanup(svc.close)
        reply = svc.step(
            RequestIdentity(episode_id="ep-unk", request_id="r1", sequence=1),
            StepRequest(command=PoseCommand(arms={"arm": ArmCommand(pose=p0, gripper=0.0)}), expected_state_version=0),
        )
        self.assertEqual(reply["execution_status"], "unknown")
        self.assertEqual(svc.info().lifecycle, "failed")

        # 3) AsyncSink survives emit() exceptions and closes cleanly even when the queue is full.
        class _FailingSink:
            def __init__(self):
                self.closed = False
            def emit(self, _record):
                raise OSError("disk full")
            def close(self):
                self.closed = True

        inner = _FailingSink()
        async_sink = AsyncSink(inner, capacity=2)
        for i in range(10):
            async_sink.emit(MetricRecord(name="m", wall_ns=i, values={"v": i}))
        async_sink.close(timeout_s=2.0)
        self.assertTrue(inner.closed)
        self.assertGreater(async_sink.errors, 0)

        # 4) AsyncSink.close(timeout_s=...) skips inner.close() if drain thread is still blocked.
        sink_entered = threading.Event()
        sink_release = threading.Event()

        class _HangingSink:
            def __init__(self):
                self.closed = False
            def emit(self, _record):
                sink_entered.set()
                sink_release.wait(timeout=5.0)
            def close(self):
                self.closed = True

        hanging = _HangingSink()
        hanging_async = AsyncSink(hanging, capacity=2)
        hanging_async.emit(MetricRecord(name="m", wall_ns=1, values={"v": 1}))
        self.assertTrue(sink_entered.wait(timeout=2.0))
        hanging_async.close(timeout_s=0.05)
        self.assertFalse(hanging.closed)
        sink_release.set()

        # 5) _on_step skips superseded non-terminal live camera captures via shared helper.
        capture_versions: list[int] = []
        cap_entered = threading.Event()
        cap_release = threading.Event()

        def _capture_live(_cams):
            if not capture_versions:
                capture_versions.append(1)
                cap_entered.set()
                cap_release.wait(timeout=5.0)
            else:
                capture_versions.append(2)
            return 0.0, {}

        svc2 = EnvironmentService(_UnknownBackend(), info, artifacts)
        self.addCleanup(svc2.close)
        svc2._image_stride = None
        svc2._info = svc2._info.model_copy(update={
            "environment": svc2._info.environment.model_copy(update={"observation_interval_steps": 1})
        })
        svc2._capture_cameras = _capture_live
        st1 = st.model_copy(update={"state_version": 1, "native_steps": 1, "ended": False})
        st2 = st.model_copy(update={"state_version": 2, "native_steps": 2, "ended": False})
        st3 = st.model_copy(update={"state_version": 3, "native_steps": 3, "ended": False})
        svc2._on_step(st1)
        self.assertTrue(cap_entered.wait(timeout=2.0))
        svc2._on_step(st2)  # queued while v1 blocks; superseded by v3 before executing
        svc2._on_step(st3)
        cap_release.set()
        svc2._snapshot_publisher.close(timeout_s=2.0)
        self.assertEqual(len(capture_versions), 2)

        # 6) R1LiteHardware.step_pose respects config.kinematics.capsule_self_collision (True vs False).
        from types import SimpleNamespace
        from evoab.embody.r1_lite.adapter import R1LiteHardware
        from evoab.envs.protocol.contracts import PosePathFailure

        for enabled in (True, False):
            hw = object.__new__(R1LiteHardware)
            hw.fault = None
            hw.outcome = None
            hw.steps = 0
            hw.state_version = 0
            hw.gripper_targets = {"left": 0.0, "right": 0.0}
            hw._sent_grippers = {"left", "right"}
            hw.config = SimpleNamespace(
                allow_motion=True, max_episode_steps=10, max_step_m=0.1, max_step_rad=0.5,
                workspace={}, frame_id="torso_link3",
                kinematics=SimpleNamespace(capsule_self_collision=enabled),
            )
            p_cur = Pose(position=(0.2, 0.2, 0.3), quaternion=(1.0, 0.0, 0.0, 0.0))
            hw.feedback = SimpleNamespace(
                arms={
                    "left": SimpleNamespace(pose=p_cur, joints=[0.0] * 6, gripper=0.0),
                    "right": SimpleNamespace(pose=p_cur, joints=[0.0] * 6, gripper=0.0),
                },
            )
            hw.validate_commands = lambda _cmds, _mode: None
            hw._refresh_feedback = lambda: hw.feedback
            hw._kinematics_seed = lambda _fb: np.zeros(12)
            hw._state = lambda: EnvironmentState(
                arms={"left": ArmState(control_pose=p_cur, joints=[0.0] * 6, gripper=0.0, gripper_command=0.0)},
                state_version=hw.state_version, native_steps=hw.steps,
            )
            seen_flags: list[bool] = []

            def _check_path(_wps, _seed, _poses, *, check_self_collision=True):
                seen_flags.append(check_self_collision)
                if check_self_collision:
                    return PosePathFailure(
                        arm="left", waypoint_index=0, reason="self_collision",
                        collision_links=("l1", "l5"), collision_clearance_m=-0.01, segment_fraction=1.0,
                    )
                return None

            hw._ik = SimpleNamespace(check_path=_check_path)
            hw.transport = SimpleNamespace(request=Mock(return_value={"ok": True}))
            hw._decode = lambda _raw: hw.feedback
            rec = hw.step_pose(PoseCommand(arms={"left": ArmCommand(pose=p_cur, gripper=0.0)}))
            self.assertEqual(seen_flags, [enabled])
            step_calls = [c for c in hw.transport.request.call_args_list if c.args and c.args[0] == "step"]
            if enabled:
                self.assertFalse(rec.accepted)
                self.assertEqual(rec.execution_outcome, "none")
                self.assertEqual(rec.diagnostics["reason"], "self_collision")
                self.assertEqual(step_calls, [])
            else:
                self.assertTrue(rec.accepted)
                self.assertEqual(len(step_calls), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
