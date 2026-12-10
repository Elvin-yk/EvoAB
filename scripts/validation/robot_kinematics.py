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


def _write_r1_hardware_fixture_urdf(root: Path) -> Path:
    """Create a 6-DOF dual-arm R1 Lite fixture URDF matching its joint names and Z-Y-Y-Y-Z-X axes."""
    lines = [
        '<robot name="r1_lite_fixture">',
        '  <link name="base_link"/>',
        '  <link name="torso_link3"/>',
        '  <joint name="torso_mount" type="fixed">'
        '<parent link="base_link"/><child link="torso_link3"/>'
        '<origin xyz="0.14 0.0 0.38" rpy="0 0 0"/></joint>',
    ]
    for side, y_sign in (("left", 1.0), ("right", -1.0)):
        base_arm = f"{side}_arm_base_link"
        lines.append(f'  <link name="{base_arm}"/>')
        lines.append(
            f'  <joint name="{side}_arm_base_joint" type="fixed">'
            f'<parent link="torso_link3"/><child link="{base_arm}"/>'
            f'<origin xyz="0 {y_sign * 0.28:.4f} 0.12" rpy="0 0 0"/></joint>'
        )
        specs = (
            (1, "0 0 0.08", "0 0 1", -2.8798, 2.8798),
            (2, f"0 {y_sign * 0.03:.4f} 0.05", "0 1 0", 0.0, 3.1416),
            (3, "0.26 0 0", "0 1 0", -3.3161, 0.0),
            (4, "0.24 0 0", "0 1 0", -1.5708, 1.5708),
            (5, "0.06 0 0", "0 0 1", -1.5708, 1.5708),
            (6, "0.05 0 0", "1 0 0", -2.8798, 2.8798),
        )
        parent = base_arm
        for idx, xyz, axis, lower, upper in specs:
            link = f"{side}_arm_link{idx}"
            lines.append(f'  <link name="{link}"/>')
            lines.append(
                f'  <joint name="{side}_arm_joint{idx}" type="revolute">'
                f'<parent link="{parent}"/><child link="{link}"/>'
                f'<origin xyz="{xyz}" rpy="0 0 0"/>'
                f'<axis xyz="{axis}"/>'
                f'<limit lower="{lower}" upper="{upper}" effort="50" velocity="3"/>'
                f'</joint>'
            )
            parent = link
        tip = f"{side}_gripper_link"
        lines.append(f'  <link name="{tip}"/>')
        lines.append(
            f'  <joint name="{side}_gripper_mount" type="fixed">'
            f'<parent link="{parent}"/><child link="{tip}"/>'
            f'<origin xyz="0.06 0 0" rpy="0 0 0"/></joint>'
        )
    lines.append("</robot>")
    path = root / "r1_lite_fixture.urdf"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class _MockGalaxeaTransport:
    """Offline Galaxea ROS worker transport for joint-position plan execution checks."""

    def __init__(self, kin: PosePathIK, seed: np.ndarray, *, frame_id: str = "base_link"):
        self.kin = kin
        self.seed = seed.copy()
        self.frame_id = frame_id
        self.gripper_mm = {"left": 80.0, "right": 80.0}
        self.joint_velocities: dict[str, list[float] | None] = {"left": [0.0] * 6, "right": [0.0] * 6}
        self.pose_offsets: dict[str, np.ndarray] = {}
        self.joint_control_ready = True
        self.submissions: list[dict] = []
        self.reads: list[bool] = []
        self.read_payloads: list[dict] = []
        self.step_hook = None
        self.read_hook = None
        self._now = 100.0

    def request(self, operation: str, **payload) -> dict:
        if operation == "control_mode":
            return {
                "end_effector_control": {
                    "end_effector_control.enable": not self.joint_control_ready,
                    "end_effector_control.enable_left_ee": not self.joint_control_ready,
                    "end_effector_control.enable_right_ee": False,
                },
                "joint_control_ready": self.joint_control_ready,
            }
        if operation == "step":
            self.submissions.append(payload)
            for side, target in payload["targets"].items():
                assert "joints" in target and "pose" not in target, "Expected joint-position target only"
                self.seed[self.kin.arms[side].qpos] = np.asarray(target["joints"], dtype=float)
                if target["send_gripper"]:
                    self.gripper_mm[side] = 100.0 * float(target["gripper"])
            if self.step_hook is not None:
                self.step_hook(len(self.submissions), payload, self)
        elif operation == "read":
            self.reads.append(bool(payload.get("fresh", False)))
            self.read_payloads.append(dict(payload))
            if self.read_hook is not None:
                self.read_hook(len(self.reads), bool(payload.get("fresh", False)), self)
        else:
            raise AssertionError(f"Unexpected transport operation {operation!r}")
        self._now += 0.1
        poses = self.kin.poses(self.seed)
        arms = {}
        for side, pose in poses.items():
            if side in self.pose_offsets:
                pose = Pose(position=tuple(np.asarray(pose.position) + self.pose_offsets[side]),
                            quaternion=pose.quaternion)
            vel = self.joint_velocities[side]
            arms[side] = {
                "pose": pose.model_dump(),
                "frame_id": self.frame_id,
                "joints": self.seed[self.kin.arms[side].qpos].tolist(),
                "gripper_mm": self.gripper_mm[side],
                "joint_velocities": list(vel) if vel is not None else None,
            }
        return {"captured_at": self._now, "arms": arms}

    def close(self) -> None:
        pass


class R1LitePlannedJointExecutionChecks(unittest.TestCase):
    """Offline acceptance checks for Issue #112: R1 Lite checked joint trajectory execution."""

    HOME = {"left": [0.0, 1.0, -1.4, 0.0, 0.4, 0.0], "right": [0.0, 1.0, -1.4, 0.0, 0.4, 0.0]}

    def _build_stack(
        self,
        root: Path,
        *,
        episode_id: str = "r1-ep-1",
        left_joints=None,
        right_joints=None,
        guards: IKGuards | None = None,
        configured: bool = True,
        max_joint_vel_rad_s: float = 0.5,
        plan_start_joint_tolerance_rad: float = 0.02,
        joint_tracking_tolerance_rad: float = 0.10,
        urdf: Path | None = None,
        base_link: str = "base_link",
    ):
        from evoab.embody.kinematics import load_urdf_kinematics
        from evoab.embody.r1_lite.adapter import HardwareConfig, R1LiteHardware
        from evoab.embody.r1_lite.interface import ARMS, arm_joints
        from evoab.envs.protocol.contracts import ActionReply, EpisodeInfo, RequestIdentity, StepRequest
        from evoab.envs.protocol.service import EnvironmentService
        from evoab.tools.gripper.provider import CHECK_MOVE_FEASIBILITY, GripperTools

        urdf_path = urdf or _write_r1_hardware_fixture_urdf(root)
        tips = {side: f"{side}_gripper_link" for side in ARMS}
        names = {side: arm_joints(side) for side in ARMS}
        policy = guards or IKGuards(min_jacobian_ratio=0.001)
        kin = load_urdf_kinematics(urdf_path, base_link, tips, names, policy)
        seed = kin.seed_from_joints({
            "left": self.HOME["left"] if left_joints is None else left_joints,
            "right": self.HOME["right"] if right_joints is None else right_joints,
        })
        sdk = _MockGalaxeaTransport(kin, seed, frame_id=base_link)
        cfg = HardwareConfig(
            sdk_version="2.5.0",
            frame_id=base_link,
            max_joint_vel_rad_s=max_joint_vel_rad_s,
            plan_start_joint_tolerance_rad=plan_start_joint_tolerance_rad,
            joint_tracking_tolerance_rad=joint_tracking_tolerance_rad,
            kinematics=(
                {"urdf": urdf_path, "base_link": base_link, "tip_links": tips, "guards": policy}
                if configured else None
            ),
        )
        hw = R1LiteHardware(sdk, cfg, episode_id=episode_id, task="test", instruction="test")
        artifacts = Mock()
        artifacts.root = None
        artifacts.put_json.return_value = {"artifact_id": "trace.json", "media_type": "application/json"}
        artifacts.close.return_value = None
        info = EpisodeInfo(
            episode_id=episode_id, task="test", integration="r1_lite",
            environment=hw.description.model_copy(update={"cameras": []}),
            capabilities=["pose", "published_observations"],
        )
        service = EnvironmentService(hw, info, artifacts)
        self.addCleanup(service.close)

        client = Mock(uncertain=False)
        client.info = service.info()
        client.record.return_value = {"state": hw.read_state().model_dump()}
        client.measure_state.side_effect = service.measure_state
        client.check_pose_path.side_effect = service.check_pose_path

        def send_step(request: StepRequest) -> ActionReply:
            seq = service.info().next_sequence
            identity = RequestIdentity(episode_id=episode_id, request_id=f"step-{seq}", sequence=seq)
            return ActionReply.model_validate(service.step(identity, request))

        client.step.side_effect = send_step
        episode = Episode(client, service.info(), root, artifacts=artifacts)
        tools = GripperTools(episode, names=("move", CHECK_MOVE_FEASIBILITY))
        return kin, sdk, hw, service, episode, tools

    @staticmethod
    def _pose6(pose: Pose) -> list[float]:
        from evoab.envs.protocol.pose import quaternion_to_rpy
        return [*pose.position, *quaternion_to_rpy(pose.quaternion).tolist()]

    def test_select_checked_plan_among_two_paths_and_keep_standalone_move(self):
        from evoab.envs.protocol.contracts import (
            PLANNED_JOINT_EXECUTION, PlanCommand, PosePathCheckRequest, RequestIdentity, StepRequest,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kin, sdk, hw, service, episode, tools = self._build_stack(root, max_joint_vel_rad_s=1.0)
            self.assertIn(PLANNED_JOINT_EXECUTION, service.info().capabilities)
            schemas = {tool.name: tool.spec["input_schema"] for tool in tools.get_tools()}
            self.assertIn("plan_id", schemas["move"]["properties"])
            self.assertNotIn("plan_id", schemas["check_move_feasibility"]["properties"])

            # 1. Check two different via-waypoint paths to the EXACT SAME goal pose; select path A.
            start_meas = service.measure_state()
            p_left = start_meas.state.arms["left"].control_pose
            p_right = start_meas.state.arms["right"].control_pose
            goal_left = Pose(position=tuple(np.asarray(p_left.position) + [0.02, 0.0, 0.0]),
                             quaternion=p_left.quaternion)
            via_high = Pose(position=tuple(np.asarray(p_left.position) + [0.01, 0.0, 0.015]),
                            quaternion=p_left.quaternion)
            via_low = Pose(position=tuple(np.asarray(p_left.position) + [0.01, 0.0, -0.015]),
                           quaternion=p_left.quaternion)
            reply_high = service.check_pose_path(PosePathCheckRequest(
                start=start_meas, waypoints=[{"left": via_high, "right": p_right}, {"left": goal_left, "right": p_right}],
            ))
            reply_low = service.check_pose_path(PosePathCheckRequest(
                start=start_meas, waypoints=[{"left": via_low, "right": p_right}, {"left": goal_left, "right": p_right}],
            ))
            self.assertIsNone(reply_high.failure)
            self.assertIsNone(reply_low.failure)
            self.assertIsNotNone(reply_high.plan_id)
            self.assertIsNotNone(reply_low.plan_id)
            self.assertNotEqual(reply_high.plan_id, reply_low.plan_id)
            expected_high_via = list(hw._plans[reply_high.plan_id].waypoints[0]["left"])
            expected_low_via = list(hw._plans[reply_low.plan_id].waypoints[0]["left"])
            self.assertFalse(np.allclose(expected_high_via, expected_low_via, atol=1e-3))

            out = tools.move(plan_id=reply_high.plan_id)
            self.assertTrue(out.success)
            self.assertTrue(out.action.complete)
            self.assertEqual(out.extra["feedback"]["plan_id"], reply_high.plan_id)
            dispatched_left = [sub["targets"]["left"]["joints"] for sub in sdk.submissions]
            self.assertTrue(any(np.allclose(q, expected_high_via, atol=1e-6) for q in dispatched_left))
            self.assertFalse(any(np.allclose(q, expected_low_via, atol=1e-3) for q in dispatched_left))

            # 2. Through GripperTools: check two profiles to same goal, verify budget-exhausted returns NO plan_id.
            cur = hw.read_state().arms["left"].control_pose
            goal2 = Pose(position=tuple(np.asarray(cur.position) + [0.025, 0.0, 0.0]), quaternion=cur.quaternion)
            target_arg = [{"arm": "left", "pose": self._pose6(goal2)}]
            exhausted = tools.check_move_feasibility(targets=target_arg, profile="precision", max_steps=1)
            self.assertFalse(exhausted.extra["kinematically_feasible"])
            self.assertEqual(exhausted.extra["failure"]["reason"], "step_budget_exhausted")
            self.assertNotIn("plan_id", exhausted.extra)

            c_std = tools.check_move_feasibility(targets=target_arg, profile="standard")
            c_prec = tools.check_move_feasibility(targets=target_arg, profile="precision")
            self.assertTrue(c_std.extra["kinematically_feasible"] and c_prec.extra["kinematically_feasible"])
            self.assertNotEqual(c_std.extra["plan_id"], c_prec.extra["plan_id"])
            self.assertLess(c_std.extra["solved_waypoints"], c_prec.extra["solved_waypoints"])
            out_std = tools.move(plan_id=c_std.extra["plan_id"])
            self.assertTrue(out_std.action.complete)
            self.assertEqual(out_std.extra["feedback"]["progress"]["total_waypoints"], c_std.extra["solved_waypoints"])

            # 3. Standalone move (pose target & stationary gripper) remains available in V1.
            cur2 = hw.read_state().arms["left"].control_pose
            goal3 = Pose(position=tuple(np.asarray(cur2.position) + [0.01, 0.0, 0.0]), quaternion=cur2.quaternion)
            standalone = tools.move(targets=[{"arm": "left", "pose": self._pose6(goal3)}], profile="standard")
            self.assertTrue(standalone.success)
            self.assertTrue(standalone.action.complete)
            grasp = tools.move(targets=[{"arm": "left", "gripper": "close"}], steps=2)
            self.assertTrue(grasp.success)
            self.assertAlmostEqual(sdk.gripper_mm["left"], 0.0, places=5)

    def test_validate_before_dispatch_refuses_with_zero_motion(self):
        from evoab.envs.protocol.contracts import PLANNED_JOINT_EXECUTION, PlanCommand, RequestRejected

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # 1. Uncalibrated hardware (kinematics=None) advertises no plan execution and refuses direct step_plan.
            _, sdk_uncal, hw_uncal, svc_uncal, _, tools_uncal = self._build_stack(
                root, episode_id="ep-uncal", configured=False,
            )
            self.assertNotIn(PLANNED_JOINT_EXECUTION, svc_uncal.info().capabilities)
            uncal_schemas = {tool.name: tool.spec["input_schema"] for tool in tools_uncal.get_tools()}
            self.assertNotIn("plan_id", uncal_schemas["move"]["properties"])
            receipt = hw_uncal.step_plan(PlanCommand(plan_id="plan-00000000-0001-abcdef"))
            self.assertFalse(receipt.accepted)
            self.assertEqual((receipt.execution_outcome, receipt.diagnostics["reason"]),
                             ("none", "kinematics_uncalibrated"))
            self.assertEqual(len(sdk_uncal.submissions), 0)
            with self.assertRaisesRegex(RequestRejected, "not supported"):
                tools_uncal.move(plan_id="plan-00000000-0001-abcdef")

            # 2. Calibrated hardware validates mode, FK calibration, plan_id, episode ownership, start joints.
            kin, sdk, hw, _, _, tools = self._build_stack(root, episode_id="ep-main", plan_start_joint_tolerance_rad=0.02)
            _, _, _, _, _, tools_other = self._build_stack(root, episode_id="ep-other")
            cur = hw.read_state().arms["left"].control_pose
            goal = Pose(position=tuple(np.asarray(cur.position) + [0.015, 0.0, 0.0]), quaternion=cur.quaternion)
            checked = tools.check_move_feasibility(targets=[{"arm": "left", "pose": self._pose6(goal)}])
            plan_id = checked.extra["plan_id"]

            # Mutual exclusivity with targets / options.
            with self.assertRaisesRegex(RequestRejected, "on its own"):
                tools.move(plan_id=plan_id, targets=[{"arm": "left"}])
            with self.assertRaisesRegex(RequestRejected, "does not accept plan_id"):
                tools.check_move_feasibility(plan_id=plan_id)

            # Controller not in joint mode.
            sdk.joint_control_ready = False
            out = tools.move(plan_id=plan_id)
            self.assertEqual((out.extra["feedback"]["reason"], out.extra["feedback"]["no_execution"]),
                             ("controller_not_in_joint_mode", True))
            self.assertEqual(out.action.executed, "none")
            self.assertEqual(len(sdk.submissions), 0)
            sdk.joint_control_ready = True

            # Live FK calibration mismatch before dispatch.
            sdk.pose_offsets["left"] = np.array([0.02, 0.0, 0.0])
            out = tools.move(plan_id=plan_id)
            self.assertEqual(out.extra["feedback"]["reason"], "kinematics_uncalibrated")
            self.assertEqual(len(sdk.submissions), 0)
            sdk.pose_offsets.clear()

            # Invalid / unknown plan_id.
            out = tools.move(plan_id="plan-does-not-exist")
            self.assertEqual(out.extra["feedback"]["reason"], "invalid_plan")
            self.assertEqual(len(sdk.submissions), 0)

            # Plan belonging to another episode.
            out_other = tools_other.move(plan_id=plan_id)
            self.assertEqual(out_other.extra["feedback"]["reason"], "plan_episode_mismatch")
            self.assertEqual(out_other.action.executed, "none")

            # Start joints drifted beyond configured tolerance.
            saved_seed = sdk.seed.copy()
            sdk.seed[kin.arms["left"].qpos[0]] += 0.05
            out_drift = tools.move(plan_id=plan_id)
            fb_drift = out_drift.extra["feedback"]
            self.assertEqual((fb_drift["reason"], fb_drift["no_execution"], fb_drift["diverged_arm"]),
                             ("start_joint_mismatch", True, "left"))
            self.assertEqual(fb_drift["exceeded_joint_indices"], [0])
            self.assertIn("expected_joints", fb_drift)
            self.assertIn("measured_joints", fb_drift)
            self.assertEqual(len(sdk.submissions), 0)

            # Restore start within tolerance, execute once, then verify replay is refused.
            sdk.seed = saved_seed
            ok = tools.move(plan_id=plan_id)
            self.assertTrue(ok.action.complete)
            sent_count = len(sdk.submissions)
            replay = tools.move(plan_id=plan_id)
            self.assertEqual(replay.extra["feedback"]["reason"], "plan_already_executed")
            self.assertEqual(len(sdk.submissions), sent_count)

    def test_track_saved_trajectory_interpolation_speed_held_arms_grippers_and_zero_ik(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kin, sdk, hw, _, _, tools = self._build_stack(root, max_joint_vel_rad_s=0.25)
            start_left_q = list(hw.read_state().arms["left"].joints)
            start_right_q = list(hw.read_state().arms["right"].joints)
            cur = hw.read_state().arms["left"].control_pose
            goal = Pose(position=tuple(np.asarray(cur.position) + [0.04, 0.0, 0.02]), quaternion=cur.quaternion)
            checked = tools.check_move_feasibility(
                targets=[{"arm": "left", "pose": self._pose6(goal), "gripper": 0.25}],
                profile="standard",
            )
            plan_id = checked.extra["plan_id"]
            stored = hw._plans[plan_id]
            stored_left_waypoints = [list(wp["left"]) for wp in stored.waypoints]
            self.assertEqual(stored.held_arms, ("right",))
            self.assertEqual(stored.grippers, {"left": 0.25})

            # Planned execution must make ZERO IK calls.
            with patch.object(hw._ik, "solve", side_effect=AssertionError("solve must not be called")), \
                 patch.object(hw._ik, "check_path", side_effect=AssertionError("check_path must not be called")), \
                 patch.object(hw._ik, "solve_path", side_effect=AssertionError("solve_path must not be called")):
                out = tools.move(plan_id=plan_id)

            self.assertTrue(out.success)
            self.assertTrue(out.action.complete)
            self.assertTrue(out.extra["feedback"]["stop_confirmed"])
            self.assertGreater(len(sdk.submissions), len(stored_left_waypoints),
                               "Expected velocity-bounded interpolation between waypoints")

            max_tick_delta = 0.25 * hw.config.control_period_s
            prev_left = np.asarray(start_left_q, dtype=float)
            wp_cursor = 0
            for idx, sub in enumerate(sdk.submissions):
                self.assertEqual(sub["max_joint_vel_rad_s"], 0.25)
                left_q = np.asarray(sub["targets"]["left"]["joints"], dtype=float)
                right_q = np.asarray(sub["targets"]["right"]["joints"], dtype=float)
                # Speed limit per control tick.
                self.assertLessEqual(float(np.max(np.abs(left_q - prev_left))), max_tick_delta + 1e-9)
                # Held arm stays at its verified start joints.
                np.testing.assert_allclose(right_q, start_right_q, atol=1e-9)
                # Explicit gripper command sent once on left; right gripper preserved untouched.
                self.assertEqual(sub["targets"]["left"]["send_gripper"], idx == 0)
                self.assertAlmostEqual(sub["targets"]["left"]["gripper"], 0.25)
                self.assertFalse(sub["targets"]["right"]["send_gripper"])
                if wp_cursor < len(stored_left_waypoints) and np.allclose(left_q, stored_left_waypoints[wp_cursor], atol=1e-9):
                    wp_cursor += 1
                prev_left = left_q
            self.assertEqual(wp_cursor, len(stored_left_waypoints),
                             "Every stored waypoint must be hit in exact order")

    def test_stop_and_report_divergence_confirmed_and_unconfirmed(self):
        for drift_after_stop, expected_confirmed in ((False, True), (True, False)):
            with self.subTest(stop_confirmed=expected_confirmed), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                kin, sdk, hw, _, _, tools = self._build_stack(
                    root, max_joint_vel_rad_s=0.5, joint_tracking_tolerance_rad=0.08,
                )
                cur = hw.read_state().arms["left"].control_pose
                goal = Pose(position=tuple(np.asarray(cur.position) + [0.05, 0.0, 0.0]), quaternion=cur.quaternion)
                checked = tools.check_move_feasibility(
                    targets=[{"arm": "left", "pose": self._pose6(goal)}], profile="precision",
                )
                plan_id = checked.extra["plan_id"]
                total_waypoints = checked.extra["solved_waypoints"]
                self.assertGreaterEqual(total_waypoints, 4)

                diverged = False

                def inject_divergence(step_num, _payload, transport):
                    nonlocal diverged
                    if step_num == 2:
                        transport.seed[kin.arms["left"].qpos[2]] += 0.18
                        diverged = True

                def inject_post_stop_drift(_read_num, fresh, transport):
                    if drift_after_stop and diverged and fresh:
                        transport.seed[kin.arms["left"].qpos[2]] += 0.03
                        transport.joint_velocities["left"] = [0.0, 0.0, 0.25, 0.0, 0.0, 0.0]

                sdk.step_hook = inject_divergence
                sdk.read_hook = inject_post_stop_drift

                out = tools.move(plan_id=plan_id)
                fb = out.extra["feedback"]
                # Controller stopped immediately on step 2, published a hold target at measured joints,
                # waited >= control_period_s for settle confirmation, and withheld remaining waypoints.
                self.assertEqual(len(sdk.submissions), 3)
                hold_cmd = sdk.submissions[2]["targets"]
                for side in ("left", "right"):
                    np.testing.assert_allclose(hold_cmd[side]["joints"], fb["measured_joints"][side], atol=1e-4)
                    self.assertFalse(hold_cmd[side]["send_gripper"])
                self.assertGreaterEqual(sdk.read_payloads[-1].get("min_wait_s", 0.0), hw.config.control_period_s)
                self.assertEqual(fb["plan_id"], plan_id)
                self.assertEqual(fb["reason"], "joint_tracking_diverged")
                self.assertEqual(fb["stop_reason"], "tracking_interrupted")
                self.assertEqual(fb["diverged_arm"], "left")
                self.assertEqual(fb["exceeded_joint_indices"], [2])
                self.assertEqual(fb["progress"]["steps_executed"], 2)
                self.assertGreater(fb["progress"]["total_steps"], 2)
                self.assertEqual(fb["progress"]["total_waypoints"], total_waypoints)
                self.assertIn("stopped_waypoint_index", fb["progress"])
                self.assertIn("expected_joints", fb)
                self.assertIn("measured_joints", fb)
                self.assertGreater(
                    abs(fb["measured_joints"]["left"][2] - fb["expected_joints"]["left"][2]), 0.15,
                )
                self.assertIs(fb["stop_confirmed"], expected_confirmed)
                self.assertFalse(out.action.complete)
                self.assertEqual(out.action.executed, "some")
                self.assertIs(out.action.stopped, expected_confirmed)
                self.assertFalse(out.action.operator_required)

    def test_ros2_worker_publishes_speed_limited_joints_and_checks_moca_mode(self):
        program = """
import json, sys, types
from types import SimpleNamespace

# Stub minimal ROS 2 modules to verify ros2_worker.SDK offline without ROS installed.
rclpy = types.ModuleType("rclpy")
rclpy.ok = lambda: True
rclpy.spin_once = lambda *a, **k: None
rclpy.spin_until_future_complete = lambda node, fut, timeout_sec=2.0: None
class _QoS:
    def __init__(self, **kw): self.kw = kw
qos_mod = types.ModuleType("rclpy.qos")
qos_mod.QoSProfile = _QoS
qos_mod.DurabilityPolicy = SimpleNamespace(VOLATILE=1)
qos_mod.ReliabilityPolicy = SimpleNamespace(BEST_EFFORT=1)

class _Msg:
    def __init__(self):
        self.header = SimpleNamespace(stamp=None, frame_id="")
        self.position = []
        self.velocity = []
        self.pose = SimpleNamespace(position=SimpleNamespace(x=0,y=0,z=0), orientation=SimpleNamespace(x=0,y=0,z=0,w=1))
        self.data = b""

geom = types.ModuleType("geometry_msgs")
geom_msg = types.ModuleType("geometry_msgs.msg")
geom_msg.PoseStamped = _Msg
sens = types.ModuleType("sensor_msgs")
sens_msg = types.ModuleType("sensor_msgs.msg")
sens_msg.CompressedImage = _Msg
sens_msg.JointState = _Msg
rcli = types.ModuleType("rcl_interfaces")
rcli_msg = types.ModuleType("rcl_interfaces.msg")
rcli_msg.ParameterType = SimpleNamespace(PARAMETER_BOOL=1)
rcli_srv = types.ModuleType("rcl_interfaces.srv")
class _GetParams:
    class Request:
        def __init__(self): self.names = []
rcli_srv.GetParameters = _GetParams

published = []
mode_values = [False, False, False]

class _Pub:
    def __init__(self, topic): self.topic = topic
    def get_subscription_count(self): return 1
    def publish(self, msg): published.append((self.topic, list(msg.position), list(msg.velocity)))

class _Client:
    def wait_for_service(self, timeout_sec=2.0): return True
    def call_async(self, req):
        res = SimpleNamespace(values=[SimpleNamespace(type=1, bool_value=v) for v in mode_values])
        return SimpleNamespace(done=lambda: True, result=lambda: res)

class _Node:
    def create_subscription(self, *a, **k): return None
    def create_publisher(self, kind, topic, depth): return _Pub(topic)
    def create_client(self, srv, name): return _Client()
    def count_publishers(self, topic): return 1
    def get_clock(self): return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=1_000_000_000, to_msg=lambda: "stamp"))

rclpy.create_node = lambda name: _Node()
for name, mod in {
    "rclpy": rclpy, "rclpy.qos": qos_mod,
    "geometry_msgs": geom, "geometry_msgs.msg": geom_msg,
    "sensor_msgs": sens, "sensor_msgs.msg": sens_msg,
    "rcl_interfaces": rcli, "rcl_interfaces.msg": rcli_msg, "rcl_interfaces.srv": rcli_srv,
}.items():
    sys.modules[name] = mod

from evoab.embody.r1_lite import ros2_worker
args = SimpleNamespace(camera_topics={}, period=0.1, timeout=1.0, max_age=0.3, max_joint_vel=0.4, motion=True, cameras_only=False)
sdk = ros2_worker.SDK(args)

# 1. Control mode check: disabled EE -> joint_control_ready=True; enabled EE -> False.
reply = json.loads(sdk.exchange({"operation": "control_mode"}))["data"]
assert reply["joint_control_ready"] is True, reply
mode_values[:] = [True, True, False]
reply_ee = json.loads(sdk.exchange({"operation": "control_mode"}))["data"]
assert reply_ee["joint_control_ready"] is False, reply_ee

# 2. Prepare joint + gripper JointState messages with speed limit.
msgs = sdk.prepare({
    "left": {"joints": [0.1, 0.2, -0.3, 0.4, 0.5, -0.6], "gripper": 0.25, "send_gripper": True},
    "right": {"joints": [0.0, 1.0, -1.4, 0.0, 0.4, 0.0], "gripper": 0.8, "send_gripper": False},
}, sdk.node.get_clock().now(), max_joint_vel=0.3)
for pub, msg in msgs:
    pub.publish(msg)
assert published == [
    ("/motion_target/target_joint_state_arm_left", [0.1, 0.2, -0.3, 0.4, 0.5, -0.6], [0.3] * 6),
    ("/motion_target/target_position_gripper_left", [25.0], []),
    ("/motion_target/target_joint_state_arm_right", [0.0, 1.0, -1.4, 0.0, 0.4, 0.0], [0.3] * 6),
], published
"""
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]),
                   PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run([sys.executable, "-B", "-c", program], env=env,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_december_1_incident_approach_preview_rejects_and_issues_no_plan(self):
        from evoab.embody.r1_lite.interface import R1_LITE_CONTROLLER_JOINT_LIMITS_RAD
        from evoab.envs.protocol.contracts import PosePathCheckRequest

        # Installed controller limits (1 deg inside mechanical limits) + near-limit Dec 1 start (left J2 = 1.012 deg).
        installed_guards = IKGuards(
            max_joint_delta_rad=0.35,
            min_jacobian_ratio=0.01,
            controller_joint_limits_rad=R1_LITE_CONTROLLER_JOINT_LIMITS_RAD,
        )
        edge_left = [0.0, 0.017662732029, -0.017662732029, 0.0, 0.0, 0.0]
        right_start = [0.0, 1.0, -1.4, 0.0, 0.4, 0.0]

        urdf_override = os.environ.get("EVOAB_R1_LITE_URDF")
        cases = [("fixture", None, "base_link", [0.0, 0.017662732029, -0.40, 0.0, 0.2, 0.0])]
        if urdf_override and Path(urdf_override).is_file():
            cases.append(("pinned_r1_urdf", Path(urdf_override), "torso_link3", edge_left))

        for label, urdf_path, base_link, left_start in cases:
            with self.subTest(urdf=label), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                kin, sdk, hw, service, _, _ = self._build_stack(
                    root, left_joints=left_start, right_joints=right_start,
                    guards=installed_guards, urdf=urdf_path, base_link=base_link,
                )
                start_meas = service.measure_state()
                p_left = start_meas.state.arms["left"].control_pose
                p_right = start_meas.state.arms["right"].control_pose
                # Nominal waypoint 1 is reachable within limits; nominal waypoint 2 crosses into a disallowed joint limit / jump.
                q_wp1 = np.array(left_start)
                q_wp1[1] += 0.04
                q_wp1[2] -= 0.04
                seed_wp1 = kin.seed_from_joints({"left": q_wp1.tolist(), "right": right_start})
                pose_wp1 = kin.poses(seed_wp1)["left"]
                # Waypoint 2 pushes J2 below the 1.000 deg controller lower bound (or requires a jump).
                q_wp2_bad = np.array(left_start)
                q_wp2_bad[1] = 0.002
                seed_wp2 = kin.seed_from_joints({"left": q_wp2_bad.tolist(), "right": right_start})
                pose_wp2 = kin.poses(seed_wp2)["left"]
                waypoints = [
                    {"left": pose_wp1, "right": p_right},
                    {"left": pose_wp2, "right": p_right},
                    {"left": p_left, "right": p_right},
                ]
                reply = service.check_pose_path(PosePathCheckRequest(start=start_meas, waypoints=waypoints))
                self.assertIsNotNone(reply.failure)
                # Nominal waypoint 2 (1-based) == zero-based waypoint_index 1.
                self.assertEqual(reply.failure.arm, "left")
                self.assertEqual(reply.failure.waypoint_index, 1)
                self.assertEqual(reply.solved_waypoints, 1)
                self.assertIsNone(reply.plan_id)
                self.assertEqual(len(hw._plans), 0)
                self.assertEqual(len(sdk.submissions), 0)

    def test_working_memory_preserves_plan_id(self):
        import json
        from evoab.agent.context.tool_turn import latest_working_memory

        t1_asst = {
            "role": "assistant",
            "tool_calls": [{"id": "c1", "function": {"name": "check_move_feasibility", "arguments": "{}"}}],
        }
        t1_tool = {
            "role": "tool", "tool_call_id": "c1", "name": "check_move_feasibility",
            "content": json.dumps({
                "call_ok": True, "kinematically_feasible": True, "state_version": 0,
                "solved_waypoints": 4, "plan_id": "plan-deadbeef-0001-123456",
            }),
        }
        t2_asst = {
            "role": "assistant",
            "tool_calls": [{"id": "c2", "function": {"name": "capture_scene", "arguments": "{}"}}],
        }
        t2_tool = {
            "role": "tool", "tool_call_id": "c2", "name": "capture_scene",
            "content": json.dumps({"call_ok": True}),
        }
        wm = latest_working_memory([{"role": "user", "content": "task"}, t1_asst, t1_tool, t2_asst, t2_tool])
        self.assertEqual(wm["recent_notes"][0]["plan_id"], "plan-deadbeef-0001-123456")

    def test_protocol_wire_contracts_for_plan_command_and_reply(self):
        from pydantic import TypeAdapter, ValidationError
        from evoab.envs.protocol.contracts import (
            ActionCommand, PlanCommand, PosePathCheckReply, PosePathFailure, StepRequest,
        )

        # PlanCommand round-trips through ActionCommand discriminator and StepRequest JSON.
        req = StepRequest(command=PlanCommand(plan_id="plan-deadbeef-0001-abcdef"), expected_state_version=3)
        decoded = StepRequest.model_validate_json(req.model_dump_json())
        self.assertIsInstance(decoded.command, PlanCommand)
        self.assertEqual(decoded.command.plan_id, "plan-deadbeef-0001-abcdef")
        self.assertIsInstance(TypeAdapter(ActionCommand).validate_json(decoded.command.model_dump_json()), PlanCommand)

        # A failed PosePathCheckReply can never carry a plan_id.
        with self.assertRaises(ValidationError):
            PosePathCheckReply(
                state_version=0,
                solved_waypoints=1,
                failure=PosePathFailure(arm="left", waypoint_index=1, reason="joint_limits"),
                plan_id="plan-deadbeef-0001-abcdef",
            )

    def test_pr145_review_fixes_hold_abort_post_final_and_object_grasp(self):
        # 1) Missing joint_velocities must not mark stop_confirmed=True vacuously,
        #    and post-final unconfirmed stop or drift must return accepted=False, partial.
        with tempfile.TemporaryDirectory() as directory:
            kin, sdk, hw, _, _, tools = self._build_stack(Path(directory), max_joint_vel_rad_s=1.0)
            cur = hw.read_state().arms["left"].control_pose
            goal = Pose(position=tuple(np.asarray(cur.position) + [0.02, 0.0, 0.0]), quaternion=cur.quaternion)
            plan_id = tools.check_move_feasibility(
                targets=[{"arm": "left", "pose": self._pose6(goal)}], profile="precision",
            ).extra["plan_id"]
            sdk.joint_velocities["left"] = None
            out = tools.move(plan_id=plan_id)
            fb = out.extra["feedback"]
            self.assertFalse(out.action.complete)
            self.assertIs(fb["stop_confirmed"], False)
            self.assertEqual(fb["reason"], "stop_unconfirmed")
            self.assertEqual(fb["stop_reason"], "tracking_interrupted")

        # 2) Post-final-tick drift past joint_tracking_tolerance_rad returns accepted=False, partial.
        with tempfile.TemporaryDirectory() as directory:
            kin, sdk, hw, _, _, tools = self._build_stack(
                Path(directory), max_joint_vel_rad_s=1.0, joint_tracking_tolerance_rad=0.08,
            )
            cur = hw.read_state().arms["left"].control_pose
            goal = Pose(position=tuple(np.asarray(cur.position) + [0.02, 0.0, 0.0]), quaternion=cur.quaternion)
            plan_id = tools.check_move_feasibility(
                targets=[{"arm": "left", "pose": self._pose6(goal)}], profile="precision",
            ).extra["plan_id"]

            def drift_on_final_settle(_read_num, fresh, transport):
                if fresh and len(transport.submissions) > 0:
                    transport.seed[kin.arms["left"].qpos[1]] += 0.15

            sdk.read_hook = drift_on_final_settle
            out = tools.move(plan_id=plan_id)
            fb = out.extra["feedback"]
            self.assertFalse(out.action.complete)
            self.assertEqual(fb["reason"], "joint_tracking_diverged")
            self.assertEqual(fb["stop_reason"], "tracking_interrupted")

        # 3) Mid-plan abort via abort_motion() (invoked by EnvironmentService.close()) stops dispatching,
        #    sends a measured-joint hold command, and returns partial.
        with tempfile.TemporaryDirectory() as directory:
            kin, sdk, hw, service, _, tools = self._build_stack(Path(directory), max_joint_vel_rad_s=0.3)
            cur = hw.read_state().arms["left"].control_pose
            goal = Pose(position=tuple(np.asarray(cur.position) + [0.05, 0.0, 0.0]), quaternion=cur.quaternion)
            plan_id = tools.check_move_feasibility(
                targets=[{"arm": "left", "pose": self._pose6(goal)}], profile="precision",
            ).extra["plan_id"]

            def abort_after_first_tick(step_num, _payload, _transport):
                if step_num == 1:
                    hw.abort_motion("server_shutdown")

            sdk.step_hook = abort_after_first_tick
            out = tools.move(plan_id=plan_id)
            fb = out.extra["feedback"]
            self.assertEqual(fb["reason"], "motion_aborted")
            self.assertEqual(fb["progress"]["steps_executed"], 1)
            self.assertGreater(fb["progress"]["total_steps"], 1)
            # 1 trajectory tick + 1 hold command at measured joints.
            self.assertEqual(len(sdk.submissions), 2)
            self.assertFalse(sdk.submissions[1]["targets"]["left"]["send_gripper"])
            self.assertTrue(fb["stop_confirmed"])
            self.assertFalse(out.action.complete)
            self.assertEqual(out.action.executed, "some")

        # 4) Physical object grasp via check_move_feasibility(gripper="close") + move(plan_id=...)
        #    completes cleanly even when the fingers stop on an object at opening > 0.05.
        with tempfile.TemporaryDirectory() as directory:
            kin, sdk, hw, _, _, tools = self._build_stack(Path(directory), max_joint_vel_rad_s=1.0)
            checked = tools.check_move_feasibility(
                targets=[{"arm": "left", "gripper": "close"}],
                profile="precision",
            )
            plan_id = checked.extra["plan_id"]

            def stop_fingers_on_object(_step_num, _payload, transport):
                # Simulate grasping a 35 mm object instead of reaching 0 mm.
                transport.gripper_mm["left"] = 35.0

            sdk.step_hook = stop_fingers_on_object
            out = tools.move(plan_id=plan_id)
            fb = out.extra["feedback"]
            self.assertTrue(out.success)
            self.assertTrue(fb["targets_reached"])
            self.assertTrue(out.action.complete)
            self.assertTrue(fb["arms"]["left"]["closing_command"])

        # 5) Divergence where the controller refuses the hold target must report stop_confirmed=False
        #    even when subsequent reads show zero joint delta and zero velocity.
        from evoab.embody.r1_lite.adapter import DispatchRefused
        with tempfile.TemporaryDirectory() as directory:
            kin, sdk, hw, _, _, tools = self._build_stack(
                Path(directory), max_joint_vel_rad_s=0.5, joint_tracking_tolerance_rad=0.08,
            )
            cur = hw.read_state().arms["left"].control_pose
            goal = Pose(position=tuple(np.asarray(cur.position) + [0.05, 0.0, 0.0]), quaternion=cur.quaternion)
            plan_id = tools.check_move_feasibility(
                targets=[{"arm": "left", "pose": self._pose6(goal)}], profile="precision",
            ).extra["plan_id"]

            def diverge_then_refuse_hold(step_num, _payload, transport):
                if step_num == 2:
                    transport.seed[kin.arms["left"].qpos[2]] += 0.18
                elif step_num == 3:
                    raise DispatchRefused("controller rejected hold command")

            sdk.step_hook = diverge_then_refuse_hold
            out = tools.move(plan_id=plan_id)
            fb = out.extra["feedback"]
            self.assertEqual(fb["reason"], "joint_tracking_diverged")
            self.assertIs(fb["stop_confirmed"], False)
            self.assertIs(out.action.stopped, False)
            self.assertFalse(out.action.complete)

        # 6) Normal session cancellation sends out-of-band POST /abort over HTTP without blocking
        #    on EnvironmentClient._write_lock, EnvironmentService._motion_lock, or OwnedAdapter's pool.
        import threading
        from types import SimpleNamespace
        from evoab.envs.protocol.client import EnvironmentClient
        from evoab.envs.protocol.contracts import EpisodeInfo
        from evoab.envs.protocol.owner import OwnedAdapter
        from evoab.envs.protocol.routes import build_router
        from evoab.envs.protocol.service import EnvironmentService
        from evoab.envs.protocol.snapshots import CapturedObservation
        from evoab.records.artifacts.store import ArtifactStore
        from evoab.servers.hosting import HttpServer, create_app
        from evoab.session import Session
        from evoab.tools.gripper.provider import CHECK_MOVE_FEASIBILITY, GripperTools

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for sub in ("base", "srv", "client"):
                (root / sub).mkdir()
            kin, sdk, hw, _, _, _ = self._build_stack(root / "base", max_joint_vel_rad_s=0.3)
            hw.capture = lambda cameras=None, high_resolution=False: CapturedObservation(
                "ep-http-abort", hw.state_version, 1.0, hw.read_state().model_dump(mode="json"), {},
            )
            owned = OwnedAdapter(lambda: hw)
            artifacts = ArtifactStore(root / "srv")
            info = EpisodeInfo(
                episode_id="ep-http-abort",
                task="cancel-test",
                integration="r1_lite",
                environment=owned.description.model_copy(update={"cameras": []}),
                capabilities=["pose", "published_observations"],
            )
            service = EnvironmentService(owned, info, artifacts)
            service.initialize()
            server = HttpServer(create_app(build_router(service)), "127.0.0.1", 0)
            server.start_background()
            client = EnvironmentClient(server.url)
            try:
                client.connect()
                episode = Episode(client, client.info, root / "client", artifacts=artifacts)
                tools = GripperTools(episode, names=("move", CHECK_MOVE_FEASIBILITY))
                cur = owned.read_state().arms["left"].control_pose
                goal = Pose(position=tuple(np.asarray(cur.position) + [0.05, 0.0, 0.0]), quaternion=cur.quaternion)
                plan_id = tools.check_move_feasibility(
                    targets=[{"arm": "left", "pose": self._pose6(goal)}], profile="precision",
                ).extra["plan_id"]

                first_tick_entered = threading.Event()
                allow_first_tick_finish = threading.Event()

                def pause_on_first_tick(step_num, _payload, _transport):
                    if step_num == 1:
                        first_tick_entered.set()
                        allow_first_tick_finish.wait(timeout=5.0)

                sdk.step_hook = pause_on_first_tick
                result_box = []

                def run_move():
                    result_box.append(tools.move(plan_id=plan_id))

                worker = threading.Thread(target=run_move)
                worker.start()
                self.assertTrue(first_tick_entered.wait(timeout=5.0))

                # Invoke Session._abort_active_work while client.step() holds _write_lock and
                # OwnedAdapter's single owner thread is inside step_plan().
                fake_session = object.__new__(Session)
                fake_session._cancel_event = threading.Event()
                fake_session._assembly = SimpleNamespace(
                    code_tools=None,
                    integration_session=SimpleNamespace(episode=SimpleNamespace(env=client)),
                )
                fake_session._abort_active_work("interrupted")
                allow_first_tick_finish.set()
                worker.join(timeout=5.0)
                self.assertFalse(worker.is_alive())
                out = result_box[0]
                fb = out.extra["feedback"]
                self.assertEqual(fb["reason"], "motion_aborted")
                self.assertEqual(fb["progress"]["steps_executed"], 1)
                self.assertGreater(fb["progress"]["total_steps"], 1)
                self.assertTrue(fb["stop_confirmed"])
                self.assertFalse(out.action.complete)

                # Verify abort_motion uses a short bounded timeout even when EnvironmentClient has a 450s timeout.
                from unittest.mock import patch
                seen_timeouts: list[float] = []
                orig_req = client._transport.request

                def spy_request(method, path, **kwargs):
                    seen_timeouts.append(kwargs.get("timeout_s"))
                    return orig_req(method, path, **kwargs)

                with patch.object(client._transport, "request", side_effect=spy_request):
                    client.abort_motion("timeout")
                self.assertEqual(seen_timeouts, [2.0])
            finally:
                client.close()
                server.stop()
                service.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
