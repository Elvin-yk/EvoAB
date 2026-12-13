"""Validation suite for OpenArm 2.0 + FW-mini mobile MuJoCo simulation and capability gating."""

from __future__ import annotations

import os
from pathlib import Path
import unittest

from evoab.embody import ROBOT_BACKENDS, robot_backend
from evoab.envs import load_integration
from evoab.envs.episode_tools import unavailable_sensor_and_motion_tools
from evoab.envs.protocol.contracts import (
    BASE_MOTION,
    BASE_VELOCITY,
    ArmCommand,
    ArmControlCapabilities,
    ArmDescription,
    BaseCommand,
    BaseOdometry,
    BaseVelocityCommand,
    BodyPathCheckRequest,
    CameraDescription,
    EnvironmentDescription,
    EpisodeInfo,
    HoldTarget,
    Pose,
    PoseCommand,
    PosePathCheckRequest,
)


def _find_assets_root() -> Path | None:
    candidates = [
        Path(os.environ["OPENARM_ASSETS_ROOT"]) if os.environ.get("OPENARM_ASSETS_ROOT") else None,
        Path.home() / "projects",
        Path.home() / "EvoAB",
    ]
    for root in candidates:
        if root is not None and (root / "openarm_v2.0").is_dir():
            return root
    return None


class OpenArmMobileRegistrationTests(unittest.TestCase):
    def test_backend_and_tool_modules_registered(self) -> None:
        backend = robot_backend("openarm_mobile", "mujoco")
        self.assertEqual(backend.integration, "openarm_mobile_mujoco")
        self.assertFalse(backend.physical)
        self.assertIn("openarm_mobile_mujoco", ROBOT_BACKENDS)

        try:
            import jsonschema  # noqa: F401
        except ImportError:
            self.skipTest("jsonschema not installed in this Python environment")

        sim_spec = load_integration("openarm_mobile_mujoco").get_integration_spec()
        sim_module_names = {m.name for m in sim_spec.tool_modules}
        self.assertTrue({"scene", "gripper", "base", "navigation", "episode"}.issubset(sim_module_names))

        hw_spec = load_integration("openarm").get_integration_spec()
        hw_module_names = {m.name for m in hw_spec.tool_modules}
        self.assertTrue({"scene", "gripper", "base", "navigation", "episode"}.issubset(hw_module_names))

    def test_capability_gating_mobile_vs_fixed_base(self) -> None:
        arm = ArmDescription(
            name="left",
            control_frame="base_link",
            grasp_site_description="tip",
            rotation_radius_m=0.1,
            joint_names=[f"j{i}" for i in range(1, 8)],
            control=ArmControlCapabilities(commands=["pose"]),
        )
        depth_cam = CameraDescription(name="scene", role="scene", has_depth=True, has_calibration=True)
        fixed_info = EpisodeInfo(
            episode_id="ep-fixed",
            task="tabletop",
            environment=EnvironmentDescription(
                arms=[arm],
                cameras=[depth_cam],
                control_frequency_hz=10.0,
                max_episode_steps=100,
            ),
            capabilities=["pose"],
            integration="openarm_mobile_mujoco",
        )
        missing_fixed = set(unavailable_sensor_and_motion_tools(fixed_info))
        self.assertTrue({"move_base", "get_base_clearance", "navigate_to"}.issubset(missing_fixed))

        mobile_info = fixed_info.model_copy(
            update={"capabilities": ["pose", BASE_MOTION, BASE_VELOCITY]}
        )
        missing_mobile = set(unavailable_sensor_and_motion_tools(mobile_info))
        self.assertFalse({"move_base", "get_base_clearance", "navigate_to"}.intersection(missing_mobile))


class OpenArmMobileMuJoCoLiveTests(unittest.TestCase):
    def test_live_mobile_and_fixed_base_mujoco(self) -> None:
        assets_root = _find_assets_root()
        if assets_root is None:
            self.skipTest("openarm_v2.0 assets not found on host")
        try:
            import mujoco  # noqa: F401
        except ImportError:
            self.skipTest("mujoco not installed in this Python environment")

        from evoab.embody.openarm.mobile_mujoco_sim import (
            TASK_APPROACH_AND_STACK,
            TASK_TABLETOP,
            OpenArmMuJoCo,
        )
        from evoab.tools.navigation.clearance import compute_depth_clearance
        from evoab.tools.navigation.contracts import base_navigation_config

        sim = OpenArmMuJoCo(assets_root, "val-mobile", task=TASK_APPROACH_AND_STACK, seed=0)
        try:
            st0 = sim.read_state()
            self.assertIsNotNone(st0.base)
            BaseOdometry.model_validate(st0.metadata["base_odometry"])
            self.assertIn(BASE_VELOCITY, sim.description.metadata)
            self.assertIn("base_navigation", sim.description.metadata)

            # Check pose-path feasibility & arm step while stationary.
            meas = sim.measure_state()
            left_pose = meas.state.arms["left"].control_pose
            right_pose = meas.state.arms["right"].control_pose
            lifted = Pose(
                position=(left_pose.position[0], left_pose.position[1], left_pose.position[2] + 0.015),
                quaternion=left_pose.quaternion,
            )
            self.assertIsNone(
                sim.check_pose_path(PosePathCheckRequest(waypoints=[{"left": lifted, "right": right_pose}], start=meas))
            )
            r_arm = sim.step_pose(
                PoseCommand(
                    arms={
                        "left": ArmCommand(pose=lifted, gripper=1.0),
                        "right": HoldTarget(hold_current=True),
                    }
                )
            )
            self.assertTrue(r_arm.accepted)

            # Check BaseVelocityCommand (omnidirectional) and BaseCommand (staged turn+drive).
            r_vel = sim.step_base_velocity(BaseVelocityCommand(vx_mps=0.12, vy_mps=0.04, wz_radps=0.0))
            self.assertTrue(r_vel.accepted)
            self.assertIsNotNone(r_vel.state.base)
            self.assertGreater(r_vel.state.base.x_m, 0.0)

            meas2 = sim.measure_state()
            self.assertIsNone(
                sim.check_body_path(BodyPathCheckRequest(command=BaseCommand(forward_m=0.08, turn_rad=0.04), start=meas2))
            )
            r_body = sim.step_body(BaseCommand(forward_m=0.08, turn_rad=0.04))
            self.assertTrue(r_body.accepted and r_body.stop_confirmed)

            # Check RGB-D capture & clearance calculation.
            obs = sim.capture(["scene"])
            frame = obs.cameras["scene"]
            self.assertEqual(frame.rgb.shape, (480, 640, 3))
            self.assertIsNotNone(frame.depth_m)
            nav_cfg = base_navigation_config(sim.description.metadata["base_navigation"])
            clearance = compute_depth_clearance(frame, nav_cfg, camera="scene")
            self.assertIn("min_clearance_m", clearance)
        finally:
            sim.close()

        sim_fixed = OpenArmMuJoCo(assets_root, "val-fixed", task=TASK_TABLETOP, seed=0, mobile=False)
        try:
            st_f = sim_fixed.read_state()
            self.assertIsNone(st_f.base)
            self.assertNotIn(BASE_VELOCITY, sim_fixed.description.metadata)
            self.assertNotIn("base_navigation", sim_fixed.description.metadata)
        finally:
            sim_fixed.close()


if __name__ == "__main__":
    unittest.main()
