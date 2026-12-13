"""Offline unit tests for OpenArm 2.0 FW-mini mobile base integration on the uniform runtime."""

from __future__ import annotations

import math
import time
import unittest

from evoab.embody.openarm.chassis import OpenArmChassisConfig, OpenArmMobileEpisodeAdapter
from evoab.embody.openarm.fw_mini_can import (
    CAN_ID_BMS_FB,
    CAN_ID_CTRL_FB,
    CAN_ID_FRONT_ANGLE_FB,
    CAN_ID_IO_FB,
    CAN_ID_REAR_ANGLE_FB,
    GEAR_CRAB,
    GEAR_FOUR_WHEEL_STEER,
    GEAR_PARK,
    BmsFeedback,
    CtrlFeedback,
    FWMiniCanBus,
    IoFeedback,
    decode_angle_pair_deg,
    decode_ctrl_fb,
    decode_io_fb,
    encode_ctrl_cmd,
    pack_can_frame,
    select_drive_command,
)
from evoab.embody.runtime.contracts import (
    ArmSample,
    ArmTopology,
    ControllerHealth,
    DriverReceipt,
    RobotSample,
    RobotTopology,
)
from evoab.envs.protocol.contracts import (
    BASE_VELOCITY,
    ArmControlCapabilities,
    BaseCommand,
    BaseOdometry,
    BaseVelocityCommand,
    BodyPathCheckRequest,
    Pose,
    RequestRejected,
)


class _FakeDriver:
    def describe(self) -> RobotTopology:
        return RobotTopology(
            arms=[
                ArmTopology(
                    name="left",
                    control_frame="arm_origin",
                    grasp_site_description="openarm_left_ee_base_link (wrist)",
                    rotation_radius_m=0.05,
                    joint_names=[f"openarm_left_joint{i}" for i in range(1, 8)],
                    control=ArmControlCapabilities(commands=["pose"]),
                    pose_native=True,
                )
            ],
            control_frequency_hz=10.0,
            max_episode_steps=100,
            physical_hardware=True,
        )

    def read_state(self, *, fresh: bool = False) -> RobotSample:
        return RobotSample(
            arms={"left": ArmSample(joints=[0.0] * 7, pose=Pose(position=[0.1, 0.1, 0.0], quaternion=[1, 0, 0, 0]), gripper=0.0)},
            measured_at=time.time(),
            health=ControllerHealth(ready=True),
        )

    def execute_step(self, cmd) -> DriverReceipt:
        return DriverReceipt(dispatched=True, accepted=True, sample=self.read_state())

    def hold_or_stop(self) -> bool:
        return True

    def close(self) -> None:
        pass


class _FakeBus:
    def __init__(self) -> None:
        self.x = self.y = self.yaw = 0.0
        self.vx = self.vy = self.wz = 0.0
        self.park_calls = 0
        self.interlock_reason: str | None = None
        self.fail_next_send: str | None = None
        self.wheel_angles_deg: tuple[float, float, float, float] | None = (1.5, -1.5, -1.5, 1.5)
        self.last_cmd: tuple[float, float, float] | None = None

    def read_odometry(self):
        return (
            BaseOdometry(pose=(self.x, self.y, self.yaw), body_velocity=(self.vx, self.vy, self.wz)),
            CtrlFeedback(gear=1, vx_mps=self.vx, vy_mps=self.vy, wz_radps=self.wz, received_monotonic=time.monotonic()),
            0.01,
        )

    def read_io_feedback(self):
        return IoFeedback(False, False, False, False, True, time.monotonic()), 0.01

    def read_bms_feedback(self):
        return BmsFeedback(voltage_v=27.5, current_a=-1.0, remaining_capacity_ah=10.0, received_monotonic=time.monotonic()), 55, 0.01

    def read_wheel_angles_deg(self):
        return self.wheel_angles_deg

    def check_motion_ready(self) -> str | None:
        return self.interlock_reason

    def send_velocity_period(self, vx: float, vy: float, wz: float, duration_s: float) -> BaseOdometry:
        if self.fail_next_send is not None:
            msg = self.fail_next_send
            self.fail_next_send = None
            raise RuntimeError(msg)
        self.last_cmd = (vx, vy, wz)
        self.vx, self.vy, self.wz = vx, vy, wz
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.x += (c * vx - s * vy) * duration_s
        self.y += (s * vx + c * vy) * duration_s
        self.yaw += wz * duration_s
        return self.read_odometry()[0]

    def park(self, repeats: int = 5) -> None:
        self.vx = self.vy = self.wz = 0.0
        self.park_calls += 1

    def close(self) -> None:
        self.park()


class OpenArmMobileHardwareTests(unittest.TestCase):
    def test_closed_loop_drive_geofence_and_return_to_origin(self) -> None:
        bus = _FakeBus()
        cfg = OpenArmChassisConfig(
            can_interface="can0",
            max_step_travel_m=0.25,
            max_episode_travel_m=0.40,
            control_period_s=0.05,
        )
        adapter = OpenArmMobileEpisodeAdapter(
            _FakeDriver(),
            chassis_bus=bus,
            chassis_config=cfg,
            episode_id="ep-mobile-test",
            task="mobile_test",
            instruction="move base",
            allow_motion=True,
            verify_fk_on_init=False,
        )
        try:
            self.assertIn(BASE_VELOCITY, adapter.description.metadata)
            state = adapter.read_state()
            self.assertIsNotNone(state.base)
            self.assertIn("base_odometry", state.metadata)
            odom = BaseOdometry.model_validate(state.metadata["base_odometry"])
            self.assertEqual(odom.pose, (0.0, 0.0, 0.0))
            self.assertEqual(state.metadata["chassis_bms"]["battery_voltage_v"], 27.5)
            self.assertEqual(state.metadata["chassis_status"]["wheel_angles_deg"]["fl"], 1.5)

            r1 = adapter.step_body(BaseCommand(forward_m=0.06))
            self.assertTrue(r1.accepted and r1.stop_confirmed)
            self.assertLessEqual(abs(bus.x - 0.06), cfg.position_tolerance_m)
            self.assertIsNotNone(r1.state.base)
            self.assertAlmostEqual(r1.state.base.x_m, bus.x, places=5)

            # Omnidirectional lateral velocity (crab gear path) via step_base_velocity.
            r_lat = adapter.step_base_velocity(BaseVelocityCommand(vx_mps=0.0, vy_mps=0.08, wz_radps=0.0))
            self.assertTrue(r_lat.accepted)
            self.assertEqual(bus.last_cmd, (0.0, 0.08, 0.0))
            self.assertGreater(bus.y, 0.0)
            r_brake = adapter.step_base_velocity(BaseVelocityCommand(vx_mps=0.0, vy_mps=0.0, wz_radps=0.0))
            self.assertTrue(r_brake.accepted and r_brake.stop_confirmed)

            # Geofence enforcement on both step_body and step_base_velocity.
            bus.x = 0.38
            bus.y = 0.0
            with self.assertRaises(RequestRejected):
                adapter.step_body(BaseCommand(forward_m=0.10))
            bus.x = 0.40
            with self.assertRaises(RequestRejected):
                adapter.step_base_velocity(BaseVelocityCommand(vx_mps=0.10, vy_mps=0.0, wz_radps=0.0))
            bus.x = 0.38

            r2 = adapter.step_body(BaseCommand(forward_m=-0.10))
            self.assertTrue(r2.accepted)
            self.assertLessEqual(abs(bus.x - 0.28), cfg.position_tolerance_m)

            meas = adapter.measure_state()
            self.assertIsNone(adapter.check_body_path(BodyPathCheckRequest(command=BaseCommand(forward_m=0.05), start=meas)))
            self.assertIsNotNone(adapter.check_body_path(BodyPathCheckRequest(command=BaseCommand(forward_m=0.20), start=meas)))

            # Safety interlock blocks preflight check_body_path and step_base_velocity.
            bus.interlock_reason = "FW-mini charger is connected; unplug the manual charger before commanding motion"
            self.assertIsNotNone(adapter.check_body_path(BodyPathCheckRequest(command=BaseCommand(forward_m=0.05), start=meas)))
            with self.assertRaises(RequestRejected):
                adapter.step_base_velocity(BaseVelocityCommand(vx_mps=0.05, vy_mps=0.0, wz_radps=0.0))
            bus.interlock_reason = None

            # Mid-drive RuntimeError from CAN bus returns a clean partial receipt instead of raising.
            bus.fail_next_send = "FW-mini E-stop is active"
            r_fault = adapter.step_body(BaseCommand(forward_m=0.05))
            self.assertFalse(r_fault.accepted)
            self.assertEqual(r_fault.execution_outcome, "partial")
            self.assertEqual(r_fault.diagnostics["reason"], "motion_interlock")
        finally:
            adapter.close()

    def test_fw_mini_can_protocol_and_interlocks(self) -> None:
        self.assertEqual(select_drive_command(0.0, 0.0, 0.0), (GEAR_PARK, 0.0, 0.0, 0.0))
        self.assertEqual(select_drive_command(0.10, 0.0, 0.15), (GEAR_FOUR_WHEEL_STEER, 0.10, 0.0, 0.15))
        self.assertEqual(select_drive_command(0.0, 0.08, 0.0), (GEAR_CRAB, 0.0, 0.08, 0.0))

        payload = encode_ctrl_cmd(GEAR_CRAB, 0.05, -0.08, 0.0, counter=3)
        fb = decode_ctrl_fb(payload)
        self.assertIsNotNone(fb)
        assert fb is not None
        self.assertEqual(fb.gear, GEAR_CRAB)
        self.assertAlmostEqual(fb.vx_mps, 0.05, places=3)
        self.assertAlmostEqual(fb.vy_mps, -0.08, places=3)

        # IO feedback flags: charger_connected (bit 3 = 0x08).
        io_raw = bytearray(8)
        io_raw[5] = 0x08
        crc = 0
        for b in io_raw[:7]:
            crc ^= b
        io_raw[7] = crc
        io = decode_io_fb(bytes(io_raw))
        self.assertIsNotNone(io)
        assert io is not None
        self.assertTrue(io.charger_connected)
        self.assertFalse(io.estop)

        # Steering angle pair decode (left=12.34 deg, right=-5.67 deg).
        ang = bytearray(8)
        ang[0:2] = (1234).to_bytes(2, "little", signed=True)
        ang[2:4] = (-567).to_bytes(2, "little", signed=True)
        crc = 0
        for b in ang[:7]:
            crc ^= b
        ang[7] = crc
        pair = decode_angle_pair_deg(bytes(ang))
        self.assertEqual(pair, (12.34, -5.67))


if __name__ == "__main__":
    unittest.main()
