"""Offline validation suite for OpenArm FW-mini SocketCAN and hardware server contracts."""

from __future__ import annotations

import math
import tempfile
import threading
import time
import unittest
from collections import deque
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from evoab.embody.openarm.fw_mini_can import (
    CAN_ID_BMS_FB,
    CAN_ID_BMS_FLAG_FB,
    CAN_ID_CTRL_CMD,
    CAN_ID_CTRL_FB,
    CAN_ID_IO_FB,
    GEAR_CRAB,
    GEAR_FOUR_WHEEL_STEER,
    GEAR_PARK,
    FWMiniCanBus,
    _xor_checksum,
    decode_bms_fb,
    decode_angle_pair_deg,
    decode_bms_soc,
    decode_ctrl_fb,
    decode_io_fb,
    encode_ctrl_cmd,
    pack_can_frame,
    select_drive_command,
    unpack_can_frame,
)
from evoab.embody.openarm.hardware import (
    CameraConfig,
    ChassisConfig,
    OpenArmHardware,
    OpenArmHardwareConfig,
    get_integration_spec,
)
from evoab.envs.episode_tools import unavailable_sensor_and_motion_tools
from evoab.envs.protocol.contracts import (
    BASE_VELOCITY,
    BaseVelocityCommand,
    EpisodeInfo,
    RequestRejected,
)
from evoab.envs.protocol.service import EnvironmentService
from evoab.envs.protocol.snapshots import CameraFrame
from evoab.records.artifacts.store import ArtifactStore
from evoab.tools.navigation import provider as nav_provider
from evoab.tools.scene import provider as scene_provider


def _make_io_payload(
    *,
    estop: bool = False,
    joypad_ctrl: bool = False,
    charger_connected: bool = False,
    joypad_online: bool = False,
) -> bytes:
    d = bytearray(8)
    flags = (
        (0x01 if estop else 0)
        | (0x02 if joypad_ctrl else 0)
        | (0x08 if charger_connected else 0)
        | (0x20 if joypad_online else 0)
    )
    d[5] = flags
    d[7] = _xor_checksum(d)
    return bytes(d)


class FakeCanTransport:
    """In-memory SocketCAN double that echoes commanded motion into ctrl_fb frames."""

    def __init__(
        self,
        *,
        estop: bool = False,
        joypad_ctrl: bool = False,
        charger_connected: bool = False,
        fail_send_after: int | None = None,
    ):
        self.sent: list[tuple[int, bytes]] = []
        self.estop = estop
        self.joypad_ctrl = joypad_ctrl
        self.charger_connected = charger_connected
        self.fail_send_after = fail_send_after
        self._lock = threading.Lock()
        self._queue: deque[bytes] = deque()
        self._vx = 0.0
        self._vy = 0.0
        self._wz = 0.0
        self._gear = GEAR_PARK
        self._cnt = 0
        self._closed = False
        self._tick = 0

    def send_frame(self, frame: bytes) -> None:
        can_id, payload = unpack_can_frame(frame)
        with self._lock:
            if self.fail_send_after is not None and len(self.sent) >= self.fail_send_after:
                self.fail_send_after = None
                raise OSError("Simulated SocketCAN TX error")
            self.sent.append((can_id, payload))
            if can_id == CAN_ID_CTRL_CMD:
                fb = decode_ctrl_fb(payload)
                if fb is not None:
                    self._gear = fb.gear
                    self._vx = fb.vx_mps
                    self._vy = fb.vy_mps
                    self._wz = fb.wz_radps

    def recv_frame(self, timeout_s: float) -> bytes | None:
        if self._closed:
            return None
        time.sleep(min(0.005, max(0.001, timeout_s)))
        with self._lock:
            self._tick += 1
            self._cnt = (self._cnt + 1) & 0x0F
            mod = self._tick % 4
            if mod == 1:
                return pack_can_frame(
                    CAN_ID_CTRL_FB,
                    encode_ctrl_cmd(self._gear, self._vx, self._vy, self._wz, counter=self._cnt),
                )
            if mod == 2:
                return pack_can_frame(
                    CAN_ID_IO_FB,
                    _make_io_payload(
                        estop=self.estop,
                        joypad_ctrl=self.joypad_ctrl,
                        charger_connected=self.charger_connected,
                        joypad_online=True,
                    ),
                )
            if mod == 3:
                return pack_can_frame(CAN_ID_BMS_FB, bytes.fromhex("77 0B 00 00 D0 07 00 AB"))
            return pack_can_frame(CAN_ID_BMS_FLAG_FB, bytes.fromhex("64 00 00 A0 0F FA 00 31"))

    def close(self) -> None:
        self._closed = True


class FakeDepthCamera:
    def capture(self) -> CameraFrame:
        rgb = np.zeros((24, 32, 3), dtype=np.uint8)
        depth = np.full((24, 32), 2.0, dtype=np.float32)
        return CameraFrame(
            rgb=rgb,
            depth_m=depth,
            intrinsic_K=np.eye(3, dtype=np.float64),
            T_world_from_optical=np.eye(4, dtype=np.float64),
            calibration={"frame": "base_link"},
        )

    def close(self) -> None:
        pass


class TestFWMiniProtocol(unittest.TestCase):
    def test_ctrl_round_trip_and_bad_crc(self) -> None:
        for gear, vx, vy, wz in (
            (GEAR_PARK, 0.0, 0.0, 0.0),
            (GEAR_FOUR_WHEEL_STEER, 0.123, 0.0, -0.345),
            (GEAR_CRAB, -0.05, 0.15, 0.0),
        ):
            payload = encode_ctrl_cmd(gear, vx, vy, wz, counter=7)
            fb = decode_ctrl_fb(payload)
            self.assertIsNotNone(fb)
            assert fb is not None
            self.assertEqual(fb.gear, gear)
            self.assertAlmostEqual(fb.vx_mps, vx, places=3)
            self.assertAlmostEqual(fb.vy_mps, vy, places=3)
            self.assertAlmostEqual(fb.wz_radps, wz, places=3)

            corrupted = bytearray(payload)
            corrupted[7] ^= 0xFF
            self.assertIsNone(decode_ctrl_fb(bytes(corrupted)))

    def test_decode_real_captured_frames(self) -> None:
        ctrl = decode_ctrl_fb(bytes.fromhex("01 00 00 00 00 00 B0 B1"))
        self.assertIsNotNone(ctrl)
        assert ctrl is not None
        self.assertEqual(ctrl.gear, GEAR_PARK)
        self.assertEqual((ctrl.vx_mps, ctrl.vy_mps, ctrl.wz_radps), (0.0, 0.0, 0.0))

        io = decode_io_fb(bytes.fromhex("04 11 14 00 00 08 F0 F9"))
        self.assertIsNotNone(io)
        assert io is not None
        self.assertFalse(io.estop)
        self.assertFalse(io.joypad_ctrl)
        self.assertTrue(io.charger_connected)
        self.assertFalse(io.joypad_online)

        bms = decode_bms_fb(bytes.fromhex("77 0B 00 00 D0 07 00 AB"))
        self.assertIsNotNone(bms)
        assert bms is not None
        self.assertAlmostEqual(bms.voltage_v, 29.35, places=2)
        self.assertAlmostEqual(bms.current_a, 0.0, places=2)
        self.assertAlmostEqual(bms.remaining_capacity_ah, 20.0, places=2)

        soc = decode_bms_soc(bytes.fromhex("64 00 00 A0 0F FA 00 31"))
        self.assertEqual(soc, 100)

        front = decode_angle_pair_deg(bytes.fromhex("36 15 C0 EA 00 00 40 49"))
        rear = decode_angle_pair_deg(bytes.fromhex("C0 EA 40 15 00 00 40 3F"))
        self.assertEqual(front, (54.30, -54.40))
        self.assertEqual(rear, (-54.40, 54.40))

    def test_select_drive_command_modes(self) -> None:
        self.assertEqual(select_drive_command(0.0, 0.0, 0.0), (GEAR_PARK, 0.0, 0.0, 0.0))
        self.assertEqual(select_drive_command(0.1, 0.0, 0.0), (GEAR_FOUR_WHEEL_STEER, 0.1, 0.0, 0.0))
        self.assertEqual(select_drive_command(0.1, 0.002, 0.0), (GEAR_FOUR_WHEEL_STEER, 0.1, 0.0, 0.0))
        self.assertEqual(select_drive_command(0.1, 0.05, 0.25), (GEAR_FOUR_WHEEL_STEER, 0.1, 0.0, 0.25))
        self.assertEqual(select_drive_command(0.0, 0.08, 0.0), (GEAR_CRAB, 0.0, 0.08, 0.0))
        self.assertEqual(select_drive_command(0.0, 0.002, 0.0), (GEAR_CRAB, 0.0, 0.002, 0.0))
        self.assertEqual(select_drive_command(0.05, -0.08, 0.005), (GEAR_CRAB, 0.05, -0.08, 0.0))


class TestFWMiniCanBusSafety(unittest.TestCase):
    def test_gear_transition_inserts_park_frames(self) -> None:
        ft = FakeCanTransport()
        bus = FWMiniCanBus("can0", motion_enabled=True, command_hz=100.0, transport=ft)
        try:
            bus.wait_for_feedback(timeout_s=1.0)
            time.sleep(0.04)
            bus.send_velocity_period(0.08, 0.0, 0.0, duration_s=0.02)
            bus.send_velocity_period(0.0, 0.08, 0.0, duration_s=0.02)
            gears = [decode_ctrl_fb(p).gear for _, p in ft.sent]  # type: ignore[union-attr]
            self.assertIn(GEAR_FOUR_WHEEL_STEER, gears)
            self.assertIn(GEAR_CRAB, gears)
            first_crab = gears.index(GEAR_CRAB)
            self.assertGreaterEqual(first_crab, 3)
            self.assertEqual(gears[first_crab - 1], GEAR_PARK)
            self.assertEqual(gears[first_crab - 2], GEAR_PARK)
        finally:
            bus.close()

    def test_estop_and_rc_mode_block_motion_before_tx(self) -> None:
        for kwargs, msg in (
            ({"estop": True}, "E-stop"),
            ({"joypad_ctrl": True}, "RC remote"),
            ({"charger_connected": True}, "charger is connected"),
        ):
            ft = FakeCanTransport(**kwargs)
            bus = FWMiniCanBus("can0", motion_enabled=True, transport=ft)
            try:
                bus.wait_for_feedback(timeout_s=1.0)
                time.sleep(0.05)
                with self.assertRaisesRegex(RuntimeError, msg):
                    bus.send_velocity_period(0.05, 0.0, 0.0, duration_s=0.02)
                self.assertEqual(ft.sent, [])
            finally:
                bus.close()

    def test_tx_error_triggers_park(self) -> None:
        ft = FakeCanTransport(fail_send_after=1)
        bus = FWMiniCanBus("can0", motion_enabled=True, command_hz=100.0, transport=ft)
        try:
            bus.wait_for_feedback(timeout_s=1.0)
            time.sleep(0.05)
            with self.assertRaises(OSError):
                bus.send_velocity_period(0.08, 0.0, 0.0, duration_s=0.05)
            gears = [decode_ctrl_fb(p).gear for _, p in ft.sent]  # type: ignore[union-attr]
            self.assertEqual(gears[-1], GEAR_PARK)
        finally:
            bus.close()


class TestOpenArmHardwareIntegration(unittest.TestCase):
    def test_camera_device_index_validation(self) -> None:
        self.assertEqual(CameraConfig(device_index=0).device_index, 0)
        self.assertEqual(CameraConfig(device_index="/dev/video2").device_index, "/dev/video2")
        for bad in (-1, "", "   ", True):
            with self.assertRaises(ValidationError):
                CameraConfig(device_index=bad)  # type: ignore[arg-type]

    def test_camera_none_schema_and_safety_interlocks(self) -> None:
        cfg = OpenArmHardwareConfig(
            chassis=ChassisConfig(can_interface="can0", control_period_s=0.03, max_linear_mps=0.10, max_angular_radps=0.30),
            camera=CameraConfig(backend="none"),
        )
        ft = FakeCanTransport()
        adapter = OpenArmHardware(cfg, episode_id="test-none", motion_enabled=True, can_transport=ft)
        try:
            time.sleep(0.05)
            state = adapter.read_state()
            self.assertEqual(state.metadata["chassis_estop"], False)
            self.assertEqual(state.metadata["chassis_rc_mode"], False)
            self.assertAlmostEqual(state.metadata["battery_voltage_v"], 29.35, places=2)
            self.assertEqual(state.metadata["battery_soc_pct"], 100)
            self.assertEqual(adapter.limits.stall_timeout_s, 4.0)

            with tempfile.TemporaryDirectory() as td:
                info = EpisodeInfo(
                    episode_id="test-none",
                    task=adapter.instruction,
                    integration="openarm",
                    environment=adapter.description,
                    metadata={},
                    capabilities=["published_observations"],
                )
                svc = EnvironmentService(adapter, info, ArtifactStore(Path(td)))
                svc.initialize()
                svc_info = svc.info()
                self.assertIn(BASE_VELOCITY, svc_info.capabilities)
                specs = scene_provider.camera_tool_specs(svc_info.environment, segmentation_enabled=False)
                self.assertEqual([s.name for s in specs], ["view_env_state"])
                props = specs[0].input_schema["properties"]
                self.assertNotIn("cameras", props)
                unavailable = unavailable_sensor_and_motion_tools(svc_info)
                for hidden in ("capture_scene", "locate", "get_base_clearance", "navigate_to"):
                    self.assertIn(hidden, unavailable)
                self.assertNotIn("move_base", unavailable)

                # Forward, lateral (crab), and park steps
                receipt_fwd = adapter.step_base_velocity(BaseVelocityCommand(vx_mps=0.08, vy_mps=0.0, wz_radps=0.0))
                self.assertTrue(receipt_fwd.accepted)
                receipt_lat = adapter.step_base_velocity(BaseVelocityCommand(vx_mps=0.0, vy_mps=0.08, wz_radps=0.0))
                self.assertTrue(receipt_lat.accepted)

                # Hardware safety rejection on E-stop
                ft.estop = True
                time.sleep(0.05)
                with self.assertRaises(RequestRejected):
                    adapter.step_base_velocity(BaseVelocityCommand(vx_mps=0.05, vy_mps=0.0, wz_radps=0.0))
                ft.estop = False
                time.sleep(0.05)

                # Velocity limit rejection
                with self.assertRaises(RequestRejected):
                    adapter.step_base_velocity(BaseVelocityCommand(vx_mps=0.25, vy_mps=0.0, wz_radps=0.0))

                svc.close()
        finally:
            adapter.close()
        sent_gears = [decode_ctrl_fb(p).gear for _, p in ft.sent]  # type: ignore[union-attr]
        self.assertIn(GEAR_FOUR_WHEEL_STEER, sent_gears)
        self.assertIn(GEAR_CRAB, sent_gears)
        self.assertEqual(sent_gears[-1], GEAR_PARK)

    def test_depth_camera_enables_navigation(self) -> None:
        cfg = OpenArmHardwareConfig(
            chassis=ChassisConfig(can_interface="can0", control_period_s=0.03),
            camera=CameraConfig(backend="zed", enable_depth=True),
        )
        ft = FakeCanTransport()
        adapter = OpenArmHardware(
            cfg, episode_id="test-zed", motion_enabled=False, can_transport=ft, camera_reader=FakeDepthCamera()
        )
        try:
            with tempfile.TemporaryDirectory() as td:
                info = EpisodeInfo(
                    episode_id="test-zed",
                    task=adapter.instruction,
                    integration="openarm",
                    environment=adapter.description,
                    metadata={},
                    capabilities=["published_observations"],
                )
                svc = EnvironmentService(adapter, info, ArtifactStore(Path(td)))
                svc.initialize()
                svc_info = svc.info()
                self.assertTrue(nav_provider.supports_navigation(svc_info))
                specs = scene_provider.camera_tool_specs(svc_info.environment, segmentation_enabled=False)
                self.assertEqual([s.name for s in specs], ["view_env_state", "capture_scene", "locate"])
                self.assertEqual(ft.sent, [])
                svc.close()
        finally:
            adapter.close()
        self.assertEqual(ft.sent, [])


if __name__ == "__main__":
    unittest.main()
