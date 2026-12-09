"""Supervised physical OpenArm + FW-mini hardware adapter and EvoAB episode server.

Provides parity with ``evoab.embody.openarm.mujoco_sim`` for mobile-base verification:
- Same ``BaseMotionLimits`` / ``BaseOdometry`` / ``base_navigation`` contracts.
- Pure-Python SocketCAN FW-mini chassis driver (no ROS 2 required).
- Optional Stereolabs ZED RGB-D or OpenCV USB scene camera reader.
- Explicit ``--probe`` (read-only) vs ``--enable-motion`` (supervised episode) modes,
  with automatic ``GEAR_PARK`` braking on close, exception, ``SIGINT``, and ``SIGTERM``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import signal
import sys
import time
import tomllib
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from evoab.embody.openarm import HARDWARE
from evoab.embody.openarm.fw_mini_can import CanTransport, FWMiniCanBus
from evoab.envs.protocol.contracts import (
    BASE_VELOCITY,
    ActionCommand,
    BaseMotionLimits,
    BaseVelocityCommand,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    FiniteFloat,
    RequestRejected,
    StateMeasurement,
    StepReceipt,
)
from evoab.envs.protocol.hosting import serve_episode
from evoab.envs.protocol.pose import rpy_to_quaternion
from evoab.envs.protocol.snapshots import CameraFrame, CapturedObservation

MAX_VALID_DEPTH_M = 20.0


def _rotation_matrix_from_rpy(rpy: tuple[float, float, float]) -> np.ndarray:
    w, x, y, z = rpy_to_quaternion(rpy)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _extrinsic_from_pose(xyz_rpy: tuple[float, float, float, float, float, float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _rotation_matrix_from_rpy((xyz_rpy[3], xyz_rpy[4], xyz_rpy[5]))
    T[:3, 3] = np.array(xyz_rpy[:3], dtype=np.float64)
    return T


class ChassisConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    can_interface: str = Field(default="can2", min_length=1)
    control_period_s: FiniteFloat = Field(default=0.1, gt=0.01, le=0.5)
    command_hz: FiniteFloat = Field(default=50.0, ge=10.0, le=200.0)
    feedback_timeout_s: FiniteFloat = Field(default=2.0, gt=0.1, le=10.0)
    feedback_max_age_s: FiniteFloat = Field(default=0.5, gt=0.05, le=5.0)
    # Conservative defaults for physical FW-mini bring-up (ceiling matches simulation 0.30 / 0.90).
    max_linear_mps: FiniteFloat = Field(default=0.15, gt=0.0, le=0.30)
    max_angular_radps: FiniteFloat = Field(default=0.45, gt=0.0, le=0.90)
    braking_steps: int = Field(default=6, ge=2, le=20)
    # 4-wheel independent steering needs ~1.5-3s to unpark from +-54 deg before rolling.
    stall_timeout_s: FiniteFloat = Field(default=4.0, ge=0.5, le=10.0)


class NavigationGeometryConfig(BaseModel):
    """Matches simulation ``base_navigation`` metadata for RGB-D clearance & guarded navigation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    camera: str = Field(default="scene", min_length=1)
    base_radius_m: FiniteFloat = Field(default=0.28, gt=0.05, le=1.0)
    self_filter_radius_m: FiniteFloat = Field(default=0.50, gt=0.05, le=1.5)
    floor_z_base_m: FiniteFloat = Field(default=0.0)
    min_obstacle_height_m: FiniteFloat = Field(default=0.06, ge=0.01, le=0.5)
    max_obstacle_height_m: FiniteFloat = Field(default=0.90, gt=0.2, le=3.0)
    default_safety_margin_m: FiniteFloat = Field(default=0.08, ge=0.03, le=0.6)
    max_range_m: FiniteFloat = Field(default=4.0, gt=0.5, le=10.0)


class CameraConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: Literal["zed", "opencv", "none"] = "zed"
    device_index: int | str = Field(default=0)
    width: int = Field(default=640, ge=160)
    height: int = Field(default=480, ge=120)
    enable_depth: bool = True
    # Optical frame (+X right, +Y down, +Z forward) pose in base_link: [x, y, z, roll, pitch, yaw].
    # Default matches openarm_mujoco head ZED mount at (0.06, 0.0, 1.22) pitched down 40 deg.
    optical_in_base_xyz_rpy: tuple[
        FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat
    ] = (0.06, 0.0, 1.22, -2.2689, 0.0, -1.5708)

    @field_validator("device_index", mode="before")
    @classmethod
    def _validate_device_index(cls, value: int | str) -> int | str:
        if isinstance(value, bool):
            raise ValueError("device_index must be a non-negative integer or device path")
        if isinstance(value, int) and value < 0:
            raise ValueError("device_index integer must be >= 0")
        if isinstance(value, str) and not value.strip():
            raise ValueError("device_index path must be non-empty")
        return value


class OpenArmHardwareConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chassis: ChassisConfig = Field(default_factory=ChassisConfig)
    navigation: NavigationGeometryConfig = Field(default_factory=NavigationGeometryConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    max_episode_steps: int = Field(default=400, ge=10, le=5000)


class ZedCameraReader:
    """Lazy Stereolabs ZED SDK reader producing RGB, metric depth, and calibrated K/T."""

    def __init__(self, config: CameraConfig):
        import pyzed.sl as sl

        self._sl = sl
        self._config = config
        self._zed = sl.Camera()
        init = sl.InitParameters()
        init.camera_resolution = sl.RESOLUTION.VGA if config.width <= 672 else sl.RESOLUTION.HD720
        init.camera_fps = 30
        init.coordinate_units = sl.UNIT.METER
        init.depth_mode = sl.DEPTH_MODE.NEURAL if config.enable_depth else sl.DEPTH_MODE.NONE
        status = self._zed.open(init)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"Failed to open Stereolabs ZED camera: {status}")
        info = self._zed.get_camera_information()
        calib = info.camera_configuration.calibration_parameters.left_cam
        self._K = np.array(
            [[calib.fx, 0.0, calib.cx], [0.0, calib.fy, calib.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self._T_base_from_opt = _extrinsic_from_pose(config.optical_in_base_xyz_rpy)
        self._runtime = sl.RuntimeParameters()
        self._image = sl.Mat()
        self._depth = sl.Mat()

    def capture(self) -> CameraFrame:
        sl = self._sl
        if self._zed.grab(self._runtime) != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError("Stereolabs ZED grab() failed")
        self._zed.retrieve_image(self._image, sl.VIEW.LEFT)
        bgra = self._image.get_data()
        rgb = np.ascontiguousarray(bgra[:, :, 2::-1], dtype=np.uint8)
        depth_m = None
        if self._config.enable_depth:
            self._zed.retrieve_measure(self._depth, sl.MEASURE.DEPTH)
            raw = self._depth.get_data().astype(np.float32, copy=False)
            depth_m = np.where(
                np.isfinite(raw) & (raw > 0.05) & (raw < MAX_VALID_DEPTH_M),
                raw,
                np.nan,
            ).astype(np.float32)
        return CameraFrame(
            rgb=rgb,
            depth_m=depth_m,
            intrinsic_K=self._K,
            T_world_from_optical=self._T_base_from_opt,
            calibration={"frame": "base_link"},
        )

    def close(self) -> None:
        self._zed.close()


class OpenCVCameraReader:
    """USB RGB camera fallback using OpenCV (no depth)."""

    def __init__(self, config: CameraConfig):
        import cv2

        self._cv2 = cv2
        self._cap = cv2.VideoCapture(config.device_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open OpenCV camera device {config.device_index}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)

    def capture(self) -> CameraFrame:
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            raise RuntimeError("OpenCV camera read() failed")
        rgb = np.ascontiguousarray(bgr[:, :, ::-1], dtype=np.uint8)
        return CameraFrame(rgb=rgb)

    def close(self) -> None:
        self._cap.release()


def _build_camera_reader(config: CameraConfig):
    if config.backend == "none":
        return None
    if config.backend == "zed":
        return ZedCameraReader(config)
    return OpenCVCameraReader(config)


class OpenArmHardware:
    """Physical OpenArm FW-mini chassis adapter sharing the exact simulation navigation contracts."""

    def __init__(
        self,
        config: OpenArmHardwareConfig,
        *,
        episode_id: str,
        task: str = "chassis_verification",
        instruction: str = "Verify FW-mini mobile base motion and depth clearance safely.",
        motion_enabled: bool = False,
        can_transport: CanTransport | None = None,
        camera_reader=None,
    ):
        self.config = config
        self.episode_id = episode_id
        self.task = task
        self.instruction = instruction
        self.motion_enabled = motion_enabled
        self.limits = BaseMotionLimits(
            max_linear_mps=config.chassis.max_linear_mps,
            max_angular_radps=config.chassis.max_angular_radps,
            braking_steps=config.chassis.braking_steps,
            stall_timeout_s=config.chassis.stall_timeout_s,
        )
        self.bus = FWMiniCanBus(
            interface=config.chassis.can_interface,
            motion_enabled=motion_enabled,
            feedback_max_age_s=config.chassis.feedback_max_age_s,
            command_hz=config.chassis.command_hz,
            transport=can_transport,
        )
        try:
            self.bus.wait_for_feedback(timeout_s=config.chassis.feedback_timeout_s)
            self.camera = camera_reader if camera_reader is not None else _build_camera_reader(config.camera)
        except BaseException:
            self.bus.close()
            raise

        self.steps = 0
        self.ended = False
        self.outcome: dict | None = None
        self.description = self._describe()

    def _has_scene_camera(self) -> bool:
        return self.camera is not None

    def _has_scene_depth(self) -> bool:
        return self.camera is not None and self.config.camera.backend == "zed" and self.config.camera.enable_depth

    def _describe(self) -> EnvironmentDescription:
        cameras = []
        if self._has_scene_camera():
            has_depth = self._has_scene_depth()
            cameras.append(
                CameraDescription(
                    name="scene",
                    role="scene",
                    has_depth=has_depth,
                    has_calibration=has_depth,
                )
            )
        metadata: dict = {
            "robot": HARDWARE.robot,
            "backend": HARDWARE.backend,
            "physical_hardware": True,
            "observation_source": "fw_mini_socketcan",
            "chassis": "fw-mini",
            "can_interface": self.config.chassis.can_interface,
            "finish_statuses": ["success", "failure", "give_up"],
            BASE_VELOCITY: self.limits.model_dump(),
            "robot_prompt": (
                "You control a PHYSICAL OpenArm FW-mini omnidirectional mobile base over SocketCAN. "
                "Arms are disabled in this chassis-verification session. "
                "Move in small conservative increments, verify clearance with get_base_clearance when depth is available, "
                "and confirm stop_confirmed=true after every move."
            ),
        }
        if self._has_scene_depth():
            metadata["base_navigation"] = self.config.navigation.model_dump()
        return EnvironmentDescription(
            arms=[],
            cameras=cameras,
            control_frequency_hz=1.0 / self.config.chassis.control_period_s,
            max_episode_steps=self.config.max_episode_steps,
            metadata=metadata,
        )

    def episode_identity(self):
        return self.instruction, {
            "robot": HARDWARE.robot,
            "backend": HARDWARE.backend,
            "task_id": self.task,
            "can_interface": self.config.chassis.can_interface,
        }

    def read_state(self) -> EnvironmentState:
        odom, fb, age_s = self.bus.read_odometry()
        metadata: dict = {
            "base_odometry": odom.model_dump(),
            "chassis_gear": fb.gear,
            "feedback_age_s": round(age_s, 4),
        }
        io_state = self.bus.read_io_feedback()
        if io_state is not None:
            io, io_age_s = io_state
            if io_age_s <= self.config.chassis.feedback_max_age_s:
                metadata.update(
                    chassis_estop=io.estop,
                    chassis_rc_mode=io.joypad_ctrl,
                    chassis_rc_online=io.joypad_online,
                    chassis_charging=io.charge_state,
                    chassis_charger_connected=io.charger_connected,
                )
        wheel_angles = self.bus.read_wheel_angles_deg()
        if wheel_angles is not None:
            metadata["wheel_angles_deg"] = [round(a, 2) for a in wheel_angles]
        bms_state = self.bus.read_bms_feedback()
        if bms_state is not None:
            bms, soc_pct, _ = bms_state
            metadata["battery_voltage_v"] = round(bms.voltage_v, 2)
            if soc_pct is not None:
                metadata["battery_soc_pct"] = soc_pct
        return EnvironmentState(
            arms={},
            state_version=self.steps,
            native_steps=self.steps,
            ended=self.ended,
            metadata=metadata,
        )

    def measure_state(self) -> StateMeasurement:
        return StateMeasurement(state=self.read_state(), measured_at=time.time())

    def validate_commands(self, commands: list[ActionCommand], mode: str) -> None:
        raise RequestRejected("Arm commands are disabled in OpenArm chassis hardware verification")

    def step_base_velocity(self, command: BaseVelocityCommand) -> StepReceipt:
        if not self.motion_enabled:
            raise RequestRejected("OpenArm hardware server was started without --enable-motion")
        if self.ended:
            raise RequestRejected("Episode has ended")
        speed = math.hypot(command.vx_mps, command.vy_mps)
        if speed > self.limits.max_linear_mps + 1e-9 or abs(command.wz_radps) > self.limits.max_angular_radps + 1e-9:
            raise RequestRejected("Requested chassis velocity exceeds configured hardware safety limits")
        nonzero = speed > 0.0 or abs(command.wz_radps) > 0.0
        if nonzero and self.config.max_episode_steps - self.steps <= self.limits.braking_steps:
            raise RequestRejected("Remaining episode steps are reserved for braking")
        if nonzero:
            rejection = self.bus.check_motion_ready()
            if rejection is not None:
                raise RequestRejected(rejection)

        try:
            odom = self.bus.send_velocity_period(
                command.vx_mps,
                command.vy_mps,
                command.wz_radps,
                duration_s=self.config.chassis.control_period_s,
            )
        except BaseException:
            self.bus.park()
            raise
        self.steps += 1
        self.ended = self.steps >= self.config.max_episode_steps
        return StepReceipt(
            accepted=True,
            state=self.read_state(),
            stop_confirmed=odom.stationary,
            diagnostics={"executed_steps": 1},
        )

    def step_pose(self, command):
        raise RequestRejected("Arm pose commands are disabled in chassis verification mode")

    def step_joints(self, command):
        raise RequestRejected("Arm joint commands are disabled in chassis verification mode")

    def step_native(self, command):
        raise RequestRejected("Raw actions are unavailable on OpenArm hardware")

    def preview_joints(self, commands):
        raise RequestRejected("Joint previews are unavailable on OpenArm hardware")

    def capture(self, cameras: list[str] | None = None, *, high_resolution: bool = False) -> CapturedObservation:
        available = [c.name for c in self.description.cameras]
        if not available:
            if cameras:
                raise RequestRejected("No cameras are configured on this OpenArm hardware server")
            frames: dict[str, CameraFrame] = {}
        else:
            names = available if cameras is None else cameras
            if not names or len(set(names)) != len(names) or not set(names) <= set(available):
                raise RequestRejected(f"Select distinct cameras from {', '.join(available)}")
            assert self.camera is not None
            frames = {"scene": self.camera.capture()} if "scene" in names else {}

        state = self.read_state()
        return CapturedObservation(
            self.episode_id,
            self.steps,
            time.time(),
            state.model_dump(mode="json"),
            frames,
            terminated=self.outcome is not None and self.steps < self.config.max_episode_steps,
            truncated=self.steps >= self.config.max_episode_steps,
        )

    def finish(self, reason: str, status: str | None = None) -> dict:
        self.bus.park()
        if self.outcome is None:
            self.ended = True
            self.outcome = {
                "task_success": None,
                "native_steps": self.steps,
                "reason": reason,
                "task_id": self.task,
            }
        return dict(self.outcome)

    def close(self) -> None:
        self.bus.close()
        if self.camera is not None:
            try:
                self.camera.close()
            except Exception:
                pass
            self.camera = None


def get_integration_spec():
    """Register physical OpenArm hardware client spec (mirrors r1_lite hardware safety policy)."""
    from evoab.agent.context.prompt import Prompt, register_prompt_builder
    from evoab.envs.episode_tools import BASE_MODULE, EPISODE_MODULE, NAVIGATION_MODULE, SCENE_MODULE
    from evoab.envs.gripper import build_gripper_spec, validate_gripper_cli
    from evoab.envs.prepared_episode import PreparedEpisodeSession

    @register_prompt_builder(HARDWARE.integration)
    def prompt(context):
        return Prompt(
            user=context.task or (context.episode.instruction if context.episode else ""),
            system=(
                f"You control the `{HARDWARE.integration}` physical robot through the declared tools. "
                "Follow safety bounds, verify effects from live observations, and never replay uncertain motion."
            ),
        )

    def validate(args):
        validate_gripper_cli(args)
        if args.deploy or args.action_model_url:
            raise ValueError("OpenArm hardware requires a prepared --env-url and local EvoAB control")

    spec = build_gripper_spec(
        name=HARDWARE.integration,
        create_session=PreparedEpisodeSession,
        validate_cli=validate,
        tool_modules=(SCENE_MODULE, BASE_MODULE, NAVIGATION_MODULE, EPISODE_MODULE),
    )
    spec.allow_automatic_retry = False
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware-config", type=Path, required=True, help="TOML configuration for OpenArm FW-mini hardware")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", action="store_true", help="Read-only check: verify FW-mini CAN feedback & camera, then exit")
    mode.add_argument("--enable-motion", action="store_true", help="Serve a supervised physical chassis episode")
    parser.add_argument("--task", default="chassis_verification")
    parser.add_argument("--instruction", default="Verify FW-mini mobile base motion and depth clearance safely.")
    parser.add_argument("--run-id", default="openarm-hw-probe")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=HARDWARE.default_port)
    args = parser.parse_args()

    if args.enable_motion and args.output_dir is None:
        parser.error("--enable-motion requires --output-dir")

    raw = tomllib.loads(args.hardware_config.read_text(encoding="utf-8"))
    config = OpenArmHardwareConfig.model_validate(raw)

    active: list[OpenArmHardware] = []

    def _safe_park_and_exit(signum, _frame):
        for adapter in list(active):
            adapter.close()
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, _safe_park_and_exit)
    signal.signal(signal.SIGTERM, _safe_park_and_exit)

    def factory() -> OpenArmHardware:
        adapter = OpenArmHardware(
            config,
            episode_id=args.run_id,
            task=args.task,
            instruction=args.instruction,
            motion_enabled=args.enable_motion,
        )
        active.append(adapter)
        return adapter

    if args.probe:
        adapter = factory()
        try:
            time.sleep(0.15)
            obs = adapter.capture()
            summary = {
                "state": obs.state,
                "cameras": {
                    name: {
                        "rgb_shape": list(frame.rgb.shape) if frame.rgb is not None else None,
                        "has_depth": frame.depth_m is not None,
                        "has_calibration": frame.intrinsic_K is not None,
                    }
                    for name, frame in obs.cameras.items()
                },
            }
            print(json.dumps(summary, indent=2))
        finally:
            adapter.close()
        return

    serve_episode(
        factory,
        args,
        HARDWARE.integration,
        capabilities=("published_observations",),
    )


if __name__ == "__main__":
    main()
