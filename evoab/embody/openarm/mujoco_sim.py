"""Serve an OpenArm 2.0 tabletop or reach episode in Enactic's bimanual fixed-pedestal MuJoCo scene."""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from evoab.embody.capsule_path import SerialCapsuleGuard
from evoab.embody.kinematics import IKGuards, KinematicArm
from evoab.embody.mujoco import stack as mujoco_stack
from evoab.embody.mujoco.adapter import FixedBaseMuJoCoAdapter, load_mujoco_hardware_config
from evoab.embody.openarm import MUJOCO
from evoab.embody.openarm.self_collision import make_openarm_collision_from_frames, openarm_capsule_links
from evoab.embody.openarm.stack import TABLE_HEIGHT, build_stack_model
from evoab.embody.pose_control import CONTROL_PERIOD_S, Workspace, bounded_motion_profiles, pose_step_limits
from evoab.envs.protocol.contracts import (
    ArmControlCapabilities, ArmDescription, CameraDescription, EnvironmentDescription, Pose, PosePathCheckRequest, PosePathFailure,
)
from evoab.envs.protocol.pose import quaternion_distance
from evoab.envs.protocol.snapshots import image_recording_stride
from evoab.envs.simulation import asset_root, serve_episode, server_parser

REVISION = "d06b67e74840637e1024dbeaf84336eba79aa547"
SCENE = "v2/pedestal/pedestal.xml"
SIDES = ("left", "right")
REACH_SIDES = {"reach_left": "left", "reach_right": "right"}
TASKS = (*REACH_SIDES, mujoco_stack.TASK)
CAMERAS = {"scene": "camera_head_left", "left_wrist": "camera_wrist_left", "right_wrist": "camera_wrist_right"}
REACH_CONTROL_HZ = 20
LIFT_M = 0.04
POSITION_TOLERANCE_M = 0.005
ORIENTATION_TOLERANCE_RAD = 0.05


@dataclass(frozen=True)
class Arm:
    names: list[str]
    site: int
    qpos: np.ndarray
    dofs: np.ndarray
    drives: np.ndarray
    limits: np.ndarray
    fingers: np.ndarray
    gripper_drive: int
    open_angle: float

    @classmethod
    def from_model(cls, model: mujoco.MjModel, side: str) -> Arm:
        names = [f"openarm_{side}_joint{i}" for i in range(1, 8)]
        joints = [model.joint(name).id for name in names]
        drives = np.array([model.actuator(f"{side}_joint{i}_ctrl").id for i in range(1, 8)])
        bounds = model.jnt_range[joints]
        motor = model.actuator_ctrlrange[drives]
        limits = np.column_stack((np.maximum(bounds[:, 0], motor[:, 0]), np.minimum(bounds[:, 1], motor[:, 1])))
        fingers = [model.joint(f"openarm_{side}_finger_joint{i}").id for i in (1, 2)]
        finger_range = model.jnt_range[fingers[0]]
        return cls(names, model.site(f"{side}_ee_control_point").id, model.jnt_qposadr[joints],
                   model.jnt_dofadr[joints], drives, limits, model.jnt_qposadr[fingers],
                   model.actuator(f"{side}_finger1_ctrl").id, float(finger_range[np.argmax(np.abs(finger_range))]))

    def pose(self, data: mujoco.MjData) -> Pose:
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, data.site_xmat[self.site])
        return Pose(position=data.site_xpos[self.site], quaternion=quat)


class OpenArm(FixedBaseMuJoCoAdapter):
    def __init__(self, root: Path, task: str, run_id: str, seed: int, max_steps: int, *,
                 guards: IKGuards | None = None, workspace: dict[str, Workspace] | None = None,
                 calibrated: bool = True) -> None:
        model = (build_stack_model(root / SCENE, seed) if task == mujoco_stack.TASK
                 else mujoco.MjModel.from_xml_path(str(root / SCENE)))
        control_hz = 1 / CONTROL_PERIOD_S if task == mujoco_stack.TASK else REACH_CONTROL_HZ
        max_step_m, max_step_rad = pose_step_limits(control_hz)
        self._init_mujoco(model, {side: Arm.from_model(model, side) for side in SIDES},
                          episode_id=run_id, max_steps=max_steps, substeps=round(1 / (control_hz * model.opt.timestep)),
                          max_step_m=max_step_m, max_step_rad=max_step_rad, camera_names=CAMERAS,
                          low_resolution_size=(480, 300), high_resolution_size=(960, 600),
                          calibrated=calibrated, guards=guards, workspace=workspace)
        mujoco.mj_resetDataKeyframe(model, self.data, model.key("home").id)
        mujoco.mj_forward(model, self.data)
        self.task, self.seed = task, seed
        self.stack_steps = 0
        if task == mujoco_stack.TASK:
            self.instruction = mujoco_stack.INSTRUCTION
        else:
            self.side = REACH_SIDES[task]
            self.start = self.arms[self.side].pose(self.data)
            x, y, z = self.start.position
            self.goal = Pose(position=(x, y, z + LIFT_M), quaternion=self.start.quaternion)
            self.instruction = (f"Measure the starting pose of the {self.side} wrist. Raise it by 4 cm along world +Z "
                                "while keeping its orientation. Verify the measured lift to within 5 mm and 0.05 rad.")
        self.description = EnvironmentDescription(
            arms=[ArmDescription(name=side, control_frame="world", rotation_radius_m=max_step_m / max_step_rad,
                                 grasp_site_description=(f"OpenArm wrist site {side}_ee_control_point. The pinch surface "
                                                         "is approximately 0.15 m along its local -Z axis."),
                                 joint_names=arm.names, control=ArmControlCapabilities(commands=["pose"]))
                  for side, arm in self.arms.items()],
            cameras=[CameraDescription(name=name, role="scene" if name == "scene" else "wrist",
                                       has_depth=False, has_calibration=calibrated) for name in CAMERAS],
            control_frequency_hz=control_hz, max_episode_steps=max_steps,
            metadata={"robot": MUJOCO.robot, "backend": MUJOCO.backend, "physical_hardware": False,
                      "observation_source": "mujoco", "native_scene": SCENE, "image_recording_stride": image_recording_stride(control_hz),
                      "normalized_opening_tolerance": 0.05, "finish_statuses": ["success", "failure", "give_up"],
                      "motion_profiles": bounded_motion_profiles(max_step_m)},
        )

    def episode_identity(self) -> tuple[str, dict[str, str | int]]:
        return self.instruction, {"robot": MUJOCO.robot, "backend": MUJOCO.backend, "task_id": self.task,
                             "seed": self.seed, "native_revision": REVISION, "native_scene": SCENE, "simulator_version": mujoco.__version__}

    def _capsule_guards(
        self, reference: mujoco.MjData, chains: Mapping[str, KinematicArm],
    ) -> dict[str, SerialCapsuleGuard]:
        guards = {}
        for side, chain in chains.items():
            frames = {
                name: (reference.body(name).xpos, reference.body(name).xmat.reshape(3, 3))
                for name in openarm_capsule_links(side)
            }
            guards[side] = make_openarm_collision_from_frames(side, chain.offsets[:-1], chain.axes, frames)
        return guards

    def _arm_gripper_state(self, side: str) -> tuple[float, float]:
        arm = self.arms[side]
        return (float(np.clip(self.data.qpos[arm.fingers].mean() / arm.open_angle, 0, 1)),
                float(np.clip(self.data.ctrl[arm.gripper_drive] / arm.open_angle, 0, 1)))

    def _set_gripper_control(self, control, side, opening):
        if opening is not None:
            arm = self.arms[side]
            control[arm.gripper_drive] = opening * arm.open_angle

    def _after_step(self):
        if self.task == mujoco_stack.TASK:
            stacked = mujoco_stack.is_released_stack(self.model, self.data, TABLE_HEIGHT)
            self.stack_steps = self.stack_steps + 1 if stacked else 0

    def check_pose_path(self, request: PosePathCheckRequest) -> PosePathFailure | None:
        return self._check_pose_path_impl(request, position_tolerance_m=1e-8, orientation_tolerance_rad=1e-6,
                                          joint_tolerance_rad=0, require_state_version=True)

    def _task_result(self) -> dict:
        if self.task == mujoco_stack.TASK:
            return {"task_success": self.stack_steps >= mujoco_stack.STABLE_STEPS, "stack_steps": self.stack_steps,
                    "task_id": self.task, "seed": self.seed}
        final = self.arms[self.side].pose(self.data)
        error = math.dist(final.position, self.goal.position)
        angle = quaternion_distance(final.quaternion, self.goal.quaternion)
        return {
            "task_success": self.steps > 0 and error <= POSITION_TOLERANCE_M and angle <= ORIENTATION_TOLERANCE_RAD,
            "arm": self.side, "measured_lift_m": final.position[2] - self.start.position[2],
            "position_error_m": error, "orientation_error_rad": angle,
        }

    def finish(self, reason: str, status: str | None = None) -> dict:
        if self.outcome is None:
            self.outcome = {**self._task_result(), "native_steps": self.steps, "reason": reason}
        return self.outcome


def main() -> None:
    parser = server_parser(__doc__, MUJOCO.default_port)
    parser.add_argument("--max-steps", type=int, help="Control-step limit (stack_blocks: 1200, reach: 160)")
    parser.add_argument("--hardware-config", type=Path, help="Apply IK guards and control-frame workspace bounds")
    parser.add_argument("--calibrated", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.max_steps is None:
        args.max_steps = 1200 if args.task == mujoco_stack.TASK else 160
    if args.task not in TASKS or args.max_steps < 1 or args.seed < 0 or args.depth:
        parser.error("Use stack_blocks, reach_left or reach_right with RGB, a nonnegative seed and a positive step limit")
    root = asset_root(args.native_root, REVISION, Path(__file__).with_name("SHA256SUMS"))
    guards, workspace = load_mujoco_hardware_config(args.hardware_config, SIDES)
    serve_episode(lambda: OpenArm(root, args.task, args.run_id, args.seed, args.max_steps,
                                  guards=guards, workspace=workspace, calibrated=args.calibrated), args, MUJOCO.integration)


if __name__ == "__main__":
    main()
