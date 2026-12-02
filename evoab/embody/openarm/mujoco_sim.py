"""Serve an OpenArm 2.0 tabletop or reach episode in Enactic's bimanual fixed-pedestal MuJoCo scene."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from evoab.embody.openarm import MUJOCO
from evoab.embody.openarm.stack import TABLE_HEIGHT, build_stack_model
from evoab.envs import mujoco_stack
from evoab.envs.protocol.contracts import (
    ActionCommand, ArmCommand, ArmControlCapabilities, ArmDescription, ArmState, CameraDescription,
    EnvironmentDescription, EnvironmentState, HoldTarget, JointCommand, NativeCommand, Pose, PoseCommand, PosePathCheckRequest,
    PosePathFailure, RequestRejected, StateMeasurement, StepReceipt,
)
from evoab.envs.protocol.snapshots import CameraFrame, CapturedObservation, image_recording_stride
from evoab.envs.simulation import serve_episode, server_parser, source_root
from evoab.tools.gripper.pose import quaternion_distance, quaternion_multiply

REVISION = "d06b67e74840637e1024dbeaf84336eba79aa547"
SCENE = "v2/pedestal/pedestal.xml"
SIDES = ("left", "right")
REACH_SIDES = {"reach_left": "left", "reach_right": "right"}
TASKS = (*REACH_SIDES, mujoco_stack.TASK)
CAMERAS = {"scene": "camera_head_left", "left_wrist": "camera_wrist_left", "right_wrist": "camera_wrist_right"}
CONTROL_HZ = 20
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
        limits = np.stack((np.maximum(bounds[:, 0], motor[:, 0]), np.minimum(bounds[:, 1], motor[:, 1])))
        fingers = [model.joint(f"openarm_{side}_finger_joint{i}").id for i in (1, 2)]
        finger_range = model.jnt_range[fingers[0]]
        return cls(names, model.site(f"{side}_ee_control_point").id, model.jnt_qposadr[joints],
                   model.jnt_dofadr[joints], drives, limits, model.jnt_qposadr[fingers],
                   model.actuator(f"{side}_finger1_ctrl").id, float(finger_range[np.argmax(np.abs(finger_range))]))

    def pose(self, data: mujoco.MjData) -> Pose:
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, data.site_xmat[self.site])
        return Pose(position=data.site_xpos[self.site], quaternion=quat)

    def solve(self, model: mujoco.MjModel, scratch: mujoco.MjData, target: Pose) -> np.ndarray | None:
        """Solve on scratch state using the world-frame site Jacobian and a measured joint seed."""
        scratch.qpos[self.qpos] = np.clip(scratch.qpos[self.qpos], *self.limits)
        jac_pos, jac_rot = np.empty((3, model.nv)), np.empty((3, model.nv))
        rot_error, quat = np.empty(3), np.empty(4)
        for _ in range(64):
            mujoco.mj_kinematics(model, scratch)
            mujoco.mj_comPos(model, scratch)
            pos_error = target.position - scratch.site_xpos[self.site]
            mujoco.mju_mat2Quat(quat, scratch.site_xmat[self.site])
            relative = quaternion_multiply(target.quaternion, quat * [1, -1, -1, -1])
            mujoco.mju_quat2Vel(rot_error, relative, 1.0)
            if np.linalg.norm(pos_error) < 0.0003 and np.linalg.norm(rot_error) < 0.003:
                return scratch.qpos[self.qpos].copy()
            mujoco.mj_jacSite(model, scratch, jac_pos, jac_rot, self.site)
            jac = np.vstack((jac_pos[:, self.dofs], 0.2 * jac_rot[:, self.dofs]))
            error = np.r_[pos_error, 0.2 * rot_error]
            delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.0001 * np.eye(6), error)
            joints = scratch.qpos[self.qpos]
            scratch.qpos[self.qpos] = np.clip(joints + np.clip(delta, -0.12, 0.12), *self.limits)
        return None


class OpenArm:
    def __init__(self, root: Path, task: str, run_id: str, seed: int, max_steps: int) -> None:
        self.model = (build_stack_model(root / SCENE, seed) if task == mujoco_stack.TASK
                      else mujoco.MjModel.from_xml_path(str(root / SCENE)))
        self.data = mujoco.MjData(self.model)
        self.scratch = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        mujoco.mj_forward(self.model, self.data)
        self.arms = {side: Arm.from_model(self.model, side) for side in SIDES}
        self.arm_dofs = np.concatenate([arm.dofs for arm in self.arms.values()])
        self.substeps = round(1 / (CONTROL_HZ * self.model.opt.timestep))
        self.task, self.run_id, self.seed = task, run_id, seed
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
        self.steps = 0
        self.outcome: dict | None = None
        self.renderers: dict[int, mujoco.Renderer] = {}
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = 960, 600
        self.description = EnvironmentDescription(
            arms=[ArmDescription(name=side, control_frame="world", rotation_radius_m=0.12,
                                 grasp_site_description=(f"OpenArm wrist site {side}_ee_control_point. The pinch surface "
                                                         "is approximately 0.15 m along its local -Z axis."),
                                 joint_names=arm.names, control=ArmControlCapabilities(commands=["pose"]))
                  for side, arm in self.arms.items()],
            cameras=[CameraDescription(name=name, role="scene" if name == "scene" else "wrist",
                                       has_depth=False, has_calibration=True) for name in CAMERAS],
            control_frequency_hz=CONTROL_HZ, max_episode_steps=max_steps,
            metadata={"robot": MUJOCO.robot, "backend": MUJOCO.backend, "physical_hardware": False,
                      "observation_source": "mujoco", "native_scene": SCENE, "image_recording_stride": image_recording_stride(CONTROL_HZ),
                      "normalized_opening_tolerance": 0.05, "finish_statuses": ["success", "failure", "give_up"],
                      "motion_profiles": {
                          "precision": {"max_step_m": 0.01, "position_tolerance_m": 0.003, "orientation_tolerance_rad": 0.035},
                      }},
        )
        if task == mujoco_stack.TASK:
            self.description.metadata.update(table_height_m=TABLE_HEIGHT, block_size_m=2 * mujoco_stack.HALF_BLOCK)

    @property
    def ended(self) -> bool:
        return self.outcome is not None or self.steps >= self.description.max_episode_steps

    def episode_identity(self) -> tuple[str, dict[str, str | int]]:
        return self.instruction, {"robot": MUJOCO.robot, "backend": MUJOCO.backend, "task_id": self.task,
                             "seed": self.seed, "native_revision": REVISION, "native_scene": SCENE, "simulator_version": mujoco.__version__}

    def read_state(self) -> EnvironmentState:
        return EnvironmentState(arms={side: ArmState(
            control_pose=arm.pose(self.data), joints=self.data.qpos[arm.qpos].tolist(),
            gripper=float(np.clip(self.data.qpos[arm.fingers].mean() / arm.open_angle, 0, 1)),
            gripper_command=float(np.clip(self.data.ctrl[arm.gripper_drive] / arm.open_angle, 0, 1)),
            metadata={"gripper_opening_measured": True},
        ) for side, arm in self.arms.items()}, state_version=self.steps, native_steps=self.steps, ended=self.ended)

    def measure_state(self) -> StateMeasurement:
        return StateMeasurement(state=self.read_state(), measured_at=time.time())

    def validate_commands(self, commands: list[ActionCommand], mode: str) -> None:
        for command in commands:
            if (mode != "pose" or not isinstance(command, PoseCommand) or command.solver != "native"
                    or command.arms.keys() != self.arms.keys()
                    or any(not isinstance(target, (ArmCommand, HoldTarget)) for target in command.arms.values())):
                raise RequestRejected("Supply one native pose or hold per OpenArm arm")

    def check_pose_path(self, request: PosePathCheckRequest) -> PosePathFailure | None:
        measured = self.read_state()
        start = request.start.state
        if start.state_version != measured.state_version or start.arms.keys() != self.arms.keys():
            raise RequestRejected("Supply the current measured OpenArm state")
        for side, current in measured.arms.items():
            expected = start.arms[side]
            if (not np.array_equal(expected.joints, current.joints)
                    or math.dist(expected.control_pose.position, current.control_pose.position) > 1e-8
                    or quaternion_distance(expected.control_pose.quaternion, current.control_pose.quaternion) > 1e-6):
                raise RequestRejected(f"The {side} arm differs from the measured start")
        self.scratch.qpos[:] = self.data.qpos
        for index, waypoint in enumerate(request.waypoints):
            if waypoint.keys() != self.arms.keys():
                raise RequestRejected("Each waypoint must include both OpenArm arms")
            for side, arm in self.arms.items():
                if arm.solve(self.model, self.scratch, waypoint[side]) is None:
                    return PosePathFailure(arm=side, waypoint_index=index, reason="ik_no_solution")
        return None

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        if self.ended:
            raise RequestRejected("The OpenArm episode has ended")
        self.validate_commands([command], "pose")
        self.scratch.qpos[:] = self.data.qpos
        control = self.data.ctrl.copy()
        for side, target in command.arms.items():
            arm = self.arms[side]
            if isinstance(target, HoldTarget):
                joints = self.data.qpos[arm.qpos]
            else:
                joints = arm.solve(self.model, self.scratch, target.pose)
                if joints is None:
                    return StepReceipt(accepted=False, state=self.read_state(), execution_outcome="none",
                                       diagnostics={"reason": "ik_no_solution", "arm": side})
            control[arm.drives] = joints
            if target.gripper is not None:
                control[arm.gripper_drive] = target.gripper * arm.open_angle
        self.data.ctrl[:] = control
        for _ in range(self.substeps):
            self.data.qfrc_applied[self.arm_dofs] = self.data.qfrc_bias[self.arm_dofs]
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        if self.task == mujoco_stack.TASK:
            stacked = mujoco_stack.is_released_stack(self.model, self.data, TABLE_HEIGHT)
            self.stack_steps = self.stack_steps + 1 if stacked else 0
        return StepReceipt(accepted=True, state=self.read_state())

    step_pose_with_hold = step_pose

    def step_joints(self, command: JointCommand) -> StepReceipt:
        raise RequestRejected("OpenArm accepts pose commands")

    def step_native(self, command: NativeCommand) -> StepReceipt:
        raise RequestRejected("OpenArm accepts pose commands")

    def preview_joints(self, commands: list[JointCommand]) -> dict[str, Any]:
        raise RequestRejected("Joint previews are unavailable")

    def capture(self, cameras: list[str] | None = None, *, high_resolution: bool = False) -> CapturedObservation:
        names = list(CAMERAS) if cameras is None else cameras
        if not names or len(set(names)) != len(names) or not set(names) <= CAMERAS.keys():
            raise RequestRejected("Select distinct OpenArm cameras from scene, left_wrist and right_wrist")
        width, height = (960, 600) if high_resolution else (480, 300)
        if width not in self.renderers:
            self.renderers[width] = mujoco.Renderer(self.model, height=height, width=width)
        renderer = self.renderers[width]
        frames = {}
        for name in names:
            camera = self.model.camera(CAMERAS[name])
            renderer.update_scene(self.data, camera=camera.id)
            focal = 0.5 * height / math.tan(math.radians(float(camera.fovy[0])) / 2)
            intrinsic = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
            world = np.eye(4)
            world[:3, :3] = self.data.cam_xmat[camera.id].reshape(3, 3) @ np.diag([1, -1, -1])
            world[:3, 3] = self.data.cam_xpos[camera.id]
            frames[name] = CameraFrame(renderer.render(), intrinsic_K=intrinsic, T_world_from_optical=world)
        return CapturedObservation(self.run_id, self.steps, time.time(), self.read_state().model_dump(mode="json"),
                                   frames, terminated=self.outcome is not None, truncated=self.steps >= self.description.max_episode_steps)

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

    def close(self) -> None:
        for renderer in self.renderers.values():
            renderer.close()
        self.renderers.clear()


def main() -> None:
    parser = server_parser(__doc__, 18792)
    parser.add_argument("--max-steps", type=int, help="Control-step limit (stack_blocks: 1200, reach: 160)")
    args = parser.parse_args()
    if args.max_steps is None:
        args.max_steps = 1200 if args.task == mujoco_stack.TASK else 160
    if args.task not in TASKS or args.max_steps < 1 or args.seed < 0 or args.depth:
        parser.error("Use stack_blocks, reach_left or reach_right with RGB, a nonnegative seed and a positive step limit")
    root = source_root(args.native_root, REVISION)
    serve_episode(lambda: OpenArm(root, args.task, args.run_id, args.seed, args.max_steps), args, MUJOCO.integration)


if __name__ == "__main__":
    main()
