"""Shared fixed-base MuJoCo robot adapter for guarded pose control and camera rendering."""

from __future__ import annotations

import math
import time
import tomllib
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from evoab.embody.capsule_path import SerialCapsuleGuard
from evoab.embody.kinematics import IKGuards, KinematicArm, KinematicsConfig, PosePathIK
from evoab.embody.mujoco.kinematics import arm_chain
from evoab.embody.pose_control import (
    Workspace,
    rejected_ik_step,
    same_pose,
    select_cameras,
    validate_path_start,
    validate_pose_commands,
    within_pose_step,
)
from evoab.envs.protocol.contracts import (
    ActionCommand,
    ArmState,
    EnvironmentDescription,
    EnvironmentState,
    HoldTarget,
    JointCommand,
    NativeCommand,
    Pose,
    PoseCommand,
    PosePathCheckRequest,
    PosePathFailure,
    RequestRejected,
    StateMeasurement,
    StepReceipt,
)
from evoab.envs.protocol.snapshots import CameraFrame, CapturedObservation

if TYPE_CHECKING:
    import mujoco


def load_mujoco_hardware_config(
    path: Path | None, arm_names: Collection[str],
) -> tuple[IKGuards, dict[str, Workspace]]:
    """Read native IK guards and optional workspace bounds in the simulated control frame."""
    if path is None:
        return IKGuards(), {}
    with path.open("rb") as file:
        config = tomllib.load(file)
    kinematics = config.get("kinematics", {})
    if not isinstance(kinematics, dict) or set(kinematics) - KinematicsConfig.model_fields.keys():
        raise ValueError("Invalid [kinematics] section")
    if set(kinematics) & {"urdf", "base_link", "tip_links"}:
        chain = KinematicsConfig.model_validate(kinematics)
        if set(chain.tip_links) != set(arm_names):
            raise ValueError("Configure a tip link for each arm")
    guards = IKGuards.model_validate(kinematics.get("guards", {}))

    workspace: dict[str, Workspace] = {}
    raw_workspace = config.get("workspace")
    if raw_workspace is not None:
        if not isinstance(raw_workspace, dict):
            raise ValueError("The [workspace] section must be a TOML table")
        allowed = set(arm_names)
        unknown = set(raw_workspace) - allowed
        if unknown:
            raise ValueError(f"Unknown workspace arm(s): {sorted(unknown)}")
        workspace = {side: Workspace.model_validate(bounds) for side, bounds in raw_workspace.items()}
    return guards, workspace


def render_camera_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    camera_name: str,
    *,
    width: int,
    height: int,
    calibrated: bool,
) -> CameraFrame:
    camera = model.camera(camera_name)
    renderer.update_scene(data, camera=camera.id)
    rgb = renderer.render()
    if not calibrated:
        return CameraFrame(rgb)
    focal = 0.5 * height / math.tan(math.radians(float(camera.fovy[0])) / 2)
    intrinsic = np.array([[focal, 0.0, (width - 1) / 2], [0.0, focal, (height - 1) / 2], [0.0, 0.0, 1.0]])
    world = np.eye(4)
    world[:3, :3] = data.cam_xmat[camera.id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    world[:3, 3] = data.cam_xpos[camera.id]
    return CameraFrame(rgb, intrinsic_K=intrinsic, T_world_from_optical=world)


class FixedBaseMuJoCoAdapter:
    """Common pose-step, IK-guard, workspace and rendering loop for fixed-base MuJoCo robots."""

    model: mujoco.MjModel
    data: mujoco.MjData
    arms: dict[str, Any]
    ik: PosePathIK
    description: EnvironmentDescription
    episode_id: str
    max_steps: int
    substeps: int
    max_step_m: float
    max_step_rad: float
    workspace: dict[str, Workspace]
    calibrated: bool
    _camera_names: Mapping[str, str]
    low_resolution_size: tuple[int, int]
    high_resolution_size: tuple[int, int]

    def _init_mujoco(
        self,
        model: mujoco.MjModel,
        arms: dict[str, Any],
        *,
        episode_id: str,
        max_steps: int,
        substeps: int,
        max_step_m: float,
        max_step_rad: float,
        camera_names: Mapping[str, str],
        low_resolution_size: tuple[int, int],
        high_resolution_size: tuple[int, int],
        calibrated: bool,
        guards: IKGuards | None = None,
        workspace: Mapping[str, Workspace] | None = None,
    ) -> None:
        import mujoco

        self.model = model
        self.data = mujoco.MjData(model)
        self.arms = arms
        self.episode_id = episode_id
        self.max_steps = max_steps
        self.substeps = substeps
        self.max_step_m = max_step_m
        self.max_step_rad = max_step_rad
        self.workspace = dict(workspace or {})
        self.calibrated = calibrated
        self._camera_names = dict(camera_names)
        self.low_resolution_size = low_resolution_size
        self.high_resolution_size = high_resolution_size
        self.steps = 0
        self.outcome: dict | None = None
        self.renderers: dict[tuple[int, int], mujoco.Renderer] = {}

        # Build serial-arm kinematic chains at zero arm joint angles before applying home poses.
        reference = mujoco.MjData(model)
        for arm in arms.values():
            reference.qpos[arm.qpos] = 0.0
        mujoco.mj_kinematics(model, reference)
        chains = {
            side: arm_chain(model, reference, site=arm.site, dofs=arm.dofs, qpos=arm.qpos, limits=arm.limits)
            for side, arm in arms.items()
        }
        self.ik = PosePathIK(reference.qpos, chains, guards,
                             capsule_guards=self._capsule_guards(reference, chains))
        self._arm_dofs = np.concatenate([arm.dofs for arm in arms.values()])
        self.model.vis.global_.offwidth = max(low_resolution_size[0], high_resolution_size[0])
        self.model.vis.global_.offheight = max(low_resolution_size[1], high_resolution_size[1])

    def _capsule_guards(
        self, reference: mujoco.MjData, chains: Mapping[str, KinematicArm],
    ) -> dict[str, SerialCapsuleGuard]:
        return {}

    @property
    def ended(self) -> bool:
        return self.outcome is not None or self.steps >= self.max_steps

    @property
    def terminated(self) -> bool:
        return self.outcome is not None and self.steps < self.max_steps

    def site_pose(self, site_id: int) -> Pose:
        import mujoco

        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, self.data.site_xmat[site_id])
        return Pose(position=self.data.site_xpos[site_id], quaternion=quaternion)

    def _arm_gripper_state(self, side: str) -> tuple[float, float]:
        raise NotImplementedError

    def _set_gripper_control(self, control: np.ndarray, side: str, opening: float | None) -> None:
        raise NotImplementedError

    def _after_step(self) -> None:
        pass

    def read_state(self) -> EnvironmentState:
        arm_states = {}
        for side, arm in self.arms.items():
            gripper, gripper_command = self._arm_gripper_state(side)
            arm_states[side] = ArmState(
                control_pose=self.site_pose(arm.site),
                joints=self.data.qpos[arm.qpos].tolist(),
                gripper=gripper,
                gripper_command=gripper_command,
                metadata={"gripper_opening_measured": True},
            )
        return EnvironmentState(arms=arm_states, state_version=self.steps, native_steps=self.steps, ended=self.ended)

    def measure_state(self) -> StateMeasurement:
        return StateMeasurement(state=self.read_state(), measured_at=time.time())

    def validate_commands(self, commands: list[ActionCommand], mode: str) -> None:
        validate_pose_commands(commands, mode, self.arms.keys(), workspace=self.workspace)

    def _validate_measured_workspace(self, state: EnvironmentState) -> None:
        for side, bounds in self.workspace.items():
            if not bounds.contains(state.arms[side].control_pose.position):
                raise RequestRejected(f"{side} measured pose is outside its configured workspace")

    def _check_pose_path_impl(
        self,
        request: PosePathCheckRequest,
        *,
        position_tolerance_m: float = 0.001,
        orientation_tolerance_rad: float = 0.01,
        joint_tolerance_rad: float = 0.01,
        require_state_version: bool = False,
    ) -> PosePathFailure | None:
        measured = self.read_state()
        validate_path_start(
            request.start.state,
            measured,
            position_tolerance_m=position_tolerance_m,
            orientation_tolerance_rad=orientation_tolerance_rad,
            joint_tolerance_rad=joint_tolerance_rad,
            require_state_version=require_state_version,
        )
        self._validate_measured_workspace(measured)
        for waypoint in request.waypoints:
            for side, bounds in self.workspace.items():
                if side in waypoint and not bounds.contains(waypoint[side].position):
                    raise RequestRejected(f"{side} target is outside its configured workspace")
        seed = self.ik.seed_from_joints({side: arm.joints for side, arm in measured.arms.items()})
        start_poses = {side: arm.control_pose for side, arm in measured.arms.items()}
        return self.ik.check_path(request.waypoints, seed, start_poses)

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        import mujoco

        if self.ended:
            raise RequestRejected("The episode has ended")
        self.validate_commands([command], "pose")
        state = self.read_state()
        self._validate_measured_workspace(state)
        # Validate every arm before solving IK so RequestRejected never depends on arm dict order.
        requested: dict[str, tuple[Pose | None, float | None]] = {}
        for side, target in command.arms.items():
            measured = state.arms[side].control_pose
            if isinstance(target, HoldTarget):
                requested[side] = (None, target.gripper)
                continue
            if not within_pose_step(measured, target.pose, self.max_step_m, self.max_step_rad):
                raise RequestRejected(f"{side} requested pose exceeds the control limits")
            pose = None if same_pose(target.pose, measured) else target.pose
            requested[side] = (pose, target.gripper)

        seed = self.ik.seed_from_joints({side: arm.joints for side, arm in state.arms.items()})
        control = self.data.ctrl.copy()
        solved_joints: dict[str, np.ndarray] = {}
        for side, (pose, gripper) in requested.items():
            joints = self.ik.solve(side, pose, seed=seed)
            if isinstance(joints, PosePathFailure):
                return rejected_ik_step(joints, state)
            solved_joints[side] = joints
            control[self.arms[side].drives] = joints
            self._set_gripper_control(control, side, gripper)

        for side, guard in self.ik.capsule_guards.items():
            contact = guard.check_segment(seed[self.arms[side].qpos], solved_joints[side])
            if contact is not None:
                return rejected_ik_step(
                    PosePathFailure(
                        arm=side,
                        waypoint_index=0,
                        reason="self_collision",
                        collision_links=contact.links,
                        collision_clearance_m=contact.clearance_m,
                        segment_fraction=contact.segment_fraction,
                    ),
                    state,
                )

        self.data.ctrl[:] = control
        for _ in range(self.substeps):
            self.data.qfrc_applied[self._arm_dofs] = self.data.qfrc_bias[self._arm_dofs]
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        self._after_step()
        return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"executed_steps": 1})

    step_pose_with_hold = step_pose

    def step_joints(self, command: JointCommand) -> StepReceipt:
        raise RequestRejected("Joint targets are unavailable in native pose control mode")

    def step_native(self, command: NativeCommand) -> StepReceipt:
        raise RequestRejected("Raw native commands are unavailable")

    def preview_joints(self, commands: list[JointCommand]) -> dict[str, Any]:
        raise RequestRejected("Joint previews are unavailable")

    def capture(self, cameras: list[str] | None = None, *, high_resolution: bool = False) -> CapturedObservation:
        import mujoco

        names = select_cameras(self.description, cameras)
        size = self.high_resolution_size if high_resolution else self.low_resolution_size
        width, height = size
        if size not in self.renderers:
            self.renderers[size] = mujoco.Renderer(self.model, height=height, width=width)
        renderer = self.renderers[size]
        frames = {
            name: render_camera_frame(
                self.model, self.data, renderer, self._camera_names[name],
                width=width, height=height, calibrated=self.calibrated,
            )
            for name in names
        }
        return CapturedObservation(
            self.episode_id, self.steps, time.time(), self.read_state().model_dump(mode="json"),
            frames, terminated=self.terminated,
            truncated=self.steps >= self.max_steps,
        )

    def close(self) -> None:
        for renderer in self.renderers.values():
            renderer.close()
        self.renderers.clear()
