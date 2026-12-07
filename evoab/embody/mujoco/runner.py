"""Serve one operator-configured fixed-base MuJoCo scene."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import runpy
import sys

import mujoco
import numpy as np

from evoab.embody.mujoco.adapter import FixedBaseMuJoCoAdapter, load_mujoco_hardware_config
from evoab.embody.mujoco.manifest import ArmMapping, Profile, Task
from evoab.embody.pose_control import bounded_motion_profiles, pose_step_limits
from evoab.envs.protocol.contracts import (
    ArmControlCapabilities, ArmDescription, CameraDescription, EnvironmentDescription, PosePathCheckRequest,
)
from evoab.envs.protocol.snapshots import image_recording_stride
from evoab.envs.simulation import serve_episode


@dataclass(frozen=True)
class Arm:
    site: int
    qpos: np.ndarray
    dofs: np.ndarray
    drives: np.ndarray
    limits: np.ndarray
    fingers: np.ndarray
    gripper_drive: int
    closed: float
    opened: float


def bind_arm(model: mujoco.MjModel, spec: ArmMapping) -> Arm:
    joints = [model.joint(name).id for name in spec.joints]
    drives = np.array([model.actuator(name).id for name in spec.actuators])
    fingers = [model.joint(name).id for name in spec.gripper_joints]
    gripper = model.actuator(spec.gripper_actuator).id
    site = model.site(spec.ee_site)
    chain = []
    body = int(site.bodyid[0])
    while body:
        start = model.body_jntadr[body]
        chain = list(range(start, start + model.body_jntnum[body])) + chain
        body = model.body_parentid[body]
    if chain != joints:
        raise ValueError(f"{spec.ee_site} must descend from the listed fixed-base serial arm joints in order")
    for drive, joint in zip([*drives, gripper], [*joints, fingers[0]], strict=True):
        if (model.actuator_trntype[drive] != mujoco.mjtTrn.mjTRN_JOINT
                or model.actuator_trnid[drive, 0] != joint
                or not np.allclose(model.actuator_gear[drive], [1, 0, 0, 0, 0, 0])
                or model.actuator_dyntype[drive] != mujoco.mjtDyn.mjDYN_NONE
                or model.actuator_gaintype[drive] != mujoco.mjtGain.mjGAIN_FIXED
                or model.actuator_biastype[drive] != mujoco.mjtBias.mjBIAS_AFFINE
                or model.actuator_gainprm[drive, 0] <= 0
                or not np.isclose(model.actuator_biasprm[drive, 1], -model.actuator_gainprm[drive, 0])
                or not model.actuator_ctrllimited[drive] or not model.jnt_limited[joint]):
            raise ValueError(f"{model.actuator(drive).name} must be a bounded direct position actuator for {model.joint(joint).name}")
    bounds = model.jnt_range[joints]
    controls = model.actuator_ctrlrange[drives]
    limits = np.column_stack((np.maximum(bounds[:, 0], controls[:, 0]), np.minimum(bounds[:, 1], controls[:, 1])))
    if np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("Arm joint and actuator ranges must overlap")
    if any(model.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE)
           or not model.jnt_limited[j] for j in fingers):
        raise ValueError("Gripper joints must be bounded slide or hinge joints")
    low = max(model.jnt_range[fingers, 0].max(), model.actuator_ctrlrange[gripper, 0])
    high = min(model.jnt_range[fingers, 1].min(), model.actuator_ctrlrange[gripper, 1])
    closed, opened = sorted((float(low), float(high)), key=abs)
    closed = spec.gripper_closed if spec.gripper_closed is not None else closed
    opened = spec.gripper_open if spec.gripper_open is not None else opened
    if closed == opened or not (low <= closed <= high and low <= opened <= high):
        raise ValueError("Gripper endpoints must be distinct and reachable by every listed finger and its drive")
    return Arm(site.id, model.jnt_qposadr[joints], model.jnt_dofadr[joints], drives, limits,
               model.jnt_qposadr[fingers], gripper, closed, opened)


class RobotSimulation(FixedBaseMuJoCoAdapter):
    def __init__(self, profile: Profile, task: Task, run_id: str, seed: int):
        self.profile, self.task, self.seed = profile, task, seed
        spec = profile.robot_model
        model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
        arms = {name: bind_arm(model, arm) for name, arm in spec.arms.items()}
        for camera in spec.cameras.values():
            model.camera(camera)
        substeps = round(1 / (model.opt.timestep * spec.control_hz))
        if substeps < 1 or not np.isclose(substeps * model.opt.timestep * spec.control_hz, 1):
            raise ValueError("The control period must be a whole number of physics steps")
        distance, angle = pose_step_limits(spec.control_hz)
        guards, workspace = load_mujoco_hardware_config(spec.hardware_config, arms.keys())
        self._init_mujoco(model, arms, episode_id=run_id, max_steps=task.max_steps, substeps=substeps,
                          max_step_m=distance, max_step_rad=angle, camera_names=spec.cameras,
                          low_resolution_size=(480, 300), high_resolution_size=(960, 600),
                          calibrated=spec.calibrated, guards=guards, workspace=workspace)
        mujoco.mj_resetDataKeyframe(model, self.data, model.key(spec.keyframe).id)
        mujoco.mj_forward(model, self.data)
        self.evaluator = None
        self._finish_error: Exception | None = None
        if task.evaluator:
            filename, _, name = task.evaluator.rpartition(":")
            self.evaluator = runpy.run_path(filename).get(name)
            if not callable(self.evaluator):
                raise ValueError(f"Missing evaluator function {name!r}")
        self.description = EnvironmentDescription(
            arms=[ArmDescription(name=name, control_frame="world", rotation_radius_m=distance / angle,
                                 grasp_site_description=arm.grasp_site_description or f"MJCF site {arm.ee_site}",
                                 joint_names=arm.joints, control=ArmControlCapabilities(commands=["pose"]))
                  for name, arm in spec.arms.items()],
            cameras=[CameraDescription(name=name, role="wrist" if name.endswith("_wrist") else "scene",
                                       has_depth=False, has_calibration=spec.calibrated) for name in spec.cameras],
            control_frequency_hz=spec.control_hz, max_episode_steps=task.max_steps,
            metadata={"robot": profile.robot, "backend": "mujoco", "physical_hardware": False,
                      "observation_source": "mujoco", "motion_profiles": bounded_motion_profiles(distance),
                      "image_recording_stride": image_recording_stride(spec.control_hz),
                      "finish_statuses": ["success", "failure", "give_up"]})

    def episode_identity(self):
        return self.task.instruction, {"robot": self.profile.robot, "robot_sim": self.profile.id,
                                       "backend": "mujoco", "task_id": self.task.id, "seed": self.seed}

    def _arm_gripper_state(self, side):
        arm = self.arms[side]
        values = np.array([self.data.qpos[arm.fingers].mean(), self.data.ctrl[arm.gripper_drive]])
        return tuple(np.clip((values - arm.closed) / (arm.opened - arm.closed), 0, 1))

    def _set_gripper_control(self, control, side, opening):
        if opening is not None:
            arm = self.arms[side]
            control[arm.gripper_drive] = arm.closed + opening * (arm.opened - arm.closed)

    def check_pose_path(self, request: PosePathCheckRequest):
        return self._check_pose_path_impl(request, position_tolerance_m=1e-8, orientation_tolerance_rad=1e-6,
                                          joint_tolerance_rad=0, require_state_version=True)

    def finish(self, reason: str, status: str | None = None) -> dict:
        if self.outcome is not None:
            return self.outcome
        if self._finish_error is not None:
            raise self._finish_error
        result = {"task_success": None}
        if self.evaluator is not None:
            try:
                value = self.evaluator(self.model, self.data, self.steps)
                result = {"task_success": value} if isinstance(value, bool) else value
                if not isinstance(result, dict) or not isinstance(result.get("task_success"), bool):
                    raise ValueError("Evaluator must return bool or a dict with boolean task_success")
                json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True)
            except Exception as error:
                self._finish_error = error
                raise
        self.outcome = {**result, "native_steps": self.steps, "reason": reason}
        return self.outcome


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--port", required=True, type=int)
    args = parser.parse_args()
    args.host = "127.0.0.1"
    profile = Profile.model_validate_json(sys.stdin.buffer.read())
    task = profile.task(args.task)
    serve_episode(lambda: RobotSimulation(profile, task, args.run_id, args.seed), args, "robot_sim")


if __name__ == "__main__":
    main()
