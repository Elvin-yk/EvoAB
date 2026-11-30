"""MuJoCo planar chassis dynamics and ideal local odometry for the mobile scene."""

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from evoab.envs.protocol.contracts import BaseMotionLimits, BaseOdometry, BaseVelocityCommand


LIMITS = BaseMotionLimits(max_linear_mps=0.3, max_angular_radps=0.9, braking_steps=6)
JOINTS = ("chassis_x", "chassis_y", "chassis_yaw")


def add_chassis(body: ET.Element, actuators: ET.Element) -> None:
    # Two slides followed by yaw keep translation axes fixed in the episode frame.
    for name, axis, kind, gain, force in (
        ("chassis_x", "1 0 0", "slide", 1000, 180),
        ("chassis_y", "0 1 0", "slide", 1000, 180),
        ("chassis_yaw", "0 0 1", "hinge", 180, 70),
    ):
        ET.SubElement(body, "joint", name=name, type=kind, axis=axis)
        ET.SubElement(actuators, "velocity", name=name, joint=name, kv=str(gain), forcerange=f"{-force} {force}")


class PlanarBase:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.data = data
        joints = [model.joint(name).id for name in JOINTS]
        self.dofs = model.jnt_dofadr[joints]
        self.drives = [model.actuator(name).id for name in JOINTS]
        self.yaw = model.jnt_qposadr[joints[-1]]
        self.dt = model.opt.timestep
        self.pose = np.zeros(3)

    def drive(self, command: BaseVelocityCommand) -> None:
        yaw = self.data.qpos[self.yaw]
        c, s = math.cos(yaw), math.sin(yaw)
        self.data.ctrl[self.drives] = (c * command.vx_mps - s * command.vy_mps,
                                      s * command.vx_mps + c * command.vy_mps, command.wz_radps)

    def sample(self) -> None:
        # The episode starts facing odom +X. Integrate actual velocities, including contacts.
        self.pose += self.data.qvel[self.dofs] * self.dt

    def odometry(self) -> BaseOdometry:
        vx, vy, wz = self.data.qvel[self.dofs]
        yaw = self.data.qpos[self.yaw]
        c, s = math.cos(yaw), math.sin(yaw)
        return BaseOdometry(pose=tuple(self.pose), body_velocity=(c * vx + s * vy, -s * vx + c * vy, wz))
