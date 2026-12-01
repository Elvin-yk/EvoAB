"""MuJoCo planar chassis dynamics and ideal local odometry for the mobile scene."""

import math
import xml.etree.ElementTree as ET

import mujoco

from evoab.envs.protocol.contracts import BaseMotionLimits, BaseOdometry, BaseVelocityCommand


LIMITS = BaseMotionLimits(max_linear_mps=0.3, max_angular_radps=0.9, braking_steps=6)
JOINTS = ("chassis_x", "chassis_y", "chassis_yaw")


def add_chassis(body: ET.Element, actuators: ET.Element, equality: ET.Element) -> None:
    # Two slides followed by yaw keep translation axes fixed in the episode frame.
    for name, axis, kind, gain, force in (
        ("chassis_x", "1 0 0", "slide", 1000, 180),
        ("chassis_y", "0 1 0", "slide", 1000, 180),
        ("chassis_yaw", "0 0 1", "hinge", 180, 70),
    ):
        ET.SubElement(body, "joint", name=name, type=kind, axis=axis)
        ET.SubElement(actuators, "velocity", name=name, joint=name, kv=str(gain), forcerange=f"{-force} {force}")
        ET.SubElement(equality, "joint", name=f"park_{name}", joint1=name, active="false",
                      solref="0.004 1", solimp="0.99 0.99 0.001")


class PlanarBase:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model, self.data = model, data
        joints = [model.joint(name).id for name in JOINTS]
        self.dofs = model.jnt_dofadr[joints]
        self.drives = [model.actuator(name).id for name in JOINTS]
        self.qpos = model.jnt_qposadr[joints]
        self.origin = data.qpos[self.qpos].copy()
        self.locks = [model.equality(f"park_{name}").id for name in JOINTS]

    def park(self) -> None:
        if not self.data.eq_active[self.locks[0]]:
            # A single-joint equality targets the displacement from the model's reference pose.
            self.model.eq_data[self.locks, 0] = self.data.qpos[self.qpos] - self.model.qpos0[self.qpos]
            self.data.eq_active[self.locks] = True

    def release(self) -> None:
        self.data.eq_active[self.locks] = False

    def drive(self, command: BaseVelocityCommand) -> None:
        yaw = self.data.qpos[self.qpos[2]]
        c, s = math.cos(yaw), math.sin(yaw)
        self.data.ctrl[self.drives] = (c * command.vx_mps - s * command.vy_mps,
                                      s * command.vx_mps + c * command.vy_mps, command.wz_radps)

    def odometry(self) -> BaseOdometry:
        dx, dy, dyaw = self.data.qpos[self.qpos] - self.origin
        c0, s0 = math.cos(self.origin[2]), math.sin(self.origin[2])
        vx, vy, wz = self.data.qvel[self.dofs]
        yaw = self.data.qpos[self.qpos[2]]
        c, s = math.cos(yaw), math.sin(yaw)
        return BaseOdometry(pose=(c0 * dx + s0 * dy, -s0 * dx + c0 * dy, dyaw),
                            body_velocity=(c * vx + s * vy, -s * vx + c * vy, wz))
