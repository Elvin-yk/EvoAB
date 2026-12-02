"""Fixed-base serial arm kinematics for R1 Lite pose-path checks."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from evoab.embody.kinematics import IKGuards, KinematicArm, PosePathIK, rotation_matrix
from evoab.tools.gripper.pose import quaternion_multiply, rpy_to_quaternion

from .interface import ARMS


class KinematicsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    urdf: Path
    base_link: str = Field(min_length=1)
    tip_links: dict[Literal["left", "right"], str]
    guards: IKGuards = Field(default_factory=IKGuards)

    @model_validator(mode="after")
    def check_links(self) -> KinematicsConfig:
        if set(self.tip_links) != set(ARMS) or len({self.base_link, *self.tip_links.values()}) != 3:
            raise ValueError("Configure a distinct SDK tip link for each arm and a common base link")
        return self


def _vector(element: ET.Element | None, attribute: str, default: str) -> np.ndarray:
    raw = default if element is None else element.get(attribute, default)
    values = np.array([float(item) for item in raw.split()])
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError(f"Expected three finite URDF values for {attribute}, got {raw!r}")
    return values


def load_hardware_kinematics(
    urdf: Path,
    base_link: str,
    tip_links: dict[str, str],
    joint_names: dict[str, list[str]],
    guards: IKGuards | None = None,
) -> PosePathIK:
    """Read the rigid mounts, revolute axes and SDK tip frames from an expanded URDF."""
    robot = ET.parse(urdf).getroot()
    links = {link.attrib["name"] for link in robot.findall("link")}
    if base_link not in links or not set(tip_links.values()) <= links:
        raise ValueError("The kinematics URDF must define the configured base and tip links")
    by_child = {joint.find("child").attrib["link"]: joint for joint in robot.findall("joint")}
    arms = {}
    offset = 0
    for side, tip_link in tip_links.items():
        chain = {}
        child = tip_link
        while child != base_link:
            if child in chain or child not in by_child or child not in links:
                raise ValueError(f"The {side} tip must descend from the configured base in the kinematics URDF")
            joint = by_child[child]
            chain[child] = joint
            child = joint.find("parent").attrib["link"]
        active = [joint for joint in reversed(chain.values()) if joint.attrib["type"] != "fixed"]
        if ([joint.attrib["name"] for joint in active] != joint_names[side]
                or any(joint.attrib["type"] != "revolute" or joint.find("mimic") is not None for joint in active)):
            raise ValueError(f"The {side} tip chain must contain the six SDK arm joints in order, with fixed mounts")

        position = np.zeros(3)
        orientation = np.array([1., 0., 0., 0.])
        anchors, axes, limits = [], [], []
        for joint in reversed(chain.values()):
            origin = joint.find("origin")
            position = position + rotation_matrix(orientation) @ _vector(origin, "xyz", "0 0 0")
            orientation = quaternion_multiply(orientation, rpy_to_quaternion(_vector(origin, "rpy", "0 0 0")))
            if joint.attrib["type"] == "fixed":
                continue
            axis = _vector(joint.find("axis"), "xyz", "1 0 0")
            length = np.linalg.norm(axis)
            if length == 0:
                raise ValueError(f"The {side} joint {joint.attrib['name']} has a zero axis")
            limit = joint.find("limit")
            if limit is None or not {"lower", "upper"} <= limit.attrib.keys():
                raise ValueError(f"The {side} SDK arm joints require finite position limits in the kinematics URDF")
            lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
            if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
                raise ValueError(f"The {side} SDK arm joints require finite position limits in the kinematics URDF")
            anchors.append(position)
            axes.append(rotation_matrix(orientation) @ (axis / length))
            limits.append((lower, upper))
        qpos = np.arange(offset, offset + len(active))
        arms[side] = KinematicArm.from_reference(qpos, limits, anchors, axes, position, orientation,
                                                  joint_names=tuple(joint_names[side]))
        offset += len(active)
    return PosePathIK(np.zeros(offset), arms, guards)
