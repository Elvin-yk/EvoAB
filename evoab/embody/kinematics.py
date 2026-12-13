"""Shared serial-arm kinematics and IK guard primitives across robot embodiments."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, ConfigDict, Field, field_validator

from evoab.envs.protocol.contracts import FiniteFloat
from evoab.tools.gripper.pose import quaternion_multiply


class IKGuards(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_joint_delta_rad: float = Field(default=0.35, gt=0, allow_inf_nan=False)
    min_jacobian_ratio: float = Field(default=0.01, gt=0, lt=1, allow_inf_nan=False)
    controller_joint_limits_rad: dict[str, tuple[FiniteFloat, FiniteFloat]] = Field(default_factory=dict)

    @field_validator("controller_joint_limits_rad")
    @classmethod
    def ordered_limits(cls, limits: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
        for name, (lower, upper) in limits.items():
            if lower >= upper:
                raise ValueError(f"Invalid controller joint limits for {name}")
        return limits


def _rotation_matrix(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


@dataclass(frozen=True)
class KinematicArm:
    qpos: np.ndarray
    limits: np.ndarray
    # Successive base-to-joint and joint-to-tip offsets, all in the zero-pose base frame.
    offsets: np.ndarray
    axes: np.ndarray
    tip_quaternion: np.ndarray

    @classmethod
    def from_reference(
        cls, qpos: ArrayLike, limits: ArrayLike, anchors: ArrayLike, axes: ArrayLike,
        tip_position: ArrayLike, tip_quaternion: ArrayLike,
    ) -> KinematicArm:
        points = np.vstack((np.zeros(3), anchors, tip_position))
        return cls(np.asarray(qpos, dtype=int), np.asarray(limits, dtype=float), np.diff(points, axis=0),
                   np.asarray(axes, dtype=float), np.asarray(tip_quaternion, dtype=float))

    def forward(self, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        position = np.zeros(3)
        orientation = np.array([1., 0., 0., 0.])
        axes = np.empty_like(self.axes)
        anchors = np.empty_like(self.axes)
        for i, (axis, angle) in enumerate(zip(self.axes, joints, strict=True)):
            rotation = _rotation_matrix(orientation)
            position += rotation @ self.offsets[i]
            anchors[i] = position
            axes[i] = rotation @ axis
            half = angle / 2
            orientation = quaternion_multiply(orientation, np.r_[math.cos(half), math.sin(half) * axis])
        position += _rotation_matrix(orientation) @ self.offsets[-1]
        return position, quaternion_multiply(orientation, self.tip_quaternion), anchors, axes
