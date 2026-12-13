"""Contracts for depth-backed base clearance perception and guarded navigation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import Field

from evoab.envs.protocol.contracts import Contract, FiniteFloat
from evoab.tools.base.contracts import BaseMotionParameters, PositionTolerance, Profile, Translation, YawTolerance

SafetyMargin = Annotated[FiniteFloat, Field(ge=0.03, le=0.6)]
MaxRange = Annotated[FiniteFloat, Field(ge=0.5, le=10.0)]
MinObstacleHeight = Annotated[FiniteFloat, Field(ge=0.01, le=0.5)]


class BaseNavigationConfig(Contract):
    """Robot-declared geometry used to project camera depth into base_link clearances."""

    camera: str = "scene"
    base_radius_m: FiniteFloat = Field(default=0.30, gt=0.05, le=1.5)
    self_filter_radius_m: FiniteFloat = Field(default=0.32, gt=0.05, le=1.5)
    floor_z_base_m: FiniteFloat = Field(default=-0.10, ge=-2.0, le=0.5)
    min_obstacle_height_m: MinObstacleHeight = 0.06
    max_obstacle_height_m: FiniteFloat = Field(default=1.45, gt=0.2, le=3.0)
    default_safety_margin_m: SafetyMargin = 0.10
    corridor_lateral_margin_m: FiniteFloat = Field(default=0.05, ge=0.0, le=0.5)
    max_range_m: MaxRange = 4.0
    check_interval_steps: int = Field(default=2, ge=1, le=10, strict=True)
    pixel_stride: int = Field(default=4, ge=1, le=16, strict=True)


def base_navigation_config(metadata: Mapping[str, Any] | None, *, default_camera: str = "scene") -> BaseNavigationConfig:
    raw = (metadata or {}).get("base_navigation")
    if isinstance(raw, Mapping):
        merged = {"camera": default_camera, **raw}
        return BaseNavigationConfig.model_validate(merged)
    return BaseNavigationConfig(camera=default_camera)


class ClearanceRequest(Contract):
    camera: str | None = Field(default=None, description="Calibrated depth scene camera to inspect (defaults to scene).")
    min_obstacle_height_m: MinObstacleHeight | None = Field(
        default=None,
        description="Minimum height above the floor (m) to treat points as obstacles.",
    )
    max_range_m: MaxRange | None = Field(
        default=None,
        description="Maximum forward range (m) to inspect in the depth image.",
    )


class NavigateRequest(Contract):
    dx_m: Translation = Field(default=0, description="Forward target displacement in metres in base_link.")
    dy_m: Translation = Field(default=0, description="Left target displacement in metres in base_link.")
    dyaw_rad: FiniteFloat = Field(default=0, ge=-math.pi, le=math.pi, description="Counterclockwise turn in radians.")
    profile: Profile = "approach"
    safety_margin_m: SafetyMargin | None = Field(
        default=None,
        description="Minimum chassis-edge clearance (m) to keep from obstacles before braking.",
    )
    max_steps: int = Field(default=80, ge=1, le=120, strict=True, description="Control periods including braking.")
    position_tolerance_m: PositionTolerance | None = None
    yaw_tolerance_rad: YawTolerance | None = None

    @property
    def brake_only(self) -> bool:
        return self.dx_m == self.dy_m == self.dyaw_rad == 0

    def parameters(self, profiles: Mapping[str, BaseMotionParameters]) -> BaseMotionParameters:
        overrides = self.model_dump(include={"position_tolerance_m", "yaw_tolerance_rad"}, exclude_none=True)
        return profiles[self.profile].model_copy(update=overrides)
