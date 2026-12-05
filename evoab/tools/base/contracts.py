"""Relative chassis goals and the motion profiles used to execute them."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import Field

from evoab.envs.protocol.contracts import Contract, FiniteFloat


Profile = Literal["standard", "approach", "precision"]
Translation = Annotated[FiniteFloat, Field(ge=-1, le=1)]
PositionTolerance = Annotated[FiniteFloat, Field(ge=0.005, le=0.1)]
YawTolerance = Annotated[FiniteFloat, Field(ge=0.01, le=0.3)]


class BaseMotionParameters(Contract):
    speed_scale: FiniteFloat = Field(gt=0, le=1)
    position_tolerance_m: PositionTolerance
    yaw_tolerance_rad: YawTolerance


BASE_PROFILES = {
    "standard": BaseMotionParameters(speed_scale=1, position_tolerance_m=0.02, yaw_tolerance_rad=0.03),
    "approach": BaseMotionParameters(speed_scale=0.6, position_tolerance_m=0.015, yaw_tolerance_rad=0.025),
    "precision": BaseMotionParameters(speed_scale=0.35, position_tolerance_m=0.008, yaw_tolerance_rad=0.018),
}


def base_motion_profiles(overrides: Mapping[str, Any] | None) -> dict[str, BaseMotionParameters]:
    profiles = BASE_PROFILES.copy()
    for name, values in (overrides or {}).items():
        if name not in profiles:
            raise ValueError(f"Unknown base motion profile {name!r}")
        profiles[name] = BaseMotionParameters.model_validate(values)
    return profiles


class BaseMoveRequest(Contract):
    dx_m: Translation = Field(default=0, description="Forward displacement in metres from the call start.")
    dy_m: Translation = Field(default=0, description="Left displacement in metres from the call start.")
    dyaw_rad: FiniteFloat = Field(default=0, ge=-math.pi, le=math.pi, description="Counterclockwise turn in radians.")
    profile: Profile = "standard"
    max_steps: int = Field(default=80, ge=1, le=120, strict=True, description="Control periods including braking.")
    position_tolerance_m: PositionTolerance | None = None
    yaw_tolerance_rad: YawTolerance | None = None

    @property
    def brake_only(self) -> bool:
        return self.dx_m == self.dy_m == self.dyaw_rad == 0

    def parameters(self, profiles: Mapping[str, BaseMotionParameters]) -> BaseMotionParameters:
        overrides = self.model_dump(include={"position_tolerance_m", "yaw_tolerance_rad"}, exclude_none=True)
        return profiles[self.profile].model_copy(update=overrides)
