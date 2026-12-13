"""Depth-guarded relative base navigation built on BaseMotion."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from evoab.envs.protocol.contracts import BaseMotionLimits
from evoab.tools.base.contracts import BaseMotionParameters, BaseMoveRequest
from evoab.tools.base.motion import BaseMotion
from evoab.tools.navigation.clearance import compute_depth_clearance, corridor_clearance
from evoab.tools.navigation.contracts import BaseNavigationConfig, NavigateRequest
from evoab.tools.scene.perception import _frame_and_image

if TYPE_CHECKING:
    from evoab.envs.prepared_episode import Episode


class GuardedBaseMotion(BaseMotion):
    """Execute a relative base goal while braking before forward depth obstacles."""

    def __init__(
        self,
        episode: Episode,
        request: NavigateRequest,
        parameters: BaseMotionParameters,
        limits: BaseMotionLimits,
        nav_config: BaseNavigationConfig,
    ):
        move_request = BaseMoveRequest(
            dx_m=request.dx_m,
            dy_m=request.dy_m,
            dyaw_rad=request.dyaw_rad,
            profile=request.profile,
            max_steps=request.max_steps,
            position_tolerance_m=request.position_tolerance_m,
            yaw_tolerance_rad=request.yaw_tolerance_rad,
        )
        super().__init__(episode, move_request, parameters, limits)
        self.nav_config = nav_config
        self.safety_margin_m = (
            nav_config.default_safety_margin_m if request.safety_margin_m is None else float(request.safety_margin_m)
        )
        self.last_clearance: dict | None = None
        self.last_corridor_clearance_m: float | None = None
        self.blind_sector_motion = False

    def _capture_frame(self):
        camera = self.nav_config.camera
        snapshot = self.episode.observation([camera])
        frame, _ = _frame_and_image(
            self.episode.env, snapshot, camera, mirror=self.episode.artifact_mirror, load_depth=True
        )
        return frame

    def refresh_clearance(self) -> dict | None:
        try:
            frame = self._capture_frame()
            self.last_clearance = compute_depth_clearance(frame, self.nav_config, camera=self.nav_config.camera)
            return self.last_clearance
        except Exception as error:
            self.artifact_errors.append(f"{type(error).__name__}: {error}")
            return self.last_clearance

    def _check_corridor(self, vx_mps: float, vy_mps: float) -> str | None:
        speed = math.hypot(vx_mps, vy_mps)
        if speed < 1e-4:
            return None
        frame = self._capture_frame()
        dist_m, in_blind, summary = corridor_clearance(frame, self.nav_config, (vx_mps, vy_mps))
        self.last_clearance = summary
        self.last_corridor_clearance_m = dist_m
        self.blind_sector_motion |= in_blind
        if dist_m is None:
            return None
        braking_dist = 0.5 * speed * (self.dt * min(self.limits.braking_steps, 3))
        if dist_m <= self.safety_margin_m + braking_dist:
            self.stop_evidence.update(
                obstacle_clearance_m=dist_m,
                safety_margin_m=self.safety_margin_m,
                braking_distance_m=round(braking_dist, 4),
            )
            return "obstacle_blocked"
        return None

    def _drive(self) -> str:
        best_error = math.inf
        stagnant_steps = 0
        stall_steps = math.ceil(0.8 / self.dt)
        steps_since_check = self.nav_config.check_interval_steps
        while not self.at_goal:
            if self.remaining <= self.limits.braking_steps:
                self.stop_evidence.update(
                    remaining_steps_at_brake=self.remaining,
                    braking_reserve_steps=self.limits.braking_steps,
                )
                return "step_budget_exhausted"
            error = self.position_error + 0.25 * abs(self.yaw_error)
            if error < best_error - 0.001:
                best_error, stagnant_steps = error, 0
            else:
                stagnant_steps += 1
                if stagnant_steps >= stall_steps:
                    self.stop_evidence["stagnant_time_s"] = stagnant_steps * self.dt
                    return "stalled"
            cmd = self._velocity()
            near_obstacle = (
                self.last_corridor_clearance_m is not None
                and self.last_corridor_clearance_m < self.safety_margin_m + 0.25
            )
            if near_obstacle or steps_since_check >= self.nav_config.check_interval_steps:
                if reason := self._check_corridor(cmd.vx_mps, cmd.vy_mps):
                    return reason
                steps_since_check = 0
            if reason := self._step(cmd):
                return reason
            steps_since_check += 1
        return "reached"

    def feedback(self, reason: str, *, no_execution: bool) -> dict:
        data = super().feedback(reason, no_execution=no_execution)
        data.update(
            safety_margin_m=self.safety_margin_m,
            blind_sector_motion=self.blind_sector_motion,
            clearance=self.last_clearance,
        )
        return data
