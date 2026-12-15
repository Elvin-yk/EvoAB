"""Rigorous YHS FW-mini V1.1.0 4WS dual-gear kinematics, pause, hysteresis & dwell state machine.

Mirrors the real hardware wire contract in ``evoab/embody/openarm/fw_mini_can.py``:
- ``GEAR_FOUR_WHEEL_STEER (6)``: activates (vx, wz), zeroes vy.
- ``GEAR_CRAB (8)``: activates (vx, vy), zeroes wz.
- ``GEAR_PARK (1)``: zero-velocity brake lock.
- Switching between gears 6 and 8 enforces a GEAR_PARK steering-realignment pause and a
  minimum hold hysteresis window to prevent chattering on hardware.
- Task dwell-parking frames strictly exclude gear-switch pauses and safety stops.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from evoab.embody.openarm.fw_mini_can import (
    GEAR_CRAB,
    GEAR_FOUR_WHEEL_STEER,
    GEAR_PARK,
    select_drive_command,
)

ChassisMode = Literal["dual_gear", "pure_4t4d"]


@dataclass(frozen=True)
class FWMiniSimConfig:
    """Calibrated FW-mini V1.1.0 control and switching parameters (10 Hz policy rate)."""

    chassis_mode: ChassisMode = "dual_gear"
    control_period_s: float = 0.1
    # Velocity limits (covers hardware conservative 0.12 m/s up to sim 0.25 m/s via DR).
    max_vx_mps: float = 0.22
    max_vy_mps: float = 0.18
    max_wz_radps: float = 0.55
    # Acceleration rate limits (m/s^2, rad/s^2) enforced per 10 Hz step.
    max_lin_accel_mps2: float = 0.80
    max_ang_accel_radps2: float = 2.00
    # Hardware gear-switch pause (number of 10 Hz control steps spent in GEAR_PARK).
    gear_switch_pause_steps: int = 3  # 0.3 s
    # Minimum steps to hold an active drive gear before allowing a switch to the other gear.
    min_gear_hold_steps: int = 8  # 0.8 s
    # Explicit lateral intent threshold to enter GEAR_CRAB (prevents stochastic vy noise chattering).
    crab_intent_min_ratio: float = 0.35
    # Four-wheel steering angle slew rate (rad/s) for realistic wheel-angle observation feedback.
    steer_slew_radps: float = 3.2
    # Wheelbase and track width of FW-mini (metres) for Ackermann/4WS angle feedback model.
    wheelbase_m: float = 0.34
    track_width_m: float = 0.38
    # Command deadband (fraction of max velocity): small realistic noise floor without freezing exploration.
    cmd_deadband_ratio: float = 0.06
    # Task dwell-to-park thresholds (measured physical body velocity below bounds for N consecutive normal steps).
    dwell_linear_mps: float = 0.05
    dwell_angular_radps: float = 0.10
    dwell_required_steps: int = 3  # 0.3 s


@dataclass(frozen=True)
class FWMiniStepResult:
    """Executed chassis command and diagnostic state for one 10 Hz policy step."""

    gear: int
    cmd_vx_mps: float
    cmd_vy_mps: float
    cmd_wz_radps: float
    is_gear_switching: bool
    switched_this_step: bool
    gear_switch_blocked_by_hysteresis: bool
    dwell_count: int
    task_park_triggered: bool
    wheel_angles_rad: tuple[float, float, float, float]


class FWMiniDualGearController:
    """Stateful controller translating 10 Hz continuous policy outputs into FW-mini commands."""

    def __init__(self, config: FWMiniSimConfig | None = None) -> None:
        self.config = config or FWMiniSimConfig()
        self.reset()

    def reset(self) -> None:
        self.active_gear: int = GEAR_PARK
        self.pending_gear: int | None = None
        self.pause_remaining: int = 0
        self.park_brake_remaining: int = 0
        self.steps_in_active_gear: int = 0
        self.dwell_count: int = 0
        self.total_gear_switches: int = 0
        self.total_pause_steps: int = 0
        self.last_cmd: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.wheel_angles_rad: list[float] = [0.0, 0.0, 0.0, 0.0]  # fl, fr, rl, rr

    def _desired_wheel_angles(self, gear: int, vx: float, vy: float, wz: float) -> tuple[float, float, float, float]:
        if gear == GEAR_PARK:
            return tuple(self.wheel_angles_rad)  # hold steering angles during park
        if gear == GEAR_CRAB:
            if math.hypot(vx, vy) < 1e-4:
                return tuple(self.wheel_angles_rad)
            angle = math.atan2(vy, vx)
            # Keep wheel angle in [-pi/2, pi/2] by reversing wheel drive direction when needed.
            if angle > 0.5 * math.pi:
                angle -= math.pi
            elif angle < -0.5 * math.pi:
                angle += math.pi
            return (angle, angle, angle, angle)
        # GEAR_FOUR_WHEEL_STEER (symmetric front/rear counter-steering).
        if abs(wz) < 1e-4:
            return (0.0, 0.0, 0.0, 0.0)
        half_l = 0.5 * self.config.wheelbase_m
        half_w = 0.5 * self.config.track_width_m
        if abs(vx) < 1e-3:
            # In-place rotation: tangent to chassis circle.
            a = math.atan2(half_l, half_w)
            return (-a, a, a, -a)
        radius = vx / wz
        fl = math.atan2(half_l, radius - half_w)
        fr = math.atan2(half_l, radius + half_w)
        return (fl, fr, -fl, -fr)

    def _slew_wheels(self, target: tuple[float, float, float, float]) -> None:
        max_delta = self.config.steer_slew_radps * self.config.control_period_s
        for i in range(4):
            diff = target[i] - self.wheel_angles_rad[i]
            if diff > max_delta:
                self.wheel_angles_rad[i] += max_delta
            elif diff < -max_delta:
                self.wheel_angles_rad[i] -= max_delta
            else:
                self.wheel_angles_rad[i] = target[i]

    def _rate_limit(self, vx: float, vy: float, wz: float) -> tuple[float, float, float]:
        dt = self.config.control_period_s
        max_dv = self.config.max_lin_accel_mps2 * dt
        max_dw = self.config.max_ang_accel_radps2 * dt
        lvx, lvy, lwz = self.last_cmd

        def _clamp_delta(cur: float, prev: float, step: float) -> float:
            return max(prev - step, min(prev + step, cur))

        return (
            _clamp_delta(vx, lvx, max_dv),
            _clamp_delta(vy, lvy, max_dv),
            _clamp_delta(wz, lwz, max_dw),
        )

    def step(
        self,
        req_vx: float,
        req_vy: float,
        req_wz: float,
        *,
        measured_body_vel: tuple[float, float, float],
        park_requested: bool = False,
        safety_stop: bool = False,
        allow_dwell_increment: bool = True,
    ) -> FWMiniStepResult:
        """Process one 10 Hz velocity/park request and update gear/hysteresis/dwell state."""
        cfg = self.config
        vx = max(-cfg.max_vx_mps, min(cfg.max_vx_mps, float(req_vx)))
        vy = 0.0 if cfg.chassis_mode == "pure_4t4d" else max(-cfg.max_vy_mps, min(cfg.max_vy_mps, float(req_vy)))
        wz = max(-cfg.max_wz_radps, min(cfg.max_wz_radps, float(req_wz)))

        # Apply small hardware noise deadband (6%) without creating a wide zero-gradient plateau.
        if abs(vx) < cfg.cmd_deadband_ratio * cfg.max_vx_mps:
            vx = 0.0
        if abs(vy) < cfg.cmd_deadband_ratio * cfg.max_vy_mps:
            vy = 0.0
        if abs(wz) < cfg.cmd_deadband_ratio * cfg.max_wz_radps:
            wz = 0.0

        if safety_stop:
            self.active_gear = GEAR_PARK
            self.pending_gear = None
            self.pause_remaining = 0
            self.park_brake_remaining = 0
            self.dwell_count = 0  # safety stop NEVER counts toward task parking
            self.last_cmd = (0.0, 0.0, 0.0)
            return FWMiniStepResult(
                gear=GEAR_PARK,
                cmd_vx_mps=0.0,
                cmd_vy_mps=0.0,
                cmd_wz_radps=0.0,
                is_gear_switching=False,
                switched_this_step=False,
                gear_switch_blocked_by_hysteresis=False,
                dwell_count=0,
                task_park_triggered=False,
                wheel_angles_rad=tuple(self.wheel_angles_rad),
            )

        # If mid-switch pause, stay in GEAR_PARK and slew wheels toward pending gear.
        if self.pause_remaining > 0:
            self.pause_remaining -= 1
            self.total_pause_steps += 1
            self.park_brake_remaining = 0
            self.dwell_count = 0  # gear-switch pause MUST NOT increment dwell
            self.last_cmd = (0.0, 0.0, 0.0)
            if self.pending_gear is not None:
                self._slew_wheels(self._desired_wheel_angles(self.pending_gear, vx, vy, wz))
            if self.pause_remaining == 0 and self.pending_gear is not None:
                self.active_gear = self.pending_gear
                self.pending_gear = None
                self.steps_in_active_gear = 0
            return FWMiniStepResult(
                gear=GEAR_PARK,
                cmd_vx_mps=0.0,
                cmd_vy_mps=0.0,
                cmd_wz_radps=0.0,
                is_gear_switching=True,
                switched_this_step=False,
                gear_switch_blocked_by_hysteresis=False,
                dwell_count=0,
                task_park_triggered=False,
                wheel_angles_rad=tuple(self.wheel_angles_rad),
            )

        # Explicit non-terminating park request: engage GEAR_PARK brake for `dwell_required_steps`
        # (decouples motion from parking under stochastic Gaussian exploration).
        if self.park_brake_remaining > 0 or park_requested:
            if self.park_brake_remaining == 0:
                self.park_brake_remaining = max(1, cfg.dwell_required_steps)
            self.park_brake_remaining -= 1
            self.active_gear = GEAR_PARK
            self.last_cmd = (0.0, 0.0, 0.0)
            self.dwell_count = cfg.dwell_required_steps - self.park_brake_remaining
            task_parked = self.park_brake_remaining == 0
            return FWMiniStepResult(
                gear=GEAR_PARK,
                cmd_vx_mps=0.0,
                cmd_vy_mps=0.0,
                cmd_wz_radps=0.0,
                is_gear_switching=False,
                switched_this_step=False,
                gear_switch_blocked_by_hysteresis=False,
                dwell_count=self.dwell_count,
                task_park_triggered=task_parked,
                wheel_angles_rad=tuple(self.wheel_angles_rad),
            )

        # Map continuous velocity request through intentional CRAB gating + exact FW-mini wire selector.
        if abs(vx) < 1e-4 and abs(vy) < 1e-4 and abs(wz) < 1e-4:
            req_gear, proj_vx, proj_vy, proj_wz = GEAR_PARK, 0.0, 0.0, 0.0
        else:
            vy_norm = abs(vy) / max(cfg.max_vy_mps, 1e-6)
            wz_norm = abs(wz) / max(cfg.max_wz_radps, 1e-6)
            allow_crab = (
                cfg.chassis_mode != "pure_4t4d"
                and vy_norm >= cfg.crab_intent_min_ratio
                and vy_norm > 1.2 * wz_norm
            )
            if allow_crab:
                req_gear, proj_vx, proj_vy, proj_wz = select_drive_command(vx, vy, 0.0)
            else:
                req_gear, proj_vx, proj_vy, proj_wz = select_drive_command(vx, 0.0, wz)
            if cfg.chassis_mode == "pure_4t4d" and req_gear == GEAR_CRAB:
                req_gear, proj_vx, proj_vy, proj_wz = GEAR_FOUR_WHEEL_STEER, vx, 0.0, wz

        switched_this_step = False
        blocked_by_hysteresis = False

        # Handle switching between the two active drive gears (6 <-> 8).
        if (
            req_gear in (GEAR_FOUR_WHEEL_STEER, GEAR_CRAB)
            and self.active_gear in (GEAR_FOUR_WHEEL_STEER, GEAR_CRAB)
            and req_gear != self.active_gear
        ):
            if self.steps_in_active_gear < cfg.min_gear_hold_steps:
                # Hysteresis holds current gear and projects request onto current gear's active axes.
                blocked_by_hysteresis = True
                if self.active_gear == GEAR_FOUR_WHEEL_STEER:
                    req_gear, proj_vx, proj_vy, proj_wz = GEAR_FOUR_WHEEL_STEER, vx, 0.0, wz
                else:
                    req_gear, proj_vx, proj_vy, proj_wz = GEAR_CRAB, vx, vy, 0.0
            else:
                # Initiate gear switch through GEAR_PARK pause.
                self.total_gear_switches += 1
                switched_this_step = True
                if cfg.gear_switch_pause_steps > 0:
                    self.pending_gear = req_gear
                    self.active_gear = GEAR_PARK
                    self.pause_remaining = cfg.gear_switch_pause_steps - 1
                    self.total_pause_steps += 1
                    self.dwell_count = 0
                    self.last_cmd = (0.0, 0.0, 0.0)
                    self._slew_wheels(self._desired_wheel_angles(req_gear, vx, vy, wz))
                    if self.pause_remaining == 0:
                        self.active_gear = req_gear
                        self.pending_gear = None
                        self.steps_in_active_gear = 0
                    return FWMiniStepResult(
                        gear=GEAR_PARK,
                        cmd_vx_mps=0.0,
                        cmd_vy_mps=0.0,
                        cmd_wz_radps=0.0,
                        is_gear_switching=True,
                        switched_this_step=True,
                        gear_switch_blocked_by_hysteresis=False,
                        dwell_count=0,
                        task_park_triggered=False,
                        wheel_angles_rad=tuple(self.wheel_angles_rad),
                    )
                self.active_gear = req_gear
                self.steps_in_active_gear = 0
        else:
            if req_gear != self.active_gear:
                self.active_gear = req_gear
                self.steps_in_active_gear = 0

        if self.active_gear in (GEAR_FOUR_WHEEL_STEER, GEAR_CRAB):
            self.steps_in_active_gear += 1

        cmd_vx, cmd_vy, cmd_wz = self._rate_limit(proj_vx, proj_vy, proj_wz)
        # Re-enforce inactive-axis zeroing after rate limiting so wire invariant always holds.
        if self.active_gear == GEAR_FOUR_WHEEL_STEER:
            cmd_vy = 0.0
        elif self.active_gear == GEAR_CRAB:
            cmd_wz = 0.0
        else:
            cmd_vx, cmd_vy, cmd_wz = 0.0, 0.0, 0.0

        self.last_cmd = (cmd_vx, cmd_vy, cmd_wz)
        self._slew_wheels(self._desired_wheel_angles(self.active_gear, cmd_vx, cmd_vy, cmd_wz))

        # Update task dwell counter from measured physical chassis velocity during normal execution
        # (relying on measured chassis velocity lets inertia filter single-step stochastic action jitter).
        mvx, mvy, mwz = measured_body_vel
        low_speed = math.hypot(mvx, mvy) <= cfg.dwell_linear_mps and abs(mwz) <= cfg.dwell_angular_radps
        if allow_dwell_increment and low_speed:
            self.dwell_count += 1
        else:
            self.dwell_count = 0

        task_parked = self.dwell_count >= cfg.dwell_required_steps
        if task_parked:
            self.active_gear = GEAR_PARK
            self.last_cmd = (0.0, 0.0, 0.0)

        return FWMiniStepResult(
            gear=self.active_gear,
            cmd_vx_mps=cmd_vx,
            cmd_vy_mps=cmd_vy,
            cmd_wz_radps=cmd_wz,
            is_gear_switching=False,
            switched_this_step=switched_this_step,
            gear_switch_blocked_by_hysteresis=blocked_by_hysteresis,
            dwell_count=self.dwell_count,
            task_park_triggered=task_parked,
            wheel_angles_rad=tuple(self.wheel_angles_rad),
        )
