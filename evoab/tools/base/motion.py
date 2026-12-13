"""Track one relative goal using acknowledged, one-period body velocities."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, TypeVar

from evoab.envs.protocol.client import EnvironmentRequestError
from evoab.envs.protocol.contracts import (
    ActionReply, BaseMotionLimits, BaseOdometry, BaseVelocityCommand, EnvironmentState, StepRequest,
)
from evoab.tools.base.contracts import BaseMotionParameters, BaseMoveRequest
from evoab.tools.toolkit import ToolOutput

if TYPE_CHECKING:
    from evoab.envs.prepared_episode import Episode

_PhaseResult = TypeVar("_PhaseResult")


def rotate(x: float, y: float, angle: float) -> tuple[float, float]:
    c, s = math.cos(angle), math.sin(angle)
    return c * x - s * y, s * x + c * y


def displacement(dx: float, dy: float, dyaw: float) -> dict[str, float]:
    return {"dx_m": dx, "dy_m": dy, "dyaw_rad": dyaw}


def speed_limit(error: float, maximum: float, deceleration: float, dt: float) -> float:
    return min(maximum, 2.5 * error, math.sqrt(2 * deceleration * error), error / dt)


class BaseMotion:
    """All measurements and failure evidence belong to this invocation."""

    def __init__(self, episode: Episode, request: BaseMoveRequest, parameters: BaseMotionParameters,
                 limits: BaseMotionLimits):
        self.episode, self.request, self.parameters, self.limits = episode, request, parameters, limits
        self.dt = 1 / episode.description.environment.control_frequency_hz
        self.start = episode.state
        self.origin: BaseOdometry | None = None
        self.measured: BaseOdometry | None = None
        self.dx = self.dy = self.dyaw = 0.0
        self.accepted = 0
        self.last_reply: ActionReply | None = None
        self.partial = False
        self.uncertain = False
        self.measurement_current = False
        self.operator_required = False
        self.error: ToolOutput | None = None
        self.stop_evidence: dict = {}
        self.artifact_errors: list[str] = []

    @property
    def native_steps(self) -> int:
        return self.episode.state.native_steps - self.start.native_steps

    @property
    def remaining(self) -> int:
        if self.episode.state.ended:
            return 0
        return min(self.request.max_steps - self.native_steps, self.episode.remaining_steps)

    @property
    def stopped(self) -> bool | None:
        if not self.measurement_current or self.measured is None:
            return None
        if self.last_reply is not None:
            confirmed = self.last_reply.feedback.get("stop_confirmed")
            if confirmed is False or (confirmed is None and self.last_reply.partially_executed):
                return confirmed
        return self.measured.stationary

    @property
    def position_error(self) -> float:
        return math.hypot(self.request.dx_m - self.dx, self.request.dy_m - self.dy)

    @property
    def yaw_error(self) -> float:
        return self.request.dyaw_rad - self.dyaw

    @property
    def at_goal(self) -> bool:
        return (self.position_error <= self.parameters.position_tolerance_m
                and abs(self.yaw_error) <= self.parameters.yaw_tolerance_rad)

    def _observe(self, state: EnvironmentState) -> None:
        measured = BaseOdometry.model_validate(state.metadata.get("base_odometry"))
        if self.origin is None:
            self.origin = measured
        elif self.measured is not None:
            self.dyaw += math.remainder(measured.pose[2] - self.measured.pose[2], math.tau)
        x0, y0, yaw0 = self.origin.pose
        self.dx, self.dy = rotate(measured.pose[0] - x0, measured.pose[1] - y0, -yaw0)
        self.measured = measured
        self.measurement_current = True

    def record_error(self, error: ToolOutput, *, pending_on_entry: bool = False) -> str:
        facts = error.extra
        status = facts.get("execution_status")
        if status is not None:
            self.stop_evidence["execution_status"] = status
        self.partial |= status == "partial"
        self.uncertain |= self.episode.env.uncertain or bool(facts.get("execution_uncertain"))
        if self.uncertain or status == "partial":
            self.measurement_current = False
        if self.error is not None:
            self.stop_evidence["prior_error"] = self.error.error
        self.error = error
        self.stop_evidence["error"] = error.error
        if pending_on_entry:
            return "pending_receipt"
        if self.uncertain:
            return facts.get("stop_reason", "execution_unknown")
        if self.operator_required:
            return "operator_recovery_required"
        return "partial_execution" if status == "partial" else "command_rejected"

    def _step(self, command: BaseVelocityCommand) -> str | None:
        before = self.episode.state
        request = StepRequest(command=command, expected_state_version=before.state_version)
        try:
            reply = self.episode.env.step(request, expected_native_steps=before.native_steps)
        except EnvironmentRequestError as error:
            if error.error.details.get("requires_operator_recovery"):
                self.operator_required = True
                self.stop_evidence["requires_operator_recovery"] = True
            raise
        self.episode.accept_primitive(reply)
        self.last_reply = reply
        if reply.artifact_error and reply.artifact_error not in self.artifact_errors:
            self.artifact_errors.append(reply.artifact_error)
        self._observe(reply.state_after)
        facts = reply.feedback
        self.accepted += int(bool(facts.get("accepted")))
        self.partial |= reply.partially_executed
        self.operator_required |= bool(facts.get("requires_operator_recovery"))
        if self.operator_required or reply.partially_executed or not facts.get("accepted"):
            self.stop_evidence.update({key: facts[key] for key in
                ("diagnostics", "execution_outcome", "requires_operator_recovery", "error") if key in facts})
            if self.operator_required:
                return "operator_recovery_required"
            return facts.get("stop_reason") or ("partial_execution" if reply.partially_executed else "command_rejected")
        return None

    def _velocity(self) -> BaseVelocityCommand:
        scale = self.parameters.speed_scale
        braking_time = self.dt * self.limits.braking_steps
        linear = self.limits.max_linear_mps
        angular = self.limits.max_angular_radps
        distance = self.position_error
        speed = speed_limit(distance, scale * linear, linear / braking_time, self.dt)
        wz = math.copysign(speed_limit(abs(self.yaw_error), scale * angular, angular / braking_time, self.dt),
                           self.yaw_error)
        # Project the start-frame error into the body axes at mid-period.
        ex, ey = rotate(self.request.dx_m - self.dx, self.request.dy_m - self.dy, -self.dyaw - 0.5 * wz * self.dt)
        gain = speed / distance if distance else 0.0
        return BaseVelocityCommand(vx_mps=gain * ex, vy_mps=gain * ey, wz_radps=wz)

    def _drive(self) -> str:
        best_error = math.inf
        stagnant_steps = 0
        stall_steps = math.ceil(self.limits.stall_timeout_s / self.dt)
        while not self.at_goal:
            if self.remaining <= self.limits.braking_steps:
                self.stop_evidence.update(remaining_steps_at_brake=self.remaining,
                                          braking_reserve_steps=self.limits.braking_steps)
                return "step_budget_exhausted"
            error = self.position_error + 0.25 * abs(self.yaw_error)
            if error < best_error - 0.001:
                best_error, stagnant_steps = error, 0
            else:
                stagnant_steps += 1
                if stagnant_steps >= stall_steps:
                    self.stop_evidence["stagnant_time_s"] = stagnant_steps * self.dt
                    return "stalled"
            if reason := self._step(self._velocity()):
                return reason
        return "reached"

    def _brake(self, budget: int, *, release_drive: bool = False) -> str | None:
        for _ in range(budget):
            if self.stopped and not release_drive:
                break
            if not self.remaining:
                break
            if reason := self._step(BaseVelocityCommand()):
                return reason
            release_drive = False
        return None

    def _phase(self, operation: Callable[..., _PhaseResult], **arguments) -> _PhaseResult | str:
        result = self.episode.invoke(operation, **arguments)
        return self.record_error(result) if isinstance(result, ToolOutput) else result

    def run(self) -> str:
        self._observe(self.start)
        self.episode.require_active()
        if self.request.brake_only:
            failure = self._phase(self._brake, budget=self.remaining)
            return failure or ("reached" if self.stopped else "step_budget_exhausted")

        # A stationary miss after goal braking gets one more approach.
        for attempt in range(2):
            accepted_before = self.accepted
            reason = self._phase(self._drive)
            if not self.measurement_current or self.operator_required:
                return reason
            interrupted = reason not in {"reached", "stalled", "step_budget_exhausted"}
            budget = min(self.remaining, self.limits.braking_steps) if interrupted else self.remaining
            release_drive = self.accepted > accepted_before and not interrupted
            if failure := self._phase(self._brake, budget=budget, release_drive=release_drive):
                self.stop_evidence["braking_after"] = reason
                return failure
            if reason != "reached":
                return reason
            if not self.stopped:
                return "step_budget_exhausted"
            if self.at_goal:
                return "reached"
            if (self.position_error > 2 * self.parameters.position_tolerance_m
                    or abs(self.yaw_error) > 2 * self.parameters.yaw_tolerance_rad):
                break
        self.stop_evidence["corrective_approaches"] = attempt
        return "outside_tolerance"

    def feedback(self, reason: str, *, no_execution: bool) -> dict:
        request = self.request
        measured = self.measured is not None
        return {
            "reached": reason == "reached" and self.stopped is True,
            "stop_reason": reason, "stop_confirmed": self.stopped, "stop_evidence": self.stop_evidence,
            "profile": request.profile, "requested_max_steps": request.max_steps,
            "steps_executed": self.accepted, "executed_native_steps": self.native_steps, "no_execution": no_execution,
            "requested_displacement": displacement(request.dx_m, request.dy_m, request.dyaw_rad),
            "measured_displacement": displacement(self.dx, self.dy, self.dyaw) if measured else None,
            "measurement_confirmed": self.measurement_current,
            "remaining_error": {"distance_m": 0.0 if request.brake_only else self.position_error,
                                "yaw_rad": 0.0 if request.brake_only else self.yaw_error} if measured else None,
            "body_velocity": self.measured.body_velocity if self.measured is not None else None,
            "position_tolerance_m": self.parameters.position_tolerance_m, "yaw_tolerance_rad": self.parameters.yaw_tolerance_rad,
        }
