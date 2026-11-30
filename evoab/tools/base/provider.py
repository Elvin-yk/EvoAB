"""Move a mobile base relative to its starting frame using acknowledged velocity steps."""

import math

from evoab.envs.protocol.contracts import (
    BASE_VELOCITY, BaseMotionLimits, BaseOdometry, BaseVelocityCommand, EnvironmentState, StepRequest,
)
from evoab.runtime.scheduler import ToolExecutionPolicy
from evoab.tools.presentation import round_physical
from evoab.tools.scene.perception import snapshot_images, snapshot_metadata
from evoab.tools.toolkit import ActionOutcome, ToolDef, ToolOutput, ToolProvider, ToolSpec, bind_tools, schema


NAME = "move_base"
MAX_CONTROL_STEPS = 80
POSITION_TOLERANCE_M = 0.008
YAW_TOLERANCE_RAD = 0.018
POLICY = ToolExecutionPolicy(resource_key="episode", return_mode="background", concurrency="exclusive", mutates_world=True)
SPEC = ToolSpec(NAME,
    "Move the chassis relative to its pose at the start of this call. +X is forward, +Y left, and positive yaw "
    "turns counterclockwise. Translation and yaw can be combined. Arm and gripper targets hold. "
    "Check feedback.reached, measured_displacement and stop_confirmed before using the new camera view to reach.",
    schema({"dx_m": {"type": "number", "minimum": -1, "maximum": 1, "description": "Forward displacement in metres."},
            "dy_m": {"type": "number", "minimum": -1, "maximum": 1, "description": "Left displacement in metres."},
            "dyaw_rad": {"type": "number", "minimum": -math.pi, "maximum": math.pi, "description": "Relative yaw in radians."}},
           required=("dx_m", "dy_m", "dyaw_rad")))


def rotate(x: float, y: float, angle: float) -> tuple[float, float]:
    c, s = math.cos(angle), math.sin(angle)
    return c * x - s * y, s * x + c * y


def odometry(state: EnvironmentState) -> BaseOdometry:
    return BaseOdometry.model_validate(state.metadata.get("base_odometry"))


def displacement(start: BaseOdometry, current: BaseOdometry) -> tuple[float, float, float]:
    x0, y0, yaw0 = start.pose
    x, y, yaw = current.pose
    dx, dy = rotate(x - x0, y - y0, -yaw0)
    return dx, dy, yaw - yaw0


def displacement_fields(delta: tuple[float, float, float]) -> dict[str, float]:
    return dict(zip(("dx_m", "dy_m", "dyaw_rad"), delta, strict=True))


class BaseTools(ToolProvider):
    provider_id = "base"

    def __init__(self, episode):
        self.episode = episode

    def get_tools(self) -> list[ToolDef]:
        if BASE_VELOCITY not in self.episode.description.capabilities:
            return []
        return bind_tools([SPEC], provider_id=self.provider_id, handlers={NAME: self.move_base}, invoke=self.invoke)

    def invoke(self, handler, **arguments) -> ToolOutput:
        episode = self.episode
        start = episode.state
        result = episode.invoke(handler, **arguments)
        if not result.error:
            return result
        uncertain = episode.env.uncertain or result.extra.get("execution_uncertain", False)
        partial = result.extra.get("execution_status") == "partial"
        steps = episode.state.native_steps - start.native_steps
        reason = "partial_execution" if partial else "command_rejected"
        if uncertain:
            reason = "execution_unknown"
        stopped = None
        feedback = {"reached": False, "stop_reason": result.extra.pop("stop_reason", reason), "confirmed_steps": steps}
        try:
            measured = odometry(episode.state)
            delta = displacement(odometry(start), measured)
        except ValueError:
            pass  # A malformed initial observation cannot establish a displacement or a stop.
        else:
            feedback["last_confirmed_displacement"] = displacement_fields(delta)
            if not uncertain and not partial:
                stopped = measured.stationary
        feedback["stop_confirmed"] = stopped
        executed = "some" if steps or partial else "none"
        result.extra.update(no_execution=executed == "none" and not uncertain, feedback=round_physical(feedback))
        result.action = ActionOutcome(complete=False, executed="unknown" if uncertain else executed, stopped=stopped)
        return result

    def move_base(self, dx_m: float, dy_m: float, dyaw_rad: float) -> ToolOutput:
        episode = self.episode
        episode.require_active()
        if not all(math.isfinite(v) for v in (dx_m, dy_m, dyaw_rad)):
            raise ValueError("Displacements must be finite")
        limits = BaseMotionLimits.model_validate(episode.description.environment.metadata[BASE_VELOCITY])
        start = episode.state
        origin = odometry(start)
        budget = min(MAX_CONTROL_STEPS, episode.remaining_steps)
        best_error, stagnant_steps = math.inf, 0
        last_reply, brake_reason = None, None
        braking = True
        partial = False

        while True:
            measured = odometry(episode.state)
            # Odometry yaw is continuous. Preserve the requested turn direction, including +/- pi.
            dx, dy, dyaw = displacement(origin, measured)
            ex, ey = rotate(dx_m - dx, dy_m - dy, -dyaw)
            angle_error = dyaw_rad - dyaw
            distance = math.hypot(ex, ey)
            at_goal = distance <= POSITION_TOLERANCE_M and abs(angle_error) <= YAW_TOLERANCE_RAD
            steps = episode.state.native_steps - start.native_steps
            stopped = measured.stationary and (last_reply is None or last_reply.feedback.get("stop_confirmed") is not False)
            if at_goal and braking and stopped:
                reason = "reached"
                break
            if steps >= budget or episode.state.ended:
                reason = brake_reason or "step_budget_exhausted"
                break
            error = distance + 0.25 * abs(angle_error)
            if error < best_error - 0.001:
                best_error, stagnant_steps = error, 0
            else:
                stagnant_steps += 1
            if stagnant_steps >= 8 and not at_goal:
                brake_reason = "stalled"
            if budget - steps <= limits.braking_steps and brake_reason is None:
                brake_reason = "step_budget_exhausted"
            if brake_reason and braking and stopped:
                reason = brake_reason
                break
            braking = at_goal or brake_reason is not None
            command = BaseVelocityCommand()
            if not braking:
                gain = min(2.5, limits.max_linear_mps / distance) if distance else 0.0
                command = BaseVelocityCommand(vx_mps=ex * gain, vy_mps=ey * gain,
                    wz_radps=max(-limits.max_angular_radps, min(limits.max_angular_radps, 2.5 * angle_error)))
            before = episode.state
            last_reply = episode.env.step(StepRequest(command=command, expected_state_version=before.state_version))
            if last_reply.execution_status == "unknown" or last_reply.feedback.get("execution_outcome") == "unknown":
                return ToolOutput(success=False, error="Chassis execution is unconfirmed", extra={"execution_uncertain": True})
            after = last_reply.state_after
            if last_reply.feedback.get("accepted") and (
                after.native_steps != before.native_steps + 1 or after.state_version <= before.state_version
            ):
                return ToolOutput(success=False, error="Chassis velocity step returned a stale measurement",
                                  extra={"execution_uncertain": True, "stop_reason": "stale_odometry"})
            try:
                odometry(after)
            except ValueError:
                return ToolOutput(success=False, error="Chassis velocity step returned no valid odometry",
                                  extra={"execution_uncertain": True, "stop_reason": "odometry_unavailable"})
            episode.accept_primitive(last_reply)
            partial = last_reply.execution_status == "partial" or last_reply.feedback.get("execution_outcome") == "partial"
            if partial:
                reason = last_reply.feedback.get("stop_reason", "partial_execution")
                break
            if not last_reply.feedback.get("accepted") or last_reply.feedback.get("requires_operator_recovery"):
                reason = last_reply.feedback.get("stop_reason", "command_rejected")
                break

        measured = odometry(episode.state)
        steps = episode.state.native_steps - start.native_steps
        facts = last_reply.feedback if last_reply is not None else {}
        stopped = measured.stationary and facts.get("stop_confirmed") is not False
        feedback = round_physical({"reached": reason == "reached", "stop_reason": reason, "steps_executed": steps,
            "stop_confirmed": stopped,
            "measured_displacement": displacement_fields(displacement(origin, measured)),
            "body_velocity": measured.body_velocity})
        result = ToolOutput(extra={"feedback": feedback}, action=ActionOutcome(complete=feedback["reached"],
                            executed="some" if steps or partial else "none", stopped=stopped,
                            operator_required=bool(facts.get("requires_operator_recovery"))))
        if last_reply is not None:
            episode.publish(last_reply.model_copy(update={"state_before": start, "feedback": feedback}))
            if last_reply.artifact_error:
                result.extra["artifact_error"] = last_reply.artifact_error
        cameras = [camera.name for camera in episode.description.environment.cameras if camera.role == "scene"][:1]
        if cameras:
            try:
                snapshot = episode.observation(cameras)
                result.images = snapshot_images(episode.env, snapshot, cameras, mirror=episode.artifact_mirror)
                result.extra.update(image_cameras=cameras, **snapshot_metadata(snapshot, cameras, mirror=episode.artifact_mirror))
            except Exception as error:
                # Image transport is independent from the acknowledged motion.
                result.extra["artifact_error"] = str(error)
        return result
