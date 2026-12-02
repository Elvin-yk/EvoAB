"""Model-facing relative chassis motion and its measured result."""

from __future__ import annotations

from typing import TYPE_CHECKING

from evoab.agent.context.prompt import PromptContribution
from evoab.envs.protocol.contracts import BASE_VELOCITY, BaseMotionLimits, RequestRejected
from evoab.runtime.scheduler import ToolExecutionPolicy
from evoab.tools.base.contracts import BaseMotionParameters, BaseMoveRequest, Profile, base_motion_profiles
from evoab.tools.base.motion import BaseMotion
from evoab.tools.presentation import round_physical, state_for_model
from evoab.tools.scene.perception import snapshot_images, snapshot_metadata
from evoab.tools.toolkit import ActionOutcome, ToolDef, ToolOutput, ToolProvider, ToolSpec, bind_tools, schema

if TYPE_CHECKING:
    from evoab.envs.prepared_episode import Episode


NAME = "move_base"
POLICY = ToolExecutionPolicy(resource_key="episode", return_mode="background", concurrency="exclusive", mutates_world=True)


class BaseTools(ToolProvider):
    provider_id = "base"

    def __init__(self, episode: Episode):
        self.episode = episode

    @property
    def limits(self) -> BaseMotionLimits:
        if BASE_VELOCITY not in self.episode.description.capabilities:
            raise RequestRejected("This episode does not advertise mobile base control")
        return BaseMotionLimits.model_validate(self.episode.description.environment.metadata[BASE_VELOCITY])

    @property
    def profiles(self) -> dict[str, BaseMotionParameters]:
        return base_motion_profiles(self.episode.description.environment.metadata.get("base_motion_profiles"))

    @property
    def prompt_contributions(self):
        if BASE_VELOCITY not in self.episode.description.capabilities:
            return ()
        limits = self.limits
        ruler = self.episode.description.environment.metadata.get("visual_ruler")
        ruler_note = ""
        if isinstance(ruler, dict):
            cam = ruler.get("camera", "scene")
            rx = ruler.get("reach_zone_x_m")
            reach_text = f" (x={rx[0]:g}..{rx[1]:g} m)" if isinstance(rx, list) and len(rx) == 2 else ""
            ruler_note = (
                f" The {cam} image overlays a ground-plane metric grid in base_link coordinates "
                "(+X forward in meters, +Y left / -Y right) and a green REACH ZONE"
                f"{reach_text} marking comfortable arm-reach docking. Read where the table legs or "
                "object base touch the floor on this grid to estimate dx_m and dy_m. The grid is "
                "shown during base positioning and hides automatically once arm motion begins so "
                "the tabletop remains unobstructed."
            )
        return (PromptContribution(system=(
            "move_base uses base_link at the start of each call. +X is forward, +Y is left and positive yaw "
            f"is counterclockwise. The chassis limits are {limits.max_linear_mps:g} m/s and "
            f"{limits.max_angular_radps:g} rad/s. Each call reserves its last {limits.braking_steps} control "
            "periods for braking. call_ok describes call validity. Check feedback.reached and "
            "feedback.stop_confirmed before a dependent action. After moving the base, use the new camera "
            "view to estimate object positions and recompute arm targets in the new base frame. "
            "artifact_error describes an observation or archive failure. Use capture_scene to recover an image. "
            "Never repeat a chassis motion to recover its image."
            f"{ruler_note}"
        ), source="tools/base"),)

    def get_tools(self) -> list[ToolDef]:
        if BASE_VELOCITY not in self.episode.description.capabilities:
            return []
        profiles = ", ".join(
            f"{name} ({p.speed_scale:.0%} speed, {p.position_tolerance_m:g} m / {p.yaw_tolerance_rad:g} rad)"
            for name, p in self.profiles.items()
        )
        properties = {}
        for key, prop in BaseMoveRequest.model_json_schema()["properties"].items():
            if "anyOf" in prop and "type" not in prop:
                non_null = [branch for branch in prop["anyOf"] if branch.get("type") != "null"]
                merged = {k: v for k, v in prop.items() if k not in ("anyOf", "default")}
                if len(non_null) == 1:
                    merged.update(non_null[0])
                properties[key] = merged
            else:
                properties[key] = prop
        spec = ToolSpec(NAME,
            "Move the chassis relative to its starting pose. Combine forward, left and counterclockwise displacement. "
            "Arms and grippers hold their targets. Omit all displacements or set them to zero to brake in place. "
            f"Profiles give speed limits and arrival tolerances: {profiles}. max_steps includes braking and "
            "is capped by remaining episode steps. Inspect feedback.reached, stop_confirmed and measured_displacement. "
            "Returns the measured state and the final scene image when available.",
            schema(properties))
        return bind_tools([spec], provider_id=self.provider_id, handlers={NAME: self.move_base}, invoke=self.episode.invoke)

    def move_base(self, dx_m: float = 0, dy_m: float = 0, dyaw_rad: float = 0, profile: Profile = "standard",
                  max_steps: int = 80, position_tolerance_m: float | None = None,
                  yaw_tolerance_rad: float | None = None) -> ToolOutput:
        request = BaseMoveRequest(dx_m=dx_m, dy_m=dy_m, dyaw_rad=dyaw_rad, profile=profile, max_steps=max_steps,
                                  position_tolerance_m=position_tolerance_m, yaw_tolerance_rad=yaw_tolerance_rad)
        motion = BaseMotion(self.episode, request, request.parameters(self.profiles), self.limits)
        pending_on_entry = self.episode.env.uncertain
        reason = self.episode.invoke(motion.run)
        if isinstance(reason, ToolOutput):
            reason = motion.record_error(reason, pending_on_entry=pending_on_entry)
        return self.action_output(motion, reason, pending_on_entry=pending_on_entry)

    @staticmethod
    def action_outcome(motion: BaseMotion, reason: str, *, pending_on_entry: bool) -> ActionOutcome:
        executed = "some" if motion.accepted or motion.native_steps or motion.partial else "none"
        if motion.uncertain and not pending_on_entry:
            executed = "unknown"
        return ActionOutcome(complete=reason == "reached" and motion.stopped is True,
                             executed=executed, stopped=motion.stopped,
                             operator_required=motion.operator_required or motion.uncertain or motion.stopped is not True)

    def action_output(self, motion: BaseMotion, reason: str, *, pending_on_entry: bool) -> ToolOutput:
        episode = self.episode
        result = motion.error or ToolOutput()
        result.action = self.action_outcome(motion, reason, pending_on_entry=pending_on_entry)
        no_execution = result.action.executed == "none"
        feedback = round_physical(motion.feedback(reason, no_execution=no_execution))
        if motion.last_reply is not None:
            episode.publish(motion.last_reply.model_copy(update={"state_before": motion.start, "feedback": feedback}))
        if result.error:
            result.extra.pop("stop_reason", None)
            status = {"none": "not_started", "some": "partial", "unknown": "unknown"}[result.action.executed]
            result.extra.update(no_execution=no_execution, execution_uncertain=motion.uncertain, execution_status=status)
        result.extra.update(state=state_for_model(episode.state.model_dump(mode="json")),
                            remaining_steps=episode.remaining_steps, feedback=feedback, snapshot_id=None, image_cameras=[])
        cameras = episode.description.environment.cameras
        if cameras and motion.measurement_current and (not result.error or motion.last_reply is not None):
            camera = next((cam.name for cam in cameras if cam.role == "scene"), cameras[0].name)
            try:
                snapshot = episode.observation([camera])
                result.extra["snapshot_id"] = snapshot["snapshot_id"]
                images = snapshot_images(episode.env, snapshot, [camera], mirror=episode.artifact_mirror)
                metadata = snapshot_metadata(snapshot, [camera], mirror=episode.artifact_mirror)
                result.extra.update(metadata, image_cameras=[camera])
                result.images = images
            except Exception as error:
                motion.artifact_errors.append(f"{type(error).__name__}: {error}")
        if motion.artifact_errors:
            result.extra["artifact_error"] = "\n".join(motion.artifact_errors)
        return result
