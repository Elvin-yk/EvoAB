"""Model-facing depth-backed base clearance and obstacle-aware navigation tools."""

from __future__ import annotations

from typing import TYPE_CHECKING

from evoab.agent.context.prompt import PromptContribution
from evoab.envs.protocol.contracts import BASE_VELOCITY, BaseMotionLimits, EpisodeInfo, RequestRejected
from evoab.runtime.scheduler import ToolExecutionPolicy
from evoab.tools.base.contracts import BaseMotionParameters, Profile, base_motion_profiles
from evoab.tools.base.provider import BaseTools
from evoab.tools.navigation.clearance import compute_depth_clearance
from evoab.tools.navigation.contracts import (
    BaseNavigationConfig,
    ClearanceRequest,
    NavigateRequest,
    base_navigation_config,
)
from evoab.tools.navigation.motion import GuardedBaseMotion
from evoab.tools.presentation import round_physical, state_for_model
from evoab.tools.scene.perception import _frame_and_image, snapshot_images, snapshot_metadata
from evoab.tools.toolkit import ToolDef, ToolOutput, ToolProvider, ToolSpec, bind_tools, schema

if TYPE_CHECKING:
    from evoab.envs.prepared_episode import Episode


GET_BASE_CLEARANCE = "get_base_clearance"
NAVIGATE_TO = "navigate_to"
NAMES = (GET_BASE_CLEARANCE, NAVIGATE_TO)

CLEARANCE_POLICY = ToolExecutionPolicy(
    resource_key="episode", return_mode="immediate", concurrency="parallel", mutates_world=False
)
NAVIGATE_POLICY = ToolExecutionPolicy(
    resource_key="episode", return_mode="background", concurrency="exclusive", mutates_world=True
)


def tool_policies() -> dict[str, ToolExecutionPolicy]:
    return {GET_BASE_CLEARANCE: CLEARANCE_POLICY, NAVIGATE_TO: NAVIGATE_POLICY}


def depth_scene_camera(info: EpisodeInfo) -> str | None:
    """Return the calibrated depth scene camera name if available."""
    for camera in info.environment.cameras:
        if camera.role == "scene" and camera.has_depth and camera.has_calibration:
            return camera.name
    return None


def supports_navigation(info: EpisodeInfo) -> bool:
    return BASE_VELOCITY in info.capabilities and depth_scene_camera(info) is not None


def _flatten_optional_schema(properties: dict) -> dict:
    flattened = {}
    for key, prop in properties.items():
        if "anyOf" in prop and "type" not in prop:
            non_null = [branch for branch in prop["anyOf"] if branch.get("type") != "null"]
            merged = {k: v for k, v in prop.items() if k not in ("anyOf", "default")}
            if len(non_null) == 1:
                merged.update(non_null[0])
            flattened[key] = merged
        else:
            flattened[key] = prop
    return flattened


class NavigationTools(ToolProvider):
    provider_id = "navigation"

    def __init__(self, episode: Episode, *, names: tuple[str, ...] = NAMES):
        self.episode = episode
        self.names = tuple(names)

    @property
    def enabled(self) -> bool:
        return supports_navigation(self.episode.description)

    @property
    def limits(self) -> BaseMotionLimits:
        if BASE_VELOCITY not in self.episode.description.capabilities:
            raise RequestRejected("This episode does not advertise mobile base control")
        return BaseMotionLimits.model_validate(self.episode.description.environment.metadata[BASE_VELOCITY])

    @property
    def profiles(self) -> dict[str, BaseMotionParameters]:
        return base_motion_profiles(self.episode.description.environment.metadata.get("base_motion_profiles"))

    @property
    def nav_config(self) -> BaseNavigationConfig:
        cam = depth_scene_camera(self.episode.description)
        if cam is None:
            raise RequestRejected("This episode does not advertise a calibrated depth scene camera")
        return base_navigation_config(self.episode.description.environment.metadata, default_camera=cam)

    @property
    def prompt_contributions(self):
        if not self.enabled:
            return ()
        cfg = self.nav_config
        return (
            PromptContribution(
                system=(
                    f"Obstacle-aware base navigation is available using calibrated {cfg.camera} RGB-D depth "
                    f"(chassis radius {cfg.base_radius_m:g} m, default safety margin {cfg.default_safety_margin_m:g} m). "
                    "Call get_base_clearance to read measured chassis-edge clearances in base_link for visible forward "
                    "sectors (front, front_left, front_right) and front_surface_yaw_rad (the dyaw_rad needed to square "
                    "up perpendicular to a planar front table/workbench); side and rear sectors are blind_sectors (null) "
                    "because the head camera faces forward. Prefer navigate_to over blind move_base when approaching "
                    "tables or obstacles: navigate_to brakes automatically with stop_reason='obstacle_blocked' and "
                    "stop_confirmed=True before contact. For tabletop manipulation, pass dyaw_rad=front_surface_yaw_rad "
                    "(when non-null and |yaw| > 0.04 rad) to square up with the table and dock close enough (typically "
                    "front clearance 0.05-0.12 m) so target objects sit symmetrically inside arm reach without "
                    "cross-body IK limits. Confirm stop_confirmed=True before starting arm manipulation. If an arm move "
                    "is rejected as unreachable, inspect get_base_clearance and reposition closer with navigate_to "
                    "before retrying."
                ),
                source="tools/navigation",
            ),
        )

    def get_tools(self) -> list[ToolDef]:
        if not self.enabled:
            return []
        specs = []
        handlers = {}
        if GET_BASE_CLEARANCE in self.names:
            specs.append(
                ToolSpec(
                    GET_BASE_CLEARANCE,
                    "Read chassis-edge obstacle clearances in base_link from the calibrated head RGB-D depth image. "
                    "Returns front, front_left, front_right clearances in metres, min_clearance_m, "
                    "front_surface_yaw_rad (exact dyaw_rad to align perpendicular to a front table/workbench when "
                    "detected), explicit blind_sectors (left, right, rear) and the current scene RGB image.",
                    schema(_flatten_optional_schema(ClearanceRequest.model_json_schema()["properties"])),
                )
            )
            handlers[GET_BASE_CLEARANCE] = self.get_base_clearance
        if NAVIGATE_TO in self.names:
            specs.append(
                ToolSpec(
                    NAVIGATE_TO,
                    "Move the chassis to a relative pose (dx_m, dy_m, dyaw_rad) in base_link while monitoring forward "
                    "head RGB-D depth clearance. Automatically brakes before obstacles (stop_reason='obstacle_blocked', "
                    "stop_confirmed=True). Returns measured displacement, updated clearance and the final scene image.",
                    schema(_flatten_optional_schema(NavigateRequest.model_json_schema()["properties"])),
                )
            )
            handlers[NAVIGATE_TO] = self.navigate_to
        return bind_tools(specs, provider_id=self.provider_id, handlers=handlers, invoke=self.episode.invoke)

    def get_base_clearance(
        self,
        camera: str | None = None,
        min_obstacle_height_m: float | None = None,
        max_range_m: float | None = None,
    ) -> ToolOutput:
        request = ClearanceRequest(
            camera=camera, min_obstacle_height_m=min_obstacle_height_m, max_range_m=max_range_m
        )
        cfg = self.nav_config
        cam = request.camera or cfg.camera
        snapshot = self.episode.observation([cam])
        frame, _ = _frame_and_image(
            self.episode.env, snapshot, cam, mirror=self.episode.artifact_mirror, load_depth=True
        )
        clearance = round_physical(
            compute_depth_clearance(
                frame,
                cfg,
                camera=cam,
                min_obstacle_height_m=request.min_obstacle_height_m,
                max_range_m=request.max_range_m,
            )
        )
        images = snapshot_images(self.episode.env, snapshot, [cam], mirror=self.episode.artifact_mirror)
        metadata = snapshot_metadata(snapshot, [cam], mirror=self.episode.artifact_mirror)
        return ToolOutput(
            images=images,
            extra={
                "clearance": clearance,
                "state": state_for_model(self.episode.state.model_dump(mode="json")),
                "snapshot_id": snapshot["snapshot_id"],
                "image_cameras": [cam],
                **metadata,
            },
        )

    def navigate_to(
        self,
        dx_m: float = 0,
        dy_m: float = 0,
        dyaw_rad: float = 0,
        profile: Profile = "approach",
        safety_margin_m: float | None = None,
        max_steps: int = 80,
        position_tolerance_m: float | None = None,
        yaw_tolerance_rad: float | None = None,
    ) -> ToolOutput:
        request = NavigateRequest(
            dx_m=dx_m,
            dy_m=dy_m,
            dyaw_rad=dyaw_rad,
            profile=profile,
            safety_margin_m=safety_margin_m,
            max_steps=max_steps,
            position_tolerance_m=position_tolerance_m,
            yaw_tolerance_rad=yaw_tolerance_rad,
        )
        motion = GuardedBaseMotion(
            self.episode, request, request.parameters(self.profiles), self.limits, self.nav_config
        )
        pending_on_entry = self.episode.env.uncertain
        reason = self.episode.invoke(motion.run)
        if isinstance(reason, ToolOutput):
            reason = motion.record_error(reason, pending_on_entry=pending_on_entry)
        if motion.measurement_current and (not motion.error or motion.last_reply is not None):
            motion.refresh_clearance()
        return BaseTools(self.episode).action_output(motion, reason, pending_on_entry=pending_on_entry)
