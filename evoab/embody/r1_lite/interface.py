"""Control and observation contracts of the Galaxea R1 Lite backends."""

from collections.abc import Collection

from evoab.embody.pose_control import bounded_motion_profiles
from evoab.envs.protocol.contracts import (
    ArmControlCapabilities, ArmDescription, CameraDescription, EnvironmentDescription,
)
from evoab.envs.protocol.snapshots import image_recording_stride

ARMS = ("left", "right")
RGB_CAMERAS = ("scene", "left_wrist", "right_wrist")

# Installed Galaxea moca_adapter / r1lite_2026.urdf controller joint limits (radians, 1 deg inside mechanical stops).
R1_LITE_CONTROLLER_JOINT_LIMITS_RAD: dict[str, tuple[float, float]] = {
    f"{side}_arm_joint{idx}": limits
    for side in ARMS
    for idx, limits in (
        (1, (-2.87979, 2.87979)),
        (2, (0.0174533, 3.12414)),
        (3, (-3.29867, -0.0174533)),
        (4, (-1.64061, 1.64061)),
        (5, (-1.55334, 1.55334)),
        (6, (-2.87979, 2.87979)),
    )
}


def arm_joints(side: str) -> list[str]:
    return [f"{side}_arm_joint{i}" for i in range(1, 7)]


def robot_description(*, frame: str, period_s: float, max_steps: int, max_step_m: float,
                      max_step_rad: float, physical_hardware: bool, cameras: Collection[str],
                      joint_tracking_tolerance_rad: float | None = None) -> EnvironmentDescription:
    # The planner uses the same bounds as the hardware adapter for individual waypoints.
    radius = max(0.1, max_step_m / max_step_rad)
    return EnvironmentDescription(
        arms=[
            ArmDescription(
                name=side,
                control_frame=frame,
                grasp_site_description="Galaxea SDK end-effector pose origin.",
                rotation_radius_m=radius,
                joint_names=arm_joints(side),
                joint_tracking_tolerance_rad=joint_tracking_tolerance_rad,
                control=ArmControlCapabilities(commands=["pose"]),
            )
            for side in ARMS
        ],
        cameras=[CameraDescription(name=name, role="scene" if name == "scene" else "wrist",
                                   has_depth=False, has_calibration=False)
                 for name in RGB_CAMERAS if name in cameras],
        control_frequency_hz=1 / period_s,
        max_episode_steps=max_steps,
        metadata={
            "physical_hardware": physical_hardware,
            "image_recording_stride": image_recording_stride(1 / period_s),
            "normalized_opening_tolerance": 0.05,
            "finish_statuses": ["success", "failure", "give_up"],
            "motion_profiles": bounded_motion_profiles(max_step_m, position_tolerances_m=(0.02, 0.015, 0.005)),
        },
    )
