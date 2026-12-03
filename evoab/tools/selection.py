"""Named tool groups shared by recipes and launchers."""

TOOL_GROUPS = {
    "@scene": ("view_env_state", "capture_scene", "locate", "get_robot_status"),
    "@motion": ("move", "move_chunk"),
    "@code": ("write_code", "run_code"),
    "@observation": (
        "capture_observation",
        "get_latest_observation",
        "get_observation",
        "list_observations",
        "publish_insight",
        "get_latest_insight",
        "read_insight_updates",
    ),
}
