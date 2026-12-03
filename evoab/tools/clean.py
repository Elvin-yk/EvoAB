"""Model-only result views for clean manipulation; execution records stay intact."""
from copy import deepcopy

from evoab.agent.context.prompt import PromptContribution
from evoab.tools.gripper.pose import quaternion_to_rpy
from evoab.tools.presentation import round_physical


RESULT_NOTES = (PromptContribution(system=(
    "Clean result format: call_ok reports call validity, not object success. "
    "state.arms[name].pose is measured world [x,y,z,roll,pitch,yaw] (metres, fixed-axis XYZ radians); "
    "gripper is measured opening (0=closed, 1=open), gripper_command is retained drive intent (omit gripper to preserve grip). "
    "Pose arrival does not establish object contact; artifact_error means image delivery failed, never replay acknowledged motion. "
    "observation.cameras[name] holds image_path, image_size [h,w], and calibration matrices when available (rounded to 5 decimals; "
    "observation.artifact_ref holds full snapshot JSON). Static calibration and robot resources are in the initial observation."
), source="tools/clean"),)


def _pose6(pose):
    return round_physical([*pose["position"], *quaternion_to_rpy(pose["quaternion"]).tolist()])


def state_view(state, *, initial=False):
    result = deepcopy(state)
    for arm in result.get("arms", {}).values():
        arm["pose"] = _pose6(arm.pop("control_pose"))
        metadata = arm.pop("metadata", {})
        for key in ("gripper_opening_m", "gripper_target_opening_m"):
            if key in metadata:
                arm[key] = metadata.pop(key)
        for key, equivalent in (("gripper_applied_command", arm.get("gripper_command")),
                                ("gripper_applied_target_opening_m", arm.get("gripper_target_opening_m"))):
            if key in metadata and metadata[key] != equivalent:
                arm[key] = metadata[key]
            metadata.pop(key, None)
        # This contract only publishes T_world_from_root for a static robot base.
        if not initial:
            metadata.pop("T_world_from_root", None)
        if "T_world_from_root" in metadata:
            metadata["T_world_from_root"] = round_physical(metadata["T_world_from_root"])
        if metadata:
            arm["metadata"] = metadata
        for key in ("joints", "gripper", "gripper_command", "gripper_opening_m",
                    "gripper_target_opening_m", "gripper_applied_command", "gripper_applied_target_opening_m"):
            if key in arm:
                arm[key] = round_physical(arm[key])
    metadata = result.get("metadata", {})
    metadata.pop("instruction", None)
    metadata.pop("remaining_steps", None)
    if not metadata:
        result.pop("metadata", None)
    # Observation provenance owns its version; execution counters remain in state.
    result.pop("state_version", None)
    return result


def feedback_view(feedback):
    """Trim redundant pose echoes and zero-failure IK stats while keeping all error/recovery evidence."""
    result = deepcopy(feedback)
    ik_stats = result.get("ik_statistics")
    keep_ik = isinstance(ik_stats, dict) and bool(ik_stats.get("ik_request_failures", 0))
    for key in ("control_frames", "profile", "requested_max_steps", "requested_steps", "action"):
        result.pop(key, None)
    if not keep_ik:
        result.pop("ik_statistics", None)
    if not result.get("goal_recovery"):
        result.pop("goal_recovery", None)
    if not result.get("stop_evidence"):
        result.pop("stop_evidence", None)
    if not result.get("no_execution"):
        result.pop("no_execution", None)
    has_recovery = bool(result.get("goal_recovery"))
    for arm in result.get("arms", {}).values():
        drop_keys = (
            "target_pose", "actual_pose", "target_position", "target_quaternion",
            "actual_position", "actual_quaternion", "target_gripper", "actual_gripper",
        )
        if not has_recovery:
            drop_keys = (*drop_keys, "execution_target_position", "execution_target_quaternion")
        for key in drop_keys:
            arm.pop(key, None)
        if arm.get("opening_reached") is None:
            arm.pop("opening_reached", None)
    if not result.get("arms"):
        result.pop("arms", None)
    return result


def observation_view(payload):
    cameras = {}
    for name, original in payload.get("camera_calibration", {}).items():
        camera = deepcopy(original)
        for key in ("intrinsic_K", "T_world_from_optical"):
            if camera.get(key) is None:
                camera.pop(key, None)
            else:
                camera[key] = round_physical(camera[key])
        # Unsupported/invalid calibration remains explicit; only intentional RGB-only is quiet.
        if camera.get("calibration", {}).get("status") == "disabled":
            camera.pop("calibration")
        cameras[name] = camera
    return {"state_version": payload.get("image_state_version", payload.get("state_version")),
            "captured_at": payload.get("captured_at"),
            "artifact_ref": payload.get("observation_path"),
            "cameras": cameras, "image_cameras": list(payload.get("image_cameras", cameras))}


def result_view(payload, *, initial=False):
    """Preserve errors and unrecognized evidence; omit only documented repetition."""
    if payload.get("call_ok") is False or payload.get("error"):
        return deepcopy(payload)
    result = deepcopy(payload)
    if "state" in payload:
        result["state"] = state_view(payload["state"], initial=initial)
        result.pop("remaining_steps", None)
    if "feedback" in payload:
        result["feedback"] = feedback_view(payload["feedback"])
    if "camera_calibration" in payload:
        result["observation"] = observation_view(payload)
        for key in ("camera_calibration", "image_state_version", "state_version", "captured_at",
                    "observation_path", "image_cameras", "cameras"):
            result.pop(key, None)
    for key in ("robot_resources", "robot_calibration_path", "robot_calibration_sha256", "robot_manual"):
        result.pop(key, None)
    return result
