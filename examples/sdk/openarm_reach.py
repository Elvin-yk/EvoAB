"""Measure a 4 cm wrist lift and gripper travel on a prepared OpenArm MuJoCo episode."""

import argparse
import json
from pathlib import Path

from evoab import Session, SessionConfig
from evoab.embody.openarm import MUJOCO
from evoab.envs import probe_episode
from evoab.tools.gripper.pose import quaternion_to_rpy


def call(session: Session, name: str, **arguments) -> dict:
    result = session.tools.call(name, arguments)
    if not result.success:
        raise RuntimeError(f"{name}: {result.error}")
    return result.extra


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-url", required=True)
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    prepared = probe_episode(MUJOCO.integration, args.env_url)
    if prepared["task"] != f"reach_{args.side}":
        parser.error(f"The prepared OpenArm task is {prepared['task']}")
    config = SessionConfig(robot="openarm", backend="mujoco", env_url=args.env_url, output_dir=args.output_dir,
                           episode_instance_id=prepared["episode_instance_id"])
    with Session(config) as session:
        observation = call(session, "capture_scene")
        wrist = observation["state"]["arms"][args.side]["control_pose"]
        x, y, z = wrist["position"]
        targets = [{"arm": args.side, "pose": [x, y, z + 0.04, *quaternion_to_rpy(wrist["quaternion"])]}]
        check = call(session, "check_move_feasibility", targets=targets, profile="precision")
        if not check["kinematically_feasible"]:
            raise RuntimeError(f"Pose path rejected: {check['failure']}")
        move = call(session, "move", targets=targets, profile="precision")
        if move["feedback"]["stop_reason"] != "pose_reached":
            raise RuntimeError(f"Move stopped: {move['feedback']}")
        openings = {}
        for measurement, intent in (("before_close", "open"), ("close", "close"), ("open", "open")):
            result = call(session, "move", targets=[{"arm": args.side, "gripper": intent}], steps=12)
            openings[measurement] = result["state"]["arms"][args.side]["gripper"]
        if openings["close"] > 0.05 or min(openings["before_close"], openings["open"]) < 0.95:
            raise RuntimeError(f"Measured gripper travel failed: {openings}")
        final = call(session, "get_robot_status")["arms"][args.side]["control_pose"]
        call(session, "finish", status="success", summary="Measured the wrist lift and gripper travel.")
    print(json.dumps({"arm": args.side, "measured_lift_m": final["position"][2] - z,
                      "normalized_gripper": openings, "task_success": session.result.task_success,
                      "run_dir": str(session.result.session_dir)}, indent=2))
    if not session.result.task_success:
        raise SystemExit("The native reach evaluation failed")


if __name__ == "__main__":
    main()
