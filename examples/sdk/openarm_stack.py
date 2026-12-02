"""Stack the two cubes using the OpenArm head camera and public EvoAB tools."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evoab import Session, SessionConfig
from evoab.embody.openarm import MUJOCO
from evoab.embody.openarm.stack import TABLE_HEIGHT
from evoab.envs import probe_episode
from evoab.envs.mujoco_stack import HALF_BLOCK, TASK
from evoab.tools.gripper.pose import quaternion_to_rpy

# Offset from the wrist control point to the pinch surface with the home wrist orientation.
WRIST_TO_PINCH_M = 0.149


def call(session: Session, name: str, **arguments) -> dict:
    response = session.tools.call(name, arguments)
    if not response.success:
        raise RuntimeError(f"{name}: {response.error}")
    return response.extra


def block_centers(calibration: dict) -> tuple[np.ndarray, np.ndarray]:
    """Intersect each colored cube's silhouette center ray with its mid-height plane."""
    with Image.open(calibration["image_path"]) as image:
        red, green, blue = np.asarray(image.convert("RGB"), dtype=float).transpose(2, 0, 1)
    masks = ((red > 90) & (red > 1.55 * green) & (red > 1.65 * blue),
             (blue > 100) & (blue > 1.85 * green) & (blue > 2.1 * red))
    intrinsic = np.asarray(calibration["intrinsic_K"])
    world = np.asarray(calibration["T_world_from_optical"])
    origin = world[:3, 3]
    result = []
    for name, mask in zip(("red", "blue"), masks, strict=True):
        rows, cols = np.nonzero(mask)
        if len(rows) < 200:
            raise RuntimeError(f"The head camera has no clear view of the {name} block")
        u, v = (cols.min() + cols.max()) / 2, (rows.min() + rows.max()) / 2
        ray = world[:3, :3] @ np.linalg.solve(intrinsic, [u, v, 1])
        result.append(origin + ray * ((TABLE_HEIGHT + HALF_BLOCK - origin[2]) / ray[2]))
    return result[0], result[1]


def stack(session: Session) -> None:
    wrist = call(session, "get_robot_status")["arms"]["left"]["control_pose"]
    rotation = quaternion_to_rpy(wrist["quaternion"]).tolist()

    def move(position: np.ndarray) -> None:
        feedback = call(session, "move", targets=[{"arm": "left", "pose": [*position, *rotation]}],
                        profile="precision", position_tolerance_m=0.004)["feedback"]
        if not feedback["pose_reached"]:
            raise RuntimeError(f"Wrist did not reach {position.tolist()}: {feedback['stop_reason']}")

    def grip(intent: str) -> None:
        call(session, "move", targets=[{"arm": "left", "gripper": intent}], steps=12)

    grip("open")
    move(np.asarray(wrist["position"]) + [-0.035, 0.125, 0.04])
    image = call(session, "capture_scene", cameras=["scene"])
    red, blue = block_centers(image["camera_calibration"]["scene"])
    wrist_offset = np.array([-WRIST_TO_PINCH_M, 0, 0.017])
    pickup = red + wrist_offset
    drop = blue + wrist_offset + [0, 0, 2 * HALF_BLOCK + 0.002]
    move(pickup + [0, 0, 0.075])
    move(pickup)
    grip("close")
    move(pickup + [0, 0, 0.10])
    move(np.array([drop[0], drop[1], pickup[2] + 0.10]))
    move(drop)
    grip("open")
    move(drop + [0, 0, 0.08])
    call(session, "move", steps=12)
    call(session, "finish", status="success", summary="Released the red cube over the blue cube and retracted.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-url", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    prepared = probe_episode(MUJOCO.integration, args.env_url)
    if prepared["task"] != TASK:
        parser.error(f"Prepare {TASK} before running this example")
    config = SessionConfig(robot="openarm", backend="mujoco", env_url=args.env_url,
                           episode_instance_id=prepared["episode_instance_id"], output_dir=args.output_dir)
    with Session(config) as session:
        stack(session)
    print(json.dumps({"task_success": session.result.task_success, "run_dir": str(session.result.session_dir)}))
    if not session.result.task_success:
        raise SystemExit("The native stack evaluation failed")


if __name__ == "__main__":
    main()
