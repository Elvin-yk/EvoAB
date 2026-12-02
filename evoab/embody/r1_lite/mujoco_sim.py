"""Serve a fixed-base or mobile Galaxea R1 Lite stacking episode in MuJoCo."""

from __future__ import annotations

import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evoab.envs.protocol.contracts import (
    BASE_VELOCITY, ActionCommand, ArmState, BaseVelocityCommand, EnvironmentState, HoldTarget, JointCommand, Pose, PoseCommand,
    PosePathCheckRequest, PosePathFailure, RequestRejected, StateMeasurement, StepReceipt,
)
from evoab.envs.protocol.snapshots import CameraFrame, CapturedObservation
from evoab.embody.r1_lite import MUJOCO
from evoab.embody.r1_lite.interface import (
    ARMS, CONTROL_PERIOD_S, MAX_STEP_M, MAX_STEP_RAD, RGB_CAMERAS, arm_joints, robot_description,
    select_cameras, validate_path_start, validate_pose_commands, within_pose_step,
)
from evoab.embody.r1_lite.kinematics import KinematicArm, PosePathIK
from evoab.embody.r1_lite.planar_base import LIMITS, PlanarBase, add_chassis
from evoab.envs.simulation import serve_episode, server_parser, source_root

GALAXEA_REVISION = "abe7f5161eeaa150e6eaffdf443af5df7f23f356"
TASK = "stack_blocks"
MOBILE_TASK = "mobile_stack_blocks"
INSTRUCTION = "Stack the red block on top of the blue block and release it."
TASK_INSTRUCTIONS = {TASK: INSTRUCTION, MOBILE_TASK: "Approach the table, stack the red block on top of the blue block, and release it."}
CAMERA_WIDTH, CAMERA_HEIGHT = 1280, 720
SUBSTEPS = 50
FLOOR_Z = -0.1
TABLE_HEIGHT = 0.79
HALF_BLOCK = 0.023
RULER_DISTANCES_M = (0.4, 0.6, 0.8, 1.0, 1.2, 1.5)
RULER_LATERAL_M = (-0.5, -0.25, 0.0, 0.25, 0.5)
REACH_ZONE_X_M = (0.38, 0.58)
REACH_ZONE_Y_M = (-0.30, 0.30)
FINGER_TRAVEL = np.array([0.05, -0.05])
HOME = {
    "left": (0.0, 1.0, -1.4, 0.0, 0.4, 0.0),
    "right": (0.0, 1.0, -1.4, 0.0, 0.4, 0.0),
}


def _load_ruler_font(size: int = 18):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_visual_ruler(image: np.ndarray, model: mujoco.MjModel, data: mujoco.MjData,
                      camera: str = "scene") -> np.ndarray:
    """Overlay a ground-plane metric grid in base_link coordinates onto a rendered RGB frame.

    Uses only the robot's own camera mount geometry and known floor height; reads no object poses.
    """
    h, w = image.shape[:2]
    cam_id = model.camera(camera).id
    cam_pos = data.cam_xpos[cam_id]
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3)
    fovy_rad = math.radians(float(model.cam_fovy[cam_id]))
    focal = 0.5 * h / math.tan(0.5 * fovy_rad)
    cx, cy = 0.5 * w, 0.5 * h

    root = data.body("base_link")
    base_pos = root.xpos
    base_rot = root.xmat.reshape(3, 3)
    floor_z_base = FLOOR_Z - float(base_pos[2])

    def project(x_m: float, y_m: float) -> tuple[float, float] | None:
        p_world = base_pos + base_rot @ np.array([x_m, y_m, floor_z_base], dtype=np.float64)
        p_cam = cam_rot.T @ (p_world - cam_pos)
        depth = -float(p_cam[2])
        if depth <= 0.05:
            return None
        u = cx + focal * (float(p_cam[0]) / depth)
        v = cy - focal * (float(p_cam[1]) / depth)
        return (u, v)

    def draw_ground_segment(draw: ImageDraw.ImageDraw, p0: tuple[float, float], p1: tuple[float, float],
                            fill: tuple[int, int, int, int], width: int = 2, samples: int = 24) -> None:
        pts: list[tuple[float, float]] = []
        for i in range(samples + 1):
            t = i / samples
            pt = project(p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]))
            if pt is not None and -w <= pt[0] <= 2 * w and -h <= pt[1] <= 2 * h:
                pts.append(pt)
            else:
                if len(pts) >= 2:
                    draw.line(pts, fill=fill, width=width)
                pts = []
        if len(pts) >= 2:
            draw.line(pts, fill=fill, width=width)

    def draw_label(draw: ImageDraw.ImageDraw, text: str, pt: tuple[float, float] | None,
                   fg: tuple[int, int, int, int], bg: tuple[int, int, int, int] = (0, 0, 0, 165),
                   anchor: str = "lm") -> None:
        if pt is None:
            return
        u, v = pt
        if not (10 <= u <= w - 10 and 10 <= v <= h - 10):
            return
        bbox = draw.textbbox((u, v), text, font=font, anchor=anchor)
        pad = 2
        draw.rectangle((bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad), fill=bg)
        draw.text((u, v), text, fill=fg, font=font, anchor=anchor)

    base_img = Image.fromarray(image).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_ruler_font(14)

    # 1. Highlight the comfortable docking / reach zone on the floor.
    rx0, rx1 = REACH_ZONE_X_M
    ry0, ry1 = REACH_ZONE_Y_M
    corners = [project(rx0, ry0), project(rx0, ry1), project(rx1, ry1), project(rx1, ry0)]
    if all(c is not None for c in corners):
        draw.polygon(corners, fill=(46, 204, 113, 50), outline=(46, 204, 113, 230))
    for a, b in (((rx0, ry0), (rx0, ry1)), ((rx0, ry1), (rx1, ry1)),
                 ((rx1, ry1), (rx1, ry0)), ((rx1, ry0), (rx0, ry0))):
        draw_ground_segment(draw, a, b, fill=(46, 204, 113, 235), width=3)
    draw_label(draw, "REACH ZONE", project(0.5 * (rx0 + rx1), 0.0), fg=(140, 255, 180, 255), anchor="mm")

    # 2. Longitudinal guide lines (+Y left, -Y right in base_link).
    x_min, x_max = 0.25, RULER_DISTANCES_M[-1]
    for y_m in RULER_LATERAL_M:
        is_center = abs(y_m) < 1e-6
        color = (0, 230, 255, 190) if is_center else (255, 255, 255, 120)
        draw_ground_segment(draw, (x_min, y_m), (x_max, y_m), fill=color, width=2 if is_center else 1)
        if not is_center:
            tag = f"+{y_m:g}L" if y_m > 0 else f"{y_m:g}R"
            draw_label(draw, tag, project(0.32, y_m), fg=(220, 240, 255, 255), anchor="mm")

    # 3. Transverse forward-distance lines with metric labels placed cleanly outside the lane.
    y_span = max(abs(y) for y in RULER_LATERAL_M)
    for x_m in RULER_DISTANCES_M:
        draw_ground_segment(draw, (x_m, -y_span), (x_m, y_span), fill=(255, 215, 0, 210), width=2)
        right_pt = project(x_m, -y_span)
        if right_pt is not None:
            draw_label(draw, f"{x_m:.1f}m", (right_pt[0] + 6, right_pt[1]), fg=(255, 230, 90, 255), anchor="lm")
        left_pt = project(x_m, y_span)
        if left_pt is not None:
            draw_label(draw, f"{x_m:.1f}m", (left_pt[0] - 6, left_pt[1]), fg=(255, 230, 90, 255), anchor="rm")

    return np.asarray(Image.alpha_composite(base_img, overlay).convert("RGB"))


def finger_joints(side: str) -> list[str]:
    return [f"{side}_gripper_finger_joint{i}" for i in (1, 2)]


def build_model(asset_dir: Path, seed: int, *, mobile: bool = False) -> mujoco.MjModel:
    robot = ET.parse(asset_dir / "robot.urdf").getroot()
    effort_limits = {}
    for joint in robot.findall("joint"):
        name = joint.attrib["name"]
        if name.startswith("torso_"):
            joint.set("type", "fixed")
        if joint.attrib["type"] in ("revolute", "prismatic"):
            effort_limits[name] = float(joint.find("limit").attrib["effort"])
    ET.SubElement(ET.SubElement(robot, "mujoco"), "compiler",
                  strippath="false", fusestatic="false", discardvisual="false")
    mesh_paths = {mesh.attrib["filename"] for mesh in robot.findall(".//mesh")}
    assets = {name: (asset_dir / name).read_bytes() for name in mesh_paths}
    spec = mujoco.MjSpec.from_string(ET.tostring(robot, encoding="unicode"), assets=assets)
    scene = ET.fromstring(spec.to_xml())
    ET.SubElement(scene, "option", timestep=str(CONTROL_PERIOD_S / SUBSTEPS), integrator="implicitfast")
    world = scene.find("worldbody")
    if world is None:
        raise ValueError("The converted R1 Lite model is missing its worldbody")
    world.insert(0, ET.Element("light", pos="0 0 2.5", diffuse="0.8 0.8 0.8"))
    ET.SubElement(world, "light", directional="true", pos="1 -0.8 1.9", dir="-0.45 0.5 -1",
                  ambient="0.08 0.08 0.08", diffuse="0.25 0.25 0.25", specular="0 0 0", castshadow="false")
    ET.SubElement(world, "geom", name="floor", type="plane", size="2 2 0.1", pos="0 0 -0.1",
                  rgba="0.25 0.27 0.30 1")
    ET.SubElement(world, "geom", name="table", type="box", size="0.26 0.38 0.025",
                  pos=f"0.63 0 {TABLE_HEIGHT - 0.025}", rgba="0.67 0.59 0.47 1")
    rng = np.random.default_rng(seed)
    for name, y, color in (("red", 0.22, "0.85 0.10 0.10 1"), ("blue", 0.08, "0.09 0.25 0.88 1")):
        x = 0.47 + rng.uniform(-0.015, 0.015)
        block = ET.SubElement(world, "body", name=name, pos=f"{x} {y} {TABLE_HEIGHT + HALF_BLOCK}")
        ET.SubElement(block, "freejoint")
        ET.SubElement(block, "geom", name=f"{name}_block", type="box", mass="0.04",
                      size=f"{HALF_BLOCK} {HALF_BLOCK} {HALF_BLOCK}", rgba=color,
                      friction="1.5 0.01 0.001", condim="4")

    bodies = {body.attrib["name"]: body for body in world.iter("body")}
    # The URDF camera link uses optical axes. MuJoCo cameras look along -Z with +Y up.
    ET.SubElement(bodies["camera_head_left_link"], "camera", name="scene", quat="0 1 0 0", fovy="116")
    actuators = ET.SubElement(scene, "actuator")
    if mobile:
        add_chassis(bodies["base_link"], actuators, ET.SubElement(scene, "equality"))
        for x in (0.43, 0.83):
            for y in (-0.26, 0.26):
                ET.SubElement(world, "geom", type="box", size="0.03 0.03 0.42", pos=f"{x} {y} 0.32",
                              rgba="0.45 0.38 0.28 1")
    for side in ARMS:
        ET.SubElement(bodies[f"{side}_D405_link"], "camera", name=f"{side}_wrist", quat="0 1 0 0", fovy="58")
        fingers = finger_joints(side)
        ET.SubElement(bodies[f"{side}_gripper_link"], "site", name=f"{side}_grasp",
                      pos="0 0 0", size="0.004", rgba="0 0 0 0")
        for i in (1, 2):
            finger = bodies[f"{side}_gripper_finger_link{i}"]
            for geom in finger.findall("geom"):
                if geom.get("type") == "box":
                    geom.set("friction", "2 0.02 0.001")
                    geom.set("condim", "4")
        for name in arm_joints(side) + fingers:
            joint = scene.find(f".//joint[@name='{name}']")
            if joint is None:
                raise ValueError(f"The converted R1 Lite model is missing joint {name}")
            is_finger = name in fingers
            effort = effort_limits[name]
            joint.set("armature", "0.0005" if is_finger else "0.025")
            joint.set("damping", "0.3" if is_finger else "0.9")
            ET.SubElement(actuators, "position", name=name, joint=name, ctrlrange=joint.attrib["range"],
                          forcerange=f"{-effort} {effort}", kp="350", kv="5" if is_finger else "20")
    return mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"), assets=assets)


@dataclass(frozen=True)
class Arm(KinematicArm):
    drives: np.ndarray
    finger_qpos: np.ndarray
    finger_drives: np.ndarray

    @classmethod
    def from_model(cls, model: mujoco.MjModel, side: str) -> Arm:
        names = arm_joints(side)
        arm = KinematicArm.from_joints(model, f"{side}_grasp", names)
        fingers = [model.joint(name).id for name in finger_joints(side)]
        return cls(arm.site, arm.qpos, arm.dofs, arm.limits, np.array([model.actuator(name).id for name in names]),
                   model.jnt_qposadr[fingers],
                   np.array([model.actuator(name).id for name in finger_joints(side)]))


class R1Lite:
    def __init__(self, asset_dir: Path, episode_id: str, seed: int, max_steps: int, *, task: str = TASK,
                 visual_ruler: bool = False, start_x: float = -0.55, start_y: float = 0.0,
                 start_yaw: float = 0.0):
        self.task = task
        self.visual_ruler = visual_ruler
        self._ruler_active = visual_ruler
        self.instruction = TASK_INSTRUCTIONS[task]
        self.model = build_model(asset_dir, seed, mobile=task == MOBILE_TASK)
        self.model.vis.global_.offwidth = CAMERA_WIDTH
        self.model.vis.global_.offheight = CAMERA_HEIGHT
        self.data = mujoco.MjData(self.model)
        self.base = None
        if task == MOBILE_TASK:
            # Move the start behind the arm workspace while keeping qpos0 in the IK frame.
            self.data.joint("chassis_x").qpos[0] = start_x
            self.data.joint("chassis_y").qpos[0] = start_y
            self.data.joint("chassis_yaw").qpos[0] = start_yaw
            self.base = PlanarBase(self.model, self.data)
        self.arms = {side: Arm.from_model(self.model, side) for side in ARMS}
        self.ik = PosePathIK(self.model, self.arms)
        self.episode_id = episode_id
        self.seed = seed
        self.max_steps = max_steps
        self.steps = 0
        self.stack_steps = 0
        self.ended = False
        self.outcome: dict | None = None
        self.renderer: mujoco.Renderer | None = None
        for side, arm in self.arms.items():
            self.data.qpos[arm.qpos] = self.data.ctrl[arm.drives] = HOME[side]
            self.data.qpos[arm.finger_qpos] = self.data.ctrl[arm.finger_drives] = FINGER_TRAVEL
        mujoco.mj_forward(self.model, self.data)
        self.description = robot_description(
            frame="base_link", period_s=CONTROL_PERIOD_S, max_steps=max_steps,
            max_step_m=MAX_STEP_M, max_step_rad=MAX_STEP_RAD, physical_hardware=False, cameras=RGB_CAMERAS,
        )
        self.description.metadata.update(robot=MUJOCO.robot, backend=MUJOCO.backend, observation_source="mujoco")
        if self.base is not None:
            self.description.metadata[BASE_VELOCITY] = LIMITS.model_dump()
        if self.visual_ruler:
            self.description.metadata["visual_ruler"] = {
                "camera": "scene",
                "frame": "base_link",
                "plane": "floor",
                "distances_m": list(RULER_DISTANCES_M),
                "reach_zone_x_m": list(REACH_ZONE_X_M),
                "reach_zone_y_m": list(REACH_ZONE_Y_M),
            }

    def episode_identity(self):
        return self.instruction, {"robot": MUJOCO.robot, "backend": MUJOCO.backend, "task_id": self.task, "seed": self.seed,
                             "native_revision": GALAXEA_REVISION, "simulator_version": mujoco.__version__}

    def read_state(self) -> EnvironmentState:
        arms = {}
        root = self.data.body("base_link")
        from_world = root.xmat.reshape(3, 3).T
        for side, arm in self.arms.items():
            quaternion = np.empty(4)
            rotation = from_world @ self.data.site_xmat[arm.site].reshape(3, 3)
            mujoco.mju_mat2Quat(quaternion, rotation.ravel())
            arms[side] = ArmState(
                control_pose=Pose(position=from_world @ (self.data.site_xpos[arm.site] - root.xpos), quaternion=quaternion),
                joints=self.data.qpos[arm.qpos].tolist(),
                gripper=float(np.clip(np.mean(self.data.qpos[arm.finger_qpos] / FINGER_TRAVEL), 0, 1)),
                gripper_command=float(np.clip(np.mean(self.data.ctrl[arm.finger_drives] / FINGER_TRAVEL), 0, 1)),
                metadata={"gripper_opening_measured": True},
            )
        metadata = {} if self.base is None else {"base_odometry": self.base.odometry().model_dump()}
        return EnvironmentState(arms=arms, state_version=self.steps, native_steps=self.steps, ended=self.ended, metadata=metadata)

    def measure_state(self) -> StateMeasurement:
        state = self.read_state()
        return StateMeasurement(state=state, measured_at=time.time())

    def validate_commands(self, commands: list[ActionCommand], mode: str) -> None:
        validate_pose_commands(commands, mode)

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        if self.ended:
            raise RequestRejected("Episode has ended")
        if self.base is not None and not self.base.odometry().stationary:
            raise RequestRejected("Stop the mobile base before moving an arm")
        self.validate_commands([command], "pose")
        state = self.read_state()
        seed = self.ik.seed_from_joints({side: arm.joints for side, arm in state.arms.items()})
        targets = {}
        for side, target in command.arms.items():
            arm = self.arms[side]
            if isinstance(target, HoldTarget):
                opening = state.arms[side].gripper_command if target.gripper is None else target.gripper
                targets[side] = (state.arms[side].joints, opening)
                continue
            measured = state.arms[side].control_pose
            if not within_pose_step(measured, target.pose, MAX_STEP_M, MAX_STEP_RAD):
                raise RequestRejected(f"{side} requested pose exceeds the control limits")
            q = self.ik.solve(arm, target.pose, seed=seed)
            if q is None:
                return StepReceipt(accepted=False, state=state, execution_outcome="none",
                                   diagnostics={"reason": f"{side} grasp pose is unreachable"})
            targets[side] = (q, target.gripper)
        if self.base is not None:
            self.base.park()
        if self.visual_ruler:
            self._ruler_active = False
        for side, (joints, opening) in targets.items():
            arm = self.arms[side]
            self.data.ctrl[arm.drives] = joints
            self.data.ctrl[arm.finger_drives] = opening * FINGER_TRAVEL
        self._advance()
        return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"executed_steps": 1})

    def step_base_velocity(self, command: BaseVelocityCommand) -> StepReceipt:
        if self.base is None or self.ended:
            raise RequestRejected("This episode is not available for mobile base commands")
        speed = math.hypot(command.vx_mps, command.vy_mps)
        if speed > LIMITS.max_linear_mps + 1e-9 or abs(command.wz_radps) > LIMITS.max_angular_radps:
            raise RequestRejected("Requested chassis velocity exceeds the advertised limits")
        if (speed or command.wz_radps) and self.max_steps - self.steps <= LIMITS.braking_steps:
            raise RequestRejected("Remaining chassis steps are reserved for braking")
        self.base.release()
        if self.visual_ruler:
            self._ruler_active = True
        self._advance(command)
        return StepReceipt(accepted=True, state=self.read_state(), stop_confirmed=self.base.odometry().stationary,
                           diagnostics={"executed_steps": 1})

    def _advance(self, command: BaseVelocityCommand | None = None) -> None:
        for _ in range(SUBSTEPS):
            if self.base is not None and command is not None:
                self.base.drive(command)
            for arm in self.arms.values():
                self.data.qfrc_applied[arm.dofs] = self.data.qfrc_bias[arm.dofs]
            mujoco.mj_step(self.model, self.data)
        if self.base is not None:
            self.data.ctrl[self.base.drives] = 0
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        self.stack_steps = self.stack_steps + 1 if self._is_stack() else 0
        self.ended = self.steps >= self.max_steps

    step_pose_with_hold = step_pose

    def step_joints(self, command: JointCommand) -> StepReceipt:
        raise RequestRejected("Joint targets are unavailable in SDK pose control mode")

    def _is_stack(self) -> bool:
        red, blue = self.data.body("red"), self.data.body("blue")
        relative = red.xpos - blue.xpos
        if (np.linalg.norm(relative[:2]) > 0.018 or abs(relative[2] - 2 * HALF_BLOCK) > 0.006
                or abs(blue.xpos[2] - TABLE_HEIGHT - HALF_BLOCK) > 0.006):
            return False
        block_pair = {self.model.geom("red_block").id, self.model.geom("blue_block").id}
        red_id = self.model.geom("red_block").id
        touches_blue = False
        for contact in self.data.contact:
            pair = set(contact.geom)
            if pair == block_pair:
                touches_blue = True
            elif red_id in pair:
                return False
        return (touches_blue and np.linalg.norm(red.cvel) < 0.06 and np.linalg.norm(blue.cvel) < 0.06
                and red.xmat[8] > 0.95 and blue.xmat[8] > 0.95)

    def step_native(self, command):
        raise RequestRejected("Raw action control is unavailable")

    def preview_joints(self, commands):
        raise RequestRejected("Joint previews are unavailable")

    def capture(self, cameras=None, *, high_resolution=False) -> CapturedObservation:
        names = select_cameras(self.description, cameras)
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=CAMERA_HEIGHT, width=CAMERA_WIDTH)
        frames = {}
        for name in names:
            self.renderer.update_scene(self.data, camera=name)
            rgb = self.renderer.render()
            if self._ruler_active and name == "scene":
                rgb = draw_visual_ruler(rgb, self.model, self.data, camera=name)
            frames[name] = CameraFrame(rgb)
        state = self.read_state()
        return CapturedObservation(self.episode_id, self.steps, time.time(), state.model_dump(mode="json"),
                                   frames, terminated=self.outcome is not None and self.steps < self.max_steps,
                                   truncated=self.steps >= self.max_steps)

    def finish(self, reason: str, status: str | None = None) -> dict:
        if self.outcome is None:
            self.ended = True
            self.outcome = {"task_success": self.stack_steps >= 10, "stack_steps": self.stack_steps,
                            "native_steps": self.steps, "reason": reason,
                            "task_id": self.task, "seed": self.seed}
        return dict(self.outcome)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


class R1LiteWithPoseCheck(R1Lite):
    """Expose the same optional read-only kinematic check as configured hardware."""

    def check_pose_path(self, request: PosePathCheckRequest) -> PosePathFailure | None:
        measured = self.read_state()
        validate_path_start(request.start.state, measured)
        seed = self.ik.seed_from_joints({side: arm.joints for side, arm in measured.arms.items()})
        return self.ik.check_path(request.waypoints, seed)


def main():
    parser = server_parser(__doc__, 18790)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--pose-path-ik", action="store_true", help="Enable the same read-only path IK check as hardware with configured kinematics")
    parser.add_argument("--visual-ruler", action="store_true", help="Overlay a ground-plane metric distance grid and reach zone on the scene camera RGB")
    parser.add_argument("--start-x", type=float, default=-0.55, help="Initial chassis_x offset (m) for mobile_stack_blocks")
    parser.add_argument("--start-y", type=float, default=0.0, help="Initial chassis_y offset (m) for mobile_stack_blocks")
    parser.add_argument("--start-yaw", type=float, default=0.0, help="Initial chassis_yaw (rad) for mobile_stack_blocks")
    args = parser.parse_args()
    if args.task not in TASK_INSTRUCTIONS or args.seed < 0 or args.max_steps < 1 or args.depth:
        parser.error(f"Use task {' or '.join(TASK_INSTRUCTIONS)}, a nonnegative seed, a positive step limit and RGB observations")
    root = source_root(args.native_root, GALAXEA_REVISION)
    assets = root / "galaxea_sim" / "assets" / "r1_lite"
    backend = R1LiteWithPoseCheck if args.pose_path_ik else R1Lite
    serve_episode(
        lambda: backend(assets, args.run_id, args.seed, args.max_steps, task=args.task,
                        visual_ruler=args.visual_ruler, start_x=args.start_x,
                        start_y=args.start_y, start_yaw=args.start_yaw),
        args, MUJOCO.integration,
    )


if __name__ == "__main__":
    main()
