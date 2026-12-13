"""OpenArm 2.0 + movable FW-mini MuJoCo simulation and EvoAB episode server."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import tempfile
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from evoab.embody.capsule_path import LinkCapsule, SerialCapsuleGuard, nonadjacent_pairs
from evoab.embody.kinematics import IKGuards, KinematicArm
from evoab.embody.openarm import MOBILE_MUJOCO
from evoab.embody.openarm.self_collision import (
    _MIRRORED_LINKS,
    _NEIGHBOUR_ENVELOPE_EXCLUSIONS,
    _RIGHT_CAPSULES,
)
from evoab.embody.planar_base import LIMITS, PlanarBase, add_chassis
from evoab.envs.protocol.contracts import (
    BASE_MOTION,
    BASE_VELOCITY,
    ActionCommand,
    ArmCommand,
    ArmControlCapabilities,
    ArmDescription,
    ArmState,
    BaseCommand,
    BaseState,
    BaseVelocityCommand,
    BodyPathCheckRequest,
    BodyPathFailure,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    HoldTarget,
    JointCommand,
    JointTarget,
    Pose,
    PoseCommand,
    PosePathCheckRequest,
    PosePathFailure,
    RequestRejected,
    StateMeasurement,
    StepReceipt,
)
from evoab.envs.protocol.hosting import serve_episode
from evoab.envs.protocol.snapshots import CameraFrame, CapturedObservation
from evoab.tools.gripper.pose import quaternion_multiply

DEFAULT_PORT = 18795

ARMS = ("left", "right")
CAMERAS = ("scene", "left_wrist", "right_wrist")
TASK_TABLETOP = "tabletop_manipulation"
TASK_APPROACH_AND_STACK = "approach_and_stack"
TASK_REACH_LEFT = "reach_left"
TASK_REACH_RIGHT = "reach_right"
TASKS = {TASK_TABLETOP, TASK_APPROACH_AND_STACK, TASK_REACH_LEFT, TASK_REACH_RIGHT}

CONTROL_PERIOD_S = 0.1
SIM_TIMESTEP = 0.002
SUBSTEPS = int(round(CONTROL_PERIOD_S / SIM_TIMESTEP))
MAX_STEP_M = 0.03
MAX_STEP_RAD = 0.20

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CHASSIS_HEIGHT_M = 0.32
TABLE_HEIGHT_M = 0.62
HALF_BLOCK_M = 0.025
FINGER_OPEN_RAD = math.pi / 4.0
MAX_VALID_DEPTH_M = 20.0
BASE_RADIUS_M = 0.28
SELF_FILTER_RADIUS_M = 0.50
_MUJOCO_FROM_OPTICAL = np.diag([1.0, -1.0, -1.0])

# Ergonomic downward tabletop-ready postures (pos ~ [0.35, +-0.28, 0.73] in base_link,
# fingers angled ~58 deg downward, wide so both blocks stay unoccluded in scene view).
HOME_JOINTS: dict[str, np.ndarray] = {
    "left": np.array([-0.34, -0.18, -0.22, 1.42, -1.48, -0.18, 1.18], dtype=float),
    "right": np.array([0.34, 0.18, 0.22, 1.42, 1.48, 0.18, -1.18], dtype=float),
}

DEFAULT_INSTRUCTIONS = {
    TASK_TABLETOP: (
        "Pick up the red block on the table in front of the OpenArm robot and stack it cleanly "
        "on top of the blue block. Verify the stack from the scene camera before calling finish."
    ),
    TASK_APPROACH_AND_STACK: (
        "Drive the FW-mini mobile base up to the table in front of you using depth-guarded navigation "
        "(get_base_clearance and navigate_to / move_base), align squarely in front of the tabletop, "
        "then pick up the red block and stack it cleanly on top of the blue block. "
        "Verify the completed stack from the scene camera before calling finish."
    ),
    TASK_REACH_LEFT: (
        "Measure the starting pose of the left gripper. Raise it by 6 cm along +Z while keeping "
        "its orientation. Verify and report the measured lift."
    ),
    TASK_REACH_RIGHT: (
        "Measure the starting pose of the right gripper. Raise it by 6 cm along +Z while keeping "
        "its orientation. Verify and report the measured lift."
    ),
}

_VISUAL_OBJ_MAP = {
    "body_link0.dae": "body_link0.obj",
    "base_link.dae": "arm_base_link.obj",
    "link1.dae": "arm_link1.obj",
    "link2.dae": "arm_link2.obj",
    "link3.dae": "arm_link3.obj",
    "link4.dae": "arm_link4.obj",
    "link5.dae": "arm_link5.obj",
    "link6.dae": "arm_link6.obj",
    "ee_base_link.dae": "gripper_ee_base_link.obj",
    "finger_inner.dae": "gripper_finger_inner.obj",
    "finger_outer.dae": "gripper_finger_outer.obj",
}

_CONVEX_GRIPPER_DIRS = {
    "ee_base_link.stl": ("ee_base_link", "normal_convex_6parts"),
    "finger_inner.stl": ("finger_inner", "normal_mesh_5parts"),
    "finger_outer.stl": ("finger_outer", "normal_mesh_5parts"),
}


def arm_joints(side: str) -> list[str]:
    return [f"openarm_{side}_joint{i}" for i in range(1, 8)]


def finger_joints(side: str) -> list[str]:
    return [f"openarm_{side}_finger_joint1", f"openarm_{side}_finger_joint2"]


def _finger_sign(side: str) -> float:
    """Left pinch fingers open in +rad [0, pi/4]; right pinch fingers open in -rad [-pi/4, 0]."""
    return 1.0 if side == "left" else -1.0


def _opening_to_finger_rad(side: str, opening: float) -> float:
    return _finger_sign(side) * float(np.clip(opening, 0.0, 1.0)) * FINGER_OPEN_RAD


def _finger_rad_to_opening(side: str, rad: float) -> float:
    return float(np.clip(_finger_sign(side) * rad / FINGER_OPEN_RAD, 0.0, 1.0))


def _within_pose_step(measured: Pose, target: Pose, max_step_m: float, max_step_rad: float) -> bool:
    dot = abs(sum(x * y for x, y in zip(measured.quaternion, target.quaternion)))
    return (
        math.dist(measured.position, target.position) <= max_step_m
        and 2.0 * math.acos(min(1.0, dot)) <= max_step_rad
    )


def _same_pose(first: Pose, second: Pose) -> bool:
    return _within_pose_step(first, second, max_step_m=1e-10, max_step_rad=1e-7)


def _resolve_visual_mesh(
    filename: str,
    openarm_root: Path,
    visual_obj_root: Path | None,
    openarm_desc_root: Path | None,
) -> Path | None:
    basename = Path(filename).name
    if visual_obj_root is not None and basename in _VISUAL_OBJ_MAP:
        obj_path = visual_obj_root / _VISUAL_OBJ_MAP[basename]
        if obj_path.is_file():
            return obj_path
    marker = "openarm_v2.0/"
    if marker in filename:
        rel = filename.split(marker, 1)[1]
        if rel.endswith(".dae"):
            for candidate in (
                openarm_root / rel.replace(".dae", ".stl"),
                openarm_root / rel.replace("/visual/", "/collision/").replace(".dae", ".stl"),
            ):
                if candidate.is_file():
                    return candidate
        direct = openarm_root / rel
        if direct.is_file():
            return direct
    if "pinch_gripper/meshes/" in filename and openarm_desc_root is not None:
        stem = Path(filename).stem
        stl = openarm_desc_root / "assets" / "end_effector" / "pinch_gripper" / "meshes" / "collision" / stem / f"{stem}.stl"
        if stl.is_file():
            return stl
    return None


def _resolve_collision_meshes(
    filename: str,
    openarm_root: Path,
    openarm_desc_root: Path | None,
) -> list[Path]:
    basename = Path(filename).name
    if "pinch_gripper/meshes/" in filename and openarm_desc_root is not None:
        col_root = openarm_desc_root / "assets" / "end_effector" / "pinch_gripper" / "meshes" / "collision"
        if basename in _CONVEX_GRIPPER_DIRS:
            sub_a, sub_b = _CONVEX_GRIPPER_DIRS[basename]
            parts_dir = col_root / sub_a / sub_b
            if parts_dir.is_dir():
                parts = sorted(parts_dir.glob("*.stl"))
                if parts:
                    return parts
        stem = Path(filename).stem
        single = col_root / stem / f"{stem}.stl"
        if single.is_file():
            return [single]
        return []
    marker = "openarm_v2.0/"
    if marker in filename:
        rel = filename.split(marker, 1)[1]
        direct = openarm_root / rel
        if direct.is_file():
            return [direct]
    return []


def _prepare_urdf_for_mujoco(
    openarm_root: Path,
    visual_obj_root: Path | None,
    openarm_desc_root: Path | None,
) -> tuple[str, dict[str, bytes], dict[str, float]]:
    urdf_path = openarm_root / "urdf" / "example" / "v2.urdf"
    if not urdf_path.is_file():
        raise FileNotFoundError(f"OpenArm v2.0 URDF not found at {urdf_path}")

    root = ET.fromstring(urdf_path.read_text(encoding="utf-8"))
    assets: dict[str, bytes] = {}
    effort_limits: dict[str, float] = {}

    for joint in root.findall("joint"):
        limit = joint.find("limit")
        if limit is not None and "effort" in limit.attrib:
            effort_limits[joint.attrib["name"]] = float(limit.attrib["effort"])

    def register_asset(path: Path) -> str:
        key = f"{path.parent.parent.name}_{path.parent.name}_{path.name}"
        if key not in assets:
            assets[key] = path.read_bytes()
        return key

    for link in root.findall("link"):
        link_name = link.attrib.get("name", "")
        has_visual_gripper = False

        for elem in list(link.findall("visual")):
            geom = elem.find("geometry")
            mesh = None if geom is None else geom.find("mesh")
            if mesh is None:
                continue
            resolved = _resolve_visual_mesh(mesh.attrib.get("filename", ""), openarm_root, visual_obj_root, openarm_desc_root)
            if resolved is None:
                link.remove(elem)
                continue
            if "gripper" in resolved.name or "pinch_gripper" in str(resolved):
                has_visual_gripper = True
            mesh.attrib["filename"] = register_asset(resolved)

        for elem in list(link.findall("collision")):
            geom = elem.find("geometry")
            mesh = None if geom is None else geom.find("mesh")
            if mesh is None:
                continue
            resolved_list = _resolve_collision_meshes(mesh.attrib.get("filename", ""), openarm_root, openarm_desc_root)
            if not resolved_list:
                link.remove(elem)
                continue
            if len(resolved_list) == 1:
                mesh.attrib["filename"] = register_asset(resolved_list[0])
            else:
                origin = elem.find("origin")
                scale = mesh.attrib.get("scale")
                link.remove(elem)
                for idx, part in enumerate(resolved_list):
                    c_el = ET.SubElement(link, "collision", name=f"{link_name}_col_{idx}")
                    if origin is not None:
                        ET.SubElement(c_el, "origin", **origin.attrib)
                    g_el = ET.SubElement(c_el, "geometry")
                    m_attrib = {"filename": register_asset(part)}
                    if scale is not None:
                        m_attrib["scale"] = scale
                    ET.SubElement(g_el, "mesh", **m_attrib)

        inertial = link.find("inertial")
        if inertial is not None:
            mass_el = inertial.find("mass")
            if mass_el is not None and float(mass_el.attrib.get("value", "0")) <= 0:
                mass_el.attrib["value"] = "0.05"

        if not has_visual_gripper:
            if link_name.endswith("_ee_base_link"):
                for tag in ("visual", "collision"):
                    el = ET.SubElement(link, tag)
                    ET.SubElement(el, "origin", xyz="0 0 -0.04", rpy="0 0 0")
                    ET.SubElement(ET.SubElement(el, "geometry"), "box", size="0.045 0.055 0.065")
            elif link_name.endswith("_ee_link1") or link_name.endswith("_ee_link2"):
                for tag in ("visual", "collision"):
                    el = ET.SubElement(link, tag)
                    ET.SubElement(el, "origin", xyz="0 0 -0.032", rpy="0 0 0")
                    ET.SubElement(ET.SubElement(el, "geometry"), "box", size="0.018 0.012 0.064")

    for link in list(root.findall("link")):
        if link.attrib.get("name") == "world":
            root.remove(link)
    for joint in list(root.findall("joint")):
        if joint.attrib.get("name") == "openarm_body_link0_mount_joint":
            root.remove(joint)

    mujoco_el = ET.SubElement(root, "mujoco")
    ET.SubElement(mujoco_el, "compiler", balanceinertia="true", discardvisual="false", strippath="false")

    return ET.tostring(root, encoding="unicode"), assets, effort_limits


def _find_fw_mini_stl(assets_root: Path) -> Path | None:
    for path in (
        assets_root / "fw-mini导航中间件" / "02_ros仿真文件" / "description-ros2" / "meshes" / "chassis.STL",
        assets_root / "fw-mini" / "meshes" / "chassis.STL",
    ):
        if path.is_file():
            return path
    return None


def _camera_calibration(
    model: mujoco.MjModel, data: mujoco.MjData, camera_name: str, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return pinhole intrinsics and optical-to-base_link extrinsics for a MuJoCo camera."""
    cam_id = model.camera(camera_name).id
    fovy_rad = math.radians(float(model.cam_fovy[cam_id]))
    fy = 0.5 * height / math.tan(0.5 * fovy_rad)
    fx = fy
    cx = 0.5 * width
    cy = 0.5 * height
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    root = data.body("base_link")
    base_from_world = root.xmat.reshape(3, 3).T
    world_from_cam = data.cam_xmat[cam_id].reshape(3, 3)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = base_from_world @ world_from_cam @ _MUJOCO_FROM_OPTICAL
    T[:3, 3] = base_from_world @ (data.cam_xpos[cam_id] - root.xpos)
    return K, T


def build_model(assets_root: Path, seed: int, *, tabletop: bool = True, mobile: bool = True) -> mujoco.MjModel:
    openarm_root = assets_root / "openarm_v2.0"
    visual_obj_root = assets_root / "openarm_visual_obj"
    if not visual_obj_root.is_dir():
        visual_obj_root = None
    openarm_desc_root = assets_root / "openarm_description"
    if not openarm_desc_root.is_dir():
        openarm_desc_root = None
    urdf_xml, assets, effort_limits = _prepare_urdf_for_mujoco(openarm_root, visual_obj_root, openarm_desc_root)

    base_model = mujoco.MjModel.from_xml_string(urdf_xml, assets=assets)
    with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        mujoco.mj_saveLastXML(tmp_path, base_model)
        mjcf_xml = Path(tmp_path).read_text(encoding="utf-8")
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    scene = ET.fromstring(mjcf_xml)
    option = scene.find("option")
    if option is None:
        option = ET.SubElement(scene, "option")
    option.set("timestep", str(SIM_TIMESTEP))
    option.set("integrator", "implicitfast")
    option.set("cone", "elliptic")

    visual = scene.find("visual")
    if visual is None:
        visual = ET.SubElement(scene, "visual")
    glob = visual.find("global")
    if glob is None:
        glob = ET.SubElement(visual, "global")
    glob.set("offwidth", str(CAMERA_WIDTH))
    glob.set("offheight", str(CAMERA_HEIGHT))
    headlight = visual.find("headlight")
    if headlight is None:
        headlight = ET.SubElement(visual, "headlight")
    headlight.set("ambient", "0.28 0.28 0.30")
    headlight.set("diffuse", "0.45 0.45 0.45")
    headlight.set("specular", "0.15 0.15 0.15")

    asset_el = scene.find("asset")
    if asset_el is None:
        asset_el = ET.SubElement(scene, "asset")

    ET.SubElement(asset_el, "texture", type="skybox", builtin="gradient", rgb1="0.82 0.86 0.92", rgb2="0.45 0.50 0.58", width="512", height="512")
    ET.SubElement(asset_el, "texture", name="floor_tex", type="2d", builtin="checker", rgb1="0.28 0.30 0.34", rgb2="0.33 0.35 0.39", width="256", height="256", mark="edge", markrgb="0.22 0.24 0.28")
    ET.SubElement(asset_el, "material", name="floor_mat", texture="floor_tex", texrepeat="12 12", reflectance="0.06", roughness="0.85")
    ET.SubElement(asset_el, "material", name="table_mat", rgba="0.72 0.62 0.48 1", specular="0.12", shininess="0.2")
    ET.SubElement(asset_el, "material", name="leg_mat", rgba="0.44 0.37 0.28 1", specular="0.08", shininess="0.15")
    ET.SubElement(asset_el, "material", name="robot_dark", rgba="0.18 0.20 0.23 1", specular="0.35", shininess="0.45")
    ET.SubElement(asset_el, "material", name="robot_silver", rgba="0.76 0.78 0.82 1", specular="0.55", shininess="0.65")
    ET.SubElement(asset_el, "material", name="robot_gripper", rgba="0.14 0.16 0.19 1", specular="0.30", shininess="0.40")
    ET.SubElement(asset_el, "material", name="robot_finger", rgba="0.24 0.26 0.30 1", specular="0.20", shininess="0.30")

    fw_stl = _find_fw_mini_stl(assets_root)
    has_fw_mesh = fw_stl is not None
    if fw_stl is not None:
        assets["fw_mini_chassis.stl"] = fw_stl.read_bytes()
        ET.SubElement(asset_el, "mesh", name="fw_mini_chassis_mesh", file="fw_mini_chassis.stl")

    world = scene.find("worldbody")
    assert world is not None

    # Hide all robot collision geoms in group="3" so only high-res visual geoms (group="1") render.
    for geom in world.findall(".//geom"):
        is_visual = geom.get("group") == "1" or (geom.get("contype") == "0" and geom.get("conaffinity") == "0")
        if is_visual:
            geom.set("group", "1")
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
        else:
            geom.set("group", "3")

    # Wrap FW-mini chassis + OpenArm torso into one movable root body `base_link`.
    existing_children = list(world)
    for child in existing_children:
        world.remove(child)

    base_link = ET.SubElement(world, "body", name="base_link", pos="0 0 0")
    ET.SubElement(base_link, "inertial", pos="0 0 0.22", mass="32.0", diaginertia="1.8 1.8 1.5")

    if has_fw_mesh:
        ET.SubElement(
            base_link,
            "geom",
            name="fw_mini_visual",
            type="mesh",
            mesh="fw_mini_chassis_mesh",
            pos="-0.18 0.25 0",
            euler="1.5708 0 0",
            material="robot_dark",
            group="1",
            contype="0",
            conaffinity="0",
        )
    ET.SubElement(
        base_link,
        "geom",
        name="fw_mini_collision",
        type="box",
        size="0.22 0.25 0.155",
        pos="0 0 0.16",
        group="3" if has_fw_mesh else "1",
        rgba="0.18 0.20 0.24 1",
    )

    torso_body = ET.SubElement(base_link, "body", name="openarm_body_link0", pos=f"0 0 {CHASSIS_HEIGHT_M}")
    for child in existing_children:
        torso_body.append(child)

    body_map = {b.attrib.get("name", ""): b for b in world.findall(".//body")}
    for geom in torso_body.findall("geom"):
        if geom.get("group") == "1":
            geom.set("material", "robot_silver")
            geom.attrib.pop("rgba", None)

    actuators = scene.find("actuator")
    if actuators is None:
        actuators = ET.SubElement(scene, "actuator")
    equality = scene.find("equality")
    if equality is None:
        equality = ET.SubElement(scene, "equality")

    if mobile:
        add_chassis(base_link, actuators, equality)

    # Lighting & floor.
    ET.SubElement(world, "light", pos="0.5 0.2 2.4", dir="-0.1 -0.1 -1.0", directional="true", diffuse="0.72 0.72 0.72", ambient="0.16 0.16 0.16", specular="0.2 0.2 0.2")
    ET.SubElement(world, "light", pos="1.3 -1.2 1.8", dir="-0.8 0.8 -0.7", directional="true", diffuse="0.35 0.35 0.38", ambient="0.06 0.06 0.06", castshadow="false")
    ET.SubElement(world, "geom", name="floor", type="plane", size="6 6 0.1", pos="0 0 0", material="floor_mat")

    # Head Stereolabs ZED RGB-D camera mounted atop openarm_body_link0.
    pitch = math.radians(40.0)
    ET.SubElement(
        torso_body,
        "camera",
        name="scene",
        pos="0.06 0.0 0.90",
        xyaxes=f"0 -1 0 {math.sin(pitch):.4f} 0 {math.cos(pitch):.4f}",
        fovy="72",
    )

    if tabletop:
        ET.SubElement(
            world,
            "geom",
            name="table",
            type="box",
            size="0.28 0.48 0.025",
            pos=f"0.46 0 {TABLE_HEIGHT_M - 0.025}",
            material="table_mat",
        )
        # Grounded table legs so depth sensing cleanly sees the table footprint while approaching.
        leg_half_h = (TABLE_HEIGHT_M - 0.05) / 2.0
        for lx in (0.22, 0.70):
            for ly in (-0.42, 0.42):
                ET.SubElement(
                    world,
                    "geom",
                    name=f"table_leg_{int(lx*100)}_{int(ly*100)}",
                    type="box",
                    size="0.025 0.025 " + f"{leg_half_h:.4f}",
                    pos=f"{lx} {ly} {leg_half_h:.4f}",
                    material="leg_mat",
                )
        rng = np.random.default_rng(seed)
        for name, y_pos, color in (("red", 0.16, "0.86 0.12 0.12 1"), ("blue", 0.03, "0.10 0.30 0.90 1")):
            x_pos = 0.36 + float(rng.uniform(-0.012, 0.012))
            block = ET.SubElement(
                world, "body", name=name, pos=f"{x_pos:.4f} {y_pos:.4f} {TABLE_HEIGHT_M + HALF_BLOCK_M:.4f}"
            )
            ET.SubElement(block, "freejoint")
            ET.SubElement(
                block,
                "geom",
                name=f"{name}_block",
                type="box",
                mass="0.04",
                size=f"{HALF_BLOCK_M} {HALF_BLOCK_M} {HALF_BLOCK_M}",
                rgba=color,
                friction="1.6 0.01 0.001",
                condim="4",
            )

    for side in ARMS:
        for link_idx in range(1, 7):
            l_body = body_map.get(f"openarm_{side}_link{link_idx}")
            if l_body is not None:
                mat = "robot_dark" if link_idx % 2 == 1 else "robot_silver"
                for geom in l_body.findall("geom"):
                    if geom.get("group") == "1":
                        geom.set("material", mat)
                        geom.attrib.pop("rgba", None)

        ee_body = body_map[f"openarm_{side}_ee_base_link"]
        for geom in ee_body.findall("geom"):
            if geom.get("group") == "1":
                geom.set("material", "robot_gripper")
                geom.attrib.pop("rgba", None)

        ET.SubElement(ee_body, "site", name=f"{side}_grasp", pos="0 0 -0.155", size="0.004", rgba="0 0 0 0")

        tilt = math.radians(18.0)
        ET.SubElement(
            ee_body,
            "camera",
            name=f"{side}_wrist",
            pos="0.062 0 -0.090",
            xyaxes=f"0 -1 0 {math.cos(tilt):.4f} 0 {-math.sin(tilt):.4f}",
            fovy="74",
        )

        for idx in (1, 2):
            f_body = body_map[f"openarm_{side}_ee_link{idx}"]
            for geom in f_body.findall("geom"):
                if geom.get("group") == "1":
                    geom.set("material", "robot_finger")
                    geom.attrib.pop("rgba", None)
                else:
                    geom.set("friction", "2.0 0.02 0.001")
                    geom.set("condim", "4")

        fingers = finger_joints(side)
        for jname in arm_joints(side) + fingers:
            joint = scene.find(f".//joint[@name='{jname}']")
            if joint is None:
                raise ValueError(f"Compiled OpenArm MJCF is missing joint {jname}")
            is_finger = jname in fingers
            effort = effort_limits.get(jname, 7.0 if is_finger else 27.0)
            joint.set("armature", "0.001" if is_finger else "0.025")
            joint.set("damping", "0.4" if is_finger else "1.2")
            ET.SubElement(
                actuators,
                "position",
                name=jname,
                joint=jname,
                ctrlrange=joint.attrib["range"],
                forcerange=f"{-effort} {effort}",
                kp="80" if is_finger else "350",
                kv="4" if is_finger else "25",
            )

    return mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"), assets=assets)


def _make_capsule_guard(side: str, chain: KinematicArm) -> SerialCapsuleGuard:
    """Build OpenArm 2.0 active-arm capsule self-collision guard directly from MuJoCo zero-pose geometry."""
    prefix = f"openarm_{side}_"
    capsules = []
    for index, (name, start, end, radius) in enumerate(_RIGHT_CAPSULES):
        if side == "left" and name in _MIRRORED_LINKS:
            start = (start[0], -start[1], start[2])
            end = (end[0], -end[1], end[2])
        capsules.append(LinkCapsule(prefix + name, index, start, end, radius))
    excluded = {frozenset(prefix + name for name in pair) for pair in _NEIGHBOUR_ENVELOPE_EXCLUSIONS}
    first_origin = (0.0, 0.0625 if side == "left" else -0.0625, 0.0)
    origins = [first_origin, *(tuple(v.tolist()) for v in chain.offsets[1:-1])]
    axes = [tuple(a.tolist()) for a in chain.axes]
    return SerialCapsuleGuard(origins, axes, capsules, nonadjacent_pairs(capsules, excluded))


@dataclass(frozen=True)
class Arm:
    site: int
    qpos: np.ndarray
    dofs: np.ndarray
    limits: np.ndarray
    drives: np.ndarray
    finger_qpos: np.ndarray
    finger_drives: np.ndarray

    @classmethod
    def from_model(cls, model: mujoco.MjModel, side: str) -> Arm:
        names = arm_joints(side)
        joints = [model.joint(name).id for name in names]
        fingers = [model.joint(name).id for name in finger_joints(side)]
        return cls(
            model.site(f"{side}_grasp").id,
            model.jnt_qposadr[joints],
            model.jnt_dofadr[joints],
            model.jnt_range[joints],
            np.array([model.actuator(name).id for name in names]),
            model.jnt_qposadr[fingers],
            np.array([model.actuator(name).id for name in finger_joints(side)]),
        )

    def chain_at_reference(self, model: mujoco.MjModel, data: mujoco.MjData) -> KinematicArm:
        joints = model.dof_jntid[self.dofs]
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, data.site_xmat[self.site])
        return KinematicArm.from_reference(
            self.qpos,
            self.limits,
            data.xanchor[joints],
            data.xaxis[joints],
            data.site_xpos[self.site],
            quaternion,
        )


def _orientation_error(current_quat: np.ndarray, target_quat: np.ndarray) -> np.ndarray:
    """Rotation vector from current_quat to target_quat in control frame."""
    q_cur = current_quat / np.linalg.norm(current_quat)
    q_tgt = target_quat / np.linalg.norm(target_quat)
    if float(np.dot(q_cur, q_tgt)) < 0.0:
        q_tgt = -q_tgt
    q_inv = np.array([q_cur[0], -q_cur[1], -q_cur[2], -q_cur[3]], dtype=float)
    q_err = quaternion_multiply(q_tgt, q_inv)
    sin_half = float(np.linalg.norm(q_err[1:]))
    if sin_half < 1e-10:
        return np.zeros(3, dtype=float)
    angle = 2.0 * math.atan2(sin_half, float(np.clip(q_err[0], -1.0, 1.0)))
    return (angle / sin_half) * q_err[1:]


class OpenArmPosePathIK:
    """7-DOF damped-least-squares IK with joint limits, step guards, and capsule self-collision."""

    def __init__(
        self,
        arms: dict[str, KinematicArm],
        guards: IKGuards | None = None,
        *,
        capsule_guards: dict[str, SerialCapsuleGuard] | None = None,
    ):
        self.arms = arms
        self.guards = guards or IKGuards()
        self.capsule_guards = capsule_guards or {}

    def solve(
        self,
        side: str,
        target: Pose | None,
        seed_joints: np.ndarray,
        waypoint_index: int = 0,
    ) -> np.ndarray | PosePathFailure:
        arm = self.arms[side]
        q_start = np.clip(np.asarray(seed_joints, dtype=float), arm.limits[:, 0], arm.limits[:, 1])
        if target is None:
            return q_start.copy()

        target_pos = np.asarray(target.position, dtype=float)
        target_quat = np.asarray(target.quaternion, dtype=float)
        q = q_start.copy()
        damping = 1e-3
        converged = False

        for _ in range(80):
            pos, quat, anchors, axes = arm.forward(q)
            err_pos = target_pos - pos
            err_rot = _orientation_error(quat, target_quat)
            if float(np.linalg.norm(err_pos)) < 1e-4 and float(np.linalg.norm(err_rot)) < 1e-3:
                converged = True
                break
            jac = np.empty((6, len(q)), dtype=float)
            for i in range(len(q)):
                jac[:3, i] = np.cross(axes[i], pos - anchors[i])
                jac[3:, i] = axes[i]
            err = np.concatenate((err_pos, err_rot))
            jjt = jac @ jac.T + (damping * damping) * np.eye(6)
            dq = jac.T @ np.linalg.solve(jjt, err)
            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.25:
                dq *= 0.25 / step_norm
            q = np.clip(q + dq, arm.limits[:, 0], arm.limits[:, 1])

        if not converged:
            pos, quat, _, _ = arm.forward(q)
            err_pos = float(np.linalg.norm(target_pos - pos))
            err_rot = float(np.linalg.norm(_orientation_error(quat, target_quat)))
            if err_pos > 0.005 or err_rot > 0.05:
                return PosePathFailure(arm=side, waypoint_index=waypoint_index, reason="ik_no_solution")

        if float(np.max(np.abs(q - q_start))) > self.guards.max_joint_delta_rad:
            return PosePathFailure(arm=side, waypoint_index=waypoint_index, reason="joint_jump_rejected")

        pos, _, anchors, axes = arm.forward(q)
        jac = np.empty((6, len(q)), dtype=float)
        for i in range(len(q)):
            jac[:3, i] = np.cross(axes[i], pos - anchors[i])
            jac[3:, i] = axes[i]
        sv = np.linalg.svd(jac, compute_uv=False)
        if sv[0] <= 1e-9 or (sv[-1] / sv[0]) < self.guards.min_jacobian_ratio:
            return PosePathFailure(arm=side, waypoint_index=waypoint_index, reason="singular_configuration")

        guard = self.capsule_guards.get(side)
        if guard is not None:
            contact = guard.check_segment(q_start.tolist(), q.tolist())
            if contact is not None:
                return PosePathFailure(
                    arm=side,
                    waypoint_index=waypoint_index,
                    reason="self_collision",
                    collision_links=contact.links,
                    collision_clearance_m=contact.clearance_m,
                    segment_fraction=contact.segment_fraction,
                )
        return q

    def check_path(
        self,
        waypoints: list[dict[str, Pose]],
        start_joints: dict[str, list[float]],
        start_poses: dict[str, Pose],
    ) -> PosePathFailure | None:
        current_q = {side: np.asarray(joints, dtype=float) for side, joints in start_joints.items()}
        current_pose = dict(start_poses)
        for index, waypoint in enumerate(waypoints):
            for side, target in waypoint.items():
                pose_arg = None if _same_pose(target, current_pose[side]) else target
                result = self.solve(side, pose_arg, current_q[side], waypoint_index=index)
                if isinstance(result, PosePathFailure):
                    return result
                current_q[side] = result
                current_pose[side] = target
        return None


class OpenArmMuJoCo:
    """Bimanual OpenArm 2.0 + movable FW-mini MuJoCo episode adapter."""

    def __init__(
        self,
        assets_root: Path,
        episode_id: str,
        task: str = TASK_APPROACH_AND_STACK,
        seed: int = 0,
        max_steps: int = 1200,
        *,
        enable_depth: bool = True,
        mobile: bool | None = None,
        start_x: float | None = None,
        start_y: float | None = None,
        start_yaw: float | None = None,
        guards: IKGuards | None = None,
    ):
        if task not in TASKS:
            raise ValueError(f"Unsupported OpenArm MuJoCo task {task!r}; choose from {sorted(TASKS)}")
        self.task = task
        self.tabletop = task in {TASK_TABLETOP, TASK_APPROACH_AND_STACK}
        self.mobile = self.tabletop if mobile is None else bool(mobile)
        self.enable_depth = enable_depth
        self.model = build_model(assets_root, seed, tabletop=self.tabletop, mobile=self.mobile)
        self.data = mujoco.MjData(self.model)
        self.arms = {side: Arm.from_model(self.model, side) for side in ARMS}

        # Build zero-pose kinematics in base_link frame BEFORE offsetting chassis pose.
        mujoco.mj_kinematics(self.model, self.data)
        chains = {side: arm.chain_at_reference(self.model, self.data) for side, arm in self.arms.items()}
        capsule_guards = {side: _make_capsule_guard(side, chains[side]) for side in ARMS}
        self.ik = OpenArmPosePathIK(chains, guards or IKGuards(), capsule_guards=capsule_guards)

        self.base: PlanarBase | None = None
        if self.mobile:
            sx = (-0.75 if task == TASK_APPROACH_AND_STACK else 0.0) if start_x is None else start_x
            sy = (0.10 if task == TASK_APPROACH_AND_STACK else 0.0) if start_y is None else start_y
            syaw = (-0.08 if task == TASK_APPROACH_AND_STACK else 0.0) if start_yaw is None else start_yaw
            self.data.joint("chassis_x").qpos[0] = sx
            self.data.joint("chassis_y").qpos[0] = sy
            self.data.joint("chassis_yaw").qpos[0] = syaw
            self.base = PlanarBase(self.model, self.data)

        self.episode_id = episode_id
        self.seed = seed
        self.max_steps = max_steps
        self.steps = 0
        self.stack_steps = 0
        self.ended = False
        self.outcome: dict | None = None
        self.renderer: mujoco.Renderer | None = None

        for side, arm in self.arms.items():
            self.data.qpos[arm.qpos] = self.data.ctrl[arm.drives] = HOME_JOINTS[side]
            open_rad = _opening_to_finger_rad(side, 1.0)
            self.data.qpos[arm.finger_qpos] = self.data.ctrl[arm.finger_drives] = open_rad
        if self.base is not None:
            self.base.park()
        mujoco.mj_forward(self.model, self.data)

        self.start_poses = {side: self.read_state().arms[side].control_pose for side in ARMS}
        self.description = self._describe()

    def _describe(self) -> EnvironmentDescription:
        radius = max(0.1, MAX_STEP_M / MAX_STEP_RAD)
        robot_prompt = (
            "The OpenArm 2.0 robot is mounted on an omnidirectional FW-mini mobile base (base_link frame). "
            "When the table is out of arm reach, first call get_base_clearance and navigate_to (or move_base) "
            "to approach and align squarely in front of the table edge before grasping. "
            "The grippers start in a natural downward grasp orientation; keep the starting gripper orientation "
            "(or small yaw adjustments) when descending to grasp blocks."
            if self.base is not None
            else (
                "The OpenArm 2.0 robot is on a fixed pedestal base (base_link frame). "
                "The grippers start in a natural downward grasp orientation; keep the starting gripper orientation "
                "(or small yaw adjustments) when descending to grasp blocks."
            )
        )
        metadata: dict = {
            "robot": MOBILE_MUJOCO.robot,
            "backend": MOBILE_MUJOCO.backend,
            "physical_hardware": False,
            "observation_source": "mujoco",
            "normalized_opening_tolerance": 0.05,
            "finish_statuses": ["success", "failure", "give_up"],
            "robot_prompt": robot_prompt,
            "motion_parameters": {
                "max_step_m": min(MAX_STEP_M * 0.85, 0.025),
                "position_tolerance_m": 0.02,
                "orientation_tolerance_rad": 0.10,
            },
        }
        if self.base is not None:
            metadata["chassis"] = "fw-mini"
            metadata[BASE_VELOCITY] = LIMITS.model_dump()
            if self.enable_depth:
                metadata["base_navigation"] = {
                    "camera": "scene",
                    "base_radius_m": BASE_RADIUS_M,
                    "self_filter_radius_m": SELF_FILTER_RADIUS_M,
                    "floor_z_base_m": 0.0,
                    "min_obstacle_height_m": 0.06,
                    "max_obstacle_height_m": 0.90,
                    "default_safety_margin_m": 0.06,
                    "max_range_m": 4.0,
                }
        return EnvironmentDescription(
            arms=[
                ArmDescription(
                    name=side,
                    control_frame="base_link",
                    grasp_site_description=f"Between openarm_{side} pinch gripper fingertips.",
                    rotation_radius_m=radius,
                    joint_names=arm_joints(side),
                    control=ArmControlCapabilities(commands=["pose", "joints"]),
                )
                for side in ARMS
            ],
            cameras=[
                CameraDescription(
                    name=name,
                    role="scene" if name == "scene" else "wrist",
                    has_depth=self.enable_depth and name == "scene",
                    has_calibration=True,
                )
                for name in CAMERAS
            ],
            control_frequency_hz=1.0 / CONTROL_PERIOD_S,
            max_episode_steps=self.max_steps,
            metadata=metadata,
        )

    def episode_identity(self):
        return DEFAULT_INSTRUCTIONS[self.task], {
            "robot": MOBILE_MUJOCO.robot,
            "backend": MOBILE_MUJOCO.backend,
            "task_id": self.task,
            "seed": self.seed,
            "simulator_version": mujoco.__version__,
        }

    def read_state(self) -> EnvironmentState:
        root = self.data.body("base_link")
        from_world = root.xmat.reshape(3, 3).T
        arms = {}
        for side, arm in self.arms.items():
            quat = np.empty(4)
            rot = from_world @ self.data.site_xmat[arm.site].reshape(3, 3)
            mujoco.mju_mat2Quat(quat, rot.ravel())
            pos_base = from_world @ (self.data.site_xpos[arm.site] - root.xpos)
            opening = float(np.mean([_finger_rad_to_opening(side, float(v)) for v in self.data.qpos[arm.finger_qpos]]))
            cmd = float(np.mean([_finger_rad_to_opening(side, float(v)) for v in self.data.ctrl[arm.finger_drives]]))
            arms[side] = ArmState(
                control_pose=Pose(position=pos_base.tolist(), quaternion=quat.tolist()),
                joints=self.data.qpos[arm.qpos].tolist(),
                gripper=opening,
                gripper_command=cmd,
                metadata={"gripper_opening_measured": True},
            )
        base_state: BaseState | None = None
        metadata: dict = {}
        if self.base is not None:
            odom = self.base.odometry()
            base_state = BaseState(x_m=odom.pose[0], y_m=odom.pose[1], yaw_rad=odom.pose[2])
            metadata["base_odometry"] = odom.model_dump()
        return EnvironmentState(
            arms=arms,
            base=base_state,
            state_version=self.steps,
            native_steps=self.steps,
            ended=self.ended,
            metadata=metadata,
        )

    def measure_state(self) -> StateMeasurement:
        return StateMeasurement(state=self.read_state(), measured_at=time.time())

    def check_pose_path(self, request: PosePathCheckRequest) -> PosePathFailure | None:
        measured = self.read_state()
        if request.start.state.arms.keys() != measured.arms.keys() or any(
            len(arm.joints) != 7 for arm in request.start.state.arms.values()
        ):
            raise RequestRejected("The pose path start must include seven measured joints for both OpenArm arms")
        for side, arm in measured.arms.items():
            before = request.start.state.arms[side]
            if not _within_pose_step(before.control_pose, arm.control_pose, 0.002, 0.02) or any(
                abs(x - y) > 0.02 for x, y in zip(before.joints, arm.joints)
            ):
                raise RequestRejected(f"The {side} OpenArm arm moved since the pose path start was measured")
        start_joints = {side: arm.joints for side, arm in measured.arms.items()}
        start_poses = {side: arm.control_pose for side, arm in measured.arms.items()}
        return self.ik.check_path(request.waypoints, start_joints, start_poses)

    def validate_commands(self, commands: list[ActionCommand], mode: str) -> None:
        if mode == "pose":
            for cmd in commands:
                if not isinstance(cmd, PoseCommand) or cmd.solver != "native" or set(cmd.arms) != set(ARMS):
                    raise RequestRejected("OpenArm MuJoCo pose control requires native commands for left and right")
                for target in cmd.arms.values():
                    if not isinstance(target, (ArmCommand, HoldTarget)):
                        raise RequestRejected("OpenArm MuJoCo pose control accepts pose or hold targets")
        elif mode == "joints":
            for cmd in commands:
                if not isinstance(cmd, JointCommand) or set(cmd.arms) != set(ARMS):
                    raise RequestRejected("OpenArm MuJoCo joint control requires targets for left and right")
                for target in cmd.arms.values():
                    if isinstance(target, JointTarget) and len(target.joints) != 7:
                        raise RequestRejected("Each OpenArm arm requires 7 joint angles")
        else:
            raise RequestRejected(f"Unsupported OpenArm MuJoCo control mode: {mode}")

    def _advance(self, base_command: BaseVelocityCommand | None = None) -> None:
        for _ in range(SUBSTEPS):
            if self.base is not None and base_command is not None:
                self.base.drive(base_command)
            for arm in self.arms.values():
                self.data.qfrc_applied[arm.dofs] = self.data.qfrc_bias[arm.dofs]
            mujoco.mj_step(self.model, self.data)
        if self.base is not None:
            self.data.ctrl[self.base.drives] = 0
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        if self.tabletop:
            self.stack_steps = self.stack_steps + 1 if self._is_stack() else 0
        self.ended = self.steps >= self.max_steps

    def check_body_path(self, request: BodyPathCheckRequest) -> BodyPathFailure | None:
        if self.base is None or not isinstance(request.command, BaseCommand):
            return BodyPathFailure(group=request.command.kind, reason="motion_limit", waypoint_index=0)
        if abs(request.command.forward_m) > 2.0 or abs(request.command.turn_rad) > math.pi:
            return BodyPathFailure(group="base", reason="motion_limit", waypoint_index=0)
        return None

    def step_body(self, command: BaseCommand) -> StepReceipt:
        if self.base is None or self.ended or not isinstance(command, BaseCommand):
            raise RequestRejected("This episode is not available for staged base commands")
        if abs(command.forward_m) > 2.0 or abs(command.turn_rad) > math.pi:
            raise RequestRejected("Requested base motion exceeds per-call limits")
        odom = self.base.odometry()
        start_x, start_y, start_yaw = odom.pose
        target_yaw = math.atan2(math.sin(start_yaw + command.turn_rad), math.cos(start_yaw + command.turn_rad))
        goal_x = start_x + command.forward_m * math.cos(target_yaw)
        goal_y = start_y + command.forward_m * math.sin(target_yaw)

        self.base.release()
        executed = 0
        # Phase 1: turn in place.
        while not self.ended and abs(command.turn_rad) > 0.005:
            cur = self.base.odometry()
            err = math.atan2(math.sin(target_yaw - cur.pose[2]), math.cos(target_yaw - cur.pose[2]))
            if abs(err) <= 0.02:
                break
            if self.max_steps - self.steps <= LIMITS.braking_steps or executed >= 120:
                break
            wz = float(np.clip(2.0 * err, -LIMITS.max_angular_radps, LIMITS.max_angular_radps))
            self._advance(BaseVelocityCommand(vx_mps=0.0, vy_mps=0.0, wz_radps=wz))
            executed += 1

        # Phase 2: drive along post-turn heading.
        hx, hy = math.cos(target_yaw), math.sin(target_yaw)
        while not self.ended and abs(command.forward_m) > 0.003:
            cur = self.base.odometry()
            along = (goal_x - cur.pose[0]) * hx + (goal_y - cur.pose[1]) * hy
            if abs(along) <= 0.015:
                break
            if self.max_steps - self.steps <= LIMITS.braking_steps or executed >= 200:
                break
            vx = float(np.clip(1.8 * along, -LIMITS.max_linear_mps, LIMITS.max_linear_mps))
            yaw_err = math.atan2(math.sin(target_yaw - cur.pose[2]), math.cos(target_yaw - cur.pose[2]))
            wz = float(np.clip(1.2 * yaw_err, -0.3, 0.3))
            self._advance(BaseVelocityCommand(vx_mps=vx, vy_mps=0.0, wz_radps=wz))
            executed += 1

        for _ in range(LIMITS.braking_steps):
            if self.ended or self.base.odometry().stationary:
                break
            self._advance(BaseVelocityCommand(vx_mps=0.0, vy_mps=0.0, wz_radps=0.0))
            executed += 1
        self.base.park()
        mujoco.mj_forward(self.model, self.data)

        final_odom = self.base.odometry()
        rem_dist = math.hypot(goal_x - final_odom.pose[0], goal_y - final_odom.pose[1])
        rem_yaw = abs(math.atan2(math.sin(target_yaw - final_odom.pose[2]), math.cos(target_yaw - final_odom.pose[2])))
        reached = rem_dist <= 0.03 and rem_yaw <= 0.05 and final_odom.stationary
        return StepReceipt(
            accepted=reached,
            state=self.read_state(),
            stop_confirmed=final_odom.stationary,
            execution_outcome=None if reached else "partial",
            diagnostics={
                "reason": "targets_reached" if reached else "step_budget_exhausted",
                "executed_steps": executed,
                "remaining_distance_m": round(rem_dist, 4),
                "remaining_yaw_rad": round(rem_yaw, 4),
                "base_odometry": final_odom.to_dict(),
            },
        )

    def step_base_velocity(self, command: BaseVelocityCommand) -> StepReceipt:
        if self.base is None or self.ended:
            raise RequestRejected("This episode is not available for mobile base commands")
        speed = math.hypot(command.vx_mps, command.vy_mps)
        if speed > LIMITS.max_linear_mps + 1e-9 or abs(command.wz_radps) > LIMITS.max_angular_radps + 1e-9:
            raise RequestRejected("Requested chassis velocity exceeds the advertised limits")
        if (speed or command.wz_radps) and self.max_steps - self.steps <= LIMITS.braking_steps:
            raise RequestRejected("Remaining chassis steps are reserved for braking")
        self.base.release()
        self._advance(command)
        return StepReceipt(
            accepted=True,
            state=self.read_state(),
            stop_confirmed=self.base.odometry().stationary,
            diagnostics={"executed_steps": 1},
        )

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        if self.ended:
            raise RequestRejected("Episode has ended")
        if self.base is not None and not self.base.odometry().stationary:
            raise RequestRejected("Stop the mobile base before moving an arm")
        self.validate_commands([command], "pose")
        state = self.read_state()
        targets: dict[str, tuple[np.ndarray, float]] = {}
        for side, target in command.arms.items():
            if isinstance(target, HoldTarget):
                opening = state.arms[side].gripper_command if target.gripper is None else target.gripper
                pose = None
            else:
                measured = state.arms[side].control_pose
                if not _within_pose_step(measured, target.pose, MAX_STEP_M, MAX_STEP_RAD):
                    raise RequestRejected(f"{side} requested pose exceeds the control limits")
                pose = None if _same_pose(target.pose, measured) else target.pose
                opening = target.gripper
            q = self.ik.solve(side, pose, np.asarray(state.arms[side].joints, dtype=float))
            if isinstance(q, PosePathFailure):
                evidence = q.model_dump(exclude={"arm", "waypoint_index", "reason"}, exclude_none=True)
                return StepReceipt(
                    accepted=False,
                    state=state,
                    execution_outcome="none",
                    diagnostics={"arm": q.arm, "reason": q.reason, "arms": {q.arm: {"ik_status": q.reason, **evidence}}},
                )
            targets[side] = (q, opening)

        if self.base is not None:
            self.base.park()
        for side, (joints, opening) in targets.items():
            arm = self.arms[side]
            self.data.ctrl[arm.drives] = joints
            self.data.ctrl[arm.finger_drives] = _opening_to_finger_rad(side, opening)
        self._advance()
        return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"executed_steps": 1})

    step_pose_with_hold = step_pose

    def step_joints(self, command: JointCommand) -> StepReceipt:
        if self.ended:
            raise RequestRejected("Episode has ended")
        if self.base is not None and not self.base.odometry().stationary:
            raise RequestRejected("Stop the mobile base before moving an arm")
        self.validate_commands([command], "joints")
        state = self.read_state()
        if self.base is not None:
            self.base.park()
        for side, target in command.arms.items():
            arm = self.arms[side]
            if isinstance(target, HoldTarget):
                opening = state.arms[side].gripper_command if target.gripper is None else target.gripper
                self.data.ctrl[arm.finger_drives] = _opening_to_finger_rad(side, opening)
            else:
                q = np.clip(np.asarray(target.joints, dtype=float), arm.limits[:, 0], arm.limits[:, 1])
                self.data.ctrl[arm.drives] = q
                self.data.ctrl[arm.finger_drives] = _opening_to_finger_rad(side, target.gripper)
        self._advance()
        return StepReceipt(accepted=True, state=self.read_state(), diagnostics={"executed_steps": 1})

    def step_native(self, command):
        raise RequestRejected("Raw actions are unavailable in OpenArm MuJoCo")

    def preview_joints(self, commands):
        raise RequestRejected("Joint previews are unavailable in OpenArm MuJoCo")

    def _is_stack(self) -> bool:
        red = self.data.body("red").xpos
        blue = self.data.body("blue").xpos
        return (
            float(np.linalg.norm(red[:2] - blue[:2])) < 0.04
            and abs(float(red[2] - blue[2]) - 2.0 * HALF_BLOCK_M) < 0.015
        )

    def _is_reach_success(self) -> bool:
        side = "left" if self.task == TASK_REACH_LEFT else "right"
        cur = self.read_state().arms[side].control_pose
        start = self.start_poses[side]
        goal = Pose(position=[start.position[0], start.position[1], start.position[2] + 0.06], quaternion=start.quaternion)
        return _within_pose_step(cur, goal, max_step_m=0.01, max_step_rad=0.08)

    def capture(self, cameras: list[str] | None = None, *, high_resolution: bool = False) -> CapturedObservation:
        available = [c.name for c in self.description.cameras]
        names = available if cameras is None else cameras
        if not names or len(set(names)) != len(names) or not set(names) <= set(available):
            raise RequestRejected(f"Select distinct cameras from {', '.join(available)}")

        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=CAMERA_HEIGHT, width=CAMERA_WIDTH)

        frames: dict[str, CameraFrame] = {}
        for name in names:
            self.renderer.disable_depth_rendering()
            self.renderer.update_scene(self.data, camera=name)
            rgb = self.renderer.render()

            depth_m = None
            if self.enable_depth and name == "scene":
                self.renderer.enable_depth_rendering()
                self.renderer.update_scene(self.data, camera=name)
                raw_depth = self.renderer.render().astype(np.float32, copy=False)
                self.renderer.disable_depth_rendering()
                depth_m = np.where(
                    np.isfinite(raw_depth) & (raw_depth > 0.05) & (raw_depth < MAX_VALID_DEPTH_M),
                    raw_depth,
                    np.nan,
                ).astype(np.float32)

            K, T_base_from_opt = _camera_calibration(self.model, self.data, name, CAMERA_WIDTH, CAMERA_HEIGHT)
            frames[name] = CameraFrame(
                rgb=rgb,
                depth_m=depth_m,
                intrinsic_K=K,
                T_world_from_optical=T_base_from_opt,
                calibration={"frame": "base_link"},
            )

        state = self.read_state()
        return CapturedObservation(
            self.episode_id,
            self.steps,
            time.time(),
            state.model_dump(mode="json"),
            frames,
            terminated=self.outcome is not None and self.steps < self.max_steps,
            truncated=self.steps >= self.max_steps,
        )

    def finish(self, reason: str, status: str | None = None) -> dict:
        if self.outcome is None:
            self.ended = True
            success = self.stack_steps >= 10 if self.tabletop else self._is_reach_success()
            self.outcome = {
                "task_success": success,
                "stack_steps": self.stack_steps,
                "native_steps": self.steps,
                "reason": reason,
                "task_id": self.task,
                "seed": self.seed,
            }
        return dict(self.outcome)

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def _default_assets_root() -> Path:
    if env_root := os.environ.get("OPENARM_ASSETS_ROOT"):
        return Path(env_root)
    projects = Path.home() / "projects"
    if (projects / "openarm_v2.0").is_dir():
        return projects
    return Path.home() / "EvoAB"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets-root",
        type=Path,
        default=_default_assets_root(),
        help="Directory containing openarm_v2.0 and fw-mini assets",
    )
    parser.add_argument("--task", default=TASK_APPROACH_AND_STACK, choices=sorted(TASKS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--no-depth", action="store_true", help="Disable metric depth rendering on the scene ZED camera")
    parser.add_argument("--fixed-base", action="store_true", help="Disable FW-mini mobile base (fixed pedestal mode)")
    parser.add_argument("--start-x", type=float, default=None, help="Initial chassis_x offset (m); defaults to -0.75 for approach_and_stack")
    parser.add_argument("--start-y", type=float, default=None, help="Initial chassis_y offset (m); defaults to 0.10 for approach_and_stack")
    parser.add_argument("--start-yaw", type=float, default=None, help="Initial chassis_yaw (rad); defaults to -0.08 for approach_and_stack")
    parser.add_argument("--run-id", default="openarm-mujoco-demo")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    mobile = (not args.fixed_base) and args.task in {TASK_TABLETOP, TASK_APPROACH_AND_STACK}
    caps = ("pose", "joints", "published_observations", BASE_MOTION) if mobile else ("pose", "joints", "published_observations")

    serve_episode(
        lambda: OpenArmMuJoCo(
            args.assets_root,
            args.run_id,
            task=args.task,
            seed=args.seed,
            max_steps=args.max_steps,
            enable_depth=not args.no_depth,
            mobile=mobile,
            start_x=args.start_x,
            start_y=args.start_y,
            start_yaw=args.start_yaw,
        ),
        args,
        MOBILE_MUJOCO.integration,
        capabilities=caps,
    )


if __name__ == "__main__":
    main()
