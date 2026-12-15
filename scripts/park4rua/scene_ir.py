"""Engine-agnostic Scene IR, 2D occupancy/geodesic maps, and MuJoCo room builder.

Every room is described purely as primitive geometric specs (JSON-serializable) so the
exact same layouts can compile into MuJoCo MJCF (Phase 0/1) and later Isaac USD (Phase 2).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import heapq
import json
import math
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from evoab.embody.openarm.mobile_mujoco_sim import (
    ARMS,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    CHASSIS_HEIGHT_M,
    SIM_TIMESTEP,
    TABLE_HEIGHT_M,
    _find_fw_mini_stl,
    _prepare_urdf_for_mujoco,
    arm_joints,
    finger_joints,
)
from evoab.embody.planar_base import add_chassis

# MuJoCo geom group layout used throughout Park4RUA:
# - group 0: floor plane
# - group 1: robot visual meshes (contype=0, conaffinity=0)
# - group 2: all static room obstacles (walls, partitions, table top, legs, chairs; full physics collision)
# - group 3: all robot collision geoms (fw_mini_collision, torso, arms, grippers; full physics collision)
# - group 4: graspable target marker (visual reference during base navigation; no false obstacle hits)
OBSTACLE_GEOM_GROUP = 2


@dataclass(frozen=True)
class BoxObstacle:
    """Axis-aligned or yaw-rotated solid box obstacle in world frame (metres)."""

    name: str
    pos: tuple[float, float, float]
    half_size: tuple[float, float, float]
    yaw_rad: float = 0.0
    category: str = "obstacle"
    rgba: tuple[float, float, float, float] = (0.55, 0.57, 0.62, 1.0)


@dataclass(frozen=True)
class TargetSpec:
    """Target manipulation object on the tabletop in world frame (metres)."""

    name: str
    pos: tuple[float, float, float]
    half_size: tuple[float, float, float] = (0.04, 0.04, 0.06)
    bimanual_half_width_m: float = 0.09
    rgba: tuple[float, float, float, float] = (0.86, 0.16, 0.14, 1.0)


@dataclass(frozen=True)
class RoomSceneIR:
    """Simulator-agnostic room layout specification."""

    name: str
    seed: int
    bounds_xy: tuple[float, float, float, float]  # (x_min, x_max, y_min, y_max)
    obstacles: tuple[BoxObstacle, ...]
    target: TargetSpec
    natural_starts: tuple[tuple[float, float, float], ...]  # (x, y, yaw_rad)
    corridor_width_m: float
    metadata: dict[str, float | str] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, raw: str) -> RoomSceneIR:
        data = json.loads(raw)
        return cls(
            name=str(data["name"]),
            seed=int(data["seed"]),
            bounds_xy=tuple(float(v) for v in data["bounds_xy"]),
            obstacles=tuple(
                BoxObstacle(
                    name=str(o["name"]),
                    pos=tuple(float(v) for v in o["pos"]),
                    half_size=tuple(float(v) for v in o["half_size"]),
                    yaw_rad=float(o.get("yaw_rad", 0.0)),
                    category=str(o.get("category", "obstacle")),
                    rgba=tuple(float(v) for v in o.get("rgba", (0.55, 0.57, 0.62, 1.0))),
                )
                for o in data["obstacles"]
            ),
            target=TargetSpec(
                name=str(data["target"]["name"]),
                pos=tuple(float(v) for v in data["target"]["pos"]),
                half_size=tuple(float(v) for v in data["target"]["half_size"]),
                bimanual_half_width_m=float(data["target"].get("bimanual_half_width_m", 0.09)),
                rgba=tuple(float(v) for v in data["target"].get("rgba", (0.86, 0.16, 0.14, 1.0))),
            ),
            natural_starts=tuple(tuple(float(v) for v in s) for s in data["natural_starts"]),
            corridor_width_m=float(data["corridor_width_m"]),
            metadata=dict(data.get("metadata", {})),
        )


def _perimeter_walls(
    bounds_xy: tuple[float, float, float, float],
    *,
    thickness_m: float = 0.08,
    height_m: float = 1.40,
) -> list[BoxObstacle]:
    x0, x1, y0, y1 = bounds_xy
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    hx, hy = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
    ht = 0.5 * thickness_m
    hh = 0.5 * height_m
    wall_rgba = (0.76, 0.78, 0.82, 1.0)
    return [
        BoxObstacle("wall_south", (cx, y0 - ht, hh), (hx + thickness_m, ht, hh), category="wall", rgba=wall_rgba),
        BoxObstacle("wall_north", (cx, y1 + ht, hh), (hx + thickness_m, ht, hh), category="wall", rgba=wall_rgba),
        BoxObstacle("wall_west", (x0 - ht, cy, hh), (ht, hy, hh), category="wall", rgba=wall_rgba),
        BoxObstacle("wall_east", (x1 + ht, cy, hh), (ht, hy, hh), category="wall", rgba=wall_rgba),
    ]


def _standard_table(
    center_xy: tuple[float, float] = (0.46, 0.0),
    *,
    top_half_xy: tuple[float, float] = (0.28, 0.48),
    table_height_m: float = TABLE_HEIGHT_M,
    top_thickness_m: float = 0.05,
    leg_half_m: float = 0.025,
) -> list[BoxObstacle]:
    tx, ty = center_xy
    hx, hy = top_half_xy
    ht = 0.5 * top_thickness_m
    leg_hh = 0.5 * (table_height_m - top_thickness_m)
    obstacles = [
        BoxObstacle(
            name="table_top",
            pos=(tx, ty, table_height_m - ht),
            half_size=(hx, hy, ht),
            category="table_top",
            rgba=(0.72, 0.62, 0.48, 1.0),
        )
    ]
    dx = hx - 0.04
    dy = hy - 0.06
    for i, sx in enumerate((-1.0, 1.0)):
        for j, sy in enumerate((-1.0, 1.0)):
            obstacles.append(
                BoxObstacle(
                    name=f"table_leg_{i}_{j}",
                    pos=(tx + sx * dx, ty + sy * dy, leg_hh),
                    half_size=(leg_half_m, leg_half_m, leg_hh),
                    category="table_leg",
                    rgba=(0.44, 0.37, 0.28, 1.0),
                )
            )
    return obstacles


def _chair_obstacle(
    prefix: str,
    center_xy: tuple[float, float],
    *,
    yaw_rad: float = 0.0,
    seat_half_m: float = 0.19,
    seat_height_m: float = 0.44,
    leg_half_m: float = 0.022,
) -> list[BoxObstacle]:
    """Four-legged chair with thin legs + seat + backrest (tests low vs high ray layers)."""
    cx, cy = center_xy
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)

    def _rot(lx: float, ly: float) -> tuple[float, float]:
        return cx + c * lx - s * ly, cy + s * lx + c * ly

    leg_hh = 0.5 * (seat_height_m - 0.03)
    leg_off = seat_half_m - leg_half_m - 0.01
    seat_rgba = (0.36, 0.46, 0.58, 1.0)
    leg_rgba = (0.28, 0.30, 0.34, 1.0)
    obs = [
        BoxObstacle(
            name=f"{prefix}_seat",
            pos=(cx, cy, seat_height_m - 0.015),
            half_size=(seat_half_m, seat_half_m, 0.015),
            yaw_rad=yaw_rad,
            category="chair_seat",
            rgba=seat_rgba,
        )
    ]
    for i, sx in enumerate((-1.0, 1.0)):
        for j, sy in enumerate((-1.0, 1.0)):
            lx, ly = _rot(sx * leg_off, sy * leg_off)
            obs.append(
                BoxObstacle(
                    name=f"{prefix}_leg_{i}_{j}",
                    pos=(lx, ly, leg_hh),
                    half_size=(leg_half_m, leg_half_m, leg_hh),
                    yaw_rad=yaw_rad,
                    category="chair_leg",
                    rgba=leg_rgba,
                )
            )
    bx, by = _rot(-seat_half_m + 0.02, 0.0)
    obs.append(
        BoxObstacle(
            name=f"{prefix}_back",
            pos=(bx, by, seat_height_m + 0.22),
            half_size=(0.02, seat_half_m, 0.22),
            yaw_rad=yaw_rad,
            category="chair_back",
            rgba=seat_rgba,
        )
    )
    return obs


def build_l_blind_corner_scene(
    *,
    corridor_width_m: float = 1.10,
    seed: int = 0,
) -> RoomSceneIR:
    """Room 1: L-shaped blind 90-degree corner corridor opening onto the manipulation table.

    Robot starts behind the internal partition in the lower-left wing, turns around the
    blind corner into the table bay, and docks for manipulation.
    """
    bounds = (-2.40, 1.10, -2.30, 1.15)
    obstacles = _perimeter_walls(bounds)
    obstacles.extend(_standard_table(center_xy=(0.46, 0.0)))

    # Vertical partition separating start wing (y < -0.75) from direct sight of the table.
    # Leaves a corridor of width `corridor_width_m` between x_west=-2.40 and partition_left_x.
    part_x_min = bounds[0] + corridor_width_m
    part_x_max = bounds[1]
    part_cx = 0.5 * (part_x_min + part_x_max)
    part_hx = 0.5 * (part_x_max - part_x_min)
    part_y = -0.82
    part_hy = 0.05
    part_hh = 0.65
    obstacles.append(
        BoxObstacle(
            name="l_partition_wall",
            pos=(part_cx, part_y, part_hh),
            half_size=(part_hx, part_hy, part_hh),
            category="partition",
            rgba=(0.66, 0.68, 0.72, 1.0),
        )
    )
    # Side cabinet near the upper corridor wall to tighten the post-corner turn bay.
    obstacles.append(
        BoxObstacle(
            name="corner_cabinet",
            pos=(-1.05, 0.90, 0.45),
            half_size=(0.35, 0.22, 0.45),
            category="obstacle",
            rgba=(0.56, 0.48, 0.40, 1.0),
        )
    )

    target = TargetSpec(
        name="target_cup_box",
        pos=(0.36, 0.0, TABLE_HEIGHT_M + 0.06),
        half_size=(0.045, 0.09, 0.06),
        bimanual_half_width_m=0.09,
    )
    natural_starts = (
        (-1.85, -1.55, math.radians(90.0)),
        (-1.40, -1.65, math.radians(150.0)),
        (-0.85, -1.55, math.radians(180.0)),
        (-1.85, -0.35, math.radians(15.0)),
    )
    return RoomSceneIR(
        name="l_blind_corner",
        seed=seed,
        bounds_xy=bounds,
        obstacles=tuple(obstacles),
        target=target,
        natural_starts=natural_starts,
        corridor_width_m=corridor_width_m,
        metadata={"topology": "l_blind_corner"},
    )


def build_open_tabletop_scene(*, seed: int = 0) -> RoomSceneIR:
    """Scene A (Sanity Baseline): Unobstructed room with standard manipulation table."""
    bounds = (-2.10, 1.10, -1.50, 1.50)
    obstacles = _perimeter_walls(bounds)
    obstacles.extend(_standard_table(center_xy=(0.46, 0.0)))
    target = TargetSpec(
        name="target_cup_box",
        pos=(0.36, 0.0, TABLE_HEIGHT_M + 0.06),
        half_size=(0.045, 0.09, 0.06),
        bimanual_half_width_m=0.09,
    )
    natural_starts = (
        (-1.55, 0.00, math.radians(0.0)),
        (-1.45, 0.80, math.radians(-25.0)),
        (-1.45, -0.80, math.radians(25.0)),
        (-1.10, 0.55, math.radians(-30.0)),
    )
    return RoomSceneIR(
        name="open_tabletop",
        seed=seed,
        bounds_xy=bounds,
        obstacles=tuple(obstacles),
        target=target,
        natural_starts=natural_starts,
        corridor_width_m=3.0,
        metadata={"topology": "open_tabletop"},
    )


def build_cluttered_table_scene(
    *,
    corridor_width_m: float = 1.05,
    seed: int = 0,
) -> RoomSceneIR:
    """Scene B (Kill Test H1): Cluttered room with wide north detour + tight 3D-passable squeeze shortcut.

    - Wide north bypass above chair_north stays open on inflated 2D grids up to r_inf=0.32 m,
      giving B5 a clean finite geodesic detour (~3.0 m).
    - Diagonal squeeze gap between stool_mid and chair_north is open at r_inf<=0.25 m, sealed on
      circular inflation grids r_inf>=0.28 m, yet physically passable in 3D MuJoCo with full
      OpenArm + FW-mini collision geometry (~1.9 m shortcut).
    """
    bounds = (-2.20, 1.10, -1.60, 2.05)
    obstacles = _perimeter_walls(bounds)
    obstacles.extend(_standard_table(center_xy=(0.46, 0.0)))

    # Calibrated obstacle coordinates: chair_north leaves >0.66 m to table edge and >0.95 m to north wall
    # so north detour stays connected even at r_inf=0.32 m, while stool_mid <-> chair_north forms a
    # ~0.58 m diagonal gap sealed at r_inf>=0.28 m yet 3D-passable under FW-mini alignment.
    obstacles.extend(_chair_obstacle("chair_north", (-0.70, 0.81), yaw_rad=math.radians(-20.0)))
    obstacles.extend(_chair_obstacle("chair_south", (-0.62, -0.75), yaw_rad=math.radians(25.0)))
    obstacles.extend(_chair_obstacle("stool_mid", (-1.45, 0.09), yaw_rad=math.radians(10.0), seat_half_m=0.17))

    target = TargetSpec(
        name="target_cup_box",
        pos=(0.36, 0.0, TABLE_HEIGHT_M + 0.06),
        half_size=(0.045, 0.09, 0.06),
        bimanual_half_width_m=0.09,
    )
    natural_starts = (
        (-1.72, 0.96, math.radians(-30.0)),   # NW: direct choice between squeeze shortcut vs north detour
        (-1.52, 1.20, math.radians(-35.0)),   # NW-high: near shortcut entrance vs wide north bypass
        (-1.72, -0.75, math.radians(25.0)),   # SW: south approach weaving around stool_mid / chair_south
        (-1.30, -0.88, math.radians(35.0)),   # SW-mid: close weaving into table chute
    )
    return RoomSceneIR(
        name="cluttered_table_approach",
        seed=seed,
        bounds_xy=bounds,
        obstacles=tuple(obstacles),
        target=target,
        natural_starts=natural_starts,
        corridor_width_m=corridor_width_m,
        metadata={
            "topology": "cluttered_table_approach",
            "gap_center_x": -1.075,
            "gap_center_y": 0.45,
        },
    )


@dataclass(frozen=True)
class OccupancyGrid2D:
    """2D occupancy grid derived directly from RoomSceneIR."""

    x_min: float
    y_min: float
    resolution_m: float
    occupied: np.ndarray  # shape (nx, ny), bool; True = obstacle/inflated-wall

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.occupied.shape[0]), int(self.occupied.shape[1])

    def xy_to_ij(self, x: float, y: float) -> tuple[int, int] | None:
        ix = int(math.floor((x - self.x_min) / self.resolution_m))
        iy = int(math.floor((y - self.y_min) / self.resolution_m))
        if 0 <= ix < self.occupied.shape[0] and 0 <= iy < self.occupied.shape[1]:
            return ix, iy
        return None

    def ij_to_xy(self, ix: int, iy: int) -> tuple[float, float]:
        return (
            self.x_min + (ix + 0.5) * self.resolution_m,
            self.y_min + (iy + 0.5) * self.resolution_m,
        )


def build_occupancy_grid(
    scene: RoomSceneIR,
    *,
    resolution_m: float = 0.05,
    inflate_radius_m: float = 0.28,
    z_min_m: float = 0.04,
    z_max_m: float = 1.35,
) -> OccupancyGrid2D:
    """Rasterize RoomSceneIR obstacles onto a 2D inflated occupancy grid."""
    x0, x1, y0, y1 = scene.bounds_xy
    nx = int(math.ceil((x1 - x0) / resolution_m))
    ny = int(math.ceil((y1 - y0) / resolution_m))
    xs = x0 + (np.arange(nx) + 0.5) * resolution_m
    ys = y0 + (np.arange(ny) + 0.5) * resolution_m
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    occ = np.zeros((nx, ny), dtype=bool)

    for obs in scene.obstacles:
        oz_min = obs.pos[2] - obs.half_size[2]
        oz_max = obs.pos[2] + obs.half_size[2]
        if oz_max < z_min_m or oz_min > z_max_m:
            continue
        dx = gx - obs.pos[0]
        dy = gy - obs.pos[1]
        c, s = math.cos(-obs.yaw_rad), math.sin(-obs.yaw_rad)
        lx = c * dx - s * dy
        ly = s * dx + c * dy
        # Exact Minkowski sum of oriented rectangle + disk of radius inflate_radius_m.
        ex = np.maximum(np.abs(lx) - obs.half_size[0], 0.0)
        ey = np.maximum(np.abs(ly) - obs.half_size[1], 0.0)
        occ |= (ex * ex + ey * ey) <= (inflate_radius_m * inflate_radius_m)

    # Also enforce inner perimeter safety margin.
    occ |= (gx < x0 + inflate_radius_m) | (gx > x1 - inflate_radius_m)
    occ |= (gy < y0 + inflate_radius_m) | (gy > y1 - inflate_radius_m)
    return OccupancyGrid2D(x_min=x0, y_min=y0, resolution_m=resolution_m, occupied=occ)


def compute_geodesic_distance_map(
    grid: OccupancyGrid2D,
    goal_xy_list: list[tuple[float, float]],
) -> np.ndarray:
    """Compute exact 8-connected 2D geodesic distance (metres) to the nearest goal cell."""
    nx, ny = grid.shape
    dist = np.full((nx, ny), np.inf, dtype=np.float32)
    pq: list[tuple[float, int, int]] = []

    for gx, gy in goal_xy_list:
        idx = grid.xy_to_ij(gx, gy)
        if idx is None:
            continue
        ix, iy = idx
        # Always allow goal cells even if close to table edge (exact MuJoCo check already validated them).
        if dist[ix, iy] > 0.0:
            dist[ix, iy] = 0.0
            heapq.heappush(pq, (0.0, ix, iy))

    res = grid.resolution_m
    diag = res * math.sqrt(2.0)
    neighbors = (
        (-1, 0, res), (1, 0, res), (0, -1, res), (0, 1, res),
        (-1, -1, diag), (-1, 1, diag), (1, -1, diag), (1, 1, diag),
    )
    occ = grid.occupied
    while pq:
        d, ix, iy = heapq.heappop(pq)
        if d > dist[ix, iy] + 1e-6:
            continue
        for dx, dy, step_cost in neighbors:
            nx_i, ny_i = ix + dx, iy + dy
            if 0 <= nx_i < nx and 0 <= ny_i < ny and not occ[nx_i, ny_i]:
                nd = d + step_cost
                if nd < dist[nx_i, ny_i]:
                    dist[nx_i, ny_i] = nd
                    heapq.heappush(pq, (nd, nx_i, ny_i))
    return dist


# Process-wide cache of compiled OpenArm 2.0 + FW-mini base MJCF XML and binary mesh assets.
_ROBOT_TEMPLATE_CACHE: dict[tuple[str, float], tuple[str, dict[str, bytes]]] = {}


def _get_openarm_base_template(assets_root: Path, *, sim_timestep: float) -> tuple[str, dict[str, bytes]]:
    key = (str(assets_root.resolve()), float(sim_timestep))
    cached = _ROBOT_TEMPLATE_CACHE.get(key)
    if cached is not None:
        return cached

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
    option.set("timestep", str(sim_timestep))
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

    asset_el = scene.find("asset")
    if asset_el is None:
        asset_el = ET.SubElement(scene, "asset")
    ET.SubElement(asset_el, "texture", name="floor_tex", type="2d", builtin="checker", rgb1="0.28 0.30 0.34", rgb2="0.33 0.35 0.39", width="256", height="256")
    ET.SubElement(asset_el, "material", name="floor_mat", texture="floor_tex", texrepeat="12 12", reflectance="0.06", roughness="0.85")
    ET.SubElement(asset_el, "material", name="robot_dark", rgba="0.18 0.20 0.23 1")
    ET.SubElement(asset_el, "material", name="robot_silver", rgba="0.76 0.78 0.82 1")
    ET.SubElement(asset_el, "material", name="robot_gripper", rgba="0.14 0.16 0.19 1")
    ET.SubElement(asset_el, "material", name="robot_finger", rgba="0.24 0.26 0.30 1")

    fw_stl = _find_fw_mini_stl(assets_root)
    has_fw_mesh = fw_stl is not None
    if fw_stl is not None:
        assets["fw_mini_chassis.stl"] = fw_stl.read_bytes()
        ET.SubElement(asset_el, "mesh", name="fw_mini_chassis_mesh", file="fw_mini_chassis.stl")

    world = scene.find("worldbody")
    assert world is not None
    for geom in world.findall(".//geom"):
        is_visual = geom.get("group") == "1" or (geom.get("contype") == "0" and geom.get("conaffinity") == "0")
        if is_visual:
            geom.set("group", "1")
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
        else:
            geom.set("group", "3")

    existing_children = list(world)
    for child in existing_children:
        world.remove(child)

    base_link = ET.SubElement(world, "body", name="base_link", pos="0 0 0")
    ET.SubElement(base_link, "inertial", pos="0 0 0.22", mass="32.0", diaginertia="1.8 1.8 1.5")
    if has_fw_mesh:
        ET.SubElement(
            base_link, "geom", name="fw_mini_visual", type="mesh", mesh="fw_mini_chassis_mesh",
            pos="-0.18 0.25 0", euler="1.5708 0 0", material="robot_dark", group="1", contype="0", conaffinity="0",
        )
    ET.SubElement(
        base_link, "geom", name="fw_mini_collision", type="box", size="0.22 0.25 0.155",
        pos="0 0 0.16", group="3", rgba="0.18 0.20 0.24 1",
    )

    torso_body = ET.SubElement(base_link, "body", name="openarm_body_link0", pos=f"0 0 {CHASSIS_HEIGHT_M}")
    for child in existing_children:
        torso_body.append(child)

    actuators = scene.find("actuator")
    if actuators is None:
        actuators = ET.SubElement(scene, "actuator")
    equality = scene.find("equality")
    if equality is None:
        equality = ET.SubElement(scene, "equality")

    add_chassis(base_link, actuators, equality)

    ET.SubElement(world, "light", pos="0.0 0.0 3.0", dir="0 0 -1", directional="true", diffuse="0.8 0.8 0.8")
    ET.SubElement(world, "geom", name="floor", type="plane", size="8 8 0.1", pos="0 0 0", material="floor_mat", group="0")

    pitch = math.radians(40.0)
    ET.SubElement(
        torso_body, "camera", name="scene", pos="0.06 0.0 0.90",
        xyaxes=f"0 -1 0 {math.sin(pitch):.4f} 0 {math.cos(pitch):.4f}", fovy="72",
    )

    body_map = {b.attrib.get("name", ""): b for b in world.findall(".//body")}
    for side in ARMS:
        ee_body = body_map[f"openarm_{side}_ee_base_link"]
        ET.SubElement(ee_body, "site", name=f"{side}_grasp", pos="0 0 -0.155", size="0.004", rgba="0 0 0 0")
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
                actuators, "position", name=jname, joint=jname, ctrlrange=joint.attrib["range"],
                forcerange=f"{-effort} {effort}", kp="80" if is_finger else "350", kv="4" if is_finger else "25",
            )

    xml_str = ET.tostring(scene, encoding="unicode")
    _ROBOT_TEMPLATE_CACHE[key] = (xml_str, assets)
    return xml_str, assets


def build_mujoco_model_from_ir(
    scene_ir: RoomSceneIR,
    assets_root: Path,
    *,
    sim_timestep: float = SIM_TIMESTEP,
) -> mujoco.MjModel:
    """Compile a RoomSceneIR + OpenArm 2.0 + FW-mini robot into a ready-to-step MuJoCo MjModel."""
    template_xml, assets = _get_openarm_base_template(assets_root, sim_timestep=sim_timestep)
    root = ET.fromstring(template_xml)
    world = root.find("worldbody")
    assert world is not None

    for obs in scene_ir.obstacles:
        attrib = {
            "name": f"obs_{obs.name}",
            "type": "box",
            "pos": f"{obs.pos[0]:.4f} {obs.pos[1]:.4f} {obs.pos[2]:.4f}",
            "size": f"{obs.half_size[0]:.4f} {obs.half_size[1]:.4f} {obs.half_size[2]:.4f}",
            "rgba": f"{obs.rgba[0]:.3f} {obs.rgba[1]:.3f} {obs.rgba[2]:.3f} {obs.rgba[3]:.3f}",
            "group": str(OBSTACLE_GEOM_GROUP),
            "contype": "1",
            "conaffinity": "1",
        }
        if abs(obs.yaw_rad) > 1e-6:
            attrib["euler"] = f"0 0 {obs.yaw_rad:.6f}"
        ET.SubElement(world, "geom", **attrib)

    tgt = scene_ir.target
    ET.SubElement(
        world,
        "geom",
        name=f"target_{tgt.name}",
        type="box",
        pos=f"{tgt.pos[0]:.4f} {tgt.pos[1]:.4f} {tgt.pos[2]:.4f}",
        size=f"{tgt.half_size[0]:.4f} {tgt.half_size[1]:.4f} {tgt.half_size[2]:.4f}",
        rgba=f"{tgt.rgba[0]:.3f} {tgt.rgba[1]:.3f} {tgt.rgba[2]:.3f} {tgt.rgba[3]:.3f}",
        group="4",
        contype="0",
        conaffinity="0",
    )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=assets)
