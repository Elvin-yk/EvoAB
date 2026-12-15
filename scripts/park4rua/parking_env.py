"""Native MuJoCo Gymnasium environment for Park4RUA Phase 0/1 RL & MPPI experiments.

Runs completely offline without EvoAB HTTP overhead while sharing OpenArm 2.0 URDF,
collision geometry, IK/capsule guards, V1 FK voxel table, and YHS FW-mini dual-gear
constraints with the EvoAB embodiment stack.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import heapq
import math
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from evoab.embody.kinematics import IKGuards
from evoab.embody.openarm.fw_mini_can import GEAR_CRAB, GEAR_FOUR_WHEEL_STEER, GEAR_PARK
from evoab.embody.openarm.mobile_mujoco_sim import (
    ARMS,
    HOME_JOINTS,
    Arm,
    OpenArmPosePathIK,
    _make_capsule_guard,
    _opening_to_finger_rad,
)
from evoab.embody.planar_base import PlanarBase
from evoab.envs.protocol.contracts import BaseVelocityCommand
from scripts.park4rua.fw_mini_model import FWMiniDualGearController, FWMiniSimConfig
from scripts.park4rua.paths import resolve_assets_root, resolve_repo_path
from scripts.park4rua.reachability import ReachabilityVoxelTable, build_fk_voxel_table
from scripts.park4rua.scene_ir import (
    OBSTACLE_GEOM_GROUP,
    OccupancyGrid2D,
    RoomSceneIR,
    build_cluttered_table_scene,
    build_l_blind_corner_scene,
    build_mujoco_model_from_ir,
    build_occupancy_grid,
    compute_geodesic_distance_map,
)
from scripts.park4rua.stance_heatmap import (
    MODES,
    _check_mujoco_contacts,
    _collect_geom_groups,
    _solve_and_verify_mode_v2,
    _target_visible,
    _world_to_base,
)

RewardMode = Literal["sparse", "geodesic_dense"]
StartSamplingMode = Literal["natural", "uniform_library", "sgs"]
TrackerTier = Literal["pure_odom", "in_view_reanchor"]


def _wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


@dataclass(frozen=True)
class ParkingEnvConfig:
    """Deterministic configuration for OpenArmParkingEnv."""

    assets_root: str = ""  # empty = auto-resolve (OPENARM_ASSETS_ROOT -> bundled scripts/park4rua/assets)
    voxel_cache_path: str = "outputs/park4rua/step1_stance_heatmap/openarm_fk_voxels.npz"
    library_cache_dir: str = "outputs/park4rua/scene_libraries"
    # Simulation timing: 10 Hz policy step over `sim_timestep` MuJoCo substeps.
    control_period_s: float = 0.1
    sim_timestep: float = 0.005  # 20 substeps per 0.1s step (verified vs 0.002s in verify_env.py)
    max_steps: int = 200  # 20 s episode horizon at 10 Hz
    # Dual-layer forward FOV ray sensor (matches head ZED 72 deg fovy, 4:3 -> ~88 deg hfov).
    num_rays_per_layer: int = 32
    ray_hfov_deg: float = 88.0
    ray_max_range_m: float = 4.0
    ray_z_low_m: float = 0.16   # chassis / table legs / chair legs
    ray_z_high_m: float = 0.60  # tabletop slab (0.57-0.62 m) / chair backs / walls
    ray_noise_std_m: float = 0.0
    ray_dropout_prob: float = 0.0
    # Target & odometry noise.
    target_init_xy_noise_m: float = 0.05
    target_init_z_noise_m: float = 0.01
    odom_vel_noise_std: float = 0.0
    tracker_tier: TrackerTier = "in_view_reanchor"
    reanchor_period_steps: int = 5  # 2 Hz visual re-anchoring when target is visible
    # Reachability & reward configuration.
    min_manip: float = 0.015
    use_v2_cache: bool = True            # fine-grid (1 cm x 2 deg) training memoization for exact V2 IK checks
    v2_cache_res_xy_m: float = 0.01
    v2_cache_res_yaw_deg: float = 2.0
    reward_mode: RewardMode = "sparse"
    use_pbrs: bool = True               # strict Ng et al. potential-based shaping: gamma*Phi(s') - Phi(s)
    pbrs_gamma: float = 0.99
    pbrs_clip: float = 0.75             # wide guard preserving exact PBRS conservation across shortcut exits
    reward_inflate_radius_m: float = 0.28  # decoupled from library grid for B5 inflation-radius ablation
    geodesic_progress_weight: float = 0.25
    gear_switch_reg_penalty: float = 0.002
    action_delta_reg_penalty: float = 0.0
    collision_penalty: float = 0.25
    start_sampling: StartSamplingMode = "sgs"
    modes: tuple[str, ...] = MODES
    fw_mini: FWMiniSimConfig = field(default_factory=FWMiniSimConfig)


@dataclass
class ModeLibrary:
    """Precomputed V2 goal stances, 2D/3D-SE(2) distance maps, and 3D reverse-expanded start buckets."""

    mode: str
    v1_candidate_count: int
    v2_goals: np.ndarray            # shape (M, 3): (x, y, yaw_rad)
    geodesic_map: np.ndarray        # shape (nx, ny): float32 metres (2D r=0.28 reference map)
    se2_dist_3d: np.ndarray         # shape (se2_nx, se2_ny, n_yaw): exact 3D MuJoCo collision-free SE(2) dist
    se2_dist_2d: np.ndarray         # shape (se2_nx, se2_ny): min over valid yaws of se2_dist_3d
    distance_bands: tuple[tuple[float, float], ...]
    buckets: list[np.ndarray]       # per-band array of shape (K_i, 3): (x, y, yaw_rad)
    bucket_success_ema: np.ndarray  # per-band exponential moving average success rate


class OpenArmParkingEnv(gym.Env):
    """Native MuJoCo mobile parking environment for OpenArm 2.0 + YHS FW-mini 4WS."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        scene_ir: RoomSceneIR | None = None,
        config: ParkingEnvConfig | None = None,
        *,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.config = config or ParkingEnvConfig()
        self.scene_ir = scene_ir or build_l_blind_corner_scene(seed=seed)
        self.rng = np.random.default_rng(seed)

        self.substeps = int(round(self.config.control_period_s / self.config.sim_timestep))
        if abs(self.substeps * self.config.sim_timestep - self.config.control_period_s) > 1e-6:
            raise ValueError("control_period_s must be an integer multiple of sim_timestep")

        assets_root = resolve_assets_root(self.config.assets_root)
        self.model = build_mujoco_model_from_ir(
            self.scene_ir, assets_root, sim_timestep=self.config.sim_timestep
        )
        self.data = mujoco.MjData(self.model)
        self.arms = {side: Arm.from_model(self.model, side) for side in ARMS}
        self.base = PlanarBase(self.model, self.data)

        # Build zero-pose kinematics in base_link frame BEFORE moving chassis.
        mujoco.mj_kinematics(self.model, self.data)
        chains = {side: arm.chain_at_reference(self.model, self.data) for side, arm in self.arms.items()}
        capsule_guards = {side: _make_capsule_guard(side, chains[side]) for side in ARMS}
        self.ik = OpenArmPosePathIK(
            chains,
            IKGuards(max_joint_delta_rad=math.pi, min_jacobian_ratio=self.config.min_manip),
            capsule_guards=capsule_guards,
        )

        # Load or build V1 FK voxel table.
        voxel_path = resolve_repo_path(self.config.voxel_cache_path)
        if voxel_path.is_file():
            self.voxels = ReachabilityVoxelTable.load(voxel_path)
        else:
            self.voxels = build_fk_voxel_table(chains, capsule_guards, samples_per_arm=200_000, seed=0)
            self.voxels.save(voxel_path)

        # Capture ergonomic home gripper quaternions in base_link frame (at chassis=0).
        self._set_state(0.0, 0.0, 0.0)
        self.base_quats: dict[str, tuple[float, float, float, float]] = {}
        for side in ARMS:
            _, quat, _, _ = self.ik.arms[side].forward(HOME_JOINTS[side])
            self.base_quats[side] = tuple(float(v) for v in quat)

        self.geom_groups = self._collect_room_geom_groups()
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "scene")
        self.target_world = np.asarray(self.scene_ir.target.pos, dtype=np.float64)

        # Precompute ray angles in base_link horizontal plane.
        half_fov = math.radians(0.5 * self.config.ray_hfov_deg)
        self._ray_angles = np.linspace(-half_fov, half_fov, self.config.num_rays_per_layer, dtype=np.float64)
        self._ray_geomgroup = np.zeros(6, dtype=np.uint8)
        self._ray_geomgroup[OBSTACLE_GEOM_GROUP] = 1

        # Build 2D reference occupancy grid (for visualization/default B5) and 3D SE(2) reverse-expansion library.
        self.occ_grid: OccupancyGrid2D = build_occupancy_grid(self.scene_ir, resolution_m=0.05, inflate_radius_m=0.28)
        self.se2_res_xy_m: float = 0.08
        self.se2_n_yaw: int = 16
        x0, x1, y0, y1 = self.scene_ir.bounds_xy
        self.se2_x_min: float = x0
        self.se2_y_min: float = y0
        self.se2_nx: int = int(math.ceil((x1 - x0) / self.se2_res_xy_m))
        self.se2_ny: int = int(math.ceil((y1 - y0) / self.se2_res_xy_m))
        self.libraries: dict[str, ModeLibrary] = self._load_or_build_libraries()

        # Decoupled reward occupancy/geodesic map (supports B5 inflation-radius ablation without changing starts/physics).
        if abs(self.config.reward_inflate_radius_m - 0.28) < 1e-6:
            self.reward_occ_grid = self.occ_grid
            self.reward_geo_maps = {m: self.libraries[m].geodesic_map for m in self.config.modes}
        else:
            self.reward_occ_grid = build_occupancy_grid(
                self.scene_ir, resolution_m=0.05, inflate_radius_m=self.config.reward_inflate_radius_m
            )
            self.reward_geo_maps = {
                m: compute_geodesic_distance_map(
                    self.reward_occ_grid,
                    [(float(g[0]), float(g[1])) for g in self.libraries[m].v2_goals],
                )
                for m in self.config.modes
            }

        self.controller = FWMiniDualGearController(self.config.fw_mini)

        # Define Gymnasium spaces: action = [req_vx, req_vy, req_wz, park_intent] in [-1, 1]^4.
        self.actor_obs_dim = 2 * self.config.num_rays_per_layer + 25
        self.critic_obs_dim = self.actor_obs_dim + 7
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.actor_obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        # Episode state & diagnostics.
        self.current_mode: str = self.config.modes[0]
        self.step_count: int = 0
        self.active_bucket_idx: int = -1
        self.target_est_base: np.ndarray = np.zeros(3, dtype=np.float64)
        self.time_since_seen_s: float = 0.0
        self.target_confidence: float = 1.0
        self.last_cmd_norm: np.ndarray = np.zeros(3, dtype=np.float64)
        self.prev_reward_geo_dist: float = 0.0
        self.prev_xy: tuple[float, float] = (0.0, 0.0)
        self.path_length_m: float = 0.0
        self.min_clearance_m: float = self.config.ray_max_range_m
        self.park_attempts: int = 0
        self.geo_fallback_steps: int = 0
        self.max_geo_jump_m: float = 0.0
        self.cum_task_reward: float = 0.0
        self.cum_shaping_reward: float = 0.0
        # Full shortcut traversal state machine (pre -> inside -> post -> park).
        self.gap_saw_pre: bool = False
        self.gap_attempted: bool = False
        self.gap_traversed: bool = False
        self._natural_start_cursor: int = 0
        self._use_v2_cache: bool = bool(self.config.use_v2_cache)
        self._v2_cache: dict[tuple[str, int, int, int], tuple[bool, str]] = {}

    def clone_for_eval(self) -> OpenArmParkingEnv:
        """Create a lightweight isolated evaluation clone sharing immutable model/libraries.

        Owns fresh MjData, PlanarBase, controller, RNG, and disables V2 pose memoization so
        all reported evaluation metrics use exact uncached continuous-pose V2 IK.
        """
        clone = OpenArmParkingEnv.__new__(OpenArmParkingEnv)
        gym.Env.__init__(clone)
        clone.config = self.config
        clone.scene_ir = self.scene_ir
        clone.rng = np.random.default_rng(0)
        clone.substeps = self.substeps
        clone.model = self.model
        clone.data = mujoco.MjData(self.model)
        clone.arms = self.arms
        clone.base = PlanarBase(self.model, clone.data)
        clone.ik = self.ik
        clone.voxels = self.voxels
        clone.base_quats = self.base_quats
        clone.geom_groups = self.geom_groups
        clone.cam_id = self.cam_id
        clone.target_world = self.target_world
        clone._ray_angles = self._ray_angles
        clone._ray_geomgroup = self._ray_geomgroup
        clone.occ_grid = self.occ_grid
        clone.se2_res_xy_m = self.se2_res_xy_m
        clone.se2_n_yaw = self.se2_n_yaw
        clone.se2_x_min = self.se2_x_min
        clone.se2_y_min = self.se2_y_min
        clone.se2_nx = self.se2_nx
        clone.se2_ny = self.se2_ny
        clone.libraries = self.libraries
        clone.reward_occ_grid = self.reward_occ_grid
        clone.reward_geo_maps = self.reward_geo_maps
        clone.controller = FWMiniDualGearController(self.config.fw_mini)
        clone.actor_obs_dim = self.actor_obs_dim
        clone.critic_obs_dim = self.critic_obs_dim
        clone.observation_space = self.observation_space
        clone.action_space = self.action_space
        clone.current_mode = self.config.modes[0]
        clone.step_count = 0
        clone.active_bucket_idx = -1
        clone.target_est_base = np.zeros(3, dtype=np.float64)
        clone.time_since_seen_s = 0.0
        clone.target_confidence = 1.0
        clone.last_cmd_norm = np.zeros(3, dtype=np.float64)
        clone.prev_reward_geo_dist = 0.0
        clone.prev_xy = (0.0, 0.0)
        clone.path_length_m = 0.0
        clone.min_clearance_m = self.config.ray_max_range_m
        clone.park_attempts = 0
        clone.geo_fallback_steps = 0
        clone.max_geo_jump_m = 0.0
        clone.cum_task_reward = 0.0
        clone.cum_shaping_reward = 0.0
        clone.gap_saw_pre = False
        clone.gap_attempted = False
        clone.gap_traversed = False
        clone._natural_start_cursor = 0
        clone._use_v2_cache = False
        clone._v2_cache = {}
        return clone

    def _collect_room_geom_groups(self) -> tuple[set[int], set[int], set[int], set[int]]:
        """Partition MuJoCo geoms: group 3 = robot, group 2 = obstacles, exclude floor & target."""
        robot_geoms: set[int] = set()
        left_geoms: set[int] = set()
        right_geoms: set[int] = set()
        obstacle_geoms: set[int] = set()
        for gid in range(self.model.ngeom):
            if self.model.geom_contype[gid] == 0 and self.model.geom_conaffinity[gid] == 0:
                continue
            grp = int(self.model.geom_group[gid])
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[gid])) or ""
            if grp == OBSTACLE_GEOM_GROUP:
                obstacle_geoms.add(gid)
            elif grp == 3 and bname != "world":
                robot_geoms.add(gid)
                if bname.startswith("openarm_left_"):
                    left_geoms.add(gid)
                elif bname.startswith("openarm_right_"):
                    right_geoms.add(gid)
        return robot_geoms, left_geoms, right_geoms, obstacle_geoms

    def _set_state(self, bx: float, by: float, byaw: float, arm_q: dict[str, np.ndarray] | None = None) -> None:
        self.data.qvel[:] = 0.0
        self.data.joint("chassis_x").qpos[0] = bx
        self.data.joint("chassis_y").qpos[0] = by
        self.data.joint("chassis_yaw").qpos[0] = byaw
        for side in ARMS:
            arm = self.arms[side]
            q = HOME_JOINTS[side] if arm_q is None else arm_q[side]
            self.data.qpos[arm.qpos] = q
            self.data.ctrl[arm.drives] = q
            open_rad = _opening_to_finger_rad(side, 1.0)
            self.data.qpos[arm.finger_qpos] = open_rad
            self.data.ctrl[arm.finger_drives] = open_rad
        self.base.release()
        mujoco.mj_forward(self.model, self.data)

    def _base_pose(self) -> tuple[float, float, float]:
        return (
            float(self.data.joint("chassis_x").qpos[0]),
            float(self.data.joint("chassis_y").qpos[0]),
            float(self.data.joint("chassis_yaw").qpos[0]),
        )

    def _body_velocity(self) -> tuple[float, float, float]:
        vx_w, vy_w, wz = (float(self.data.qvel[i]) for i in self.base.dofs)
        yaw = float(self.data.joint("chassis_yaw").qpos[0])
        c, s = math.cos(yaw), math.sin(yaw)
        return (c * vx_w + s * vy_w, -s * vx_w + c * vy_w, wz)

    def _check_v1_coarse(self, p_base: np.ndarray, mode: str, *, base_yaw_rad: float = 0.0) -> tuple[bool, float, float]:
        """Fast O(1) V1 FK coarse filter returning (passed, mu_L, mu_R).

        For bimanual_front, rotates world-frame lateral grasp offsets (0, +-hw, 0) into base_link
        by -base_yaw_rad so V1 aligns with the world tabletop grasp geometry in V2.
        """
        L, R, D, mu_L, mu_R = self.voxels.query(p_base)
        mm = self.config.min_manip
        if mode == "left_arm":
            return bool(L and mu_L >= mm), mu_L, mu_R
        if mode == "right_arm":
            return bool(R and mu_R >= mm), mu_L, mu_R
        if mode == "bimanual_front":
            hw = self.scene_ir.target.bimanual_half_width_m
            off_l = np.array([math.sin(base_yaw_rad) * hw, math.cos(base_yaw_rad) * hw, 0.0], dtype=np.float64)
            L_bi, _, _, mu_l_bi, _ = self.voxels.query(p_base + off_l)
            _, R_bi, _, _, mu_r_bi = self.voxels.query(p_base - off_l)
            ok = bool((D or (L_bi and R_bi)) and mu_l_bi >= mm and mu_r_bi >= mm)
            return ok, mu_l_bi, mu_r_bi
        raise ValueError(f"Unknown mode: {mode}")

    def _check_v2_fine_at_current_pose(self, mode: str, *, use_cache: bool = True) -> tuple[bool, str]:
        """Exact V2 task-geometry fine check (pre-grasp -> grasp -> lift IK + MuJoCo contacts)."""
        bx, by, byaw = self._base_pose()
        cache_key: tuple[str, int, int, int] | None = None
        if use_cache and getattr(self, "_use_v2_cache", False):
            res_xy = max(self.config.v2_cache_res_xy_m, 1e-4)
            res_yaw = max(math.radians(self.config.v2_cache_res_yaw_deg), 1e-4)
            cache_key = (
                mode,
                int(round(bx / res_xy)),
                int(round(by / res_xy)),
                int(round(_wrap_angle(byaw) / res_yaw)),
            )
            cached = self._v2_cache.get(cache_key)
            if cached is not None:
                return cached

        saved_qpos = self.data.qpos.copy()
        saved_qvel = self.data.qvel.copy()
        saved_ctrl = self.data.ctrl.copy()
        saved_eq = self.data.eq_active.copy()
        try:
            # Reuse stance_heatmap's exact V2 verifier against this env's model/data/IK.
            ok, reason = _solve_and_verify_mode_v2(
                self,  # duck-typed: uses .data, .model, .arms, .ik
                bx,
                by,
                byaw,
                self.target_world,
                mode,
                self.base_quats,
                self.geom_groups,
                bimanual_half_width_m=self.scene_ir.target.bimanual_half_width_m,
            )
            if cache_key is not None and len(self._v2_cache) < 50_000:
                self._v2_cache[cache_key] = (ok, reason)
            return ok, reason
        finally:
            self.data.qpos[:] = saved_qpos
            self.data.qvel[:] = saved_qvel
            self.data.ctrl[:] = saved_ctrl
            self.data.eq_active[:] = saved_eq
            mujoco.mj_forward(self.model, self.data)

    def _library_cache_path(self) -> Path:
        sig = hashlib.sha1(
            (
                self.scene_ir.to_json()
                + f"|v5_se2_3d_reverse|{self.se2_res_xy_m}|{self.se2_n_yaw}|{self.config.min_manip}|{','.join(self.config.modes)}"
            ).encode("utf-8")
        ).hexdigest()[:12]
        return resolve_repo_path(self.config.library_cache_dir) / f"{self.scene_ir.name}_{sig}.npz"

    def _se2_pose_to_idx(self, x: float, y: float, yaw_rad: float) -> tuple[int, int, int] | None:
        ix = int(math.floor((x - self.se2_x_min) / self.se2_res_xy_m))
        iy = int(math.floor((y - self.se2_y_min) / self.se2_res_xy_m))
        if not (0 <= ix < self.se2_nx and 0 <= iy < self.se2_ny):
            return None
        wrapped = _wrap_angle(yaw_rad)
        step = (2.0 * math.pi) / self.se2_n_yaw
        iyaw = int(round((wrapped + math.pi) / step)) % self.se2_n_yaw
        return ix, iy, iyaw

    def _se2_idx_to_pose(self, ix: int, iy: int, iyaw: int) -> tuple[float, float, float]:
        x = self.se2_x_min + (ix + 0.5) * self.se2_res_xy_m
        y = self.se2_y_min + (iy + 0.5) * self.se2_res_xy_m
        yaw = -math.pi + (2.0 * math.pi * iyaw) / self.se2_n_yaw
        return x, y, _wrap_angle(yaw)

    def _build_free_se2_table(self) -> np.ndarray:
        """Compute exact 3D MuJoCo collision-free SE(2) lattice (nx, ny, n_yaw) at HOME_JOINTS.

        Uses only an inner-inscribed prefilter (r=0.18 m < chassis half-width 0.22 m) for speed,
        then verifies every remaining (x, y, yaw) with exact 3D MuJoCo kinematics + contacts.
        """
        inner_occ = build_occupancy_grid(
            self.scene_ir, resolution_m=self.se2_res_xy_m, inflate_radius_m=0.18
        )
        free = np.zeros((self.se2_nx, self.se2_ny, self.se2_n_yaw), dtype=bool)
        # Initialize arms to HOME_JOINTS once; only chassis (x, y, yaw) changes during the scan.
        self._set_state(0.0, 0.0, 0.0)
        cx_addr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "chassis_x")])
        cy_addr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "chassis_y")])
        cyaw_addr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "chassis_yaw")])
        yaws = [-math.pi + (2.0 * math.pi * k) / self.se2_n_yaw for k in range(self.se2_n_yaw)]

        for ix in range(self.se2_nx):
            x = self.se2_x_min + (ix + 0.5) * self.se2_res_xy_m
            for iy in range(self.se2_ny):
                if ix < inner_occ.occupied.shape[0] and iy < inner_occ.occupied.shape[1] and inner_occ.occupied[ix, iy]:
                    continue
                y = self.se2_y_min + (iy + 0.5) * self.se2_res_xy_m
                for iyaw, yaw in enumerate(yaws):
                    self.data.qpos[cx_addr] = x
                    self.data.qpos[cy_addr] = y
                    self.data.qpos[cyaw_addr] = yaw
                    mujoco.mj_kinematics(self.model, self.data)
                    mujoco.mj_collision(self.model, self.data)
                    hit, _ = _check_mujoco_contacts(self.data, *self.geom_groups)
                    if not hit:
                        free[ix, iy, iyaw] = True
        return free

    def _compute_se2_reverse_distance(
        self, free_se2: np.ndarray, goals: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact 3D collision-free SE(2) reverse Dijkstra from verified V2 goal stances."""
        nx, ny, nyaw = free_se2.shape
        dist = np.full((nx, ny, nyaw), np.inf, dtype=np.float32)
        pq: list[tuple[float, int, int, int]] = []

        for gx, gy, gyaw in goals:
            idx = self._se2_pose_to_idx(float(gx), float(gy), float(gyaw))
            if idx is None:
                continue
            ix, iy, iyaw = idx
            if dist[ix, iy, iyaw] > 0.0:
                dist[ix, iy, iyaw] = 0.0
                heapq.heappush(pq, (0.0, ix, iy, iyaw))

        res = self.se2_res_xy_m
        diag = res * math.sqrt(2.0)
        xy_moves = (
            (-1, 0, res), (1, 0, res), (0, -1, res), (0, 1, res),
            (-1, -1, diag), (-1, 1, diag), (1, -1, diag), (1, 1, diag),
        )
        yaw_cost = 0.04  # small m-equivalent cost per 22.5 deg in-place turn

        while pq:
            d, ix, iy, iyaw = heapq.heappop(pq)
            if d > dist[ix, iy, iyaw] + 1e-6:
                continue
            # 8-connected translation at current orientation.
            for dx, dy, step_cost in xy_moves:
                nx_i, ny_i = ix + dx, iy + dy
                if 0 <= nx_i < nx and 0 <= ny_i < ny and free_se2[nx_i, ny_i, iyaw]:
                    nd = d + step_cost
                    if nd < dist[nx_i, ny_i, iyaw]:
                        dist[nx_i, ny_i, iyaw] = nd
                        heapq.heappush(pq, (nd, nx_i, ny_i, iyaw))
            # In-place +/-1 yaw bin rotation.
            for dyaw in (-1, 1):
                nyaw_i = (iyaw + dyaw) % nyaw
                if free_se2[ix, iy, nyaw_i]:
                    nd = d + yaw_cost
                    if nd < dist[ix, iy, nyaw_i]:
                        dist[ix, iy, nyaw_i] = nd
                        heapq.heappush(pq, (nd, ix, iy, nyaw_i))

        dist_2d = np.min(dist, axis=2).astype(np.float32)
        return dist, dist_2d

    def _is_target_visible(self) -> bool:
        """Check whether target_world lies inside the head scene camera FOV and is unoccluded by obstacles."""
        cam_pos = self.data.cam_xpos[self.cam_id]
        cam_mat = self.data.cam_xmat[self.cam_id].reshape(3, 3)
        rel_world = self.target_world - cam_pos
        rel_cam = cam_mat.T @ rel_world
        depth = float(-rel_cam[2])
        if depth <= 0.15 or depth > 3.8:
            return False
        fovy_rad = math.radians(float(self.model.cam_fovy[self.cam_id]))
        half_h = depth * math.tan(0.5 * fovy_rad)
        half_w = half_h * (640.0 / 480.0)
        if abs(float(rel_cam[0])) > 0.95 * half_w or abs(float(rel_cam[1])) > 0.95 * half_h:
            return False
        dist = float(np.linalg.norm(rel_world))
        ray_dir = rel_world / max(dist, 1e-9)
        geomid = np.array([-1], dtype=np.int32)
        # Cast only against static obstacle group (group 2) so target surface never self-occludes.
        hit = mujoco.mj_ray(self.model, self.data, cam_pos, ray_dir, self._ray_geomgroup, 1, -1, geomid)
        if hit >= 0.0 and hit < dist - 0.04:
            return False
        return True

    def _load_or_build_libraries(self) -> dict[str, ModeLibrary]:
        # 6 overlapping 3D-SE(2) reverse-expansion bands covering 0.08 m up to 3.55 m (all natural starts).
        distance_bands = (
            (0.08, 0.40),
            (0.35, 0.80),
            (0.75, 1.35),
            (1.30, 2.00),
            (1.95, 2.70),
            (2.60, 3.55),
        )
        cache_path = self._library_cache_path()
        if cache_path.is_file():
            data = np.load(cache_path, allow_pickle=False)
            libs: dict[str, ModeLibrary] = {}
            for mode in self.config.modes:
                buckets = [data[f"{mode}_bucket_{i}"] for i in range(len(distance_bands))]
                libs[mode] = ModeLibrary(
                    mode=mode,
                    v1_candidate_count=int(data[f"{mode}_v1_count"]),
                    v2_goals=data[f"{mode}_v2_goals"],
                    geodesic_map=data[f"{mode}_geo"],
                    se2_dist_3d=data[f"{mode}_se2_3d"],
                    se2_dist_2d=data[f"{mode}_se2_2d"],
                    distance_bands=distance_bands,
                    buckets=buckets,
                    bucket_success_ema=np.zeros(len(distance_bands), dtype=np.float64),
                )
            return libs

        # Scan candidate stances around target using V1 FK coarse -> V2 IK fine cascade.
        tx, ty = float(self.target_world[0]), float(self.target_world[1])
        xs = np.linspace(max(self.scene_ir.bounds_xy[0] + 0.30, tx - 0.90), min(self.scene_ir.bounds_xy[1] - 0.25, tx - 0.20), 19)
        ys = np.linspace(max(self.scene_ir.bounds_xy[2] + 0.30, ty - 0.65), min(self.scene_ir.bounds_xy[3] - 0.30, ty + 0.65), 25)
        yaws = np.radians([-30.0, -15.0, 0.0, 15.0, 30.0])

        v1_counts = {m: 0 for m in self.config.modes}
        v2_goal_lists: dict[str, list[tuple[float, float, float]]] = {m: [] for m in self.config.modes}

        for bx in xs:
            for by in ys:
                for byaw in yaws:
                    self._set_state(float(bx), float(by), float(byaw))
                    env_hit, _ = _check_mujoco_contacts(self.data, *self.geom_groups)
                    if env_hit:
                        continue
                    if not self._is_target_visible():
                        continue
                    p_base = _world_to_base(self.target_world, float(bx), float(by), float(byaw))
                    for mode in self.config.modes:
                        v1_ok, _, _ = self._check_v1_coarse(p_base, mode, base_yaw_rad=float(byaw))
                        if not v1_ok:
                            continue
                        v1_counts[mode] += 1
                        v2_ok, _ = self._check_v2_fine_at_current_pose(mode, use_cache=False)
                        if v2_ok:
                            v2_goal_lists[mode].append((float(bx), float(by), float(byaw)))

        # Build exact 3D MuJoCo collision-free SE(2) table ONCE per room (shared across modes).
        free_se2 = self._build_free_se2_table()
        free_yaw_count = np.sum(free_se2, axis=2)

        libs = {}
        save_dict: dict[str, Any] = {}
        gen_rng = np.random.default_rng(self.scene_ir.seed + 101)

        for mode in self.config.modes:
            goals = np.asarray(v2_goal_lists[mode], dtype=np.float64).reshape(-1, 3)
            if len(goals) == 0:
                raise RuntimeError(f"Scene {self.scene_ir.name} mode {mode} produced zero V2-feasible goal stances")
            # Reference 2D r=0.28 m geodesic map (for B5 default reward & audit visualization).
            geo = compute_geodesic_distance_map(self.occ_grid, [(float(g[0]), float(g[1])) for g in goals])
            # Unbiased 3D MuJoCo collision-free SE(2) reverse-expansion distance field (for SGS & Critic).
            se2_3d, se2_2d = self._compute_se2_reverse_distance(free_se2, goals)

            buckets: list[np.ndarray] = []
            for b_i, (d_lo, d_hi) in enumerate(distance_bands):
                poses: list[tuple[float, float, float]] = []
                if b_i == 0:
                    # Reverse-expansion Band 0: perturb verified V2 goals by 0.08-0.40 m while STRICTLY
                    # excluding poses that are already V2-valid (prevents sit-still free +1.0 loophole).
                    attempts = 0
                    while len(poses) < 140 and attempts < 900:
                        attempts += 1
                        g = goals[int(gen_rng.integers(0, len(goals)))]
                        sx = float(g[0] + gen_rng.uniform(-0.34, 0.14))
                        sy = float(g[1] + gen_rng.uniform(-0.30, 0.30))
                        syaw = _wrap_angle(float(g[2] + gen_rng.uniform(-math.radians(30.0), math.radians(30.0))))
                        if not (
                            self.scene_ir.bounds_xy[0] + 0.25 <= sx <= self.scene_ir.bounds_xy[1] - 0.25
                            and self.scene_ir.bounds_xy[2] + 0.25 <= sy <= self.scene_ir.bounds_xy[3] - 0.25
                        ):
                            continue
                        # Require real displacement or yaw correction from every V2 goal.
                        min_xy_dist = float(np.min(np.linalg.norm(goals[:, :2] - np.array([sx, sy]), axis=1)))
                        if min_xy_dist < 0.08 or min_xy_dist > 0.40:
                            continue
                        self._set_state(sx, sy, syaw)
                        hit, _ = _check_mujoco_contacts(self.data, *self.geom_groups)
                        if hit:
                            continue
                        # Strictly exclude poses that already pass V1+V2 at step 0.
                        p_base = _world_to_base(self.target_world, sx, sy, syaw)
                        v1_ok, _, _ = self._check_v1_coarse(p_base, mode, base_yaw_rad=syaw)
                        if v1_ok and self._is_target_visible():
                            v2_ok, _ = self._check_v2_fine_at_current_pose(mode, use_cache=False)
                            if v2_ok:
                                continue
                        poses.append((sx, sy, syaw))
                else:
                    # Sample directly from 3D SE(2) reverse-expanded cells (NO r=0.28 m 2D circular inflation).
                    mask = np.isfinite(se2_2d) & (se2_2d >= d_lo) & (se2_2d < d_hi)
                    all_cells = np.argwhere(mask)
                    if len(all_cells) > 0:
                        # Scene-agnostic passage preservation: include orientation-constrained narrow-passage
                        # cells (< half of yaw bins free) first so 3D tight gaps are never drowned out by open floor.
                        narrow_cells = [c for c in all_cells if free_yaw_count[int(c[0]), int(c[1])] < (self.se2_n_yaw // 2)]
                        open_cells = [c for c in all_cells if free_yaw_count[int(c[0]), int(c[1])] >= (self.se2_n_yaw // 2)]
                        gen_rng.shuffle(narrow_cells)
                        gen_rng.shuffle(open_cells)
                        max_bucket = 180
                        n_narrow_take = min(len(narrow_cells), max_bucket // 3)
                        chosen = narrow_cells[:n_narrow_take] + open_cells[: max_bucket - n_narrow_take]
                        if len(chosen) < max_bucket and len(narrow_cells) > n_narrow_take:
                            chosen.extend(narrow_cells[n_narrow_take : n_narrow_take + (max_bucket - len(chosen))])

                        for cell in chosen:
                            ix, iy = int(cell[0]), int(cell[1])
                            valid_yaws = np.flatnonzero(np.isfinite(se2_3d[ix, iy]))
                            if len(valid_yaws) == 0:
                                continue
                            # 70% optimal SE(2) reverse-BFS yaw, 30% arbitrary collision-free yaw for heading robustness.
                            if float(gen_rng.random()) < 0.70:
                                iyaw = int(valid_yaws[int(np.argmin(se2_3d[ix, iy, valid_yaws]))])
                            else:
                                iyaw = int(valid_yaws[int(gen_rng.integers(0, len(valid_yaws)))])
                            sx, sy, base_yaw = self._se2_idx_to_pose(ix, iy, iyaw)
                            # Try small continuous jitter; fall back to exact verified lattice pose if jitter collides.
                            j_yaw = _wrap_angle(base_yaw + float(gen_rng.uniform(-math.radians(15.0), math.radians(15.0))))
                            self._set_state(sx, sy, j_yaw)
                            hit, _ = _check_mujoco_contacts(self.data, *self.geom_groups)
                            if not hit:
                                poses.append((sx, sy, j_yaw))
                            else:
                                self._set_state(sx, sy, base_yaw)
                                hit2, _ = _check_mujoco_contacts(self.data, *self.geom_groups)
                                if not hit2:
                                    poses.append((sx, sy, base_yaw))
                arr = np.asarray(poses, dtype=np.float64).reshape(-1, 3)
                buckets.append(arr)

            libs[mode] = ModeLibrary(
                mode=mode,
                v1_candidate_count=v1_counts[mode],
                v2_goals=goals,
                geodesic_map=geo,
                se2_dist_3d=se2_3d,
                se2_dist_2d=se2_2d,
                distance_bands=distance_bands,
                buckets=buckets,
                bucket_success_ema=np.zeros(len(distance_bands), dtype=np.float64),
            )
            save_dict[f"{mode}_v1_count"] = np.int64(v1_counts[mode])
            save_dict[f"{mode}_v2_goals"] = goals
            save_dict[f"{mode}_geo"] = geo
            save_dict[f"{mode}_se2_3d"] = se2_3d
            save_dict[f"{mode}_se2_2d"] = se2_2d
            for i, b in enumerate(buckets):
                save_dict[f"{mode}_bucket_{i}"] = b

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **save_dict)
        return libs

    def _cast_dual_layer_rays(self) -> tuple[np.ndarray, np.ndarray]:
        """Cast forward-FOV rays at chassis-leg height and tabletop height against obstacle group 2."""
        bx, by, byaw = self._base_pose()
        n = self.config.num_rays_per_layer
        world_angles = byaw + self._ray_angles
        vecs = np.zeros((n, 3), dtype=np.float64)
        vecs[:, 0] = np.cos(world_angles)
        vecs[:, 1] = np.sin(world_angles)
        vec_flat = vecs.reshape(-1)

        out = []
        max_r = self.config.ray_max_range_m
        for z_h in (self.config.ray_z_low_m, self.config.ray_z_high_m):
            # Offset origin slightly forward (0.06 m) matching head ZED mounting offset.
            ox = bx + 0.06 * math.cos(byaw)
            oy = by + 0.06 * math.sin(byaw)
            pnt = np.array([ox, oy, z_h], dtype=np.float64)
            geomid = np.full(n, -1, dtype=np.int32)
            dist = np.full(n, -1.0, dtype=np.float64)
            mujoco.mj_multiRay(
                self.model,
                self.data,
                pnt,
                vec_flat,
                self._ray_geomgroup,
                1,
                -1,
                geomid,
                dist,
                None,
                n,
                max_r,
            )
            ranges = np.where((dist >= 0.0) & (dist <= max_r), dist, max_r)
            if self.config.ray_noise_std_m > 0.0:
                ranges = np.clip(ranges + self.rng.normal(0.0, self.config.ray_noise_std_m, size=n), 0.05, max_r)
            if self.config.ray_dropout_prob > 0.0:
                drop = self.rng.random(n) < self.config.ray_dropout_prob
                ranges = np.where(drop, max_r, ranges)
            out.append(ranges.astype(np.float32))
        return out[0], out[1]

    def _geodesic_distance(self, bx: float, by: float, mode: str, *, byaw: float | None = None) -> float:
        """Query unbiased 3D collision-free SE(2) shortest-path distance (metres) for Critic & diagnostics."""
        lib = self.libraries[mode]
        idx = self._se2_pose_to_idx(bx, by, 0.0 if byaw is None else byaw)
        if idx is not None:
            ix, iy, iyaw = idx
            if byaw is not None:
                val = float(lib.se2_dist_3d[ix, iy, iyaw])
                if math.isfinite(val):
                    return val
            val2 = float(lib.se2_dist_2d[ix, iy])
            if math.isfinite(val2):
                return val2
            # Smooth 3x3 neighborhood check before Euclidean fallback.
            neigh = []
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    ni, nj = ix + ox, iy + oy
                    if 0 <= ni < self.se2_nx and 0 <= nj < self.se2_ny and math.isfinite(lib.se2_dist_2d[ni, nj]):
                        neigh.append(float(lib.se2_dist_2d[ni, nj]) + self.se2_res_xy_m)
            if neigh:
                return min(neigh)
        d = np.linalg.norm(lib.v2_goals[:, :2] - np.array([bx, by]), axis=1)
        return float(np.min(d))

    def _reward_geodesic_distance(self, bx: float, by: float, mode: str, *, hold_fallback: float | None = None) -> tuple[float, bool]:
        """Query B5 reward geodesic map without Euclidean-jump artifacts inside inflated zones.

        When the robot enters an inflated obstacle cell (geodesic == inf), first checks a 3x3
        immediate neighborhood for a finite cell; if none exists, holds `hold_fallback` (zero
        spurious shaping spike) and flags `used_fallback=True`.
        """
        geo_map = self.reward_geo_maps[mode]
        idx = self.reward_occ_grid.xy_to_ij(bx, by)
        if idx is not None:
            val = float(geo_map[idx[0], idx[1]])
            if math.isfinite(val):
                return val, False
            # Smooth 1-cell neighborhood check before holding.
            nx, ny = self.reward_occ_grid.shape
            neigh = []
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    ni, nj = idx[0] + ox, idx[1] + oy
                    if 0 <= ni < nx and 0 <= nj < ny and math.isfinite(geo_map[ni, nj]):
                        neigh.append(float(geo_map[ni, nj]) + self.reward_occ_grid.resolution_m)
            if neigh:
                return min(neigh), True
        if hold_fallback is not None and math.isfinite(hold_fallback):
            return hold_fallback, True
        d = np.linalg.norm(self.libraries[mode].v2_goals[:, :2] - np.array([bx, by]), axis=1)
        return float(np.min(d)), True

    def _update_gap_traversal(self, bx: float, by: float) -> None:
        """Update full 3-stage shortcut traversal state machine (pre -> inside -> post) for Scene B."""
        if "gap_center_x" not in self.scene_ir.metadata:
            return
        mx = float(self.scene_ir.metadata["gap_center_x"])
        my = float(self.scene_ir.metadata["gap_center_y"])
        # Vector from stool_mid (-1.45, 0.09) to chair_north (-0.70, 0.81): (0.75, 0.72), norm=1.0397.
        # Unit lateral axis along obstacle wall: (0.7214, 0.6925).
        # Unit traversal axis NW -> SE toward table: (0.6925, -0.7214).
        rx, ry = bx - mx, by - my
        s_lat = 0.7214 * rx + 0.6925 * ry
        s_trav = 0.6925 * rx - 0.7214 * ry
        if s_trav < -0.25 and abs(s_lat) <= 0.90:
            self.gap_saw_pre = True
        if self.gap_saw_pre and abs(s_trav) <= 0.25 and abs(s_lat) <= 0.34:
            self.gap_attempted = True
        if self.gap_attempted and s_trav > 0.25 and abs(s_lat) <= 0.65:
            self.gap_traversed = True

    def _sample_start_pose(self, mode: str, start_mode: StartSamplingMode) -> tuple[float, float, float, int]:
        if start_mode == "natural":
            starts = self.scene_ir.natural_starts
            sx, sy, syaw = starts[self._natural_start_cursor % len(starts)]
            self._natural_start_cursor += 1
            return sx, sy, syaw, -1

        lib = self.libraries[mode]
        non_empty = [i for i, b in enumerate(lib.buckets) if len(b) > 0]
        if not non_empty:
            sx, sy, syaw = self.scene_ir.natural_starts[0]
            return sx, sy, syaw, -1

        if start_mode == "uniform_library":
            b_idx = int(self.rng.choice(non_empty))
        else:
            # Frontier-advancing SGS with smooth lookahead: focus on the first bucket below 0.50 EMA
            # (55% frontier, 20% prior anti-forgetting, 10% next-band lookahead warm-up, 15% uniform).
            frontier_pos = len(non_empty) - 1
            for pos, idx_i in enumerate(non_empty):
                if lib.bucket_success_ema[idx_i] < 0.50:
                    frontier_pos = pos
                    break
            u = float(self.rng.random())
            if u < 0.55:
                b_idx = non_empty[frontier_pos]
            elif u < 0.75:
                b_idx = non_empty[max(0, frontier_pos - 1)]
            elif u < 0.85:
                b_idx = non_empty[min(len(non_empty) - 1, frontier_pos + 1)]
            else:
                b_idx = int(self.rng.choice(non_empty))

        bucket = lib.buckets[b_idx]
        row = bucket[int(self.rng.integers(0, len(bucket)))]
        return float(row[0]), float(row[1]), float(row[2]), b_idx

    def _build_observations(self) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        ray_low, ray_high = self._cast_dual_layer_rays()
        max_r = self.config.ray_max_range_m
        cfg_fw = self.config.fw_mini

        true_vel = self._body_velocity()
        if self.config.odom_vel_noise_std > 0.0:
            meas_vel = tuple(v + float(self.rng.normal(0.0, self.config.odom_vel_noise_std)) for v in true_vel)
        else:
            meas_vel = true_vel

        vel_norm = np.array(
            [
                meas_vel[0] / max(cfg_fw.max_vx_mps, 1e-6),
                meas_vel[1] / max(cfg_fw.max_vy_mps, 1e-6),
                meas_vel[2] / max(cfg_fw.max_wz_radps, 1e-6),
            ],
            dtype=np.float32,
        )
        gear_oh = np.array(
            [
                1.0 if self.controller.active_gear == GEAR_PARK else 0.0,
                1.0 if self.controller.active_gear == GEAR_FOUR_WHEEL_STEER else 0.0,
                1.0 if self.controller.active_gear == GEAR_CRAB else 0.0,
            ],
            dtype=np.float32,
        )
        wheels = np.asarray(self.controller.wheel_angles_rad, dtype=np.float32) / (0.5 * math.pi)
        dwell_prog = np.array([self.controller.dwell_count / max(cfg_fw.dwell_required_steps, 1)], dtype=np.float32)

        tgt_est_norm = np.clip(self.target_est_base / 3.0, -1.5, 1.5).astype(np.float32)
        t_seen_norm = np.array([min(self.time_since_seen_s / 5.0, 1.0)], dtype=np.float32)
        conf = np.array([self.target_confidence], dtype=np.float32)
        mode_oh = np.array([1.0 if m == self.current_mode else 0.0 for m in MODES], dtype=np.float32)

        bx, by, byaw = self._base_pose()
        v1_est_ok, mu_l_est, mu_r_est = self._check_v1_coarse(self.target_est_base, self.current_mode, base_yaw_rad=byaw)
        v1_hint = np.array([1.0 if v1_est_ok else 0.0, mu_l_est * 10.0, mu_r_est * 10.0], dtype=np.float32)

        actor_obs = np.concatenate(
            [
                ray_low / max_r,
                ray_high / max_r,
                vel_norm,
                self.last_cmd_norm.astype(np.float32),
                gear_oh,
                wheels,
                dwell_prog,
                tgt_est_norm,
                t_seen_norm,
                conf,
                mode_oh,
                v1_hint,
            ]
        ).astype(np.float32)

        true_tgt_base = _world_to_base(self.target_world, bx, by, byaw)
        geo_d = self._geodesic_distance(bx, by, self.current_mode, byaw=byaw)
        min_ray = float(min(np.min(ray_low), np.min(ray_high)))
        v1_true_ok, _, _ = self._check_v1_coarse(true_tgt_base, self.current_mode, base_yaw_rad=byaw)
        critic_extra = np.array(
            [
                true_tgt_base[0] / 3.0,
                true_tgt_base[1] / 3.0,
                true_tgt_base[2] / 3.0,
                min(geo_d / 6.0, 1.0),
                min_ray / max_r,
                1.0 if self.controller.pause_remaining > 0 else 0.0,
                1.0 if v1_true_ok else 0.0,
            ],
            dtype=np.float32,
        )
        critic_obs = np.concatenate([actor_obs, critic_extra]).astype(np.float32)
        diag = {
            "min_ray_low_m": float(np.min(ray_low)),
            "min_ray_high_m": float(np.min(ray_high)),
            "geodesic_dist_m": geo_d,
            "v1_true_ok": 1.0 if v1_true_ok else 0.0,
        }
        return actor_obs, critic_obs, diag

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        opts = options or {}

        mode = str(opts.get("mode", self.rng.choice(self.config.modes)))
        if mode not in self.libraries:
            raise ValueError(f"Unsupported mode {mode!r}; available: {sorted(self.libraries)}")
        self.current_mode = mode

        if "start_pose" in opts:
            sx, sy, syaw = (float(v) for v in opts["start_pose"])
            b_idx = -1
        else:
            start_mode: StartSamplingMode = opts.get("start_mode", self.config.start_sampling)
            sx, sy, syaw, b_idx = self._sample_start_pose(mode, start_mode)

        self.active_bucket_idx = b_idx
        self.step_count = 0
        self.controller.reset()
        self.last_cmd_norm = np.zeros(3, dtype=np.float64)
        self._set_state(sx, sy, syaw)

        # Initialize target estimate in base_link with configured localization noise.
        true_base = _world_to_base(self.target_world, sx, sy, syaw)
        noise = np.array(
            [
                float(self.rng.normal(0.0, self.config.target_init_xy_noise_m)),
                float(self.rng.normal(0.0, self.config.target_init_xy_noise_m)),
                float(self.rng.normal(0.0, self.config.target_init_z_noise_m)),
            ],
            dtype=np.float64,
        )
        self.target_est_base = true_base + noise
        self.time_since_seen_s = 0.0
        self.target_confidence = 1.0
        self.prev_reward_geo_dist, _ = self._reward_geodesic_distance(sx, sy, mode)
        self.prev_xy = (sx, sy)
        self.path_length_m = 0.0
        self.min_clearance_m = self.config.ray_max_range_m
        self.park_attempts = 0
        self.geo_fallback_steps = 0
        self.max_geo_jump_m = 0.0
        self.cum_task_reward = 0.0
        self.cum_shaping_reward = 0.0
        self.gap_saw_pre = False
        self.gap_attempted = False
        self.gap_traversed = False
        self._update_gap_traversal(sx, sy)

        obs, critic_obs, diag = self._build_observations()
        self.min_clearance_m = min(self.min_clearance_m, diag["min_ray_low_m"], diag["min_ray_high_m"])
        info = {
            "mode": mode,
            "start_pose": (sx, sy, syaw),
            "bucket_idx": b_idx,
            "critic_obs": critic_obs,
            **diag,
        }
        return obs, info

    def _propagate_target_estimate(self, meas_vel: tuple[float, float, float]) -> bool:
        """Propagate target estimate via body odometry; optionally re-anchor when visible."""
        dt = self.config.control_period_s
        vx, vy, wz = meas_vel
        # Rigid body motion inverse: move point in base_link opposite to chassis displacement.
        dx, dy, dyaw = vx * dt, vy * dt, wz * dt
        px, py, pz = float(self.target_est_base[0]), float(self.target_est_base[1]), float(self.target_est_base[2])
        rx, ry = px - dx, py - dy
        c, s = math.cos(-dyaw), math.sin(-dyaw)
        self.target_est_base = np.array([c * rx - s * ry, s * rx + c * ry, pz], dtype=np.float64)

        visible = self._is_target_visible()
        if visible and self.config.tracker_tier == "in_view_reanchor" and (
            self.step_count % max(self.config.reanchor_period_steps, 1) == 0
        ):
            bx, by, byaw = self._base_pose()
            true_base = _world_to_base(self.target_world, bx, by, byaw)
            re_noise = np.array(
                [
                    float(self.rng.normal(0.0, 0.35 * self.config.target_init_xy_noise_m)),
                    float(self.rng.normal(0.0, 0.35 * self.config.target_init_xy_noise_m)),
                    float(self.rng.normal(0.0, 0.50 * self.config.target_init_z_noise_m)),
                ],
                dtype=np.float64,
            )
            self.target_est_base = true_base + re_noise
            self.time_since_seen_s = 0.0
            self.target_confidence = 1.0
        else:
            self.time_since_seen_s += dt
            self.target_confidence = math.exp(-0.25 * self.time_since_seen_s)
        return visible

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        cfg_fw = self.config.fw_mini
        req_vx = float(act[0]) * cfg_fw.max_vx_mps
        req_vy = float(act[1]) * cfg_fw.max_vy_mps
        req_wz = float(act[2]) * cfg_fw.max_wz_radps
        # Gate both explicit park_intent and implicit dwell by the local V1 FK reachability mask
        # (zero privileged info: uses estimated target in base_link, matching the VLM/arm mask layer).
        _, _, byaw_before = self._base_pose()
        v1_est_ok, _, _ = self._check_v1_coarse(self.target_est_base, self.current_mode, base_yaw_rad=byaw_before)
        park_requested = bool(v1_est_ok and len(act) >= 4 and float(act[3]) > 0.5)

        meas_vel_before = self._body_velocity()
        fw_res = self.controller.step(
            req_vx,
            req_vy,
            req_wz,
            measured_body_vel=meas_vel_before,
            park_requested=park_requested,
            allow_dwell_increment=v1_est_ok,
        )

        # Apply FW-mini command to MuJoCo chassis and hold arms stiff at HOME_JOINTS.
        for side in ARMS:
            arm = self.arms[side]
            self.data.ctrl[arm.drives] = HOME_JOINTS[side]
            self.data.ctrl[arm.finger_drives] = _opening_to_finger_rad(side, 1.0)

        if fw_res.gear == GEAR_PARK:
            self.base.drive(BaseVelocityCommand(vx_mps=0.0, vy_mps=0.0, wz_radps=0.0))
            self.base.park()
        else:
            self.base.release()
            self.base.drive(
                BaseVelocityCommand(
                    vx_mps=fw_res.cmd_vx_mps,
                    vy_mps=fw_res.cmd_vy_mps,
                    wz_radps=fw_res.cmd_wz_radps,
                )
            )

        collision_hit = False
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            env_hit, _ = _check_mujoco_contacts(self.data, *self.geom_groups)
            if env_hit:
                collision_hit = True
                break

        self.step_count += 1
        meas_vel_after = self._body_velocity()
        visible_true = self._propagate_target_estimate(meas_vel_after)

        cmd_norm = np.array(
            [
                fw_res.cmd_vx_mps / max(cfg_fw.max_vx_mps, 1e-6),
                fw_res.cmd_vy_mps / max(cfg_fw.max_vy_mps, 1e-6),
                fw_res.cmd_wz_radps / max(cfg_fw.max_wz_radps, 1e-6),
            ],
            dtype=np.float64,
        )
        action_delta = float(np.linalg.norm(cmd_norm - self.last_cmd_norm))
        self.last_cmd_norm = cmd_norm

        bx, by, byaw = self._base_pose()
        self.path_length_m += math.hypot(bx - self.prev_xy[0], by - self.prev_xy[1])
        self.prev_xy = (bx, by)
        self._update_gap_traversal(bx, by)

        geo_now, used_geo_fallback = self._reward_geodesic_distance(
            bx, by, self.current_mode, hold_fallback=self.prev_reward_geo_dist
        )
        geo_jump = abs(geo_now - self.prev_reward_geo_dist)
        if used_geo_fallback:
            self.geo_fallback_steps += 1
        if geo_jump > self.max_geo_jump_m:
            self.max_geo_jump_m = geo_jump

        terminated = False
        truncated = False
        outcome = "running"
        parked = False
        v1_check = False
        v2_check = "not_checked"
        park_attempt_failed: str | None = None
        first_park_success = False

        task_reward = 0.0
        progress_reward = 0.0
        reg_penalty = 0.0

        if collision_hit:
            terminated = True
            outcome = "collision"
            task_reward = -abs(self.config.collision_penalty)
        elif fw_res.task_park_triggered:
            self.park_attempts += 1
            # Two-stage cascade: V1 FK coarse -> V2 IK + MuJoCo contact fine.
            true_base = _world_to_base(self.target_world, bx, by, byaw)
            v1_check, _, _ = self._check_v1_coarse(true_base, self.current_mode, base_yaw_rad=byaw)
            if visible_true and v1_check:
                v2_ok, v2_reason = self._check_v2_fine_at_current_pose(self.current_mode)
                v2_check = v2_reason
                if v2_ok:
                    terminated = True
                    parked = True
                    outcome = "success"
                    task_reward = 1.0
                    first_park_success = (self.park_attempts == 1)
                else:
                    # Non-green dwell: do NOT terminate or reward; reset dwell so policy can adjust.
                    park_attempt_failed = f"v2_{v2_reason}"
                    self.controller.dwell_count = 0
            else:
                v2_check = "skipped_v1_or_invisible"
                park_attempt_failed = "target_not_visible" if not visible_true else "v1_unreachable"
                self.controller.dwell_count = 0

        if not terminated and self.step_count >= self.config.max_steps:
            truncated = True
            outcome = "timeout"

        if self.config.reward_mode == "geodesic_dense" and not collision_hit:
            if self.config.use_pbrs:
                # Strict Potential-Based Reward Shaping (Ng et al., ICML 1999):
                # Phi(s) = -w * d_geo(s), F(s, s') = gamma * Phi(s') - Phi(s).
                # Uses wide pbrs_clip (default 0.75) so legitimate shortcut-exit potential recovery
                # is conserved rather than artificially truncated.
                phi_prev = -self.config.geodesic_progress_weight * self.prev_reward_geo_dist
                phi_now = 0.0 if outcome == "success" else -self.config.geodesic_progress_weight * geo_now
                raw_shaping = self.config.pbrs_gamma * phi_now - phi_prev
                progress_reward = float(np.clip(raw_shaping, -self.config.pbrs_clip, self.config.pbrs_clip))
            else:
                progress_reward = self.config.geodesic_progress_weight * float(
                    np.clip(self.prev_reward_geo_dist - geo_now, -0.15, 0.15)
                )
        self.prev_reward_geo_dist = geo_now

        if fw_res.switched_this_step:
            reg_penalty += self.config.gear_switch_reg_penalty
        reg_penalty += self.config.action_delta_reg_penalty * action_delta

        reward = task_reward + progress_reward - reg_penalty
        self.cum_task_reward += task_reward
        self.cum_shaping_reward += progress_reward

        # Update SGS exponential moving average when an episode ends from a library bucket.
        if (terminated or truncated) and self.active_bucket_idx >= 0:
            lib = self.libraries[self.current_mode]
            ema = lib.bucket_success_ema[self.active_bucket_idx]
            lib.bucket_success_ema[self.active_bucket_idx] = 0.90 * ema + 0.10 * (1.0 if outcome == "success" else 0.0)

        obs, critic_obs, diag = self._build_observations()
        self.min_clearance_m = min(self.min_clearance_m, diag["min_ray_low_m"], diag["min_ray_high_m"])
        info: dict[str, Any] = {
            "mode": self.current_mode,
            "outcome": outcome,
            "success": outcome == "success",
            "first_park_success": first_park_success,
            "collision": collision_hit,
            "parked": parked,
            "park_attempts": self.park_attempts,
            "v1_check": v1_check,
            "v2_check": v2_check,
            "park_attempt_failed": park_attempt_failed,
            "gear": fw_res.gear,
            "is_gear_switching": fw_res.is_gear_switching,
            "switched_this_step": fw_res.switched_this_step,
            "gear_switch_blocked_by_hysteresis": fw_res.gear_switch_blocked_by_hysteresis,
            "total_gear_switches": self.controller.total_gear_switches,
            "total_pause_steps": self.controller.total_pause_steps,
            "dwell_count": self.controller.dwell_count,
            "base_pose": (bx, by, byaw),
            "path_length_m": round(self.path_length_m, 4),
            "min_clearance_m": round(self.min_clearance_m, 4),
            "gap_attempted": self.gap_attempted,
            "gap_traversed": self.gap_traversed,
            "shortcut_success": bool(self.gap_traversed and outcome == "success"),
            "geo_fallback_steps": self.geo_fallback_steps,
            "max_geo_jump_m": round(self.max_geo_jump_m, 4),
            "cum_task_reward": round(self.cum_task_reward, 4),
            "cum_shaping_reward": round(self.cum_shaping_reward, 4),
            "target_visible_true": visible_true,
            "reward_terms": {
                "task": task_reward,
                "progress": progress_reward,
                "reg": -reg_penalty,
            },
            "critic_obs": critic_obs,
            **diag,
        }
        return obs, float(reward), terminated, truncated, info
