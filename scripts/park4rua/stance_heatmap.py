"""Phase 0 Step 1: OpenArm 2.0 + FW-mini stance heatmap (V1 FK vs V2 collision-free IK).

Evaluates candidate mobile-base stances (x, y, yaw) around a fixed tabletop target
under three manipulation modes (left_arm, right_arm, bimanual_front), quantifying:
- V1 FK reachability & manipulability + base clearance + head-camera visibility
- V2 task-geometry feasibility (pre-grasp -> grasp -> lift IK path, self-collision,
  inter-arm collision, and full MuJoCo robot-vs-table environment collision)
- False-positive ("arrived but inoperable") rate of V1 relative to V2
- Mode divergence across left_arm, right_arm, and bimanual_front stances.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from evoab.embody.kinematics import IKGuards
from evoab.embody.openarm.mobile_mujoco_sim import (
    ARMS,
    HALF_BLOCK_M,
    HOME_JOINTS,
    TABLE_HEIGHT_M,
    TASK_APPROACH_AND_STACK,
    OpenArmMuJoCo,
)
from evoab.envs.protocol.contracts import Pose
from evoab.tools.gripper.pose import quaternion_multiply
from scripts.park4rua.paths import resolve_assets_root, resolve_repo_path
from scripts.park4rua.reachability import ReachabilityVoxelTable, build_fk_voxel_table

MODES = ("left_arm", "right_arm", "bimanual_front")


def _quat_from_z_yaw(yaw_rad: float) -> np.ndarray:
    half = 0.5 * yaw_rad
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=float)


def _world_to_base(point_world: np.ndarray, bx: float, by: float, byaw: float) -> np.ndarray:
    dx = point_world[0] - bx
    dy = point_world[1] - by
    c, s = math.cos(byaw), math.sin(byaw)
    return np.array([c * dx + s * dy, -s * dx + c * dy, point_world[2]], dtype=float)


def _collect_geom_groups(model: mujoco.MjModel) -> tuple[set[int], set[int], set[int], set[int]]:
    """Partition MuJoCo geom IDs into robot, left_arm, right_arm, and non-floor obstacles."""
    robot_geoms: set[int] = set()
    left_arm_geoms: set[int] = set()
    right_arm_geoms: set[int] = set()
    obstacle_geoms: set[int] = set()

    for gid in range(model.ngeom):
        if model.geom_contype[gid] == 0 and model.geom_conaffinity[gid] == 0:
            continue
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid])) or ""
        if gname == "floor" or bname in {"red", "blue"}:
            continue
        if bname == "world":
            obstacle_geoms.add(gid)
            continue
        robot_geoms.add(gid)
        if bname.startswith("openarm_left_"):
            left_arm_geoms.add(gid)
        elif bname.startswith("openarm_right_"):
            right_arm_geoms.add(gid)
    return robot_geoms, left_arm_geoms, right_arm_geoms, obstacle_geoms


def _check_mujoco_contacts(
    data: mujoco.MjData,
    robot_geoms: set[int],
    left_arm_geoms: set[int],
    right_arm_geoms: set[int],
    obstacle_geoms: set[int],
    *,
    penetration_tol_m: float = 0.002,
) -> tuple[bool, bool]:
    """Return (env_collision, inter_arm_collision) from current mj_forward contacts."""
    env_hit = False
    inter_arm_hit = False
    for idx in range(data.ncon):
        con = data.contact[idx]
        if con.dist > -penetration_tol_m:
            continue
        g1, g2 = int(con.geom1), int(con.geom2)
        if (g1 in robot_geoms and g2 in obstacle_geoms) or (g2 in robot_geoms and g1 in obstacle_geoms):
            env_hit = True
        if (g1 in left_arm_geoms and g2 in right_arm_geoms) or (g2 in left_arm_geoms and g1 in right_arm_geoms):
            inter_arm_hit = True
    return env_hit, inter_arm_hit


def _target_visible(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    target_world: np.ndarray,
    *,
    aspect: float = 640.0 / 480.0,
) -> bool:
    """Check whether target_world lies inside the head scene camera FOV and is unoccluded."""
    cam_pos = data.cam_xpos[cam_id]
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3)  # columns are +X right, +Y up, +Z backward (-view)
    rel_world = target_world - cam_pos
    rel_cam = cam_mat.T @ rel_world
    depth = float(-rel_cam[2])
    if depth <= 0.15 or depth > 3.5:
        return False
    fovy_rad = math.radians(float(model.cam_fovy[cam_id]))
    half_h = depth * math.tan(0.5 * fovy_rad)
    half_w = half_h * aspect
    if abs(float(rel_cam[0])) > 0.95 * half_w or abs(float(rel_cam[1])) > 0.95 * half_h:
        return False
    # Check ray occlusion from camera to slightly above target center.
    dist = float(np.linalg.norm(rel_world))
    ray_dir = rel_world / max(dist, 1e-9)
    geomid = np.array([-1], dtype=np.int32)
    hit = mujoco.mj_ray(model, data, cam_pos, ray_dir, None, 1, -1, geomid)
    if hit >= 0.0 and hit < dist - 0.06:
        return False
    return True


def _set_robot_pose(
    sim: OpenArmMuJoCo,
    bx: float,
    by: float,
    byaw: float,
    arm_q: dict[str, np.ndarray] | None = None,
) -> None:
    sim.data.joint("chassis_x").qpos[0] = bx
    sim.data.joint("chassis_y").qpos[0] = by
    sim.data.joint("chassis_yaw").qpos[0] = byaw
    for side in ARMS:
        q = HOME_JOINTS[side] if arm_q is None else arm_q[side]
        sim.data.qpos[sim.arms[side].qpos] = q
    mujoco.mj_forward(sim.model, sim.data)


def _solve_and_verify_mode_v2(
    sim: OpenArmMuJoCo,
    bx: float,
    by: float,
    byaw: float,
    target_world: np.ndarray,
    mode: str,
    base_quats: dict[str, tuple[float, float, float, float]],
    geom_groups: tuple[set[int], set[int], set[int], set[int]],
    *,
    bimanual_half_width_m: float = 0.09,
    pregrasp_dz_m: float = 0.08,
    lift_dz_m: float = 0.08,
) -> tuple[bool, str]:
    """Run V2 task-geometry check: pre-grasp -> grasp -> lift IK + self/inter-arm/env collisions."""
    robot_geoms, left_geoms, right_geoms, obstacle_geoms = geom_groups
    # Keep gripper yaw aligned with world table frame while preserving ergonomic downward pitch.
    yaw_comp = _quat_from_z_yaw(-byaw)

    if mode == "left_arm":
        sides = ("left",)
        grasp_world = {"left": target_world}
    elif mode == "right_arm":
        sides = ("right",)
        grasp_world = {"right": target_world}
    elif mode == "bimanual_front":
        sides = ("left", "right")
        grasp_world = {
            "left": target_world + np.array([0.0, bimanual_half_width_m, 0.0]),
            "right": target_world + np.array([0.0, -bimanual_half_width_m, 0.0]),
        }
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Fast physical arm-length pre-check in base_link before invoking iterative IK.
    for side in sides:
        shoulder = sim.ik.arms[side].offsets[0]
        p_base0 = _world_to_base(grasp_world[side], bx, by, byaw)
        if float(np.linalg.norm(p_base0 - shoulder)) > 0.85:
            return False, "ik_no_solution"

    # Build 3-stage waypoints (pre-grasp, grasp, lift) in base_link frame.
    stage_offsets = (pregrasp_dz_m, 0.0, lift_dz_m)
    current_q = {side: HOME_JOINTS[side].copy() for side in ARMS}

    for stage_idx, dz in enumerate(stage_offsets):
        for side in sides:
            p_world = grasp_world[side] + np.array([0.0, 0.0, dz])
            p_base = _world_to_base(p_world, bx, by, byaw)
            q_des = quaternion_multiply(yaw_comp, np.asarray(base_quats[side], dtype=float))
            q_des = q_des / max(float(np.linalg.norm(q_des)), 1e-9)
            target_pose = Pose(position=tuple(float(v) for v in p_base), quaternion=tuple(float(v) for v in q_des))
            solved = sim.ik.solve(side, target_pose, current_q[side], waypoint_index=stage_idx)
            if not isinstance(solved, np.ndarray):
                return False, solved.reason
            current_q[side] = solved

        _set_robot_pose(sim, bx, by, byaw, arm_q=current_q)
        env_hit, inter_arm_hit = _check_mujoco_contacts(
            sim.data, robot_geoms, left_geoms, right_geoms, obstacle_geoms
        )
        if inter_arm_hit:
            return False, "inter_arm_collision"
        if env_hit:
            return False, "env_collision"

    return True, "ok"


def _render_heatmap_png(
    out_path: Path,
    xs: np.ndarray,
    ys: np.ndarray,
    v1_best: dict[str, np.ndarray],
    v2_best: dict[str, np.ndarray],
    base_clear: np.ndarray,
    target_world: np.ndarray,
    stats: dict,
) -> None:
    """Render a crisp 3-panel (left_arm, right_arm, bimanual_front) V1-vs-V2 stance heatmap PNG."""
    cell = 16
    nx, ny = len(xs), len(ys)
    panel_w = nx * cell
    panel_h = ny * cell
    margin_x = 34
    margin_top = 56
    margin_bottom = 86
    gap = 28
    width = margin_x * 2 + 3 * panel_w + 2 * gap
    height = margin_top + panel_h + margin_bottom

    img = Image.new("RGB", (width, height), (248, 249, 251))
    draw = ImageDraw.Draw(img)

    # Color palette:
    # - base_collision: dark slate (70, 75, 85)
    # - neither V1 nor V2: light gray (228, 232, 238)
    # - V1 true & V2 true (true positive): emerald (38, 166, 91)
    # - V1 true & V2 false (false positive / arrived-but-inoperable): crimson-orange (231, 76, 60)
    # - V1 false & V2 true (V1 false negative / conservative FK): royal blue (52, 152, 219)
    c_coll = (72, 78, 88)
    c_none = (228, 232, 238)
    c_tp = (38, 166, 91)
    c_fp = (231, 76, 60)
    c_fn = (52, 152, 219)

    title = (
        f"Park4RUA Step 1: OpenArm 2.0 + FW-mini Stance Heatmap (max over yaw) | "
        f"Target=({target_world[0]:.2f}, {target_world[1]:.2f}, {target_world[2]:.2f})m"
    )
    draw.text((margin_x, 12), title, fill=(25, 28, 34))

    for p_idx, mode in enumerate(MODES):
        ox = margin_x + p_idx * (panel_w + gap)
        oy = margin_top
        mstat = stats["modes"][mode]
        subtitle = (
            f"{mode} | V1={mstat['v1_pass']}  V2={mstat['v2_pass']}  "
            f"FP(V1!V2)={mstat['v1_false_positive_rate']*100:.1f}%"
        )
        draw.text((ox, oy - 22), subtitle, fill=(30, 35, 45))

        for ix in range(nx):
            for iy in range(ny):
                # Plot +X to the right, +Y upward.
                px0 = ox + ix * cell
                py0 = oy + (ny - 1 - iy) * cell
                if not base_clear[ix, iy]:
                    color = c_coll
                elif v1_best[mode][ix, iy] and v2_best[mode][ix, iy]:
                    color = c_tp
                elif v1_best[mode][ix, iy] and not v2_best[mode][ix, iy]:
                    color = c_fp
                elif (not v1_best[mode][ix, iy]) and v2_best[mode][ix, iy]:
                    color = c_fn
                else:
                    color = c_none
                draw.rectangle([px0, py0, px0 + cell - 2, py0 + cell - 2], fill=color)

        # Draw panel border and axis bounds.
        draw.rectangle([ox - 1, oy - 1, ox + panel_w, oy + panel_h], outline=(110, 118, 130))
        draw.text((ox, oy + panel_h + 4), f"x:[{xs[0]:.2f},{xs[-1]:.2f}]m  y:[{ys[0]:.2f},{ys[-1]:.2f}]m", fill=(80, 86, 98))

        # Overlay table front edge (x = 0.18m) if within x bounds.
        if xs[0] <= 0.18 <= xs[-1]:
            fx = ox + int(round((0.18 - xs[0]) / max(xs[-1] - xs[0], 1e-6) * panel_w))
            draw.line([(fx, oy), (fx, oy + panel_h)], fill=(140, 90, 40), width=2)

    # Legend bar at bottom.
    ly = margin_top + panel_h + 34
    legend = [
        (c_tp, "V1 & V2 pass (True Positive)"),
        (c_fp, "V1 pass, V2 fail (Arrived-but-Inoperable FP)"),
        (c_fn, "V1 fail, V2 pass (V1 Conservative FN)"),
        (c_coll, "Home-posture / Base collision"),
        (c_none, "Unreachable / Out of FOV"),
    ]
    lx = margin_x
    for col, label in legend:
        draw.rectangle([lx, ly, lx + 14, ly + 14], fill=col, outline=(90, 95, 105))
        draw.text((lx + 20, ly + 1), label, fill=(30, 35, 45))
        lx += 20 + len(label) * 6 + 22
        if lx > width - 220:
            lx = margin_x
            ly += 22

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def run_experiment(args: argparse.Namespace) -> dict:
    t_start = time.time()
    out_dir = resolve_repo_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    voxel_cache = out_dir / "openarm_fk_voxels.npz"

    sim = OpenArmMuJoCo(
        resolve_assets_root(args.assets_root),
        "park4rua-step1",
        task=TASK_APPROACH_AND_STACK,
        seed=0,
        enable_depth=False,
    )
    chains = sim.ik.arms
    capsule_guards = sim.ik.capsule_guards

    if voxel_cache.is_file() and not args.rebuild_voxels:
        voxels = ReachabilityVoxelTable.load(voxel_cache)
    else:
        t_fk = time.time()
        voxels = build_fk_voxel_table(
            chains,
            capsule_guards,
            samples_per_arm=args.fk_samples,
            seed=0,
        )
        voxels.save(voxel_cache)
        print(f"[Step 1] Built V1 FK voxel table ({args.fk_samples} samples/arm) in {time.time() - t_fk:.1f}s", flush=True)

    # Relax single-step joint delta guard for one-shot tabletop stance feasibility
    # (real execution interpolates waypoints, whereas home->grasp spans > 1 rad in several joints).
    sim.ik.guards = IKGuards(
        max_joint_delta_rad=math.pi,
        min_jacobian_ratio=0.015,
    )

    geom_groups = _collect_geom_groups(sim.model)
    cam_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, "scene")
    base_quats = {side: sim.start_poses[side].quaternion for side in ARMS}
    target_world = np.array([args.target_x, args.target_y, args.target_z], dtype=float)

    xs = np.linspace(args.x_min, args.x_max, args.nx)
    ys = np.linspace(args.y_min, args.y_max, args.ny)
    yaws_deg = [float(v) for v in args.yaws_deg.split(",")]
    yaws = np.radians(yaws_deg)

    n_total = len(xs) * len(ys) * len(yaws)
    print(f"[Step 1] Evaluating {n_total} stances ({len(xs)}x{len(ys)}x{len(yaws)} yaws={yaws_deg})...", flush=True)

    v1_grid = {m: np.zeros((len(xs), len(ys), len(yaws)), dtype=bool) for m in MODES}
    v2_grid = {m: np.zeros((len(xs), len(ys), len(yaws)), dtype=bool) for m in MODES}
    clear_grid = np.zeros((len(xs), len(ys), len(yaws)), dtype=bool)
    vis_grid = np.zeros((len(xs), len(ys), len(yaws)), dtype=bool)
    v2_reasons = {m: Counter() for m in MODES}
    v1_fp_reasons = {m: Counter() for m in MODES}

    for ix, bx in enumerate(xs):
        for iy, by in enumerate(ys):
            for iz, byaw in enumerate(yaws):
                _set_robot_pose(sim, float(bx), float(by), float(byaw), arm_q=None)
                env_hit, _ = _check_mujoco_contacts(sim.data, *geom_groups)
                if env_hit:
                    continue
                clear_grid[ix, iy, iz] = True
                visible = _target_visible(sim.model, sim.data, cam_id, target_world)
                vis_grid[ix, iy, iz] = visible
                if not visible:
                    continue

                p_base = _world_to_base(target_world, float(bx), float(by), float(byaw))
                L, R, D, mu_L, mu_R = voxels.query(p_base)

                p_l_bi = _world_to_base(
                    target_world + np.array([0.0, args.bimanual_half_width_m, 0.0]), float(bx), float(by), float(byaw)
                )
                p_r_bi = _world_to_base(
                    target_world + np.array([0.0, -args.bimanual_half_width_m, 0.0]), float(bx), float(by), float(byaw)
                )
                L_bi, _, _, mu_L_bi, _ = voxels.query(p_l_bi)
                _, R_bi, _, _, mu_R_bi = voxels.query(p_r_bi)

                v1_pass = {
                    "left_arm": L and (mu_L >= args.min_manip),
                    "right_arm": R and (mu_R >= args.min_manip),
                    # Standard single-point overlap D OR paired left/right voxel reachability.
                    "bimanual_front": (D or (L_bi and R_bi)) and (mu_L_bi >= args.min_manip) and (mu_R_bi >= args.min_manip),
                }

                for mode in MODES:
                    v1_grid[mode][ix, iy, iz] = v1_pass[mode]
                    ok_v2, reason = _solve_and_verify_mode_v2(
                        sim,
                        float(bx),
                        float(by),
                        float(byaw),
                        target_world,
                        mode,
                        base_quats,
                        geom_groups,
                        bimanual_half_width_m=args.bimanual_half_width_m,
                    )
                    v2_grid[mode][ix, iy, iz] = ok_v2
                    v2_reasons[mode][reason] += 1
                    if v1_pass[mode] and not ok_v2:
                        v1_fp_reasons[mode][reason] += 1

    # Aggregate statistics.
    mode_stats = {}
    for mode in MODES:
        v1 = v1_grid[mode]
        v2 = v2_grid[mode]
        n_v1 = int(v1.sum())
        n_v2 = int(v2.sum())
        n_tp = int((v1 & v2).sum())
        n_fp = int((v1 & ~v2).sum())
        n_fn = int((~v1 & v2).sum())
        mode_stats[mode] = {
            "v1_pass": n_v1,
            "v2_pass": n_v2,
            "true_positive": n_tp,
            "v1_false_positive": n_fp,
            "v1_false_negative": n_fn,
            "v1_precision": round(n_tp / max(n_v1, 1), 4),
            "v1_recall": round(n_tp / max(n_v2, 1), 4),
            "v1_false_positive_rate": round(n_fp / max(n_v1, 1), 4),
            "v2_failure_breakdown_on_visible_clear": dict(v2_reasons[mode]),
            "v1_fp_failure_breakdown": dict(v1_fp_reasons[mode]),
        }

    # Mode separation metrics (proves why mode-conditioned parking is required).
    l2, r2, b2 = v2_grid["left_arm"], v2_grid["right_arm"], v2_grid["bimanual_front"]
    mode_separation = {
        "left_and_right_iou": round(float((l2 & r2).sum()) / max(float((l2 | r2).sum()), 1.0), 4),
        "left_valid_but_right_invalid_pct": round(float((l2 & ~r2).sum()) / max(float(l2.sum()), 1.0), 4),
        "right_valid_but_left_invalid_pct": round(float((r2 & ~l2).sum()) / max(float(r2.sum()), 1.0), 4),
        "single_arm_valid_but_bimanual_invalid_pct": round(
            float(((l2 | r2) & ~b2).sum()) / max(float((l2 | r2).sum()), 1.0), 4
        ),
        "bimanual_subset_of_left_and_right_pct": round(
            float((b2 & l2 & r2).sum()) / max(float(b2.sum()), 1.0), 4
        ),
    }

    summary = {
        "target_world_m": target_world.tolist(),
        "grid": {
            "x_range_m": [args.x_min, args.x_max, args.nx],
            "y_range_m": [args.y_min, args.y_max, args.ny],
            "yaws_deg": yaws_deg,
            "total_stances": n_total,
            "home_collision_free": int(clear_grid.sum()),
            "home_clear_and_visible": int(vis_grid.sum()),
        },
        "fk_voxels": {
            "samples_per_arm": voxels.samples_per_arm,
            "left_voxels": int(voxels.left_reachable.sum()),
            "right_voxels": int(voxels.right_reachable.sum()),
            "overlap_voxels": int(voxels.bimanual_overlap.sum()),
        },
        "modes": mode_stats,
        "mode_separation_v2": mode_separation,
        "elapsed_s": round(time.time() - t_start, 2),
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render max-over-yaw summary heatmap + yaw=0 slice.
    v1_any = {m: v1_grid[m].any(axis=2) for m in MODES}
    v2_any = {m: v2_grid[m].any(axis=2) for m in MODES}
    clear_any = clear_grid.any(axis=2)
    _render_heatmap_png(
        out_dir / "stance_heatmap_max_yaw.png",
        xs,
        ys,
        v1_any,
        v2_any,
        clear_any,
        target_world,
        summary,
    )
    if 0.0 in yaws_deg:
        z0 = yaws_deg.index(0.0)
        _render_heatmap_png(
            out_dir / "stance_heatmap_yaw0.png",
            xs,
            ys,
            {m: v1_grid[m][:, :, z0] for m in MODES},
            {m: v2_grid[m][:, :, z0] for m in MODES},
            clear_grid[:, :, z0],
            target_world,
            summary,
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", default="", help="Auto-resolved if empty (OPENARM_ASSETS_ROOT -> bundled assets)")
    parser.add_argument("--output-dir", default="outputs/park4rua/step1_stance_heatmap")
    parser.add_argument("--fk-samples", type=int, default=200_000)
    parser.add_argument("--rebuild-voxels", action="store_true")
    parser.add_argument("--min-manip", type=float, default=0.015)
    parser.add_argument("--bimanual-half-width-m", type=float, default=0.09)
    parser.add_argument("--target-x", type=float, default=0.36)
    parser.add_argument("--target-y", type=float, default=0.0)
    parser.add_argument("--target-z", type=float, default=TABLE_HEIGHT_M + 0.06)
    parser.add_argument("--x-min", type=float, default=-0.50)
    parser.add_argument("--x-max", type=float, default=0.15)
    parser.add_argument("--nx", type=int, default=21)
    parser.add_argument("--y-min", type=float, default=-0.60)
    parser.add_argument("--y-max", type=float, default=0.60)
    parser.add_argument("--ny", type=int, default=25)
    parser.add_argument("--yaws-deg", default="-30,-15,0,15,30")
    args = parser.parse_args()

    summary = run_experiment(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
