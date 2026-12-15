"""Rigorous physics, kinematics, sensor, terminal-gate & throughput audit for OpenArmParkingEnv."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw

from evoab.embody.openarm.fw_mini_can import GEAR_CRAB, GEAR_FOUR_WHEEL_STEER, GEAR_PARK
from scripts.park4rua.fw_mini_model import FWMiniDualGearController, FWMiniSimConfig
from scripts.park4rua.parking_env import OpenArmParkingEnv, ParkingEnvConfig
from scripts.park4rua.paths import resolve_assets_root, resolve_repo_path
from scripts.park4rua.scene_ir import (
    RoomSceneIR,
    build_cluttered_table_scene,
    build_l_blind_corner_scene,
    build_occupancy_grid,
    build_open_tabletop_scene,
    compute_geodesic_distance_map,
)
from scripts.park4rua.stance_heatmap import MODES, _world_to_base


def _audit_scene_ir_roundtrip() -> dict:
    for builder in (build_open_tabletop_scene, build_cluttered_table_scene, build_l_blind_corner_scene):
        s = builder()
        s2 = RoomSceneIR.from_json(s.to_json())
        assert s == s2, f"Scene IR JSON round-trip mismatch for {s.name}"
    return {"passed": True, "rooms_checked": 3}


def _audit_fw_mini_controller() -> dict:
    cfg = FWMiniSimConfig(gear_switch_pause_steps=3, min_gear_hold_steps=5, dwell_required_steps=5)
    ctrl = FWMiniDualGearController(cfg)

    # 1. Start in 4T4D: vy must be zeroed.
    r1 = ctrl.step(0.15, 0.002, 0.25, measured_body_vel=(0.0, 0.0, 0.0))
    assert r1.gear == GEAR_FOUR_WHEEL_STEER and r1.cmd_vy_mps == 0.0, f"Expected 4T4D with vy=0, got {r1}"

    # 2. Try switching to CRAB before min_gear_hold_steps=5 -> must be blocked by hysteresis.
    r2 = ctrl.step(0.0, 0.12, 0.0, measured_body_vel=(0.05, 0.0, 0.10))
    assert r2.gear == GEAR_FOUR_WHEEL_STEER and r2.gear_switch_blocked_by_hysteresis and r2.cmd_vy_mps == 0.0

    # Hold 4T4D until steps_in_active_gear >= 5.
    for _ in range(3):
        ctrl.step(0.10, 0.0, 0.10, measured_body_vel=(0.10, 0.0, 0.10))
    assert ctrl.steps_in_active_gear == 5

    # 3. Now switch to CRAB -> must spend exactly 3 steps in GEAR_PARK with dwell=0, then enter CRAB with wz=0.
    pause_steps = 0
    for _ in range(3):
        rp = ctrl.step(0.0, 0.12, 0.0, measured_body_vel=(0.0, 0.0, 0.0))
        assert rp.gear == GEAR_PARK and rp.is_gear_switching and rp.dwell_count == 0 and not rp.task_park_triggered
        assert rp.cmd_vx_mps == 0.0 and rp.cmd_vy_mps == 0.0 and rp.cmd_wz_radps == 0.0
        pause_steps += 1
    assert pause_steps == 3

    rc = ctrl.step(0.0, 0.12, 0.0, measured_body_vel=(0.0, 0.0, 0.0))
    assert rc.gear == GEAR_CRAB and rc.cmd_wz_radps == 0.0 and rc.cmd_vy_mps > 0.0

    # 4. Safety stop must reset dwell_count and lock GEAR_PARK.
    ctrl.dwell_count = 4
    rs = ctrl.step(0.0, 0.0, 0.0, measured_body_vel=(0.0, 0.0, 0.0), safety_stop=True)
    assert rs.gear == GEAR_PARK and rs.dwell_count == 0 and not rs.task_park_triggered

    # 5. Pure 4T4D mode must never enter CRAB.
    ctrl_4 = FWMiniDualGearController(FWMiniSimConfig(chassis_mode="pure_4t4d"))
    for _ in range(10):
        r4 = ctrl_4.step(0.0, 0.15, 0.0, measured_body_vel=(0.0, 0.0, 0.0))
        assert r4.gear != GEAR_CRAB and r4.cmd_vy_mps == 0.0

    return {"passed": True, "gear_switches": ctrl.total_gear_switches, "pause_steps": ctrl.total_pause_steps}


def _audit_ray_sensor(env: OpenArmParkingEnv) -> dict:
    # Place robot at (-0.50, 0.0, 0.0) facing the table directly (table front edge x=0.18, east wall x=1.10).
    env.reset(options={"mode": "bimanual_front", "start_pose": (-0.50, 0.0, 0.0)})
    ray_low, ray_high = env._cast_dual_layer_rays()
    mid = len(ray_low) // 2
    center_low = float(0.5 * (ray_low[mid - 1] + ray_low[mid]))
    center_high = float(0.5 * (ray_high[mid - 1] + ray_high[mid]))
    # Ray origin is bx + 0.06 = -0.44 m:
    # - High ray (z=0.60 m) should hit table front edge at x=0.18 -> expected ~0.62 m.
    # - Low ray (z=0.16 m) shoots cleanly under table top between front legs (y=+-0.42) to east wall x=1.10 -> expected ~1.54 m.
    err_high = abs(center_high - 0.62)
    err_low = abs(center_low - 1.54)
    min_any = float(min(np.min(ray_low), np.min(ray_high)))
    assert err_high < 0.03, f"High ray failed to hit table edge: got {center_high:.3f}m, expected ~0.62m"
    assert err_low < 0.05, f"Low ray failed to clear under table to east wall: got {center_low:.3f}m, expected ~1.54m"
    assert min_any > 0.45, f"Suspected ray self-hit on robot geometry: min_ray={min_any:.3f}m"
    return {
        "passed": True,
        "center_ray_high_m": round(center_high, 4),
        "expected_high_m": 0.62,
        "center_ray_low_m": round(center_low, 4),
        "expected_low_m": 1.54,
        "min_ray_any_m": round(min_any, 4),
    }


def _audit_timestep_equivalence(scene: RoomSceneIR) -> dict:
    # Compare 25-step multi-gear motion between sim_timestep=0.002 and sim_timestep=0.005.
    seq = [np.array([0.8, 0.0, 0.4])] * 8 + [np.array([0.0, 0.8, 0.0])] * 10 + [np.array([0.0, 0.0, 0.0])] * 7
    poses = {}
    for dt in (0.002, 0.005):
        cfg = ParkingEnvConfig(sim_timestep=dt, target_init_xy_noise_m=0.0, target_init_z_noise_m=0.0)
        e = OpenArmParkingEnv(scene, cfg, seed=0)
        e.reset(options={"mode": "bimanual_front", "start_pose": (-1.75, -1.45, math.radians(85.0))})
        for a in seq:
            _, _, term, trunc, info = e.step(a)
            assert not term and not trunc, f"Unexpected early end during dt equivalence test: {info['outcome']}"
        poses[dt] = e._base_pose()
    p2, p5 = poses[0.002], poses[0.005]
    pos_diff = math.hypot(p2[0] - p5[0], p2[1] - p5[1])
    yaw_diff = abs(p2[2] - p5[2])
    assert pos_diff < 0.015 and yaw_diff < 0.02, f"Timestep mismatch too large: pos={pos_diff:.4f}m yaw={yaw_diff:.4f}rad"
    return {
        "passed": True,
        "pose_dt_002": [round(v, 4) for v in p2],
        "pose_dt_005": [round(v, 4) for v in p5],
        "pos_diff_m": round(pos_diff, 5),
        "yaw_diff_rad": round(yaw_diff, 5),
    }


def _audit_collision_timeout_and_v1_v2_gate(env: OpenArmParkingEnv) -> dict:
    # 1. Collision termination (drive straight into west wall from near x=-2.05).
    env.reset(options={"mode": "bimanual_front", "start_pose": (-2.02, -1.50, math.pi)})
    hit_info = None
    for _ in range(40):
        _, r, term, trunc, info = env.step(np.array([1.0, 0.0, 0.0], dtype=np.float32))
        if term:
            hit_info = (r, term, trunc, info)
            break
    assert hit_info is not None and hit_info[1] and not hit_info[2] and hit_info[3]["collision"]

    # 2. Timeout truncation (oscillate slowly in open space so dwell never triggers).
    short_cfg = ParkingEnvConfig(max_steps=15, target_init_xy_noise_m=0.0, target_init_z_noise_m=0.0)
    short_env = OpenArmParkingEnv(env.scene_ir, short_cfg, seed=0)
    short_env.reset(options={"mode": "bimanual_front", "start_pose": (-1.75, -1.55, 0.0)})
    trunc_info = None
    for i in range(20):
        act = np.array([0.4 if i % 2 == 0 else -0.4, 0.0, 0.0], dtype=np.float32)
        _, _, term, trunc, info = short_env.step(act)
        if trunc:
            trunc_info = (term, trunc, info)
            break
    assert trunc_info is not None and not trunc_info[0] and trunc_info[1] and trunc_info[2]["outcome"] == "timeout"

    # 3. Positive V1->V2 terminal gate: dwell directly at a verified V2 goal stance.
    goal = env.libraries["bimanual_front"].v2_goals[0]
    env.reset(options={"mode": "bimanual_front", "start_pose": (float(goal[0]), float(goal[1]), float(goal[2]))})
    succ_info = None
    for _ in range(10):
        _, r, term, trunc, info = env.step(np.zeros(3, dtype=np.float32))
        if term:
            succ_info = (r, term, trunc, info)
            break
    assert succ_info is not None and succ_info[0] == 1.0 and succ_info[3]["parked"] and succ_info[3]["v2_check"] == "ok"

    # 4. Negative Red-Halo test: find a stance that passes V1 FK + visible, yet fails V2 IK.
    red_halo_pose = None
    for bx in np.linspace(-0.25, 0.05, 13):
        for by in np.linspace(-0.25, 0.25, 13):
            env._set_state(float(bx), float(by), 0.0)
            from scripts.park4rua.stance_heatmap import _check_mujoco_contacts
            hit, _ = _check_mujoco_contacts(env.data, *env.geom_groups)
            if hit or not env._is_target_visible():
                continue
            p_base = _world_to_base(env.target_world, float(bx), float(by), 0.0)
            v1_ok, _, _ = env._check_v1_coarse(p_base, "bimanual_front")
            if not v1_ok:
                continue
            v2_ok, reason = env._check_v2_fine_at_current_pose("bimanual_front")
            if not v2_ok:
                red_halo_pose = (float(bx), float(by), 0.0, reason)
                break
        if red_halo_pose is not None:
            break
    assert red_halo_pose is not None, "Could not locate a V1-true / V2-false red-halo stance for negative check"

    env.reset(options={"mode": "bimanual_front", "start_pose": red_halo_pose[:3]})
    saw_failed_park = None
    for _ in range(8):
        _, r, term, trunc, info = env.step(np.zeros(3, dtype=np.float32))
        assert not term and r == 0.0, f"Red-halo stance falsely terminated or rewarded: r={r}, info={info}"
        if info["park_attempt_failed"] is not None:
            saw_failed_park = info["park_attempt_failed"]
            assert info["dwell_count"] == 0
    assert saw_failed_park is not None, "Red-halo dwell did not report park_attempt_failed"

    return {
        "passed": True,
        "collision_detected": True,
        "timeout_truncated": True,
        "positive_v2_goal_reward": succ_info[0],
        "negative_red_halo_pose": [round(v, 3) for v in red_halo_pose[:3]],
        "negative_red_halo_rejected_reason": saw_failed_park,
    }


def _render_room_audit_png(env: OpenArmParkingEnv, out_path: Path) -> None:
    """Render top-down room diagnostic map: obstacles, geodesic distance, V2 goals, natural starts."""
    grid = env.occ_grid
    nx, ny = grid.shape
    scale = 6
    w, h = nx * scale, ny * scale
    pad_top, pad_bot, pad_x = 42, 46, 20
    img = Image.new("RGB", (w + 2 * pad_x, h + pad_top + pad_bot), (248, 249, 251))
    draw = ImageDraw.Draw(img)

    geo = env.libraries["bimanual_front"].geodesic_map
    finite = geo[np.isfinite(geo)]
    g_max = float(np.max(finite)) if len(finite) > 0 else 1.0

    for ix in range(nx):
        for iy in range(ny):
            px0 = pad_x + ix * scale
            py0 = pad_top + (ny - 1 - iy) * scale
            if grid.occupied[ix, iy]:
                col = (95, 102, 114)
            elif np.isfinite(geo[ix, iy]):
                t = min(1.0, float(geo[ix, iy]) / max(g_max, 1e-6))
                col = (int(220 + 25 * t), int(244 - 38 * t), int(235 - 50 * t))
            else:
                col = (210, 214, 220)
            draw.rectangle([px0, py0, px0 + scale - 1, py0 + scale - 1], fill=col)

    def _xy_to_px(x: float, y: float) -> tuple[int, int]:
        fx = (x - grid.x_min) / grid.resolution_m
        fy = (y - grid.y_min) / grid.resolution_m
        return int(round(pad_x + fx * scale)), int(round(pad_top + (ny - fy) * scale))

    # Draw exact obstacle rectangles (uninflated).
    for obs in env.scene_ir.obstacles:
        if obs.category == "wall":
            continue
        cx, cy = obs.pos[0], obs.pos[1]
        hx, hy = obs.half_size[0], obs.half_size[1]
        c, s = math.cos(obs.yaw_rad), math.sin(obs.yaw_rad)
        corners = [
            _xy_to_px(cx + c * sx - s * sy, cy + s * sx + c * sy)
            for sx, sy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
        ]
        fill = (165, 125, 85) if obs.category == "table_top" else (55, 60, 70)
        draw.polygon(corners, fill=fill, outline=(25, 28, 34))

    # Overlay V2 goals by mode.
    mode_colors = {
        "left_arm": (46, 134, 193),
        "right_arm": (155, 89, 182),
        "bimanual_front": (39, 174, 96),
    }
    for mode in MODES:
        col = mode_colors[mode]
        for gx, gy, _ in env.libraries[mode].v2_goals:
            px, py = _xy_to_px(float(gx), float(gy))
            draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=col)

    # Target marker.
    tx, ty = _xy_to_px(float(env.target_world[0]), float(env.target_world[1]))
    draw.rectangle([tx - 4, ty - 4, tx + 4, ty + 4], fill=(220, 40, 35), outline=(255, 255, 255))

    # Natural start poses with heading arrows.
    for sx, sy, syaw in env.scene_ir.natural_starts:
        px, py = _xy_to_px(sx, sy)
        ex, ey = _xy_to_px(sx + 0.28 * math.cos(syaw), sy + 0.28 * math.sin(syaw))
        draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(243, 156, 18), outline=(30, 30, 30))
        draw.line([(px, py), (ex, ey)], fill=(30, 30, 30), width=2)

    draw.text(
        (pad_x, 12),
        f"Room Audit: {env.scene_ir.name} | corridor={env.scene_ir.corridor_width_m:.2f}m | max_geo={g_max:.2f}m",
        fill=(25, 28, 34),
    )
    draw.text(
        (pad_x, pad_top + h + 12),
        "Blue=left_arm V2 | Purple=right_arm V2 | Green=bimanual V2 | Red=target | Orange=natural starts",
        fill=(40, 44, 52),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def _audit_anti_degeneracy(env: OpenArmParkingEnv) -> dict:
    """Verify Band 0 cannot win by sitting still AND modest actions move without deadband freeze."""
    # 1. Zero-motion sit-still test across Band 0 poses for every mode.
    free_wins = 0
    checked = 0
    for mode in MODES:
        b0 = env.libraries[mode].buckets[0]
        assert len(b0) >= 50, f"Band 0 too sparse for {mode}: {len(b0)}"
        for row in b0[:15]:
            env.reset(options={"mode": mode, "start_pose": (float(row[0]), float(row[1]), float(row[2]))})
            for _ in range(5):
                _, _, term, _, info = env.step(np.zeros(3, dtype=np.float32))
                if term and info["success"]:
                    free_wins += 1
                    break
            checked += 1
    assert free_wins == 0, f"Band 0 allowed {free_wins}/{checked} sit-still free wins!"

    # 2. Modest action (0.25) must move cleanly EVEN IF park_intent=+1.0 is spammed far outside V1 mask.
    env.reset(options={"mode": "bimanual_front", "start_pose": (-1.70, -0.75, 0.0)})
    x0, y0, _ = env._base_pose()
    far_park_fails = 0
    for _ in range(10):
        _, _, _, _, step_info = env.step(np.array([0.25, 0.0, 0.0, 1.0], dtype=np.float32))
        if step_info["park_attempt_failed"] is not None:
            far_park_fails += 1
    x1, y1, _ = env._base_pose()
    disp = math.hypot(x1 - x0, y1 - y0)
    assert disp > 0.04, f"Action 0.25 froze inside deadband or V1 gate failed: disp={disp:.4f}m"
    assert far_park_fails == 0, f"V1 mask gate failed to suppress far-range park spam: fails={far_park_fails}"

    # 3. With park intent (mu=[0, 0, 0, +0.7]) under Gaussian exploration noise std=0.45 at an interior V2 goal,
    # explicit park_intent braking must reliably complete V2 park without being killed by velocity noise.
    goals = env.libraries["left_arm"].v2_goals
    goal = goals[len(goals) // 2]
    rng = np.random.default_rng(7)
    env.reset(options={"mode": "left_arm", "start_pose": (float(goal[0]), float(goal[1]), float(goal[2]))})
    dwell_steps = None
    for st in range(1, 31):
        act = rng.normal([0.0, 0.0, 0.0, 0.7], 0.45).astype(np.float32)
        _, r, term, _, info = env.step(act)
        if term and info["success"] and r >= 0.9:
            dwell_steps = st
            break
    assert dwell_steps is not None, "Noisy park-intent policy could not complete V2 park within 30 steps"

    return {
        "passed": True,
        "band0_checked": checked,
        "band0_sit_still_free_wins": free_wins,
        "action_025_10step_disp_m": round(disp, 4),
        "stochastic_dwell_steps_at_goal": dwell_steps,
    }


def _benchmark_throughput(env: OpenArmParkingEnv, n_steps: int = 500) -> dict:
    rng = np.random.default_rng(42)
    env.reset(options={"mode": "bimanual_front", "start_mode": "uniform_library"})
    t0 = time.perf_counter()
    resets = 0
    for _ in range(n_steps):
        act = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
        _, _, term, trunc, _ = env.step(act)
        if term or trunc:
            env.reset(options={"start_mode": "uniform_library"})
            resets += 1
    elapsed = time.perf_counter() - t0
    sps = n_steps / max(elapsed, 1e-9)
    return {
        "steps": n_steps,
        "resets": resets,
        "elapsed_s": round(elapsed, 3),
        "control_steps_per_sec_1core": round(sps, 1),
        "est_minutes_for_1M_steps_8cores": round(1_000_000 / max(sps * 8.0, 1.0) / 60.0, 1),
    }


def _audit_shortcut_and_pbrs(cluttered_env: OpenArmParkingEnv) -> dict:
    """Verify Scene B inflation-radius switch (0.22/0.25 shortcut vs 0.28/0.32 north detour),
    3D MuJoCo collision-free traverse, 3-stage traversal state machine, and jump-free PBRS."""
    sc = cluttered_env.scene_ir
    bfs_by_r = {}
    for r_inf in (0.22, 0.25, 0.28, 0.32):
        grid = build_occupancy_grid(sc, resolution_m=0.05, inflate_radius_m=r_inf)
        geo = compute_geodesic_distance_map(grid, [(-0.20, 0.0)])
        cur = grid.xy_to_ij(*sc.natural_starts[0][:2])
        assert cur is not None and math.isfinite(geo[cur]), f"NW start disconnected at r_inf={r_inf}"
        d0 = float(geo[cur])
        path = []
        for _ in range(250):
            if cur is None or not math.isfinite(geo[cur]) or geo[cur] <= 0.05:
                break
            x, y = grid.ij_to_xy(*cur)
            path.append((x, y))
            best, bd = None, float(geo[cur])
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    if ox == 0 and oy == 0:
                        continue
                    ni, nj = cur[0] + ox, cur[1] + oy
                    if 0 <= ni < grid.shape[0] and 0 <= nj < grid.shape[1] and geo[ni, nj] < bd:
                        bd = float(geo[ni, nj])
                        best = (ni, nj)
            if best is None:
                break
            cur = best
        in_gap = any((-1.28 <= x <= -0.84 and 0.20 <= y <= 0.70) for x, y in path)
        north = any((y > 1.25 and -0.95 <= x <= -0.35) for x, y in path)
        bfs_by_r[f"{r_inf:.2f}"] = {"geo_m": round(d0, 2), "in_gap": in_gap, "north_detour": north}

    assert bfs_by_r["0.22"]["in_gap"] and bfs_by_r["0.25"]["in_gap"], f"Expected shortcut at r<=0.25: {bfs_by_r}"
    assert (not bfs_by_r["0.28"]["in_gap"]) and bfs_by_r["0.28"]["north_detour"], f"Expected north detour at r=0.28: {bfs_by_r}"
    assert (not bfs_by_r["0.32"]["in_gap"]) and bfs_by_r["0.32"]["north_detour"], f"Expected north detour at r=0.32: {bfs_by_r}"

    # Verify full 25-point 3D MuJoCo traverse + 3-stage traversal state machine + jump-free PBRS conservation.
    from scripts.park4rua.stance_heatmap import _check_mujoco_contacts
    cluttered_env.reset(options={"mode": "bimanual_front", "start_pose": (-1.45, 0.85, math.radians(-135.0))})
    mx, my = float(sc.metadata["gap_center_x"]), float(sc.metadata["gap_center_y"])
    dx, dy = -0.70 - (-1.45), 0.81 - 0.09
    L = math.hypot(dx, dy)
    prev_d, _ = cluttered_env._reward_geodesic_distance(-1.45, 0.85, "bimanual_front")
    max_jump = 0.0
    max_abs_pbrs = 0.0
    pbrs_clipped_steps = 0
    hits = 0
    for t in np.linspace(-0.55, 0.55, 25):
        x = mx + t * (dy / L)
        y = my + t * (-dx / L)
        cluttered_env._set_state(float(x), float(y), math.radians(-135.0))
        h, _ = _check_mujoco_contacts(cluttered_env.data, *cluttered_env.geom_groups)
        if h:
            hits += 1
        cluttered_env._update_gap_traversal(float(x), float(y))
        cur_d, _ = cluttered_env._reward_geodesic_distance(float(x), float(y), "bimanual_front", hold_fallback=prev_d)
        raw_pbrs = cluttered_env.config.pbrs_gamma * (-cluttered_env.config.geodesic_progress_weight * cur_d) - (
            -cluttered_env.config.geodesic_progress_weight * prev_d
        )
        max_abs_pbrs = max(max_abs_pbrs, abs(raw_pbrs))
        if abs(raw_pbrs) > cluttered_env.config.pbrs_clip:
            pbrs_clipped_steps += 1
        if not cluttered_env.gap_traversed:
            max_jump = max(max_jump, abs(cur_d - prev_d))
        prev_d = cur_d
    assert hits == 0, f"3D MuJoCo squeeze traverse had {hits}/25 hits!"
    assert cluttered_env.gap_saw_pre and cluttered_env.gap_attempted and cluttered_env.gap_traversed
    assert pbrs_clipped_steps == 0, f"B5 PBRS clip ({cluttered_env.config.pbrs_clip}) truncated shortcut exit ({max_abs_pbrs:.3f})!"

    # Verify 3D SE(2) reverse-expanded SGS library populates the squeeze throat and routes NW start through the gap.
    throat_by_mode = {}
    nw_se2_vs_2d = {}
    nw_x, nw_y, nw_yaw = sc.natural_starts[0]
    for mode in MODES:
        lib = cluttered_env.libraries[mode]
        counts = []
        for b in lib.buckets:
            if len(b) == 0:
                counts.append(0)
                continue
            rx, ry = b[:, 0] - mx, b[:, 1] - my
            s_lat = 0.7214 * rx + 0.6925 * ry
            s_trav = 0.6925 * rx - 0.7214 * ry
            counts.append(int(np.sum((np.abs(s_trav) <= 0.25) & (np.abs(s_lat) <= 0.34))))
        throat_by_mode[mode] = counts
        assert sum(counts) >= 8, f"3D SE(2) SGS library under-populated squeeze throat for {mode}: {counts}"
        d_se2 = cluttered_env._geodesic_distance(nw_x, nw_y, mode, byaw=nw_yaw)
        d_2d, _ = cluttered_env._reward_geodesic_distance(nw_x, nw_y, mode)
        nw_se2_vs_2d[mode] = {"se2_3d_m": round(d_se2, 2), "geo_2d_r028_m": round(d_2d, 2)}
        assert d_se2 < d_2d - 0.35, f"3D SE(2) distance did not find shortcut for {mode}: se2={d_se2:.2f} vs 2d={d_2d:.2f}"

    return {
        "passed": True,
        "bfs_by_inflate_radius": bfs_by_r,
        "3d_traverse_hits": hits,
        "traversal_state_machine_triggered": True,
        "max_pre_exit_geo_jump_m": round(max_jump, 4),
        "max_abs_pbrs_step": round(max_abs_pbrs, 4),
        "pbrs_clipped_steps": pbrs_clipped_steps,
        "sgs_throat_counts_by_mode": throat_by_mode,
        "nw_start_se2_vs_2d_m": nw_se2_vs_2d,
    }


def main() -> None:
    out_dir = resolve_repo_path("outputs/park4rua/env_audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"resolved_assets_root": str(resolve_assets_root())}

    report["scene_ir_roundtrip"] = _audit_scene_ir_roundtrip()
    report["fw_mini_controller"] = _audit_fw_mini_controller()

    rooms = [build_open_tabletop_scene(), build_cluttered_table_scene(), build_l_blind_corner_scene()]
    report["rooms"] = {}
    envs: dict[str, OpenArmParkingEnv] = {}
    for scene in rooms:
        t0 = time.perf_counter()
        cfg = ParkingEnvConfig(target_init_xy_noise_m=0.0, target_init_z_noise_m=0.0)
        env = OpenArmParkingEnv(scene, cfg, seed=0)
        envs[scene.name] = env
        init_s = time.perf_counter() - t0

        nat_checks = []
        for sx, sy, syaw in scene.natural_starts:
            env._set_state(sx, sy, syaw)
            from scripts.park4rua.stance_heatmap import _check_mujoco_contacts
            hit, _ = _check_mujoco_contacts(env.data, *env.geom_groups)
            gd = env._geodesic_distance(sx, sy, "bimanual_front", byaw=syaw)
            gd_2d, _ = env._reward_geodesic_distance(sx, sy, "bimanual_front")
            nat_checks.append(
                {
                    "pose": [round(sx, 2), round(sy, 2), round(math.degrees(syaw), 1)],
                    "collision": hit,
                    "se2_3d_bimanual_m": round(gd, 2),
                    "geo_2d_r028_bimanual_m": round(gd_2d, 2),
                }
            )
            assert not hit, f"Natural start {(sx, sy, syaw)} in {scene.name} is in collision!"

        lib_stats = {}
        for mode in MODES:
            lib = env.libraries[mode]
            lib_stats[mode] = {
                "v1_candidates": lib.v1_candidate_count,
                "v2_verified_goals": int(len(lib.v2_goals)),
                "bucket_counts": [int(len(b)) for b in lib.buckets],
            }

        _render_room_audit_png(env, out_dir / f"{scene.name}_audit.png")
        report["rooms"][scene.name] = {
            "init_and_library_s": round(init_s, 2),
            "actor_obs_dim": env.actor_obs_dim,
            "critic_obs_dim": env.critic_obs_dim,
            "natural_starts": nat_checks,
            "libraries": lib_stats,
        }

    blind_env = envs["l_blind_corner"]
    cluttered_env = envs["cluttered_table_approach"]
    report["ray_sensor"] = _audit_ray_sensor(blind_env)
    report["timestep_equivalence_002_vs_005"] = _audit_timestep_equivalence(blind_env.scene_ir)
    report["collision_timeout_v1v2_gate"] = _audit_collision_timeout_and_v1_v2_gate(blind_env)
    report["anti_degeneracy"] = _audit_anti_degeneracy(blind_env)
    report["shortcut_and_pbrs"] = _audit_shortcut_and_pbrs(cluttered_env)
    report["throughput"] = _benchmark_throughput(cluttered_env, n_steps=500)

    (out_dir / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
