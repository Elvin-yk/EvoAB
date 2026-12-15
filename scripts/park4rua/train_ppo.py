"""Vectorized Asymmetric Actor-Critic PPO trainer & evaluator for Park4RUA Kill Test & Phase 0/1.

Key guarantees:
- Exact Gymnasium timeout-truncation value bootstrapping in GAE (uses pre-reset final_critic_obs)
- Unified collision penalty & gear regularization across B5, B7, and P (only shaping differs)
- Strict PBRS option for B5 + configurable reward inflation radius for inflation-radius ablation
- Full 3-stage shortcut traversal accounting (pre -> inside -> post -> successful park)
- Periodic fixed-seed evaluation with Best Checkpoint saving + PPO diagnostics (KL, EV, ClipFrac).
"""

from __future__ import annotations

import os

# Must be set BEFORE importing numpy/torch so BLAS/OpenMP pools never fight multiprocessing workers.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
from torch.distributions import Normal

from scripts.park4rua.fw_mini_model import FWMiniSimConfig
from scripts.park4rua.parking_env import (
    OpenArmParkingEnv,
    ParkingEnvConfig,
    RewardMode,
    StartSamplingMode,
)
from scripts.park4rua.paths import resolve_assets_root, resolve_repo_path
from scripts.park4rua.vec_worker import SubprocParkingVecEnv, make_scene


class RunningMeanStd:
    """Welford online observation normalizer saved with checkpoints."""

    def __init__(self, dim: int, clip: float = 10.0) -> None:
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4
        self.clip = clip

    def update(self, batch: np.ndarray) -> None:
        arr = np.asarray(batch, dtype=np.float64)
        b_mean = arr.mean(axis=0)
        b_var = arr.var(axis=0)
        b_count = arr.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_count
        new_mean = self.mean + delta * (b_count / tot)
        m_a = self.var * self.count
        m_b = b_var * b_count
        m2 = m_a + m_b + np.square(delta) * (self.count * b_count / tot)
        self.mean = new_mean
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x: np.ndarray) -> np.ndarray:
        norm = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(norm, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": float(self.count), "clip": self.clip}

    @classmethod
    def from_state_dict(cls, d: dict[str, Any]) -> RunningMeanStd:
        obj = cls(len(d["mean"]), clip=float(d.get("clip", 10.0)))
        obj.mean = np.asarray(d["mean"], dtype=np.float64)
        obj.var = np.asarray(d["var"], dtype=np.float64)
        obj.count = float(d["count"])
        return obj


def _ortho_init(layer: nn.Linear, std: float = math.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class AsymmetricActorCritic(nn.Module):
    """Asymmetric MLP Actor-Critic (Actor uses 89-d local obs; Critic uses 96-d privileged obs)."""

    def __init__(self, actor_dim: int, critic_dim: int, action_dim: int = 4, hidden: int = 256) -> None:
        super().__init__()
        self.actor_net = nn.Sequential(
            _ortho_init(nn.Linear(actor_dim, hidden)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
        )
        self.actor_mean = _ortho_init(nn.Linear(hidden, action_dim), std=0.1)
        self.actor_logstd = nn.Parameter(torch.full((1, action_dim), -0.8))

        self.critic_net = nn.Sequential(
            _ortho_init(nn.Linear(critic_dim, hidden)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden, 1), std=1.0),
        )

    def get_value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic_net(critic_obs).squeeze(-1)

    def get_action_and_value(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(self.actor_net(actor_obs))
        logstd = torch.clamp(self.actor_logstd, -2.0, 0.5)
        std = torch.exp(logstd).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.get_value(critic_obs)
        return action, log_prob, entropy, value


def _summarize_eval_episodes(eps: list[dict[str, Any]], modes: tuple[str, ...]) -> dict[str, Any]:
    n = max(len(eps), 1)
    by_mode = {}
    for m in modes:
        me = [e for e in eps if e["mode"] == m]
        nm = max(len(me), 1)
        by_mode[m] = {
            "n": len(me),
            "sr_v2": round(sum(e["success"] for e in me) / nm, 4),
            "first_park_sr": round(sum(e["first_park_success"] for e in me) / nm, 4),
            "collision_rate": round(sum(e["collision"] for e in me) / nm, 4),
            "mean_steps": round(float(np.mean([e["steps"] for e in me])) if me else 0.0, 1),
            "mean_path_m": round(float(np.mean([e["path_length_m"] for e in me])) if me else 0.0, 3),
            "mean_gear_switches": round(float(np.mean([e["gear_switches"] for e in me])) if me else 0.0, 2),
            "shortcut_traversal_rate": round(sum(e["gap_traversed"] for e in me) / nm, 4),
            "shortcut_success_rate": round(sum(e["shortcut_success"] for e in me) / nm, 4),
        }
    succ_eps = [e for e in eps if e["success"]]
    gap_att = [e for e in eps if e["gap_attempted"]]
    return {
        "n": len(eps),
        "sr_v2": round(sum(e["success"] for e in eps) / n, 4),
        "first_park_sr": round(sum(e["first_park_success"] for e in eps) / n, 4),
        "collision_rate": round(sum(e["collision"] for e in eps) / n, 4),
        "timeout_rate": round(sum(e["outcome"] == "timeout" for e in eps) / n, 4),
        "mean_steps_all": round(float(np.mean([e["steps"] for e in eps])), 1),
        "mean_steps_success": round(float(np.mean([e["steps"] for e in succ_eps])), 1) if succ_eps else None,
        "mean_path_m_all": round(float(np.mean([e["path_length_m"] for e in eps])), 3),
        "mean_path_m_success": round(float(np.mean([e["path_length_m"] for e in succ_eps])), 3) if succ_eps else None,
        "mean_min_clearance_m": round(float(np.mean([e["min_clearance_m"] for e in eps])), 3),
        "mean_gear_switches": round(float(np.mean([e["gear_switches"] for e in eps])), 2),
        "mean_pause_steps": round(float(np.mean([e["pause_steps"] for e in eps])), 2),
        "mean_park_fails": round(float(np.mean([e["park_fails"] for e in eps])), 2),
        "gap_attempt_rate": round(len(gap_att) / n, 4),
        "gap_attempt_collision_rate": round(sum(e["collision"] for e in gap_att) / max(len(gap_att), 1), 4),
        "shortcut_traversal_rate": round(sum(e["gap_traversed"] for e in eps) / n, 4),
        "shortcut_success_rate": round(sum(e["shortcut_success"] for e in eps) / n, 4),
        "shortcut_success_count": sum(e["shortcut_success"] for e in eps),
        "mean_geo_fallback_steps": round(float(np.mean([e["geo_fallback_steps"] for e in eps])), 2),
        "by_mode": by_mode,
    }


def _extract_actor_numpy_weights(
    model: AsymmetricActorCritic, actor_rms: RunningMeanStd
) -> dict[str, np.ndarray]:
    """Snapshot actor MLP weights & obs normalizer as compact float32 NumPy arrays for parallel worker eval."""
    lin1 = model.actor_net[0]
    lin2 = model.actor_net[2]
    assert isinstance(lin1, nn.Linear) and isinstance(lin2, nn.Linear)
    return {
        "w1": lin1.weight.detach().cpu().numpy().astype(np.float32, copy=True),
        "b1": lin1.bias.detach().cpu().numpy().astype(np.float32, copy=True),
        "w2": lin2.weight.detach().cpu().numpy().astype(np.float32, copy=True),
        "b2": lin2.bias.detach().cpu().numpy().astype(np.float32, copy=True),
        "w_out": model.actor_mean.weight.detach().cpu().numpy().astype(np.float32, copy=True),
        "b_out": model.actor_mean.bias.detach().cpu().numpy().astype(np.float32, copy=True),
        "rms_mean": actor_rms.mean.astype(np.float32, copy=True),
        "rms_inv_std": (1.0 / np.sqrt(actor_rms.var + 1e-8)).astype(np.float32, copy=True),
        "rms_clip": np.float32(actor_rms.clip),
    }


@torch.no_grad()
def evaluate_checkpoint(
    model: AsymmetricActorCritic,
    actor_rms: RunningMeanStd,
    vec_env: SubprocParkingVecEnv,
    ref_env: OpenArmParkingEnv,
    env_cfg: ParkingEnvConfig,
    *,
    natural_repeats: int = 3,
    eval_lib_episodes_per_mode: int = 15,
    eval_seed: int = 9001,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Paired deterministic evaluation parallelized across all worker processes (exact uncached V2 IK)."""
    model.eval()
    scene = ref_env.scene_ir
    weights = _extract_actor_numpy_weights(model, actor_rms)

    natural_specs: list[tuple[str, tuple[float, float, float], int]] = []
    # Fixed paired perturbations around natural starts (default: 4 starts x 3 modes x 4 repeats = 48 paired episodes).
    pert_rng = np.random.default_rng(eval_seed)
    ep_counter = 0
    for r_idx in range(natural_repeats):
        for sp in scene.natural_starts:
            dx = 0.0 if r_idx == 0 else float(pert_rng.uniform(-0.08, 0.08))
            dy = 0.0 if r_idx == 0 else float(pert_rng.uniform(-0.08, 0.08))
            dyaw = 0.0 if r_idx == 0 else float(pert_rng.uniform(-math.radians(12.0), math.radians(12.0)))
            pose = (sp[0] + dx, sp[1] + dy, sp[2] + dyaw)
            for mode in env_cfg.modes:
                ep_counter += 1
                natural_specs.append((mode, pose, eval_seed + ep_counter))

    # Fixed stratified library evaluation (default: 15/mode = 45 episodes -> total 93 paired eval episodes).
    lib_rng = np.random.default_rng(eval_seed + 500)
    lib_specs: list[tuple[str, tuple[float, float, float], int]] = []
    for mode in env_cfg.modes:
        lib = ref_env.libraries[mode]
        non_empty = [b for b in lib.buckets if len(b) > 0]
        per_bucket = max(1, eval_lib_episodes_per_mode // max(len(non_empty), 1))
        for bucket in non_empty:
            idxs = lib_rng.choice(len(bucket), size=min(per_bucket, len(bucket)), replace=False)
            for idx in idxs:
                ep_counter += 1
                sp = tuple(float(v) for v in bucket[int(idx)])
                lib_specs.append((mode, sp, eval_seed + ep_counter))

    all_eps = vec_env.eval_episodes(weights, natural_specs + lib_specs)
    natural_eps = all_eps[: len(natural_specs)]
    lib_eps = all_eps[len(natural_specs) :]

    model.train()
    return (
        {
            "natural_starts": _summarize_eval_episodes(natural_eps, env_cfg.modes),
            "library_eval": _summarize_eval_episodes(lib_eps, env_cfg.modes),
        },
        natural_eps,
    )


def render_trajectories_png(
    eval_env: OpenArmParkingEnv,
    natural_eps: list[dict[str, Any]],
    title: str,
    out_path: Path,
) -> None:
    """Overlay evaluated natural-start trajectories onto the room occupancy/obstacle map."""
    scene = eval_env.scene_ir
    grid = eval_env.occ_grid
    nx, ny = grid.shape
    scale = 6
    w, h = nx * scale, ny * scale
    pad_top, pad_bot, pad_x = 38, 42, 20
    img = Image.new("RGB", (w + 2 * pad_x, h + pad_top + pad_bot), (248, 249, 251))
    draw = ImageDraw.Draw(img)

    for ix in range(nx):
        for iy in range(ny):
            px0 = pad_x + ix * scale
            py0 = pad_top + (ny - 1 - iy) * scale
            col = (195, 200, 210) if grid.occupied[ix, iy] else (242, 246, 248)
            draw.rectangle([px0, py0, px0 + scale - 1, py0 + scale - 1], fill=col)

    def _xy_to_px(x: float, y: float) -> tuple[int, int]:
        fx = (x - grid.x_min) / grid.resolution_m
        fy = (y - grid.y_min) / grid.resolution_m
        return int(round(pad_x + fx * scale)), int(round(pad_top + (ny - fy) * scale))

    for obs in scene.obstacles:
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

    for ep in natural_eps:
        pts = [_xy_to_px(x, y) for x, y in ep["trajectory"]]
        if ep["success"]:
            col = (0, 110, 220) if ep["shortcut_success"] else (34, 153, 84)
        elif ep["collision"]:
            col = (210, 55, 50)
        else:
            col = (215, 135, 20)
        if len(pts) >= 2:
            draw.line(pts, fill=col, width=2)
        sx, sy = pts[0]
        ex, ey = pts[-1]
        draw.ellipse([sx - 3, sy - 3, sx + 3, sy + 3], fill=(40, 40, 40))
        draw.ellipse([ex - 4, ey - 4, ex + 4, ey + 4], fill=col, outline=(255, 255, 255))

    draw.text((pad_x, 12), title, fill=(25, 28, 34))
    draw.text(
        (pad_x, pad_top + h + 12),
        "Green=Success | Blue=Shortcut Traversal Success | Red=Collision | Orange=Timeout",
        fill=(40, 44, 52),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def _save_checkpoint(
    path: Path,
    args: argparse.Namespace,
    env_cfg: ParkingEnvConfig,
    actor_dim: int,
    critic_dim: int,
    model: AsymmetricActorCritic,
    actor_rms: RunningMeanStd,
    critic_rms: RunningMeanStd,
    global_steps: int,
) -> None:
    torch.save(
        {
            "variant": args.variant,
            "room": args.room,
            "seed": args.seed,
            "global_steps": global_steps,
            "actor_dim": actor_dim,
            "critic_dim": critic_dim,
            "hidden": args.hidden,
            "model_state": model.state_dict(),
            "actor_rms": actor_rms.state_dict(),
            "critic_rms": critic_rms.state_dict(),
            "env_cfg": asdict(env_cfg),
        },
        path,
    )


def train_variant(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.set_num_threads(1 if device.type == "cuda" else min(4, os.cpu_count() or 1))

    variant_map: dict[str, tuple[RewardMode, StartSamplingMode]] = {
        "B5": ("geodesic_dense", "sgs"),
        "B7": ("sparse", "uniform_library"),
        "P": ("sparse", "sgs"),
    }
    reward_mode, start_sampling = variant_map[args.variant]

    # Unified collision penalty & gear regularization across B5 / B7 / P (strict single-variable control).
    coll_pen = args.coll_pen
    gear_reg = args.gear_reg

    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    resolved_assets = str(resolve_assets_root(args.assets_root))
    fw_cfg = FWMiniSimConfig(chassis_mode=args.chassis_mode)
    env_cfg = ParkingEnvConfig(
        assets_root=resolved_assets,
        max_steps=args.max_steps,
        modes=modes,
        reward_mode=reward_mode,
        use_pbrs=not args.no_pbrs,
        pbrs_gamma=args.gamma,
        pbrs_clip=args.pbrs_clip,
        reward_inflate_radius_m=args.reward_inflate_radius,
        start_sampling=start_sampling,
        geodesic_progress_weight=args.geo_weight,
        gear_switch_reg_penalty=gear_reg,
        action_delta_reg_penalty=args.act_reg,
        collision_penalty=coll_pen,
        target_init_xy_noise_m=args.target_noise_m,
        ray_noise_std_m=args.ray_noise_m,
        fw_mini=fw_cfg,
    )

    tag = args.run_tag or f"{args.room}_{args.variant}_r{args.reward_inflate_radius:.2f}_seed{args.seed}"
    out_dir = resolve_repo_path(args.output_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-warm scene library cache and keep one reusable eval env on main process.
    eval_env = OpenArmParkingEnv(make_scene(args.room, seed=0), env_cfg, seed=9001)

    vec_env = SubprocParkingVecEnv(args.room, env_cfg, num_envs=args.num_envs, seed=args.seed)
    actor_dim, critic_dim = vec_env.actor_dim, vec_env.critic_dim
    action_dim = 4
    model = AsymmetricActorCritic(actor_dim, critic_dim, action_dim=action_dim, hidden=args.hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    actor_rms = RunningMeanStd(actor_dim)
    critic_rms = RunningMeanStd(critic_dim)

    num_steps = args.rollout_steps
    batch_size = args.num_envs * num_steps
    num_updates = max(1, args.total_steps // batch_size)

    obs_buf = np.zeros((num_steps, args.num_envs, actor_dim), dtype=np.float32)
    cobs_buf = np.zeros((num_steps, args.num_envs, critic_dim), dtype=np.float32)
    act_buf = np.zeros((num_steps, args.num_envs, action_dim), dtype=np.float32)
    logp_buf = np.zeros((num_steps, args.num_envs), dtype=np.float32)
    rew_buf = np.zeros((num_steps, args.num_envs), dtype=np.float32)
    done_buf = np.zeros((num_steps, args.num_envs), dtype=np.float32)
    val_buf = np.zeros((num_steps, args.num_envs), dtype=np.float32)

    sgs_emas = {m: np.zeros(vec_env.num_buckets[m], dtype=np.float64) for m in env_cfg.modes}
    vec_env.sync_emas(sgs_emas)

    obs, cobs = vec_env.reset()
    global_steps = 0
    recent_eps: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    eval_curve: list[dict[str, Any]] = []
    first_shortcut_step: int | None = None
    best_eval_score: float = -1.0
    next_eval_step = args.eval_interval_steps if args.eval_interval_steps > 0 else num_updates * batch_size + 1

    print(
        f"[{args.variant}] room={args.room} reward={reward_mode}(pbrs={env_cfg.use_pbrs},r_inf={env_cfg.reward_inflate_radius_m:.2f},coll={coll_pen}) "
        f"envs={args.num_envs} rollout={num_steps} batch={batch_size} total={num_updates * batch_size} device={device}",
        flush=True,
    )

    try:
        for update in range(1, num_updates + 1):
            frac = 1.0 - (update - 1.0) / max(num_updates, 1)
            lr_floor = args.lr * args.lr_min_ratio
            optimizer.param_groups[0]["lr"] = max(lr_floor, args.lr * frac)

            for step_i in range(num_steps):
                actor_rms.update(obs)
                critic_rms.update(cobs)
                obs_n = actor_rms.normalize(obs)
                cobs_n = critic_rms.normalize(cobs)

                obs_buf[step_i] = obs_n
                cobs_buf[step_i] = cobs_n

                with torch.no_grad():
                    a_t = torch.as_tensor(obs_n, dtype=torch.float32, device=device)
                    c_t = torch.as_tensor(cobs_n, dtype=torch.float32, device=device)
                    action, logp, _, val = model.get_action_and_value(a_t, c_t)

                act_np = action.cpu().numpy()
                act_buf[step_i] = act_np
                logp_buf[step_i] = logp.cpu().numpy()
                val_buf[step_i] = val.cpu().numpy()

                next_obs, next_cobs, rew, term, trunc, final_cobs_list, summaries = vec_env.step(
                    np.clip(act_np, -1.0, 1.0)
                )

                # Exact timeout-truncation value bootstrapping in a single batched critic forward pass.
                adj_rew = rew.copy()
                trunc_idxs = [
                    e_idx
                    for e_idx in range(args.num_envs)
                    if trunc[e_idx] and not term[e_idx] and final_cobs_list[e_idx] is not None
                ]
                if trunc_idxs:
                    fc_batch = np.stack([critic_rms.normalize(final_cobs_list[i]) for i in trunc_idxs], axis=0)
                    with torch.no_grad():
                        boot_vs = model.get_value(
                            torch.as_tensor(fc_batch, dtype=torch.float32, device=device)
                        ).cpu().numpy()
                    for i, bv in zip(trunc_idxs, boot_vs):
                        adj_rew[i] += args.gamma * float(bv)

                rew_buf[step_i] = adj_rew
                # Boundary mask prevents GAE leaking into the auto-reset next episode.
                done_buf[step_i] = (term | trunc).astype(np.float32)
                obs, cobs = next_obs, next_cobs
                global_steps += args.num_envs

                for summ in summaries:
                    recent_eps.append(summ)
                    if summ["shortcut_success"] and first_shortcut_step is None:
                        first_shortcut_step = global_steps
                    b_idx = summ["bucket_idx"]
                    if b_idx >= 0:
                        m = summ["mode"]
                        sgs_emas[m][b_idx] = 0.90 * sgs_emas[m][b_idx] + 0.10 * (1.0 if summ["success"] else 0.0)

            vec_env.sync_emas(sgs_emas)

            with torch.no_grad():
                next_cobs_n = critic_rms.normalize(cobs)
                next_val = model.get_value(
                    torch.as_tensor(next_cobs_n, dtype=torch.float32, device=device)
                ).cpu().numpy()

            adv_buf = np.zeros_like(rew_buf)
            last_gae = np.zeros(args.num_envs, dtype=np.float32)
            for t in reversed(range(num_steps)):
                next_nonterm = 1.0 - done_buf[t]
                next_values = next_val if t == num_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + args.gamma * next_values * next_nonterm - val_buf[t]
                last_gae = delta + args.gamma * args.gae_lambda * next_nonterm * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

            b_obs = torch.as_tensor(obs_buf.reshape(-1, actor_dim), dtype=torch.float32, device=device)
            b_cobs = torch.as_tensor(cobs_buf.reshape(-1, critic_dim), dtype=torch.float32, device=device)
            b_act = torch.as_tensor(act_buf.reshape(-1, action_dim), dtype=torch.float32, device=device)
            b_logp = torch.as_tensor(logp_buf.reshape(-1), dtype=torch.float32, device=device)
            b_adv = torch.as_tensor(adv_buf.reshape(-1), dtype=torch.float32, device=device)
            b_ret = torch.as_tensor(ret_buf.reshape(-1), dtype=torch.float32, device=device)
            b_val = torch.as_tensor(val_buf.reshape(-1), dtype=torch.float32, device=device)

            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            inds = np.arange(batch_size)
            mb_size = max(64, batch_size // args.num_minibatches)
            pg_losses, v_losses, ent_losses, approx_kls, clip_fracs = [], [], [], [], []
            for _ in range(args.update_epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_size, mb_size):
                    mb = inds[start : start + mb_size]
                    _, new_logp, entropy, new_val = model.get_action_and_value(b_obs[mb], b_cobs[mb], b_act[mb])
                    log_ratio = new_logp - b_logp[mb]
                    ratio = torch.exp(log_ratio)
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        clip_frac = ((ratio - 1.0).abs() > args.clip_coef).float().mean().item()
                        approx_kls.append(float(approx_kl))
                        clip_fracs.append(float(clip_frac))

                    mb_adv = b_adv[mb]
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()

                    v_clipped = b_val[mb] + torch.clamp(new_val - b_val[mb], -args.clip_coef, args.clip_coef)
                    v_loss = 0.5 * torch.max((new_val - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()
                    ent_loss = entropy.mean()
                    loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * ent_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    ent_losses.append(float(ent_loss.item()))

            # Explained variance on rollout batch.
            y_pred = val_buf.reshape(-1)
            y_true = ret_buf.reshape(-1)
            var_y = float(np.var(y_true))
            explained_var = 0.0 if var_y < 1e-8 else float(1.0 - np.var(y_true - y_pred) / var_y)

            if update % args.log_interval == 0 or update == num_updates:
                window = recent_eps[-120:] if recent_eps else []
                nw = max(len(window), 1)
                sr = sum(e["success"] for e in window) / nw
                cr = sum(e["collision"] for e in window) / nw
                sc = sum(e["shortcut_success"] for e in window) / nw
                gs = float(np.mean([e["gear_switches"] for e in window])) if window else 0.0
                pf = float(np.mean([e["park_fails"] for e in window])) if window else 0.0
                gf = float(np.mean([e["geo_fallback_steps"] for e in window])) if window else 0.0
                by_m = {
                    m: round(
                        sum(e["success"] for e in window if e["mode"] == m)
                        / max(sum(1 for e in window if e["mode"] == m), 1),
                        3,
                    )
                    for m in env_cfg.modes
                }
                sps = global_steps / max(time.perf_counter() - t0, 1e-6)
                rec = {
                    "update": update,
                    "steps": global_steps,
                    "sps": round(sps, 1),
                    "window_eps": len(window),
                    "train_sr": round(sr, 4),
                    "train_sr_by_mode": by_m,
                    "train_coll": round(cr, 4),
                    "train_shortcut_sr": round(sc, 4),
                    "mean_gear_switches": round(gs, 2),
                    "mean_park_fails": round(pf, 2),
                    "mean_geo_fallback_steps": round(gf, 2),
                    "pg_loss": round(float(np.mean(pg_losses)), 4),
                    "v_loss": round(float(np.mean(v_losses)), 4),
                    "entropy": round(float(np.mean(ent_losses)), 3),
                    "approx_kl": round(float(np.mean(approx_kls)), 5),
                    "clip_frac": round(float(np.mean(clip_fracs)), 4),
                    "explained_variance": round(explained_var, 4),
                }
                history.append(rec)
                mode_str = " ".join(f"{m[:2].upper()}={by_m[m]*100:4.0f}%" for m in env_cfg.modes)
                print(
                    f"[{args.variant}] step={global_steps:7d} sps={sps:6.1f} "
                    f"SR={sr*100:5.1f}% ({mode_str}) "
                    f"Coll={cr*100:4.1f}% Short={sc*100:4.1f}% Gear={gs:4.1f} KL={rec['approx_kl']:.4f} EV={explained_var:+.2f}",
                    flush=True,
                )

            # Periodic fixed-seed independent evaluation (parallelized across workers) + best checkpoint tracking.
            if global_steps >= next_eval_step and update < num_updates:
                ev, _ = evaluate_checkpoint(
                    model,
                    actor_rms,
                    vec_env,
                    eval_env,
                    env_cfg,
                    natural_repeats=args.eval_natural_repeats,
                    eval_lib_episodes_per_mode=args.eval_lib_per_mode,
                )
                nat_sr = ev["natural_starts"]["sr_v2"]
                lib_sr = ev["library_eval"]["sr_v2"]
                eval_curve.append({"steps": global_steps, **ev})
                score = nat_sr + 0.25 * lib_sr
                if score > best_eval_score:
                    best_eval_score = score
                    _save_checkpoint(
                        out_dir / "best_checkpoint.pt",
                        args,
                        env_cfg,
                        actor_dim,
                        critic_dim,
                        model,
                        actor_rms,
                        critic_rms,
                        global_steps,
                    )
                print(
                    f"[{args.variant}] PERIODIC EVAL @{global_steps}: "
                    f"NatSR={nat_sr*100:5.1f}% (1stPark={ev['natural_starts']['first_park_sr']*100:4.1f}% "
                    f"Short={ev['natural_starts']['shortcut_success_rate']*100:4.1f}% "
                    f"Coll={ev['natural_starts']['collision_rate']*100:4.1f}%) | LibSR={lib_sr*100:5.1f}%",
                    flush=True,
                )
                next_eval_step += args.eval_interval_steps

        # Final paired evaluation while worker pool is still warm (parallel across all num_envs).
        eval_summary, natural_eps = evaluate_checkpoint(
            model,
            actor_rms,
            vec_env,
            eval_env,
            env_cfg,
            natural_repeats=args.eval_natural_repeats,
            eval_lib_episodes_per_mode=args.eval_lib_per_mode,
        )
    finally:
        vec_env.close()

    _save_checkpoint(
        out_dir / "checkpoint.pt", args, env_cfg, actor_dim, critic_dim, model, actor_rms, critic_rms, global_steps
    )
    eval_curve.append({"steps": global_steps, **eval_summary})
    final_score = eval_summary["natural_starts"]["sr_v2"] + 0.25 * eval_summary["library_eval"]["sr_v2"]
    if final_score >= best_eval_score:
        _save_checkpoint(
            out_dir / "best_checkpoint.pt",
            args,
            env_cfg,
            actor_dim,
            critic_dim,
            model,
            actor_rms,
            critic_rms,
            global_steps,
        )

    render_trajectories_png(
        eval_env,
        natural_eps,
        f"{args.room} | {args.variant} (r={args.reward_inflate_radius:.2f}, steps={global_steps}) | NatSR={eval_summary['natural_starts']['sr_v2']*100:.1f}%",
        out_dir / "eval_natural_trajectories.png",
    )

    result = {
        "variant": args.variant,
        "room": args.room,
        "seed": args.seed,
        "total_steps": global_steps,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "first_shortcut_step": first_shortcut_step,
        "env_cfg": asdict(env_cfg),
        "history": history,
        "eval_curve": eval_curve,
        "final_sgs_emas": {m: [round(float(v), 3) for v in arr] for m, arr in sgs_emas.items()},
        "eval": eval_summary,
    }
    (out_dir / "train_eval_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[{args.variant}] DONE in {result['elapsed_s']}s | "
        f"NatSR={eval_summary['natural_starts']['sr_v2']*100:.1f}% "
        f"ShortSR={eval_summary['natural_starts']['shortcut_success_rate']*100:.1f}% "
        f"LibSR={eval_summary['library_eval']['sr_v2']*100:.1f}%",
        flush=True,
    )
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=["B5", "B7", "P"], required=True)
    p.add_argument("--room", choices=["open_tabletop", "cluttered_table_approach", "l_blind_corner"], default="cluttered_table_approach")
    p.add_argument("--assets-root", default="", help="Auto-resolved if empty (OPENARM_ASSETS_ROOT -> bundled assets)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-tag", default="")
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--modes", default="left_arm,right_arm,bimanual_front")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-min-ratio", type=float, default=0.25)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.003)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=16)
    p.add_argument("--geo-weight", type=float, default=0.25)
    p.add_argument("--no-pbrs", action="store_true")
    p.add_argument("--pbrs-clip", type=float, default=0.75)
    p.add_argument("--reward-inflate-radius", type=float, default=0.28)
    p.add_argument("--gear-reg", type=float, default=0.002)
    p.add_argument("--act-reg", type=float, default=0.0)
    p.add_argument("--coll-pen", type=float, default=0.25)
    p.add_argument("--target-noise-m", type=float, default=0.05)
    p.add_argument("--ray-noise-m", type=float, default=0.01)
    p.add_argument("--chassis-mode", choices=["dual_gear", "pure_4t4d"], default="dual_gear")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--eval-interval-steps", type=int, default=50_000)
    p.add_argument("--eval-natural-repeats", type=int, default=4)
    p.add_argument("--eval-lib-per-mode", type=int, default=15)
    p.add_argument("--output-dir", default="outputs/park4rua/kill_test")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    train_variant(args)


if __name__ == "__main__":
    main()
