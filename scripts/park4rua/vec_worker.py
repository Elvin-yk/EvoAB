"""Torch-free multiprocessing worker and vectorized environment wrapper for Park4RUA.

Setting single-thread BLAS/OpenMP environment variables at module import time prevents
16x32 OpenMP thread thrashing under multiprocessing `spawn`, and keeping PyTorch out of
worker processes saves ~500 MB RAM per worker while enabling fast NumPy parallel eval.
"""

from __future__ import annotations

import os

# Must be set BEFORE importing numpy/mujoco so spawned workers never spin multi-thread pools.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import multiprocessing as mp
from typing import Any

import numpy as np

from scripts.park4rua.parking_env import OpenArmParkingEnv, ParkingEnvConfig
from scripts.park4rua.scene_ir import (
    RoomSceneIR,
    build_cluttered_table_scene,
    build_l_blind_corner_scene,
    build_open_tabletop_scene,
)


def make_scene(room_name: str, seed: int = 0) -> RoomSceneIR:
    if room_name == "open_tabletop":
        return build_open_tabletop_scene(seed=seed)
    if room_name == "l_blind_corner":
        return build_l_blind_corner_scene(seed=seed)
    if room_name == "cluttered_table_approach":
        return build_cluttered_table_scene(seed=seed)
    raise ValueError(f"Unknown room_name: {room_name}")


def _numpy_actor_action(obs: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """Deterministic forward pass of the 2-layer Tanh MLP actor in pure NumPy."""
    x = (obs.astype(np.float32, copy=False) - weights["rms_mean"]) * weights["rms_inv_std"]
    clip_val = float(weights["rms_clip"])
    x = np.clip(x, -clip_val, clip_val)
    h = np.tanh(x @ weights["w1"].T + weights["b1"])
    h = np.tanh(h @ weights["w2"].T + weights["b2"])
    mean = h @ weights["w_out"].T + weights["b_out"]
    return np.clip(mean, -1.0, 1.0)


def _run_eval_episode_np(
    eval_env: OpenArmParkingEnv,
    weights: dict[str, np.ndarray],
    mode: str,
    start_pose: tuple[float, float, float],
    ep_seed: int,
) -> dict[str, Any]:
    obs, info = eval_env.reset(seed=ep_seed, options={"mode": mode, "start_pose": start_pose})
    traj = [info["start_pose"][:2]]
    park_fails = 0
    for _ in range(eval_env.config.max_steps + 2):
        act = _numpy_actor_action(obs, weights)
        obs, _, term, trunc, step_info = eval_env.step(act)
        bx, by, _ = step_info["base_pose"]
        traj.append((bx, by))
        if step_info["park_attempt_failed"] is not None:
            park_fails += 1
        if term or trunc:
            return {
                "mode": mode,
                "start_pose": info["start_pose"],
                "outcome": step_info["outcome"],
                "success": bool(step_info["success"]),
                "first_park_success": bool(step_info["first_park_success"]),
                "collision": bool(step_info["collision"]),
                "steps": int(eval_env.step_count),
                "path_length_m": float(step_info["path_length_m"]),
                "min_clearance_m": float(step_info["min_clearance_m"]),
                "gear_switches": int(step_info["total_gear_switches"]),
                "pause_steps": int(step_info["total_pause_steps"]),
                "park_fails": park_fails,
                "gap_attempted": bool(step_info["gap_attempted"]),
                "gap_traversed": bool(step_info["gap_traversed"]),
                "shortcut_success": bool(step_info["shortcut_success"]),
                "geo_fallback_steps": int(step_info["geo_fallback_steps"]),
                "trajectory": traj,
            }
    raise RuntimeError("Eval episode exceeded max_steps without truncating")


def _worker_main(conn: mp.connection.Connection, room_name: str, env_cfg: ParkingEnvConfig, seed: int) -> None:
    try:
        scene = make_scene(room_name, seed=0)
        env = OpenArmParkingEnv(scene, env_cfg, seed=seed)
        eval_env: OpenArmParkingEnv | None = None
        ep_return = 0.0
        ep_len = 0
        ep_park_fails = 0

        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                obs, info = env.reset(options=payload)
                ep_return = 0.0
                ep_len = 0
                ep_park_fails = 0
                conn.send((obs, info["critic_obs"], info))
            elif cmd == "step":
                obs, reward, term, trunc, info = env.step(payload)
                ep_return += reward
                ep_len += 1
                if info["park_attempt_failed"] is not None:
                    ep_park_fails += 1

                done = term or trunc
                ep_summary = None
                final_critic_obs = None
                if done:
                    # Preserve pre-reset critic observation for exact timeout truncation bootstrapping.
                    if trunc and not term:
                        final_critic_obs = info["critic_obs"]
                    ep_summary = {
                        "mode": info["mode"],
                        "outcome": info["outcome"],
                        "success": bool(info["success"]),
                        "first_park_success": bool(info["first_park_success"]),
                        "collision": bool(info["collision"]),
                        "timeout": info["outcome"] == "timeout",
                        "return": float(ep_return),
                        "cum_task_reward": float(info["cum_task_reward"]),
                        "cum_shaping_reward": float(info["cum_shaping_reward"]),
                        "length": int(ep_len),
                        "path_length_m": float(info["path_length_m"]),
                        "min_clearance_m": float(info["min_clearance_m"]),
                        "gear_switches": int(info["total_gear_switches"]),
                        "pause_steps": int(info["total_pause_steps"]),
                        "park_fails": int(ep_park_fails),
                        "bucket_idx": int(env.active_bucket_idx),
                        "gap_attempted": bool(info["gap_attempted"]),
                        "gap_traversed": bool(info["gap_traversed"]),
                        "shortcut_success": bool(info["shortcut_success"]),
                        "geo_fallback_steps": int(info["geo_fallback_steps"]),
                        "max_geo_jump_m": float(info["max_geo_jump_m"]),
                    }
                    obs, reset_info = env.reset()
                    critic_obs = reset_info["critic_obs"]
                    ep_return = 0.0
                    ep_len = 0
                    ep_park_fails = 0
                else:
                    critic_obs = info["critic_obs"]
                conn.send((obs, critic_obs, reward, term, trunc, final_critic_obs, ep_summary))
            elif cmd == "eval_episodes":
                weights, specs = payload
                if eval_env is None:
                    # Isolated eval env shares immutable model/libraries but owns fresh MjData & exact uncached V2 IK.
                    eval_env = env.clone_for_eval()
                results = [
                    (orig_idx, _run_eval_episode_np(eval_env, weights, mode, start_pose, ep_seed))
                    for orig_idx, mode, start_pose, ep_seed in specs
                ]
                conn.send(results)
            elif cmd == "set_emas":
                for mode, ema_arr in payload.items():
                    if mode in env.libraries:
                        env.libraries[mode].bucket_success_ema[:] = ema_arr
                conn.send(True)
            elif cmd == "get_meta":
                conn.send((env.actor_obs_dim, env.critic_obs_dim, {m: len(env.libraries[m].buckets) for m in env.libraries}))
            elif cmd == "close":
                conn.close()
                break
    except Exception as exc:  # noqa: BLE001
        try:
            conn.send(("ERROR", repr(exc)))
        except OSError:
            pass
        conn.close()


class SubprocParkingVecEnv:
    """Torch-free multiprocessing vectorized wrapper for OpenArmParkingEnv with parallel eval."""

    def __init__(self, room_name: str, env_cfg: ParkingEnvConfig, num_envs: int, seed: int) -> None:
        self.num_envs = num_envs
        ctx = mp.get_context("spawn")
        self.parent_conns: list[mp.connection.Connection] = []
        self.procs: list[mp.Process] = []
        for rank in range(num_envs):
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_worker_main,
                args=(child_conn, room_name, env_cfg, seed + 1009 * rank),
                daemon=True,
            )
            proc.start()
            child_conn.close()
            self.parent_conns.append(parent_conn)
            self.procs.append(proc)

        self.parent_conns[0].send(("get_meta", None))
        meta = self.parent_conns[0].recv()
        if isinstance(meta, tuple) and len(meta) == 2 and meta[0] == "ERROR":
            raise RuntimeError(f"Worker startup failed: {meta[1]}")
        self.actor_dim, self.critic_dim, self.num_buckets = meta

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        for conn in self.parent_conns:
            conn.send(("reset", None))
        obs_list, cobs_list = [], []
        for conn in self.parent_conns:
            res = conn.recv()
            if isinstance(res, tuple) and len(res) == 2 and res[0] == "ERROR":
                raise RuntimeError(res[1])
            obs_list.append(res[0])
            cobs_list.append(res[1])
        return np.stack(obs_list, axis=0), np.stack(cobs_list, axis=0)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray | None], list[dict]]:
        for conn, act in zip(self.parent_conns, actions):
            conn.send(("step", act))
        obs_l, cobs_l, rew_l, term_l, trunc_l, final_cobs_l, summaries = [], [], [], [], [], [], []
        for conn in self.parent_conns:
            res = conn.recv()
            if isinstance(res, tuple) and len(res) == 2 and res[0] == "ERROR":
                raise RuntimeError(res[1])
            obs, cobs, r, tm, tr, fcobs, summ = res
            obs_l.append(obs)
            cobs_l.append(cobs)
            rew_l.append(r)
            term_l.append(tm)
            trunc_l.append(tr)
            final_cobs_l.append(fcobs)
            if summ is not None:
                summaries.append(summ)
        return (
            np.stack(obs_l, axis=0),
            np.stack(cobs_l, axis=0),
            np.asarray(rew_l, dtype=np.float32),
            np.asarray(term_l, dtype=np.bool_),
            np.asarray(trunc_l, dtype=np.bool_),
            final_cobs_l,
            summaries,
        )

    def eval_episodes(
        self,
        weights: dict[str, np.ndarray],
        specs: list[tuple[str, tuple[float, float, float], int]],
    ) -> list[dict[str, Any]]:
        """Evaluate deterministic episodes in parallel across all workers without perturbing training state."""
        if not specs:
            return []
        shards: list[list[tuple[int, str, tuple[float, float, float], int]]] = [[] for _ in range(self.num_envs)]
        for idx, (mode, pose, ep_seed) in enumerate(specs):
            shards[idx % self.num_envs].append((idx, mode, pose, ep_seed))

        active_ranks: list[int] = []
        for rank, shard in enumerate(shards):
            if shard:
                self.parent_conns[rank].send(("eval_episodes", (weights, shard)))
                active_ranks.append(rank)

        ordered: list[dict[str, Any] | None] = [None] * len(specs)
        for rank in active_ranks:
            res = self.parent_conns[rank].recv()
            if isinstance(res, tuple) and len(res) == 2 and res[0] == "ERROR":
                raise RuntimeError(res[1])
            for orig_idx, ep_dict in res:
                ordered[orig_idx] = ep_dict
        return [ep for ep in ordered if ep is not None]

    def sync_emas(self, emas: dict[str, np.ndarray]) -> None:
        for conn in self.parent_conns:
            conn.send(("set_emas", emas))
        for conn in self.parent_conns:
            conn.recv()

    def close(self) -> None:
        for conn in self.parent_conns:
            try:
                conn.send(("close", None))
            except OSError:
                pass
        for proc in self.procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
