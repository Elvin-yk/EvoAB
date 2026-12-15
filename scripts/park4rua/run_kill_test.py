"""Multi-seed batch runner & summary aggregator for Park4RUA Stage 1 Kill Test and Inflation Ablation.

Usage examples (on remote 16-32 core GPU server):
  # Stage 1 Kill Test: B5 vs P, 3 seeds x 1M steps on cluttered_table_approach
  PYTHONPATH=. python -u -m scripts.park4rua.run_kill_test --suite stage1 --num-envs 16 --total-steps 1000000

  # Sanity check on open_tabletop first
  PYTHONPATH=. python -u -m scripts.park4rua.run_kill_test --suite sanity --num-envs 16 --total-steps 300000

  # Inflation-radius ablation: B5 at r=0.22,0.25,0.28,0.32 vs P
  PYTHONPATH=. python -u -m scripts.park4rua.run_kill_test --suite inflation_ablation --num-envs 16 --total-steps 1000000
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

from scripts.park4rua.paths import REPO_ROOT, resolve_assets_root, resolve_repo_path


def _suite_jobs(suite: str, seeds: list[int]) -> list[tuple[str, str, str, float]]:
    """Return list of (group_name, room, variant, reward_inflate_radius)."""
    jobs: list[tuple[str, str, str, float]] = []
    if suite == "sanity":
        for v in ("B5", "P"):
            jobs.append((f"open_{v}", "open_tabletop", v, 0.28))
    elif suite == "stage1":
        for v in ("B5", "P"):
            jobs.append((f"cluttered_{v}", "cluttered_table_approach", v, 0.28))
    elif suite == "inflation_ablation":
        for r in (0.22, 0.25, 0.28, 0.32):
            jobs.append((f"B5_r{r:.2f}", "cluttered_table_approach", "B5", r))
        jobs.append(("P_sparse", "cluttered_table_approach", "P", 0.28))
    elif suite == "stage2":
        for room in ("open_tabletop", "cluttered_table_approach", "l_blind_corner"):
            for v in ("B5", "B7", "P"):
                jobs.append((f"{room}_{v}", room, v, 0.28))
    else:
        raise ValueError(f"Unknown suite: {suite}")
    return jobs


def _aggregate(results: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for group, runs in results.items():
        nat_sr = [r["eval"]["natural_starts"]["sr_v2"] for r in runs]
        fp_sr = [r["eval"]["natural_starts"]["first_park_sr"] for r in runs]
        sc_sr = [r["eval"]["natural_starts"]["shortcut_success_rate"] for r in runs]
        sc_tr = [r["eval"]["natural_starts"]["shortcut_traversal_rate"] for r in runs]
        coll = [r["eval"]["natural_starts"]["collision_rate"] for r in runs]
        path_m = [r["eval"]["natural_starts"]["mean_path_m_all"] for r in runs]
        lib_sr = [r["eval"]["library_eval"]["sr_v2"] for r in runs]
        gear = [r["eval"]["natural_starts"]["mean_gear_switches"] for r in runs]
        summary[group] = {
            "n_seeds": len(runs),
            "natural_sr_v2_mean": round(float(np.mean(nat_sr)), 4),
            "natural_sr_v2_std": round(float(np.std(nat_sr)), 4),
            "first_park_sr_mean": round(float(np.mean(fp_sr)), 4),
            "shortcut_success_rate_mean": round(float(np.mean(sc_sr)), 4),
            "shortcut_traversal_rate_mean": round(float(np.mean(sc_tr)), 4),
            "collision_rate_mean": round(float(np.mean(coll)), 4),
            "mean_path_m": round(float(np.mean(path_m)), 3),
            "mean_gear_switches": round(float(np.mean(gear)), 2),
            "library_sr_v2_mean": round(float(np.mean(lib_sr)), 4),
            "first_shortcut_steps": [r.get("first_shortcut_step") for r in runs],
        }
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=["sanity", "stage1", "inflation_ablation", "stage2"], default="stage1")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--assets-root", default="", help="Auto-resolved if empty (OPENARM_ASSETS_ROOT -> bundled assets)")
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--eval-interval-steps", type=int, default=50_000)
    p.add_argument("--coll-pen", type=float, default=0.25)
    p.add_argument("--geo-weight", type=float, default=0.25)
    p.add_argument("--output-dir", default="outputs/park4rua/kill_test")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    resolved_assets = str(resolve_assets_root(args.assets_root))
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    jobs = _suite_jobs(args.suite, seeds)
    out_root = resolve_repo_path(args.output_dir) / args.suite
    out_root.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{existing_pp}" if existing_pp else str(REPO_ROOT)

    grouped_results: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for group, room, variant, r_inf in jobs:
        for seed in seeds:
            run_tag = f"{group}_seed{seed}"
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "scripts.park4rua.train_ppo",
                "--variant", variant,
                "--room", room,
                "--assets-root", resolved_assets,
                "--seed", str(seed),
                "--run-tag", run_tag,
                "--num-envs", str(args.num_envs),
                "--rollout-steps", str(args.rollout_steps),
                "--total-steps", str(args.total_steps),
                "--eval-interval-steps", str(args.eval_interval_steps),
                "--reward-inflate-radius", str(r_inf),
                "--coll-pen", str(args.coll_pen),
                "--geo-weight", str(args.geo_weight),
                "--output-dir", str(out_root),
            ]
            print(f"[run_kill_test] {'DRY' if args.dry_run else 'RUN'} {run_tag}: {' '.join(cmd)}", flush=True)
            if args.dry_run:
                continue
            subprocess.run(cmd, check=True, env=env, cwd=str(REPO_ROOT))
            summ_path = out_root / run_tag / "train_eval_summary.json"
            grouped_results[group].append(json.loads(summ_path.read_text(encoding="utf-8")))

    if not args.dry_run:
        agg = _aggregate(grouped_results)
        (out_root / "aggregated_summary.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
        print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
