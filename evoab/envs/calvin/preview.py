"""Render initial-frame scene previews and static scene metadata inside the CALVIN container.

All official CALVIN validation tasks share Playtable Scene D, so one environment reset
produces the initial static and gripper views for every requested task ID.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from evoab.envs.simulation import source_root
from .server import BENCHMARK_REVISION, REVISION

SCENE_D_OBJECTS: tuple[dict[str, Any], ...] = (
    {"id": "sliding_door", "label": "sliding door", "count": 1, "kind": "fixture"},
    {"id": "drawer", "label": "drawer", "count": 1, "kind": "fixture"},
    {"id": "red_block", "label": "red block", "count": 1, "kind": "object"},
    {"id": "blue_block", "label": "blue block", "count": 1, "kind": "object"},
    {"id": "pink_block", "label": "pink block", "count": 1, "kind": "object"},
    {"id": "lightbulb_switch", "label": "lightbulb switch", "count": 1, "kind": "fixture"},
    {"id": "led_button", "label": "LED button", "count": 1, "kind": "fixture"},
)


def task_preview_key(task_id: str) -> str:
    return hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:24]


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".prev-", suffix=".tmp", delete=False) as tmp:
        tmp.write(data)
        temp_path = Path(tmp.name)
    try:
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _encode_jpeg(rgb) -> bytes:
    from io import BytesIO
    from PIL import Image

    buf = BytesIO()
    Image.fromarray(rgb).convert("RGB").save(buf, format="JPEG", quality=88, optimize=True)
    return buf.getvalue()


def render_previews(
    *,
    native_root: Path,
    benchmark_root: Path,
    output_dir: Path,
    tasks: list[str],
    scene: str = "D",
    seed: int = 0,
    egl: bool = True,
) -> list[str]:
    """Render CALVIN Scene D once and materialize cached preview files for ``tasks``."""
    import hydra
    import numpy as np

    root = source_root(native_root, REVISION)
    source_root(benchmark_root, BENCHMARK_REVISION)

    with hydra.initialize_config_dir(config_dir=str(root / "conf"), version_base=None):
        config = hydra.compose(config_name="config_data_collection", overrides=[
            "cameras=static_and_gripper", f"scene=calvin_scene_{scene}", "use_vr=false",
            f"env.seed={seed}", f"env.use_egl={str(egl).lower()}", "env.use_scene_info=true",
        ])
        config.data_path = str(root / "data")
        env = hydra.utils.instantiate(config.env)
    try:
        obs = env.reset()
        rgb_obs = obs["rgb_obs"]
        scene_jpg = _encode_jpeg(np.asarray(rgb_obs["rgb_static"]).copy())
        wrist_jpg = _encode_jpeg(np.asarray(rgb_obs["rgb_gripper"]).copy())
    finally:
        env.close()

    rendered: list[str] = []
    now = time.time()
    for task_id in tasks:
        task_dir = output_dir / task_preview_key(task_id)
        _atomic_write_bytes(task_dir / "scene.jpg", scene_jpg)
        _atomic_write_bytes(task_dir / "wrist.jpg", wrist_jpg)
        meta = {
            "task": task_id,
            "cameras": ["scene", "wrist"],
            "objects": list(SCENE_D_OBJECTS),
            "rendered_at": now,
            "complete": True,
        }
        _atomic_write_bytes(task_dir / "meta.json", json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8"))
        rendered.append(task_id)
        print(f"PREVIEW_DONE {task_id}", flush=True)
    return rendered


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks-json", required=True)
    parser.add_argument("--scene", choices=("A", "B", "C", "D"), default="D")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--egl", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    tasks = json.loads(args.tasks_json)
    if not isinstance(tasks, list) or not all(isinstance(t, str) for t in tasks):
        raise SystemExit("--tasks-json must be a JSON array of task IDs")
    render_previews(
        native_root=args.native_root,
        benchmark_root=args.benchmark_root,
        output_dir=args.output_dir,
        tasks=tasks,
        scene=args.scene,
        seed=args.seed,
        egl=args.egl,
    )


if __name__ == "__main__":
    main()
