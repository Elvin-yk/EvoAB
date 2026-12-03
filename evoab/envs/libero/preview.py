"""BDDL object extraction and initial-frame scene preview rendering for LIBERO / LIBERO-PRO."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from evoab.envs.simulation import source_root

_BOILERPLATE_TYPES = frozenset({
    "table", "kitchen_table", "living_room_table", "study_table", "main_table", "floor",
})

_LABEL_OVERRIDES = {
    "akita_black_bowl": "black bowl",
    "glazed_rim_porcelain_ramekin": "ramekin",
    "wooden_cabinet": "wooden cabinet",
    "white_cabinet": "white cabinet",
    "flat_stove": "stove",
    "cookies": "cookies box",
    "cream_cheese": "cream cheese",
    "alphabet_soup": "alphabet soup",
    "tomato_sauce": "tomato sauce",
    "orange_juice": "orange juice",
    "ketchup": "ketchup",
    "chocolate_pudding": "chocolate pudding",
    "bbq_sauce": "BBQ sauce",
    "salad_dressing": "salad dressing",
    "butter": "butter",
    "milk": "milk",
    "basket": "basket",
    "plate": "plate",
    "moka_pot": "moka pot",
    "wine_bottle": "wine bottle",
    "wine_rack": "wine rack",
    "microwave": "microwave",
    "wooden_tray": "wooden tray",
    "wooden_two_layer_shelf": "two-layer shelf",
    "yellow_book": "yellow book",
    "black_book": "black book",
    "red_coffee_mug": "red mug",
    "white_yellow_mug": "yellow & white mug",
    "porcelain_mug": "white mug",
    "caddy": "desk caddy",
}


def task_preview_key(task_id: str) -> str:
    return hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:24]


def _extract_block(text: str, header: str) -> str:
    """Return contents inside a balanced ``(:<header> ...)`` S-expression block."""
    match = re.search(rf"\(\s*:{re.escape(header)}\b", text)
    if not match:
        return ""
    start = match.end()
    depth = 1
    idx = start
    while idx < len(text) and depth > 0:
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        idx += 1
    return text[start : idx - 1] if depth == 0 else ""


def _human_label(type_name: str) -> str:
    if type_name in _LABEL_OVERRIDES:
        return _LABEL_OVERRIDES[type_name]
    cleaned = re.sub(r"^(?:akita|glazed_rim_porcelain)_", "", type_name)
    return cleaned.replace("_", " ").strip()


def parse_bddl_objects(bddl_text: str) -> list[dict[str, Any]]:
    """Extract deduplicated tabletop objects and interactive fixtures from a LIBERO BDDL file."""
    results: list[dict[str, Any]] = []
    for section, kind in (("objects", "object"), ("fixtures", "fixture")):
        block = _extract_block(bddl_text, section)
        if not block:
            continue
        counts: Counter[str] = Counter()
        order: list[str] = []
        for raw_line in block.splitlines():
            line = raw_line.split(";", 1)[0].strip()
            if not line or " - " not in line:
                continue
            names_part, _, type_part = line.partition(" - ")
            obj_type = type_part.strip().split()[0] if type_part.strip() else ""
            if not obj_type or obj_type in _BOILERPLATE_TYPES:
                continue
            instances = [tok for tok in names_part.strip().split() if tok]
            if not instances:
                continue
            if obj_type not in counts:
                order.append(obj_type)
            counts[obj_type] += len(instances)
        for obj_type in order:
            results.append({
                "id": obj_type,
                "label": _human_label(obj_type),
                "count": counts[obj_type],
                "kind": kind,
            })
    return results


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
    benchmark_name: str,
    native_root: Path,
    output_dir: Path,
    tasks: list[str],
    init_state_index: int = 0,
    seed: int = 0,
    settle_steps: int = 10,
) -> list[str]:
    """Render initial ``scene`` and ``wrist`` JPEGs plus BDDL object metadata for ``tasks``."""
    from tempfile import TemporaryDirectory
    import numpy as np
    import yaml

    if benchmark_name == "libero":
        from .server import REVISION
    elif benchmark_name == "libero_pro":
        from evoab.envs.libero_pro.server import REVISION
    else:
        raise ValueError(f"Unsupported LIBERO benchmark: {benchmark_name!r}")

    root = source_root(native_root, REVISION)
    native = root / "libero/libero"

    with TemporaryDirectory(prefix="evoab-libero-preview-") as cfg_tmp:
        cfg_dir = Path(cfg_tmp)
        (cfg_dir / "config.yaml").write_text(yaml.safe_dump({
            "benchmark_root": str(native),
            "bddl_files": str(native / "bddl_files"),
            "init_states": str(native / "init_files"),
            "assets": str(native / "assets"),
            "datasets": str(root / "datasets"),
        }))
        os.environ["LIBERO_CONFIG_PATH"] = str(cfg_dir)

        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv
        from robosuite import macros
        from .base_adapter import CAMERAS

        stride = -1 if macros.IMAGE_CONVENTION == "opengl" else 1
        bench_dict = benchmark.get_benchmark_dict()
        suite_cache: dict[str, tuple[Any, list[str]]] = {}
        rendered: list[str] = []

        for task_id in tasks:
            suite_name, sep, task_name = task_id.partition("/")
            if not sep or suite_name not in bench_dict:
                print(f"PREVIEW_SKIP {task_id}: unknown suite", flush=True)
                continue
            if suite_name not in suite_cache:
                suite_obj = bench_dict[suite_name](task_order_index=0)
                suite_cache[suite_name] = (suite_obj, suite_obj.get_task_names())
            suite_obj, names = suite_cache[suite_name]
            try:
                index = names.index(task_name)
            except ValueError:
                print(f"PREVIEW_SKIP {task_id}: task not in suite", flush=True)
                continue

            bddl_path = Path(suite_obj.get_task_bddl_file_path(index))
            objects = parse_bddl_objects(bddl_path.read_text(encoding="utf-8", errors="replace")) if bddl_path.is_file() else []
            states = suite_obj.get_task_init_states(index)
            state_idx = min(init_state_index, len(states) - 1) if len(states) else 0

            env = OffScreenRenderEnv(
                bddl_file_name=str(bddl_path),
                camera_names=list(CAMERAS),
                camera_heights=256,
                camera_widths=256,
                camera_depths=False,
                horizon=max(30, settle_steps + 5),
                ignore_done=True,
            )
            try:
                env.seed(seed)
                obs = env.reset()
                if len(states):
                    obs = env.set_init_state(states[state_idx])
                for _ in range(max(0, settle_steps)):
                    obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                scene_rgb = np.asarray(obs["agentview_image"])[::stride].copy()
                wrist_rgb = np.asarray(obs["robot0_eye_in_hand_image"])[::stride].copy()
            finally:
                env.close()

            task_dir = output_dir / task_preview_key(task_id)
            _atomic_write_bytes(task_dir / "scene.jpg", _encode_jpeg(scene_rgb))
            _atomic_write_bytes(task_dir / "wrist.jpg", _encode_jpeg(wrist_rgb))
            meta = {
                "task": task_id,
                "cameras": ["scene", "wrist"],
                "objects": objects,
                "seed": seed,
                "init_state_index": state_idx,
                "rendered_at": time.time(),
                "complete": True,
            }
            _atomic_write_bytes(task_dir / "meta.json", json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8"))
            rendered.append(task_id)
            print(f"PREVIEW_DONE {task_id}", flush=True)
        return rendered


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("libero", "libero_pro"), required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks-json", required=True)
    parser.add_argument("--init-state-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--settle-steps", type=int, default=10)
    args = parser.parse_args(argv)
    tasks = json.loads(args.tasks_json)
    if not isinstance(tasks, list) or not all(isinstance(t, str) for t in tasks):
        raise SystemExit("--tasks-json must be a JSON array of task IDs")
    render_previews(
        benchmark_name=args.benchmark,
        native_root=args.native_root,
        output_dir=args.output_dir,
        tasks=tasks,
        init_state_index=args.init_state_index,
        seed=args.seed,
        settle_steps=args.settle_steps,
    )


if __name__ == "__main__":
    main()
