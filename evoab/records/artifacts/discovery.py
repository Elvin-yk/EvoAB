"""Find EvoAB runs inside a selected archive without descending into run artifacts."""
from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from .run import read_result_json

_MARKERS = {"trajectory.jsonl", "monitor.json", "supervisor.json"}
_VIDEO_SUFFIXES = {".mp4", ".webm"}
_LEAVES = {
    "images", "artifacts", "videos", "monitor_media", ".codex", "codex_responses",
    "telemetry", "scratch", "home", "tmp", ".studio", ".git", "__pycache__", "node_modules",
}


def safe_run_relpath(run_dir: Path, candidate: str) -> str | None:
    """Resolve a run-local path (relative or absolute inside run_dir) to a safe run-relative POSIX path."""
    if not isinstance(candidate, str) or not candidate:
        return None
    root = run_dir.resolve()
    raw = Path(candidate)
    if not raw.is_absolute() and ".." in raw.parts:
        return None
    path = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        if raw.is_absolute() and "environment" in raw.parts:
            idx = raw.parts.index("environment")
            relocated = (root / Path(*raw.parts[idx:])).resolve()
            if relocated.is_relative_to(root) and relocated.is_file():
                return relocated.relative_to(root).as_posix()
        return None
    return path.relative_to(root).as_posix()


def sampled_camera_paths(root: Path, event: dict) -> dict[str, str]:
    """Resolve the available camera images of a trajectory sample inside its run."""
    images = event.get("image_paths")
    if not isinstance(images, dict):
        return {}
    return {name: path for name, raw in images.items()
            if (path := safe_run_relpath(root, raw)) is not None}


def recorded_videos(root: Path) -> dict[str, Path]:
    """Existing movies in this run or its videos directory."""
    root = root.resolve()
    videos = {}
    for directory in (root, root / "videos"):
        if not directory.is_dir() or not directory.resolve().is_relative_to(root):
            continue
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() in _VIDEO_SUFFIXES and path.is_file() and path.resolve().is_relative_to(root):
                videos[path.relative_to(root).as_posix()] = path
    return videos


def recording_only(directory: Path, result: dict | None) -> bool:
    """An archive containing playable media and no run lifecycle records."""
    return (result is None and not any((directory / name).is_file() for name in _MARKERS)
            and bool(recorded_videos(directory)))


def _is_run(directory: Path, files: set[str] | None = None) -> bool:
    if files is None:
        files = {path.name for path in directory.iterdir() if path.is_file()}
    if files & _MARKERS:
        return True
    if "result.json" in files:
        try:
            result = read_result_json(directory / "result.json")
        except (OSError, ValueError):
            result = {}
        if result.keys() & {"task_success", "accepted", "integration"}:
            return True
    if (directory / "videos").is_dir() or any(Path(name).suffix.lower() in _VIDEO_SUFFIXES for name in files):
        return bool(recorded_videos(directory))
    return False


def discover(paths: Iterable[Path | str], *, include_root: bool = True) -> list[Path]:
    """Find run directories or, for replay, accept an explicitly selected run itself."""
    found: dict[Path, Path] = {}
    for raw in paths:
        root = Path(raw).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Run directory does not exist: {root}")
        if include_root and (root / "deployment.json").is_file():
            found.setdefault(root, root)
            continue
        for raw_dir, children, files in os.walk(root, followlinks=False):
            directory = Path(raw_dir)
            if (include_root or directory != root) and _is_run(directory, set(files)):
                found.setdefault(directory.resolve(), directory)
                if _MARKERS.intersection(files) or "result.json" in files:
                    children.clear()
                    continue
            if "pyvenv.cfg" in files:
                children.clear()
                continue
            children[:] = sorted(name for name in children if name not in _LEAVES)
            if directory == root:
                # In-tree aliases keep their links without publishing external archives.
                for name in children:
                    child = root / name
                    if child.is_symlink() and child.is_dir():
                        target = child.resolve()
                        if target.is_relative_to(root) and _is_run(target):
                            found.setdefault(target, child)
    return list(found.values())
