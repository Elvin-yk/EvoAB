"""On-demand and batch initial-frame scene preview cache for Studio and Workbench.

Previews are stored under ``<runtime.root>/scene_previews/<task_hash>/`` with:
- ``scene.jpg``: primary tabletop / scene camera view at step 0
- ``wrist.jpg``: optional wrist / gripper camera view at step 0
- ``meta.json``: ``{"task", "cameras", "objects", "rendered_at"}``

Rendering runs inside the benchmark's prepared Docker container (one container per batch)
and never imports simulator packages on the host.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

from evoab.apps.workbench.benchmarks import PreparedRuntime

SUPPORTED_PREVIEW_INTEGRATIONS = frozenset({"libero", "libero_pro", "calvin"})
VALID_CAMERAS = frozenset({"scene", "wrist"})


def task_preview_key(task_id: str) -> str:
    return hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:24]


def preview_root(runtime: PreparedRuntime) -> Path:
    return runtime.root / "scene_previews"


def _confined_preview_root(runtime: PreparedRuntime) -> Path | None:
    """Return resolved preview directory only when it stays strictly inside ``runtime.root``."""
    root_resolved = runtime.root.resolve()
    base = preview_root(runtime).resolve()
    if base == root_resolved or not base.is_relative_to(root_resolved):
        return None
    return base


def preview_image_path(runtime: PreparedRuntime, task_id: str, camera: str = "scene") -> Path | None:
    if camera not in VALID_CAMERAS or task_id not in runtime.tasks:
        return None
    base = _confined_preview_root(runtime)
    if base is None or not base.is_dir():
        return None
    candidate = (base / task_preview_key(task_id) / f"{camera}.jpg").resolve()
    if not candidate.is_relative_to(base) or not candidate.is_file():
        return None
    return candidate


def read_preview_info(runtime: PreparedRuntime, task_id: str) -> dict[str, Any]:
    """Read cached preview URLs and object tags for ``task_id`` (fast, host-only)."""
    info: dict[str, Any] = {}
    base = _confined_preview_root(runtime)
    encoded_task = quote(task_id, safe="/")
    int_seg = quote(runtime.integration, safe="")
    prof_seg = quote(runtime.profile, safe="")

    if base is not None and base.is_dir() and is_preview_complete(base, task_id):
        task_dir = (base / task_preview_key(task_id)).resolve()
        if task_dir.is_relative_to(base) and task_dir.is_dir():
            scene_file = (task_dir / "scene.jpg").resolve()
            wrist_file = (task_dir / "wrist.jpg").resolve()
            meta_file = (task_dir / "meta.json").resolve()
            if scene_file.is_relative_to(base) and scene_file.is_file():
                try:
                    ver = scene_file.stat().st_mtime_ns
                except OSError:
                    ver = 0
                info["preview_url"] = f"/api/benchmarks/{int_seg}/{prof_seg}/previews/{encoded_task}?camera=scene&v={ver}"
            if wrist_file.is_relative_to(base) and wrist_file.is_file():
                try:
                    ver = wrist_file.stat().st_mtime_ns
                except OSError:
                    ver = 0
                info["wrist_preview_url"] = f"/api/benchmarks/{int_seg}/{prof_seg}/previews/{encoded_task}?camera=wrist&v={ver}"
            if meta_file.is_relative_to(base) and meta_file.is_file():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    meta = {}
                if isinstance(meta, dict) and isinstance(meta.get("objects"), list):
                    info["scene_objects"] = meta["objects"]

    if "scene_objects" not in info and runtime.integration == "calvin":
        from evoab.envs.calvin.preview import SCENE_D_OBJECTS
        info["scene_objects"] = list(SCENE_D_OBJECTS)
    return info


def is_preview_complete(base: Path, task_id: str) -> bool:
    """True only when ``meta.json`` (written last) and every declared camera file exist inside ``base``."""
    task_dir = (base / task_preview_key(task_id)).resolve()
    if not task_dir.is_relative_to(base) or not task_dir.is_dir():
        return False
    meta_file = (task_dir / "meta.json").resolve()
    if not meta_file.is_relative_to(base) or not meta_file.is_file():
        return False
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(meta, dict) or meta.get("complete") is False:
        return False
    cameras = meta.get("cameras")
    if isinstance(cameras, list) and cameras:
        required = tuple(c for c in cameras if c in VALID_CAMERAS) or ("scene",)
    else:
        required = ("scene",)
    for cam in required:
        cam_file = (task_dir / f"{cam}.jpg").resolve()
        if not cam_file.is_relative_to(base) or not cam_file.is_file():
            return False
    return True


def count_cached_previews(runtime: PreparedRuntime, task_ids: list[str] | None = None) -> int:
    base = _confined_preview_root(runtime)
    if base is None or not base.is_dir():
        return 0
    targets = task_ids if task_ids is not None else list(runtime.tasks)
    return sum(1 for task_id in targets if is_preview_complete(base, task_id))


@dataclass
class _RenderJob:
    running: bool = False
    done: int = 0
    total: int = 0
    current: str | None = None
    failed: int = 0
    error: str | None = None
    updated_at: float = field(default_factory=time.time)
    pending: list[tuple[str, bool]] = field(default_factory=list)
    in_flight: set[str] = field(default_factory=set)


class ScenePreviewManager:
    """Serialize background preview rendering per ``(integration, profile)``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[tuple[str, str], _RenderJob] = {}

    @staticmethod
    def _can_render_on_host(runtime: PreparedRuntime) -> tuple[bool, str | None]:
        if runtime.integration not in SUPPORTED_PREVIEW_INTEGRATIONS:
            return False, f"{runtime.integration} does not provide automatic scene preview rendering"
        if not runtime.container or not runtime.python.startswith("docker://"):
            return False, "Scene preview rendering requires a Docker container runtime"
        if shutil.which("docker") is None:
            return False, "Docker is not available on this host"
        if runtime.native_root is None:
            return False, "Prepared runtime is missing native_root metadata"
        if _confined_preview_root(runtime) is None:
            return False, "Scene preview directory escapes runtime root"
        return True, None

    def status(self, runtime: PreparedRuntime) -> dict[str, Any]:
        key = (runtime.integration, runtime.profile)
        supported, reason = self._can_render_on_host(runtime)
        with self._lock:
            job = self._jobs.get(key)
            running = bool(job and job.running)
            done = job.done if job else 0
            total = job.total if job else 0
            current = job.current if job else None
            failed = job.failed if job else 0
            error = job.error if job else (None if supported else reason)
        return {
            "integration": runtime.integration,
            "profile": runtime.profile,
            "supported": supported,
            "running": running,
            "done": done,
            "total": total,
            "current": current,
            "failed": failed,
            "error": error,
            "cached": count_cached_previews(runtime),
            "task_count": len(runtime.tasks),
        }

    def ensure(self, runtime: PreparedRuntime, tasks: list[str], *, force: bool = False) -> dict[str, Any]:
        """Queue uncached ``tasks`` for background single-container rendering."""
        valid = list(dict.fromkeys(t for t in tasks if t in runtime.tasks))
        base = _confined_preview_root(runtime)
        if base is None:
            return self.status(runtime)
        todo = valid if force else [t for t in valid if not is_preview_complete(base, t)]
        if not todo:
            return self.status(runtime)

        supported, reason = self._can_render_on_host(runtime)
        if not supported:
            snap = self.status(runtime)
            snap["error"] = reason
            return snap

        key = (runtime.integration, runtime.profile)
        start_thread = False
        entries = [(t, force) for t in todo]
        with self._lock:
            job = self._jobs.get(key)
            if job is None or not job.running:
                job = _RenderJob(running=True, done=0, total=len(entries), current=todo[0], pending=list(entries))
                self._jobs[key] = job
                start_thread = True
            else:
                existing = {t for t, _ in job.pending} | job.in_flight
                added = [(t, f) for t, f in entries if f or t not in existing]
                if added:
                    # Prioritize small on-demand single-task requests ahead of background batch queues.
                    if len(added) <= 2:
                        job.pending = added + job.pending
                    else:
                        job.pending.extend(added)
                    job.total += len(added)
                job.updated_at = time.time()

        if start_thread:
            thread = threading.Thread(
                target=self._worker,
                args=(runtime, key),
                name=f"evoab-preview-{runtime.integration}",
                daemon=True,
            )
            thread.start()
        return self.status(runtime)

    @staticmethod
    def _batch_timeout_s(runtime: PreparedRuntime, count: int) -> float:
        """Bounded per-batch watchdog timeout scaled by integration and batch size."""
        if runtime.integration == "calvin":
            return max(120.0, 90.0 + 2.0 * count)
        return max(120.0, 60.0 + 30.0 * count)

    def _build_container_command(
        self,
        runtime: PreparedRuntime,
        batch: list[str],
        out_dir: Path,
        *,
        container_name: str | None = None,
    ) -> list[str]:
        from evoab.envs.docker import container

        image, inner = container.parse(runtime.python)
        root_flag, extra_mounts, code_flag = container.options(runtime.python)
        gpu_flag = 0 if (runtime.container or {}).get("gpu", True) else False
        spec = container.spec_for(runtime.integration)
        env_vars = dict(spec.environment) if spec else {}
        mounts = [*extra_mounts, str(out_dir)]
        prefix = container.run_prefix(
            image,
            gpu=gpu_flag,
            environment=env_vars,
            mounts=mounts,
            name=container_name,
            root=root_flag,
            code=code_flag,
        )
        if runtime.integration in ("libero", "libero_pro"):
            return prefix + [
                inner, "-m", "evoab.envs.libero.preview",
                "--benchmark", runtime.integration,
                "--native-root", str(runtime.native_root),
                "--output-dir", str(out_dir),
                "--tasks-json", json.dumps(batch),
            ]
        if runtime.integration == "calvin":
            assert runtime.native_root is not None
            return prefix + [
                inner, "-m", "evoab.envs.calvin.preview",
                "--native-root", str(runtime.native_root),
                "--benchmark-root", str(runtime.native_root.parent),
                "--output-dir", str(out_dir),
                "--tasks-json", json.dumps(batch),
            ]
        raise ValueError(f"Unsupported preview integration: {runtime.integration}")

    def _worker(self, runtime: PreparedRuntime, key: tuple[str, str]) -> None:
        from evoab.envs.docker import container

        try:
            out_dir = _confined_preview_root(runtime)
            if out_dir is None:
                raise RuntimeError("Scene preview directory escapes runtime root")
            out_dir.mkdir(parents=True, exist_ok=True)
            while True:
                with self._lock:
                    job = self._jobs[key]
                    job.in_flight.clear()
                    if not job.pending:
                        job.running = False
                        job.current = None
                        job.updated_at = time.time()
                        return
                    # Take up to 20 tasks per container invocation (CALVIN renders all queued in 1 shot).
                    limit = len(job.pending) if runtime.integration == "calvin" else 20
                    raw_batch = job.pending[:limit]
                    job.pending = job.pending[limit:]
                    batch: list[str] = []
                    skipped = 0
                    for task_id, task_force in raw_batch:
                        if not task_force and is_preview_complete(out_dir, task_id):
                            skipped += 1
                        else:
                            batch.append(task_id)
                    if skipped:
                        job.done += skipped
                    if not batch:
                        job.updated_at = time.time()
                        continue
                    job.in_flight = set(batch)
                    job.current = batch[0]
                    job.updated_at = time.time()

                container_name = f"evoab-preview-{runtime.integration.replace('_', '-')}-{uuid.uuid4().hex[:12]}"
                cmd = self._build_container_command(runtime, batch, out_dir, container_name=container_name)
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                )
                timed_out = threading.Event()
                timeout_s = self._batch_timeout_s(runtime, len(batch))

                def _on_timeout(p=proc, cname=container_name, evt=timed_out) -> None:
                    evt.set()
                    try:
                        container.remove(cname)
                    except Exception:  # noqa: BLE001 - best-effort container termination on timeout
                        pass
                    try:
                        p.kill()
                    except OSError:
                        pass

                watchdog = threading.Timer(timeout_s, _on_timeout)
                watchdog.daemon = True
                watchdog.start()
                completed_in_batch = 0
                tail: list[str] = []
                try:
                    assert proc.stdout is not None
                    for raw_line in proc.stdout:
                        line = raw_line.strip()
                        if not line:
                            continue
                        tail.append(line)
                        if len(tail) > 12:
                            tail.pop(0)
                        if line.startswith("PREVIEW_DONE "):
                            done_task = line[len("PREVIEW_DONE "):].strip()
                            completed_in_batch += 1
                            with self._lock:
                                job = self._jobs[key]
                                job.done += 1
                                job.current = done_task
                                job.updated_at = time.time()
                    rc = proc.wait()
                finally:
                    watchdog.cancel()
                if timed_out.is_set():
                    tail.append(f"Preview container timed out after {int(timeout_s)}s")
                    rc = rc or -1
                if container.options(runtime.python).root:
                    container.hand_back(runtime.python, out_dir)
                if rc != 0:
                    missed = max(0, len(batch) - completed_in_batch)
                    err_msg = tail[-1] if tail else f"Preview container exited with code {rc}"
                    with self._lock:
                        job = self._jobs[key]
                        job.failed += missed
                        job.error = err_msg[:240]
                        job.pending.clear()
                        job.in_flight.clear()
                        job.running = False
                        job.current = None
                        job.updated_at = time.time()
                    return
        except Exception as exc:  # noqa: BLE001 - worker errors report via status instead of crashing thread
            with self._lock:
                job = self._jobs.get(key)
                if job is not None:
                    job.error = str(exc)[:240]
                    job.pending.clear()
                    job.in_flight.clear()
                    job.running = False
                    job.current = None
                    job.updated_at = time.time()


_manager = ScenePreviewManager()


def manager() -> ScenePreviewManager:
    return _manager
