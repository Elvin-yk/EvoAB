"""Read run identity, outcome and current model usage."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from evoab.embody import ROBOT_BACKENDS
from evoab.apps.workbench import jobs
from evoab.records.artifacts.discovery import discover, recording_only
from evoab.records.artifacts.trajectory import read_run_records
from evoab.records.artifacts.usage import LLM_CALLS_FILE, collect_run_accounting, empty_usage

#: An unfinalized run whose files changed this recently counts as running.
RUNNING_WINDOW_S = 180
#: Launch records and logs written by Studio under the runs root.
STUDIO_DIR = ".studio"
#: Archive index file inside STUDIO_DIR mapping run key -> archived_at unix timestamp.
ARCHIVED_FILE = "archived.json"
# Existing Studio logs record the replay command emitted by their version of the monitor.
_RUN_DIR_LINE = re.compile(r"^(?:Replay later: evoab replay |Replay: evoab monitor --run-dir )(.+)$", re.MULTILINE)
_SAFE_LAUNCH_ID = re.compile(r"^[\w.-]+$", re.ASCII)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def collect_usage(run_dir: Path) -> dict[str, int]:
    return collect_run_accounting(run_dir)["usage"]


def _last_change(run_dir: Path) -> float:
    latest = run_dir.stat().st_mtime
    for name in (
        LLM_CALLS_FILE,
        "trajectory.jsonl",
        "monitor_frames.jsonl",
        "service.log",
        "agent/rounds.jsonl",
        "agent/live_state.json",
    ):
        try:
            latest = max(latest, (run_dir / name).stat().st_mtime)
        except OSError:
            continue
    responses = sorted(run_dir.glob("*_responses/exchange_*"))
    if responses:
        latest = max(latest, responses[-1].stat().st_mtime)
    return latest


def load_launches(root: Path) -> list[dict[str, Any]]:
    """Studio launch records, each with its resolved run directory if known."""
    launches = []
    for record_path in sorted((root / STUDIO_DIR).glob("*.json")):
        if record_path.name == ARCHIVED_FILE:
            continue
        record = _read_json(record_path)
        if record is None or not isinstance(record.get("launch_id"), str):
            continue
        log = record_path.with_suffix(".log")
        try:
            text = log.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        match = _RUN_DIR_LINE.search(text)
        record["run_dir"] = str(Path(match.group(1).strip()).expanduser().resolve()) if match else None
        record["log_tail"] = "\n".join(text.strip().splitlines()[-6:])
        record["alive"] = jobs.is_running(record)
        launches.append(record)
    return launches


def _first_event(directory: Path) -> dict:
    try:
        with (directory / "trajectory.jsonl").open("rb") as stream:
            record = json.loads(stream.readline())
            return record if isinstance(record, dict) else {}
    except (OSError, ValueError):
        return {}


def summarize_run(
    run_dir: Path, now: float | None = None, launch: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """Describe one run directory, or None if it is not a run."""
    now = time.time() if now is None else now
    run = read_run_records(run_dir)
    result = run.result
    launch = launch or {}
    movie_archive = recording_only(run_dir, result)
    if result is None and not movie_archive and not launch and not any((run_dir / name).is_file() for name in (
        "trajectory.jsonl", "monitor.json", "supervisor.json",
    )):
        return None
    outcome = run.native_outcome or {}
    supervisor = _read_json(run_dir / "supervisor.json") or {}
    monitor = _read_json(run_dir / "monitor.json") or {}
    deployment = _read_json(run_dir / "deployment.json") or {}
    mujoco_deployment = deployment if deployment.get("runtime") == "mujoco" else {}
    first = _first_event(run_dir)
    config = (result or {}).get("config") or {}
    instruction = (result or {}).get("instruction") or launch.get("instruction")
    if not instruction:
        instruction = monitor.get("instruction") or first.get("instruction")
    integration = (result or {}).get("integration") or config.get("integration") or launch.get("integration")
    integration = integration or monitor.get("integration") or first.get("integration")
    if not integration and mujoco_deployment:
        integration = "robot_sim"
    target = ROBOT_BACKENDS.get(integration)
    finished = result is not None
    verification = (result or {}).get("verification") if isinstance((result or {}).get("verification"), dict) else None
    v_completed = verification if (verification and verification.get("status") == "completed") else None
    v_result = v_completed.get("result") if v_completed else None
    verifying = bool(finished and verification and verification.get("status") == "pending" and launch.get("alive"))
    verdict_source: str | None = None
    err_text = str((result or {}).get("error") or "")
    user_interrupted = bool(
        "Interrupted by user" in err_text
        or (result or {}).get("stop_reason") == "cancelled"
        or (result or {}).get("failure_category") == "cancelled"
    )
    if verifying:
        status = "running"
    elif finished:
        if result.get("task_success") is True:
            status = "success"
            verdict_source = "native"
        elif user_interrupted:
            status = "interrupted"
            if v_completed and v_completed.get("backend") == "vlm":
                verdict_source = v_completed.get("verdict_source") or "vlm"
        elif result.get("error") or result.get("accepted") is False:
            status = "error"
            if v_completed and v_completed.get("backend") == "vlm":
                verdict_source = v_completed.get("verdict_source") or "vlm"
        elif result.get("task_success") is None:
            if v_result == "success":
                status = "success"
                verdict_source = v_completed.get("verdict_source") or "vlm"
            elif v_result == "failure":
                status = "failure"
                verdict_source = v_completed.get("verdict_source") or "vlm"
            elif not result.get("failure_category"):
                status = "unverified"
                if v_completed and v_completed.get("backend") == "vlm":
                    verdict_source = v_completed.get("verdict_source") or "vlm"
            else:
                status = "failure"
        else:
            status = "failure"
            verdict_source = "native"
    elif supervisor.get("state") in ("evaluator_failed", "deployment_failed", "cleanup_failed"):
        status = "error"
    elif movie_archive and not launch.get("alive"):
        status = "unverified"
    elif launch.get("alive") or (not launch and now - _last_change(run_dir) < RUNNING_WINDOW_S):
        status = "running"
    else:
        status = "interrupted"
    started = launch.get("started_at") or monitor.get("started_at") or first.get("timestamp") or first.get("timestamp_unix_s")
    if started is None:
        # The session directory includes its creation timestamp, even after an archive is copied.
        stamp = re.search(r"_(\d+)_[0-9a-f]{8}$", run_dir.name)
        started = int(stamp[1]) if stamp else run_dir.stat().st_ctime
    elapsed = (result or {}).get("elapsed_s")
    if elapsed is None:
        elapsed = (now if status == "running" else _last_change(run_dir)) - started
    try:
        accounting = collect_run_accounting(run_dir)
    except OSError:
        accounting = {"usage": empty_usage(), "usage_complete": False}
    if LLM_CALLS_FILE in ((result or {}).get("storage_errors") or {}):
        accounting["usage_complete"] = False
    identity = (result or {}).get("episode_identity") or {}
    # Prefer the environment service's authoritative native instruction over catalog titles
    # (e.g., LIBERO-10 catalog strings carry a "KITCHEN SCENE*" prefix the container omits).
    default_instruction = (
        (identity.get("metadata") or {}).get("instruction")
        or identity.get("task")
        or monitor.get("default_instruction")
        or launch.get("default_instruction")
    )
    custom_instruction = bool(
        launch.get("custom_instruction")
        or outcome.get("scene_outcome") is not None
        or (default_instruction and instruction and str(instruction).strip() != str(default_instruction).strip())
    )
    cleanup_failed = supervisor.get("state") == "cleanup_failed"
    cleanup_error = supervisor.get("cleanup_error") if cleanup_failed else None
    supervisor_error = (
        supervisor.get("error")
        if supervisor.get("state") in ("evaluator_failed", "deployment_failed", "cleanup_failed")
        else None
    )
    primary_error = (result or {}).get("error") or supervisor_error or launch.get("error")
    if not finished and cleanup_error:
        summary_error = (
            f"{primary_error} ({cleanup_error})"
            if primary_error and cleanup_error not in primary_error
            else (primary_error or cleanup_error)
        )
    else:
        summary_error = primary_error
    return {
        "id": run_dir.name,
        # Same id as the replay monitor's ``#run/<id>`` route.
        "monitor_id": hashlib.sha256(str(run_dir.resolve()).encode()).hexdigest()[:16],
        "launch_id": launch.get("launch_id"),
        "status": status,
        "cleanup_failed": cleanup_failed,
        "cleanup_error": cleanup_error,
        "recording_only": movie_archive and not launch.get("alive"),
        "instruction": instruction,
        "default_instruction": default_instruction,
        "custom_instruction": custom_instruction,
        "task": (result or {}).get("task_id") or launch.get("task") or mujoco_deployment.get("task"),
        "integration": integration,
        "profile": (
            launch.get("profile")
            or config.get("robot_sim")
            or config.get("runtime_profile")
            or mujoco_deployment.get("profile")
        ),
        "benchmark": (result or {}).get("suite") or launch.get("benchmark"),
        "embodiment": launch.get("embodiment"),
        "robot": target.robot if target else None,
        "backend": target.backend if target else None,
        "simulated": not target.physical if target else launch.get("simulated", True),
        "provider_id": launch.get("provider_id"),
        "provider": launch.get("provider_label"),
        "model": (result or {}).get("model_preset") or (result or {}).get("model") or launch.get("model"),
        "agent": (result or {}).get("agent_backend") or launch.get("agent"),
        "method_id": (result or {}).get("recipe") or launch.get("method"),
        "visible_tools": launch.get("visible_tools"),
        "params": launch.get("params"),
        "roles": (result or {}).get("roles") or [],
        "reasoning_effort": (result or {}).get("reasoning_effort") or launch.get("reasoning_effort"),
        "seed": (result or {}).get("seed"),
        "max_steps": config.get("max_steps") or launch.get("max_steps") or outcome.get("step_limit"),
        "started_at": started,
        "elapsed_s": round(float(elapsed), 1),
        "environment_steps": next(
            (v for v in (outcome.get("native_steps"), outcome.get("steps"), (result or {}).get("steps"))
             if v is not None),
            None,
        ),
        "task_success": (result or {}).get("task_success"),
        "verdict_source": verdict_source,
        "verification": verification,
        "verifying": verifying,
        "agent_message": (result or {}).get("agent_message"),
        "error": summary_error,
        **accounting,
        "timing": (result or {}).get("timing"),
    }


def _pending(launch: dict[str, Any], now: float) -> dict[str, Any]:
    """A launch whose run directory has not appeared yet."""
    alive = bool(launch.get("alive"))
    target = ROBOT_BACKENDS.get(launch.get("integration"))
    return {
        "id": None,
        "monitor_id": None,
        "launch_id": launch.get("launch_id"),
        "status": "starting" if alive else "failed",
        "task": launch.get("task"),
        "instruction": launch.get("instruction"),
        "default_instruction": launch.get("default_instruction"),
        "custom_instruction": bool(launch.get("custom_instruction")),
        "integration": launch.get("integration"),
        "profile": launch.get("profile"),
        "robot": target.robot if target else None,
        "backend": target.backend if target else None,
        "benchmark": launch.get("benchmark"),
        "embodiment": launch.get("embodiment"),
        "simulated": not target.physical if target else launch.get("simulated", True),
        "provider_id": launch.get("provider_id"),
        "provider": launch.get("provider_label"),
        "model": launch.get("model"),
        "agent": launch.get("agent"),
        "method_id": launch.get("method"),
        "visible_tools": launch.get("visible_tools"),
        "params": launch.get("params"),
        "roles": [],
        "reasoning_effort": launch.get("reasoning_effort"),
        "seed": None,
        "max_steps": launch.get("max_steps"),
        "started_at": launch.get("started_at"),
        "elapsed_s": round(float(launch.get("finished_at") or now) - float(launch.get("started_at") or now), 1),
        "environment_steps": None,
        "task_success": None,
        "verdict_source": None,
        "verification": None,
        "verifying": False,
        "agent_message": None,
        "error": None if alive else launch.get("error") or launch.get("log_tail"),
        "usage": empty_usage(),
        "usage_by_source": None,
        "usage_by_role": None,
        "usage_by_phase": None,
        "usage_by_model": None,
        "timing": None,
    }


def _method(method_id: str | None, agent: str) -> str:
    """``Method label · agent`` for a run, using the method library when the method still exists."""
    from evoab.agent.loop import agent_launch
    from evoab.recipe.methods import get_method

    try:
        method = get_method(method_id) if method_id else None
    except ValueError:
        method = None
    try:
        registered = agent_launch(agent) if agent != "—" else None
    except ValueError:
        registered = None
    agent_label = registered.label if registered is not None else agent
    label = method.recipe.label if method is not None else (method_id or "—")
    return f"{label} · {agent_label}"


def short_id(run: dict[str, Any]) -> str:
    """Display id: the random suffix of the run directory, else of the launch id."""
    if run.get("id"):
        return Path(run.get("directory") or run["id"]).name.rsplit("_", 1)[-1]
    return str(run.get("launch_id") or "").rsplit("_", 1)[-1]


def run_directories(root: Path) -> dict[str, Path]:
    """Map URL-segment IDs to run directories, including distinct runs with the same basename."""
    if not root.is_dir():
        return {}
    root = root.resolve()
    directories = {}
    for path in discover([root], include_root=False):
        relative = path.relative_to(root).as_posix()
        # Flat generated names keep their existing links. Nested IDs must fit one HTTP segment.
        run_id = relative
        if not re.fullmatch(r"[\w.-]+", relative, re.ASCII):
            run_id = "~" + hashlib.sha256(relative.encode()).hexdigest()
        directories[run_id] = path
    return directories


def _match_launches(
    root: Path, directories: dict[str, Path], launches: list[dict[str, Any]]
) -> tuple[dict[Path, dict[str, Any]], list[dict[str, Any]]]:
    """Match current paths first, then uniquely identifiable paths from a relocated archive."""
    relative_paths, basenames = defaultdict(set), defaultdict(set)
    current = {path.resolve() for path in directories.values()}
    for path in directories.values():
        target = path.resolve()
        for spelling in (path, target):
            parts = spelling.relative_to(root).parts
            relative_paths[parts].add(target)
            basenames[spelling.name].add(target)

    exact, relocated = defaultdict(list), defaultdict(list)
    pending = []
    for launch in launches:
        logged = launch.get("run_dir")
        if logged:
            path = Path(logged)
            if path in current:
                exact[path].append(launch)
                continue
            if original_root := launch.get("output_root"):
                old_root = Path(original_root)
                relative = path.relative_to(old_root).parts if path.is_relative_to(old_root) else ()
                candidates = relative_paths.get(relative, set())
            else:
                # An old root component may also be a directory inside the new archive.
                # All matching full relative paths are possible until the root is known.
                parts = path.parts
                candidates = set().union(*(relative_paths.get(parts[i:], ()) for i in range(len(parts))))
                if not candidates:
                    candidates = basenames.get(path.name, set())
            if candidates:
                if len(candidates) == 1:
                    relocated[next(iter(candidates))].append(launch)
                continue
            # A log that announced a run is not evidence of a failed launch after archival.
            if not launch.get("alive"):
                continue
        pending.append(launch)
    by_directory = {}
    for path in current:
        candidates = exact.get(path) or relocated.get(path, [])
        if len(candidates) == 1:
            by_directory[path] = candidates[0]
    return by_directory, pending


def _launch_run_dir_from_log(log_path: Path, max_bytes: int = 65_536) -> str | None:
    """Extract the announced run directory from the head of a Studio launch log."""
    try:
        with log_path.open("rb") as handle:
            head = handle.read(max_bytes).decode("utf-8", errors="replace")
    except OSError:
        return None
    match = _RUN_DIR_LINE.search(head)
    if not match:
        return None
    try:
        return str(Path(match.group(1).strip()).expanduser().resolve())
    except OSError:
        return None


def _load_launch_headers(root: Path) -> list[dict[str, Any]]:
    """Lightweight Studio launch descriptors for matching a run without full log reads or PID probes."""
    studio_dir = root / STUDIO_DIR
    try:
        entries = sorted(studio_dir.glob("*.json"))
    except OSError:
        return []
    launches: list[dict[str, Any]] = []
    for record_path in entries:
        if record_path.name == ARCHIVED_FILE:
            continue
        record = _read_json(record_path)
        if record is None or not isinstance(record.get("launch_id"), str):
            continue
        record["run_dir"] = _launch_run_dir_from_log(record_path.with_suffix(".log"))
        # _match_launches skips unmatched records with alive=False; keep False here since
        # we only look up launches that matched ``run_dir`` and probe PID liveness on the match.
        record["alive"] = False
        launches.append(record)
    return launches


def is_run_live(root: Path, run_dir: Path, directories: dict[str, Path] | None = None) -> bool:
    """Whether ``run_dir`` is still active according to Studio launch records or recent mtime."""
    resolved_root = root.resolve()
    resolved_dir = run_dir.resolve()
    dirs = directories if directories is not None else run_directories(resolved_root)
    by_dir, _ = _match_launches(resolved_root, dirs, _load_launch_headers(resolved_root))
    launch = by_dir.get(resolved_dir)
    if launch is not None:
        return jobs.is_running(launch)
    return time.time() - _last_change(resolved_dir) < RUNNING_WINDOW_S


def load_archived(root: Path) -> dict[str, float]:
    """Read run-key -> archived_at unix timestamp map from ``.studio/archived.json``."""
    data = _read_json(root / STUDIO_DIR / ARCHIVED_FILE)
    raw = (data or {}).get("archived") if isinstance(data, dict) else None
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    for key, stamp in raw.items():
        if isinstance(key, str) and isinstance(stamp, (int, float)):
            out[key] = float(stamp)
    return out


def _write_archived(studio_dir: Path, mapping: dict[str, float]) -> None:
    path = studio_dir / ARCHIVED_FILE
    payload = json.dumps({"archived": mapping}, indent=2, sort_keys=True, ensure_ascii=False)
    with NamedTemporaryFile("w", encoding="utf-8", dir=studio_dir, prefix=".archived-", suffix=".tmp", delete=False) as tmp:
        tmp.write(payload)
        temp_path = Path(tmp.name)
    try:
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def set_archived(root: Path, key: str, archived: bool, *, aliases: tuple[str, ...] = ()) -> float | None:
    """Persist archive state for ``key`` under ``.studio/archived.json`` atomically."""
    studio_dir = root.resolve() / STUDIO_DIR
    studio_dir.mkdir(parents=True, exist_ok=True)
    with (studio_dir / ".archived.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        mapping = load_archived(root)
        for alias in aliases:
            if alias and alias != key:
                mapping.pop(alias, None)
        if archived:
            stamp = mapping.get(key) or time.time()
            mapping[key] = stamp
        else:
            mapping.pop(key, None)
            stamp = None
        _write_archived(studio_dir, mapping)
        return stamp


def remove_archived_keys(root: Path, keys: tuple[str, ...]) -> None:
    """Drop archive entries for deleted runs when ``archived.json`` exists."""
    targets = {k for k in keys if k}
    if not targets:
        return
    studio_dir = root.resolve() / STUDIO_DIR
    if not (studio_dir / ARCHIVED_FILE).is_file():
        return
    with (studio_dir / ".archived.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        mapping = load_archived(root)
        changed = False
        for key in targets:
            if key in mapping:
                mapping.pop(key, None)
                changed = True
        if changed:
            _write_archived(studio_dir, mapping)


def launch_artifact_paths(root: Path, launch_id: str | None) -> list[Path]:
    """Return existing ``.studio/<launch_id>.{json,log}`` files for a safe launch ID."""
    if not launch_id or not _SAFE_LAUNCH_ID.fullmatch(launch_id):
        return []
    studio_dir = root.resolve() / STUDIO_DIR
    paths: list[Path] = []
    for suffix in (".json", ".log"):
        candidate = (studio_dir / f"{launch_id}{suffix}").resolve()
        if candidate.is_relative_to(studio_dir) and candidate.is_file():
            paths.append(candidate)
    return paths


def tree_size_bytes(path: Path) -> int:
    """Total byte size of files under ``path`` without following symlinks."""
    try:
        st = path.lstat()
    except OSError:
        return 0
    if not path.is_dir() or path.is_symlink():
        return st.st_size
    total = 0
    for dirpath, _dirnames, filenames in os.walk(path, followlinks=False):
        base = Path(dirpath)
        for name in filenames:
            try:
                total += (base / name).lstat().st_size
            except OSError:
                continue
    return total


def scan_runs(root: Path, directories: dict[str, Path] | None = None) -> list[dict[str, Any]]:
    """Runs throughout the archive plus pending launches, ordered by their start time."""
    root = root.resolve()
    now = time.time()
    if directories is None:
        directories = run_directories(root)
    by_dir, pending = _match_launches(root, directories, load_launches(root))
    archived_map = load_archived(root)
    runs = []
    for run_id, path in directories.items():
        relative = path.relative_to(root).as_posix()
        summary = summarize_run(path, now, by_dir.get(path.resolve()))
        if summary is not None:
            summary.update(id=run_id, directory=relative)
            runs.append(summary)
    runs.extend(_pending(launch, now) for launch in pending)
    runs.sort(key=lambda r: r["started_at"] or 0)
    counts: dict[tuple[Any, ...], int] = {}
    method_label = cache(_method)
    for run in runs:
        if run["id"]:
            key = (run.get("integration"), run.get("profile"), run.get("task"), run.get("model"))
            counts[key] = counts.get(key, 0) + 1
            run["attempt"] = counts[key]
        else:
            run["attempt"] = None
        run["short_id"] = short_id(run)
        run["method"] = method_label(run.get("method_id"), run.get("agent") or "—")
        run["key"] = f"run/{run['id']}" if run["id"] else f"launch/{run['launch_id']}"
        archived_at = archived_map.get(run["key"])
        if archived_at is None and run.get("launch_id"):
            archived_at = archived_map.get(f"launch/{run['launch_id']}")
        run["archived"] = archived_at is not None
        run["archived_at"] = archived_at
    runs.reverse()
    return runs


def _add(bucket: dict[str, Any], run: dict[str, Any]) -> None:
    bucket["runs"] = bucket.get("runs", 0) + 1
    bucket["success"] = bucket.get("success", 0) + (1 if run["status"] == "success" else 0)
    for name, value in run["usage"].items():
        bucket[name] = bucket.get(name, 0) + value


def usage_totals(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Usage overall and grouped by API, by API · model and by day."""
    overall: dict[str, Any] = {"runs": 0, "success": 0}
    groups: dict[str, dict[str, dict[str, Any]]] = {"by_provider": {}, "by_model": {}, "by_day": {}}
    for run in runs:
        provider = run.get("provider") or "—"
        day = time.strftime("%Y-%m-%d", time.localtime(run.get("started_at") or 0))
        _add(overall, run)
        _add(groups["by_provider"].setdefault(provider, {}), run)
        for model, usage in (run.get("usage_by_model") or {"—": run["usage"]}).items():
            _add(groups["by_model"].setdefault(model, {}), {**run, "usage": usage})
        _add(groups["by_day"].setdefault(day, {}), run)
    result: dict[str, Any] = {"overall": overall}
    for name, items in groups.items():
        ordered = sorted(items.items(), key=lambda kv: kv[0] if name == "by_day" else -kv[1].get("total_tokens", 0))
        result[name] = [{"key": key, **value} for key, value in ordered]
    return result
