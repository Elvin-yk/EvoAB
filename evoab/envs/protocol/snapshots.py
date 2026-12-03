"""Frozen sensor frames shared by capture, action records, and observers."""

from __future__ import annotations

import copy
import io
import math
import queue
import threading
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any
from types import MappingProxyType

import numpy as np
from PIL import Image

from evoab.records.artifacts.store import ArtifactStore


@dataclass(frozen=True)
class CameraFrame:
    rgb: np.ndarray
    depth_m: np.ndarray | None = None
    intrinsic_K: np.ndarray | None = None
    T_world_from_optical: np.ndarray | None = None
    calibration: Mapping[str, Any] | None = None

    def freeze(self) -> CameraFrame:
        rgb = np.array(self.rgb, dtype=np.uint8, copy=True)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("RGB must have shape [height, width, 3]")
        depth = _array(self.depth_m, np.float32)
        intrinsic = _array(self.intrinsic_K, np.float64)
        extrinsic = _array(self.T_world_from_optical, np.float64)
        if depth is not None and depth.shape != rgb.shape[:2]:
            raise ValueError("Depth and RGB must have the same dimensions")
        if (intrinsic is None) != (extrinsic is None):
            raise ValueError("Camera calibration requires both K and optical-to-world")
        if intrinsic is not None:
            if intrinsic.shape != (3, 3) or extrinsic.shape != (4, 4):
                raise ValueError("Camera calibration must have shapes [3,3] and [4,4]")
            if not np.isfinite(intrinsic).all() or not np.isfinite(extrinsic).all():
                raise ValueError("Camera calibration must be finite")
        for value in (rgb, depth, intrinsic, extrinsic):
            if value is not None:
                value.setflags(write=False)
        return CameraFrame(rgb, depth, intrinsic, extrinsic, _metadata(self.calibration, freeze=True))


@dataclass(frozen=True)
class CapturedHistoryFrame:
    """One real native capture; model padding and sampling belong to backends."""
    frame_id: str
    captured_at: float
    simulation_time_s: float
    state_version: int
    frame: CameraFrame

    def freeze(self) -> CapturedHistoryFrame:
        if not self.frame_id or self.state_version < 0:
            raise ValueError("History requires a frame ID and nonnegative state version")
        if any(not math.isfinite(value) or value < 0 for value in (self.captured_at, self.simulation_time_s)):
            raise ValueError("History timestamps must be finite and nonnegative")
        return CapturedHistoryFrame(self.frame_id, self.captured_at, self.simulation_time_s,
                                    self.state_version, self.frame.freeze())


@dataclass(frozen=True)
class CapturedObservation:
    episode_id: str
    state_version: int
    captured_at: float
    state: Mapping[str, Any]
    cameras: Mapping[str, CameraFrame]
    terminated: bool = False
    truncated: bool = False
    history: Mapping[str, tuple[CapturedHistoryFrame, ...]] = field(default_factory=dict)

    def freeze(self) -> CapturedObservation:
        return CapturedObservation(
            self.episode_id, self.state_version, self.captured_at,
            copy.deepcopy(dict(self.state)),
            {name: frame.freeze() for name, frame in self.cameras.items()},
            self.terminated, self.truncated,
            {name: tuple(sample.freeze() for sample in samples) for name, samples in self.history.items()},
        )


def image_recording_stride(control_hz: float) -> int:
    """Use the nearest native control step to a 400 ms sample period."""
    return max(1, round(0.4 * control_hz))


class SnapshotQueueFull(RuntimeError):
    """Background snapshot encoding queue is full; report the loss without blocking motion."""


@dataclass
class _PublishSlot:
    seq: int
    record: bool
    has_sample: bool
    done: bool = False
    snapshot_id: str | None = None
    archive_id: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class _AsyncPublishJob:
    slot: _PublishSlot
    observation: CapturedObservation
    retain: bool
    sampled_step: int | None
    estimated_bytes: int
    on_error: Callable[[Exception], None] | None


def _observation_bytes(observation: CapturedObservation) -> int:
    total = 0
    for frame in observation.cameras.values():
        total += frame.rgb.nbytes
        if frame.depth_m is not None:
            total += frame.depth_m.nbytes
    for samples in observation.history.values():
        for sample in samples:
            total += sample.frame.rgb.nbytes
    return total


class SnapshotStore:
    """Publish immutable snapshots without holding an environment execution lock."""

    def __init__(self, artifacts: ArtifactStore, *, max_pending: int = 64,
                 max_pending_bytes: int = 512 * 1024 * 1024):
        self.artifacts = artifacts
        self._lock = threading.RLock()
        self._ready = threading.Condition(self._lock)
        self._latest: str | None = None
        self._latest_seq = 0
        self._next_seq = 0
        self._records: list[str] = []
        self._samples: list[str] = []
        self._slots: deque[_PublishSlot] = deque()
        self._max_pending = max(1, int(max_pending))
        self._max_pending_bytes = max(1, int(max_pending_bytes))
        self._pending = 0
        self._pending_bytes = 0
        self._accepting = True
        self._closed = False
        self._queue: queue.Queue[_AsyncPublishJob | None] = queue.Queue()
        self._worker: threading.Thread | None = None

    def _ensure_worker_locked(self) -> None:
        if self._worker is None:
            self._worker = threading.Thread(
                target=self._run_worker,
                name="snapshot-publisher",
                daemon=True,
            )
            self._worker.start()

    def _encode_and_store(self, observation: CapturedObservation, *,
                          retain: bool, sampled_step: int | None) -> tuple[dict, dict, dict]:
        cameras = {}
        # Encoding and persistence run after copying; native buffers are no longer accessed.
        for name, frame in observation.cameras.items():
            stream = io.BytesIO()
            Image.fromarray(frame.rgb).save(stream, format="PNG", compress_level=1)
            cameras[name] = {
                "rgb": self.artifacts.put_bytes(stream.getvalue(), "image/png", retain=retain),
                "image_size": list(frame.rgb.shape[:2]),
                "depth_m": None if frame.depth_m is None else self.artifacts.put_array(frame.depth_m, retain=retain),
                "intrinsic_K": None if frame.intrinsic_K is None else frame.intrinsic_K.tolist(),
                "T_world_from_optical": (
                    None if frame.T_world_from_optical is None else frame.T_world_from_optical.tolist()
                ),
            }
            if frame.calibration is not None:
                cameras[name]["calibration"] = _metadata(frame.calibration)
        manifest = {
            "artifact_type": "environment_snapshot", "schema_version": 2,
            "episode_id": observation.episode_id,
            "state_version": observation.state_version,
            "captured_at": observation.captured_at,
            "state": dict(observation.state), "cameras": cameras,
            "terminated": observation.terminated, "truncated": observation.truncated,
        }
        if sampled_step is not None:
            manifest["sampled_step"] = sampled_step
        if observation.history:
            history = {}
            for name, samples in observation.history.items():
                if name not in cameras or not 1 <= len(samples) <= 4096:
                    raise ValueError("History requires a declared camera and 1..4096 real frames")
                entries, seen, previous = [], set(), None
                for sample in samples:
                    if sample.frame_id in seen or sample.state_version > observation.state_version:
                        raise ValueError("History contains duplicate IDs or a future state")
                    if previous is not None and (sample.simulation_time_s <= previous.simulation_time_s
                                                 or sample.state_version < previous.state_version):
                        raise ValueError("History must follow simulation time and state ordering")
                    stream = io.BytesIO()
                    Image.fromarray(sample.frame.rgb).save(stream, format="PNG", compress_level=1)
                    entries.append({"frame_id": sample.frame_id, "captured_at": sample.captured_at,
                                    "simulation_time_s": sample.simulation_time_s,
                                    "state_version": sample.state_version,
                                    "rgb": self.artifacts.put_bytes(stream.getvalue(), "image/png",
                                                                    retain=retain and sampled_step is None)})
                    seen.add(sample.frame_id)
                    previous = sample
                history[name] = entries
            manifest["history"] = history
        if retain and sampled_step is not None and "history" in manifest:
            archive = self.artifacts.put_json({key: value for key, value in manifest.items() if key != "history"})
            ref = self.artifacts.put_json(manifest, retain=False)
        else:
            ref = archive = self.artifacts.put_json(manifest, retain=retain)
        return manifest, ref, archive

    def _complete_slot(self, slot: _PublishSlot, *, snapshot_id: str | None = None,
                       archive_id: str | None = None, error: str | None = None) -> int:
        with self._lock:
            slot.done = True
            slot.snapshot_id = snapshot_id
            slot.archive_id = archive_id
            slot.error = error
            if snapshot_id is not None and slot.seq > self._latest_seq:
                self._latest = snapshot_id
                self._latest_seq = slot.seq
            while self._slots and self._slots[0].done:
                head = self._slots.popleft()
                if head.snapshot_id is not None:
                    if head.record:
                        self._records.append(head.snapshot_id)
                    if head.has_sample and head.archive_id is not None:
                        self._samples.append(head.archive_id)
            count = len(self._samples)
            self._ready.notify_all()
            return count

    def _run_worker(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                callback_error: Exception | None = None
                try:
                    _, ref, archive = self._encode_and_store(
                        job.observation, retain=job.retain, sampled_step=job.sampled_step,
                    )
                except Exception as error:  # noqa: BLE001 - report async failure without stalling the queue.
                    callback_error = error
                    with self._lock:
                        self._pending -= 1
                        self._pending_bytes -= job.estimated_bytes
                        self._complete_slot(job.slot, error=f"{type(error).__name__}: {error}")
                else:
                    with self._lock:
                        self._pending -= 1
                        self._pending_bytes -= job.estimated_bytes
                        self._complete_slot(
                            job.slot, snapshot_id=ref["artifact_id"], archive_id=archive["artifact_id"],
                        )
                if callback_error is not None and job.on_error is not None:
                    try:
                        job.on_error(callback_error)
                    except Exception:  # noqa: BLE001 - error callbacks must never kill the publisher thread.
                        pass
            finally:
                self._queue.task_done()

    def publish(self, observation: CapturedObservation, *, record: bool = False,
                retain: bool = True, sampled_step: int | None = None) -> dict:
        observation = observation.freeze()
        has_sample = sampled_step is not None and bool(observation.cameras) and self.artifacts.root is not None
        with self._lock:
            self._next_seq += 1
            slot = _PublishSlot(seq=self._next_seq, record=record, has_sample=has_sample)
            self._slots.append(slot)
        try:
            manifest, ref, archive = self._encode_and_store(
                observation, retain=retain, sampled_step=sampled_step,
            )
        except Exception as error:
            self._complete_slot(slot, error=f"{type(error).__name__}: {error}")
            raise
        snapshot_id = ref["artifact_id"]
        count = self._complete_slot(slot, snapshot_id=snapshot_id, archive_id=archive["artifact_id"])
        result = dict(manifest, snapshot_id=snapshot_id, manifest=ref)
        if count:
            result["sample_count"] = count
        return result

    def publish_async(self, observation: CapturedObservation, *, record: bool = False,
                      retain: bool = True, sampled_step: int | None = None,
                      on_error: Callable[[Exception], None] | None = None) -> None:
        """Freeze native buffers synchronously and encode/publish on a background thread."""
        observation = observation.freeze()
        estimated = _observation_bytes(observation)
        has_sample = sampled_step is not None and bool(observation.cameras) and self.artifacts.root is not None
        with self._lock:
            if not self._accepting:
                raise RuntimeError("Snapshot publisher is closed")
            if (self._pending >= self._max_pending
                    or (self._pending > 0 and self._pending_bytes + estimated > self._max_pending_bytes)):
                raise SnapshotQueueFull(
                    f"Snapshot publish queue is full: pending={self._pending}, bytes={self._pending_bytes}"
                )
            self._ensure_worker_locked()
            self._next_seq += 1
            slot = _PublishSlot(seq=self._next_seq, record=record, has_sample=has_sample)
            self._slots.append(slot)
            self._pending += 1
            self._pending_bytes += estimated
            self._queue.put(_AsyncPublishJob(
                slot=slot,
                observation=observation,
                retain=retain,
                sampled_step=sampled_step,
                estimated_bytes=estimated,
                on_error=on_error,
            ))

    def flush(self) -> None:
        """Wait for all queued background snapshot publishes to finish and drain in order."""
        self._queue.join()

    def close(self) -> None:
        """Stop accepting background publishes, drain pending encodes, and join the worker."""
        worker: threading.Thread | None
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._accepting = False
            worker = self._worker
        if worker is not None:
            self.flush()
            self._queue.put(None)
            worker.join()

    def sampled_images(self, start: int) -> list[dict]:
        """Resolve archived paths after the corresponding files are published."""
        with self._lock:
            if not 0 <= start <= len(self._samples):
                raise LookupError("Invalid sample cursor")
            ids = self._samples[start:]
        samples = []
        for snapshot_id in ids:
            path = self.artifacts.local_path(snapshot_id)
            manifest = self.artifacts.read_json(snapshot_id)
            images = {name: str(self.artifacts.local_path(frame["rgb"]["artifact_id"]))
                      for name, frame in manifest["cameras"].items()}
            samples.append({"native_step": manifest["sampled_step"], "captured_at": manifest["captured_at"],
                            "snapshot_ref": str(path), "image_paths": images})
        return samples

    def get(self, snapshot_id: str) -> dict:
        try:
            manifest = self.artifacts.read_json(snapshot_id)
        except (ValueError, UnicodeError) as error:
            raise LookupError(f"Artifact is not a snapshot: {snapshot_id}") from error
        if not isinstance(manifest, dict) or manifest.get("artifact_type") != "environment_snapshot":
            raise LookupError(f"Artifact is not a snapshot: {snapshot_id}")
        if manifest.get("schema_version") != 2:
            raise LookupError(f"Unsupported snapshot schema: {snapshot_id}")
        return dict(manifest, snapshot_id=snapshot_id, manifest=self.artifacts.describe(snapshot_id))

    def latest(self) -> dict:
        with self._lock:
            snapshot_id = self._latest
        if snapshot_id is None:
            raise LookupError("No observation has been published")
        return self.get(snapshot_id)

    def record(self, index: int = -1) -> dict:
        with self._lock:
            if index < -1:
                raise LookupError(f"Unknown completed record: {index}")
            if index == -1:
                while any(slot.record for slot in self._slots):
                    self._ready.wait()
            else:
                while len(self._records) <= index and any(slot.record for slot in self._slots):
                    self._ready.wait()
            if not self._records or index >= len(self._records):
                raise LookupError(f"Unknown completed record: {index}")
            actual_index = len(self._records) - 1 if index == -1 else index
            snapshot_id = self._records[actual_index]
        return dict(self.get(snapshot_id), record_index=actual_index)

    def frame(self, snapshot_id: str, camera: str) -> CameraFrame:
        payload = self.get(snapshot_id)["cameras"][camera]
        rgb = np.asarray(Image.open(io.BytesIO(self.artifacts.read_bytes(payload["rgb"]["artifact_id"]))))
        depth = payload["depth_m"]
        return CameraFrame(
            rgb, None if depth is None else self.artifacts.read_array(depth["artifact_id"]),
            payload["intrinsic_K"], payload["T_world_from_optical"], payload.get("calibration"),
        ).freeze()


def _array(value, dtype):
    return None if value is None else np.array(value, dtype=dtype, copy=True)


def _metadata(value, *, freeze=False):
    if isinstance(value, Mapping):
        result = {key: _metadata(item, freeze=freeze) for key, item in value.items()}
        return MappingProxyType(result) if freeze else result
    if isinstance(value, (list, tuple)):
        result = [_metadata(item, freeze=freeze) for item in value]
        return tuple(result) if freeze else result
    return copy.deepcopy(value)
