"""Offline FK reachability and manipulability voxel table for OpenArm 2.0."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from evoab.embody.capsule_path import SerialCapsuleGuard
from evoab.embody.kinematics import KinematicArm


@dataclass(frozen=True)
class ReachabilityGridSpec:
    """Grid bounds and resolution in base_link frame (metres)."""

    origin: tuple[float, float, float] = (-0.20, -0.76, 0.24)
    shape: tuple[int, int, int] = (28, 39, 26)  # x: [-0.20, 0.92], y: [-0.76, 0.80], z: [0.24, 1.28]
    resolution_m: float = 0.04


@dataclass
class ReachabilityVoxelTable:
    """Versioned V1 FK voxel table M(x, y, z) = (L, R, D, mu_L, mu_R) in base_link."""

    spec: ReachabilityGridSpec
    left_reachable: np.ndarray
    right_reachable: np.ndarray
    bimanual_overlap: np.ndarray
    left_manipulability: np.ndarray
    right_manipulability: np.ndarray
    samples_per_arm: int
    model_version: str = "openarm_v2.0_mujoco"

    def _index(self, point_base: np.ndarray) -> tuple[int, int, int] | None:
        rel = (np.asarray(point_base, dtype=float) - np.asarray(self.spec.origin, dtype=float)) / self.spec.resolution_m
        idx = np.floor(rel).astype(int)
        if np.any(idx < 0) or idx[0] >= self.spec.shape[0] or idx[1] >= self.spec.shape[1] or idx[2] >= self.spec.shape[2]:
            return None
        return int(idx[0]), int(idx[1]), int(idx[2])

    def query(self, point_base: np.ndarray) -> tuple[bool, bool, bool, float, float]:
        """Return (L, R, D, mu_L, mu_R) at a 3D point in base_link."""
        idx = self._index(point_base)
        if idx is None:
            return False, False, False, 0.0, 0.0
        return (
            bool(self.left_reachable[idx]),
            bool(self.right_reachable[idx]),
            bool(self.bimanual_overlap[idx]),
            float(self.left_manipulability[idx]),
            float(self.right_manipulability[idx]),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            origin=np.asarray(self.spec.origin, dtype=np.float64),
            shape=np.asarray(self.spec.shape, dtype=np.int32),
            resolution_m=np.float64(self.spec.resolution_m),
            left_reachable=self.left_reachable.astype(np.bool_),
            right_reachable=self.right_reachable.astype(np.bool_),
            bimanual_overlap=self.bimanual_overlap.astype(np.bool_),
            left_manipulability=self.left_manipulability.astype(np.float32),
            right_manipulability=self.right_manipulability.astype(np.float32),
            samples_per_arm=np.int64(self.samples_per_arm),
            model_version=np.array(self.model_version),
        )

    @classmethod
    def load(cls, path: Path) -> ReachabilityVoxelTable:
        data = np.load(path, allow_pickle=False)
        spec = ReachabilityGridSpec(
            origin=tuple(float(v) for v in data["origin"]),
            shape=tuple(int(v) for v in data["shape"]),
            resolution_m=float(data["resolution_m"]),
        )
        return cls(
            spec=spec,
            left_reachable=data["left_reachable"].astype(bool),
            right_reachable=data["right_reachable"].astype(bool),
            bimanual_overlap=data["bimanual_overlap"].astype(bool),
            left_manipulability=data["left_manipulability"].astype(np.float32),
            right_manipulability=data["right_manipulability"].astype(np.float32),
            samples_per_arm=int(data["samples_per_arm"]),
            model_version=str(data["model_version"]),
        )


def _batch_forward_and_manip(chain: KinematicArm, qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized FK and 6x7 Jacobian singular-value ratio for N joint vectors."""
    n = qs.shape[0]
    ndof = len(chain.axes)
    pos = np.zeros((n, 3), dtype=np.float64)
    rot = np.broadcast_to(np.eye(3, dtype=np.float64), (n, 3, 3)).copy()
    anchors = np.empty((n, ndof, 3), dtype=np.float64)
    axes_w = np.empty((n, ndof, 3), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)

    for i in range(ndof):
        pos += np.einsum("nij,j->ni", rot, chain.offsets[i])
        anchors[:, i, :] = pos
        axis = chain.axes[i]
        axes_w[:, i, :] = np.einsum("nij,j->ni", rot, axis)
        ax, ay, az = float(axis[0]), float(axis[1]), float(axis[2])
        k = np.array([[0.0, -az, ay], [az, 0.0, -ax], [-ay, ax, 0.0]], dtype=np.float64)
        outer = np.outer(axis, axis)
        c = np.cos(qs[:, i])[:, None, None]
        s = np.sin(qs[:, i])[:, None, None]
        r_local = c * eye3 + (1.0 - c) * outer + s * k
        rot = np.einsum("nij,njk->nik", rot, r_local)

    pos += np.einsum("nij,j->ni", rot, chain.offsets[-1])

    jac = np.empty((n, 6, ndof), dtype=np.float64)
    jac[:, :3, :] = np.cross(axes_w, pos[:, None, :] - anchors).transpose(0, 2, 1)
    jac[:, 3:, :] = axes_w.transpose(0, 2, 1)
    sv = np.linalg.svd(jac, compute_uv=False)
    ratio = np.where(sv[:, 0] > 1e-9, sv[:, -1] / np.maximum(sv[:, 0], 1e-9), 0.0)
    return pos, ratio


def build_fk_voxel_table(
    chains: Mapping[str, KinematicArm],
    capsule_guards: Mapping[str, SerialCapsuleGuard] | None = None,
    *,
    spec: ReachabilityGridSpec = ReachabilityGridSpec(),
    samples_per_arm: int = 200_000,
    seed: int = 0,
) -> ReachabilityVoxelTable:
    """Sample arm joint states via vectorized FK and populate V1 reachability & manipulability voxels."""
    rng = np.random.default_rng(seed)
    origin = np.asarray(spec.origin, dtype=float)
    shape = spec.shape

    reachable = {side: np.zeros(shape, dtype=bool) for side in ("left", "right")}
    manip = {side: np.zeros(shape, dtype=np.float32) for side in ("left", "right")}
    batch_size = 20_000

    for side in ("left", "right"):
        chain = chains[side]
        guard = None if capsule_guards is None else capsule_guards.get(side)
        low = chain.limits[:, 0]
        high = chain.limits[:, 1]

        # Keep top-3 highest-manipulability joint samples per voxel, then run capsule check once per voxel.
        candidates: dict[tuple[int, int, int], list[tuple[float, np.ndarray]]] = {}
        remaining = samples_per_arm
        while remaining > 0:
            cur = min(batch_size, remaining)
            remaining -= cur
            qs = rng.uniform(low, high, size=(cur, len(low)))
            pos, scores = _batch_forward_and_manip(chain, qs)
            idx = np.floor((pos - origin) / spec.resolution_m).astype(int)
            in_bounds = (
                (idx[:, 0] >= 0) & (idx[:, 0] < shape[0])
                & (idx[:, 1] >= 0) & (idx[:, 1] < shape[1])
                & (idx[:, 2] >= 0) & (idx[:, 2] < shape[2])
            )
            for r in np.nonzero(in_bounds)[0]:
                key = (int(idx[r, 0]), int(idx[r, 1]), int(idx[r, 2]))
                sc = float(scores[r])
                bucket = candidates.get(key)
                if bucket is None:
                    candidates[key] = [(sc, qs[r])]
                elif len(bucket) < 3:
                    bucket.append((sc, qs[r]))
                    bucket.sort(key=lambda item: item[0], reverse=True)
                elif sc > bucket[-1][0]:
                    bucket[-1] = (sc, qs[r])
                    bucket.sort(key=lambda item: item[0], reverse=True)

        for (ix, iy, iz), bucket in candidates.items():
            for sc, q_cand in bucket:
                if guard is None or guard.check_segment(q_cand.tolist(), q_cand.tolist()) is None:
                    reachable[side][ix, iy, iz] = True
                    manip[side][ix, iy, iz] = sc
                    break

    overlap = reachable["left"] & reachable["right"]
    return ReachabilityVoxelTable(
        spec=spec,
        left_reachable=reachable["left"],
        right_reachable=reachable["right"],
        bimanual_overlap=overlap,
        left_manipulability=manip["left"],
        right_manipulability=manip["right"],
        samples_per_arm=samples_per_arm,
    )
