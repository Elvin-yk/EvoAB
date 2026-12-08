"""Precomputed convex-hull self-collision helper for OpenArm 2.0."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from evoab.embody.convex_hull import CheckConvexHullCollision

OPENARM_SIDES: tuple[str, str] = ("left", "right")
OPENARM_ARM_JOINTS = 7


def openarm_arm_joint_names(side: str) -> tuple[str, ...]:
    if side not in OPENARM_SIDES:
        raise ValueError(f"OpenArm side must be 'left' or 'right', got {side!r}")
    return tuple(f"openarm_{side}_joint{i}" for i in range(1, OPENARM_ARM_JOINTS + 1))


def openarm_joint_state(
    arms: Mapping[str, Sequence[float]],
    *,
    held_joints: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Build a named OpenArm joint-state mapping for ``CheckConvexHullCollision``."""
    state: dict[str, float] = dict(held_joints) if held_joints is not None else {}
    for side, angles in arms.items():
        names = openarm_arm_joint_names(side)
        if len(angles) != OPENARM_ARM_JOINTS:
            raise ValueError(f"OpenArm {side} arm requires {OPENARM_ARM_JOINTS} joint angles")
        for name, value in zip(names, angles, strict=True):
            state[name] = float(value)
    return state


def make_openarm_collision(
    *, bundle_path: Path | None = None, margin_m: float = 0.0,
) -> CheckConvexHullCollision:
    """Load the offline-precomputed bimanual OpenArm 2.0 convex-hull checker."""
    return CheckConvexHullCollision("openarm", bundle_path=bundle_path, margin_m=margin_m)
