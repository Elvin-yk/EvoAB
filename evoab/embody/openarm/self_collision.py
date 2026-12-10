"""Precomputed convex-hull self-collision helper for OpenArm 2.0."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import math
from pathlib import Path
from typing import Any

from evoab.embody.convex_hull import CheckConvexHullCollision

OPENARM_SIDES: tuple[str, str] = ("left", "right")
OPENARM_ARM_JOINTS = 7
OPENARM_FINGER_OPEN_RAD = math.pi / 4.0
OPENARM_FINGER_JOINTS: tuple[str, str] = (
    "openarm_left_finger_joint1",
    "openarm_right_finger_joint1",
)


def openarm_finger_joint_state(openings: Mapping[str, float]) -> dict[str, float]:
    """Convert normalized ``[0, 1]`` gripper openings to URDF finger joint angles.

    ``openarm.npz`` defines ``openarm_left_finger_joint1`` over ``[0, +pi/4]`` and
    ``openarm_right_finger_joint1`` over ``[-pi/4, 0]`` (0 = closed, magnitude pi/4 = open).
    """
    state: dict[str, float] = {}
    for side, raw in openings.items():
        if side not in OPENARM_SIDES:
            raise ValueError(f"OpenArm side must be 'left' or 'right', got {side!r}")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
            raise ValueError(f"OpenArm {side} gripper opening must be finite, got {raw!r}")
        opening = max(0.0, min(1.0, float(raw)))
        sign = 1.0 if side == "left" else -1.0
        state[f"openarm_{side}_finger_joint1"] = sign * opening * OPENARM_FINGER_OPEN_RAD
    return state


def openarm_arm_joint_names(side: str) -> tuple[str, ...]:
    if side not in OPENARM_SIDES:
        raise ValueError(f"OpenArm side must be 'left' or 'right', got {side!r}")
    return tuple(f"openarm_{side}_joint{i}" for i in range(1, OPENARM_ARM_JOINTS + 1))


def openarm_required_held_joints(active_sides: Collection[str]) -> tuple[str, ...]:
    """Return all joint names required in ``held_joints`` for bimanual OpenArm collision checks."""
    active = set(active_sides)
    if not active or not active <= set(OPENARM_SIDES):
        raise ValueError(f"OpenArm active_sides must be a non-empty subset of {OPENARM_SIDES}")
    required: list[str] = []
    for side in OPENARM_SIDES:
        if side not in active:
            required.extend(openarm_arm_joint_names(side))
    required.extend(OPENARM_FINGER_JOINTS)
    return tuple(required)


def validate_openarm_held_joints(active_sides: Collection[str], held_joints: Any) -> dict[str, float]:
    """Validate that ``held_joints`` supplies every inactive arm joint and both pinch finger joints."""
    if not isinstance(held_joints, Mapping):
        raise ValueError("OpenArm held_joints must be a mapping of measured joint positions")
    required = openarm_required_held_joints(active_sides)
    missing = [name for name in required if name not in held_joints]
    if missing:
        raise ValueError(
            "OpenArm held_joints is missing required measured joints for self-collision check: "
            + ", ".join(missing)
        )
    validated: dict[str, float] = {}
    for name, raw in held_joints.items():
        if not isinstance(name, str):
            raise ValueError(f"OpenArm held_joints keys must be strings, got {name!r}")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
            raise ValueError(f"OpenArm held joint {name!r} requires a finite numeric value, got {raw!r}")
        validated[name] = float(raw)
    return validated


def openarm_collision_arm(links: tuple[str, str], moving_arms: Collection[str]) -> str:
    """Attribute a bimanual OpenArm collision pair to the colliding or moving arm."""
    has_left = any(name.startswith("openarm_left_") for name in links)
    has_right = any(name.startswith("openarm_right_") for name in links)
    if has_left and not has_right:
        return "left"
    if has_right and not has_left:
        return "right"
    if len(moving_arms) == 1:
        return next(iter(moving_arms))
    return "left"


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
