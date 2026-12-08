"""Precomputed convex-hull self-collision helper for Galaxea R1 Lite."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
import xml.etree.ElementTree as ET

from evoab.embody.convex_hull import CheckConvexHullCollision, load_convex_hull_bundle

from .interface import ARMS, arm_joints

_CORE_ARM_SUFFIXES: tuple[str, ...] = (
    "arm_base_link",
    "arm_link1",
    "arm_link2",
    "arm_link3",
    "arm_link4",
    "arm_link5",
    "arm_link6",
    "gripper_link",
)
_FINGER_TRAVEL_M = (0.05, -0.05)


def r1_required_links() -> tuple[str, ...]:
    """Return the stock arm link names expected in a calibrated R1 Lite URDF."""
    return tuple(f"{side}_{suffix}" for side in ARMS for suffix in _CORE_ARM_SUFFIXES)


def r1_finger_joint_state(openings: Mapping[str, float]) -> dict[str, float]:
    """Convert normalized gripper openings in [0, 1] to prismatic finger joint positions."""
    state: dict[str, float] = {}
    for side, opening in openings.items():
        if side not in ARMS:
            raise ValueError(f"Unknown R1 Lite arm side {side!r}")
        value = float(opening)
        state[f"{side}_gripper_finger_joint1"] = value * _FINGER_TRAVEL_M[0]
        state[f"{side}_gripper_finger_joint2"] = value * _FINGER_TRAVEL_M[1]
    return state


def r1_joint_state(
    arms: Mapping[str, Sequence[float]],
    *,
    held_joints: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Build a named R1 Lite joint-state mapping for ``CheckConvexHullCollision``."""
    state: dict[str, float] = dict(held_joints) if held_joints is not None else {}
    for side, angles in arms.items():
        names = arm_joints(side)
        if len(angles) != len(names):
            raise ValueError(f"R1 Lite {side} arm requires {len(names)} joint angles")
        for name, value in zip(names, angles, strict=True):
            state[name] = float(value)
    return state


def r1_collision_arm(links: tuple[str, str], moving_arms: Collection[str]) -> str:
    """Attribute a bimanual collision pair to the colliding or moving arm."""
    has_left = any(name.startswith("left_") for name in links)
    has_right = any(name.startswith("right_") for name in links)
    if has_left and not has_right:
        return "left"
    if has_right and not has_left:
        return "right"
    if len(moving_arms) == 1:
        return next(iter(moving_arms))
    return "left"


def make_r1_collision(
    robot: ET.Element | None = None,
    *,
    root_link: str = "base_link",
    bundle_path: Path | None = None,
    margin_m: float = 0.0,
) -> CheckConvexHullCollision:
    """Load the precomputed R1 Lite convex-hull checker, optionally bound to a URDF."""
    bundle = load_convex_hull_bundle("r1_lite", bundle_path=bundle_path)
    if robot is not None:
        required = r1_required_links() if bundle_path is None else ()
        bundle = bundle.with_urdf_kinematics(robot, root_link=root_link, required_links=required)
    return CheckConvexHullCollision.from_bundle(bundle, margin_m=margin_m)
