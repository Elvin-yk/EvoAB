"""A fixed OpenArm pedestal facing two graspable blocks on a table."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from evoab.embody.mujoco.stack import HALF_BLOCK

if TYPE_CHECKING:
    import mujoco

TABLE_HEIGHT = 0.38


def build_stack_model(pedestal: Path, seed: int) -> mujoco.MjModel:
    import mujoco

    spec = mujoco.MjSpec.from_file(str(pedestal))
    box = mujoco.mjtGeom.mjGEOM_BOX
    spec.worldbody.add_geom(name="stack_table", type=box, size=[0.27, 0.31, 0.025],
                            pos=[0.38, 0, TABLE_HEIGHT - 0.025], rgba=[0.67, 0.59, 0.47, 1])
    rng = np.random.default_rng(seed)
    home = spec.key("home")
    positions = list(home.qpos)
    for name, y, color in (("red", 0.19, [0.85, 0.10, 0.10, 1]),
                           ("blue", 0.065, [0.09, 0.25, 0.88, 1])):
        xyz = [0.39 + rng.uniform(-0.015, 0.015), y, TABLE_HEIGHT + HALF_BLOCK]
        body = spec.worldbody.add_body(name=name, pos=xyz)
        body.add_freejoint(name=f"{name}_free")
        body.add_geom(name=f"{name}_block", type=box, size=[HALF_BLOCK] * 3, mass=0.04,
                      rgba=color, friction=[1.5, 0.01, 0.001], condim=4)
        positions.extend([*xyz, 1, 0, 0, 0])
    home.qpos = positions
    return spec.compile()
