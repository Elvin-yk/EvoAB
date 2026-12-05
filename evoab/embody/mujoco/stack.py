"""Native scoring shared by fixed-base MuJoCo block-stacking tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import mujoco

TASK = "stack_blocks"
INSTRUCTION = "Stack the red block on top of the blue block and release it."
HALF_BLOCK = 0.023
STABLE_STEPS = 10


def is_released_stack(model: mujoco.MjModel, data: mujoco.MjData, table_height: float) -> bool:
    red, blue = data.body("red"), data.body("blue")
    relative = red.xpos - blue.xpos
    if (np.linalg.norm(relative[:2]) > 0.018 or abs(relative[2] - 2 * HALF_BLOCK) > 0.006
            or abs(blue.xpos[2] - table_height - HALF_BLOCK) > 0.006):
        return False
    block_pair = {model.geom("red_block").id, model.geom("blue_block").id}
    red_id = model.geom("red_block").id
    touches_blue = False
    for contact in data.contact:
        pair = set(contact.geom)
        if pair == block_pair:
            touches_blue = True
        elif red_id in pair:
            return False
    return (touches_blue and np.linalg.norm(red.cvel) < 0.06 and np.linalg.norm(blue.cvel) < 0.06
            and red.xmat[8] > 0.95 and blue.xmat[8] > 0.95)
