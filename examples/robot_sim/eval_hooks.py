"""Native acceptance for the OpenArm example, evaluated at episode finish."""

import mujoco
import numpy as np


def check_lift(model, data, step):
    home = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, home, model.key("home").id)
    mujoco.mj_forward(model, home)
    site = model.site("left_ee_control_point").id
    delta = data.site_xpos[site] - home.site_xpos[site]
    relative = data.site_xmat[site].reshape(3, 3) @ home.site_xmat[site].reshape(3, 3).T
    angle = float(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
    error = float(np.linalg.norm(delta - [0, 0, 0.04]))
    return {"task_success": bool(step > 0 and error <= 0.005 and angle <= 0.05),
            "position_error_m": error, "orientation_error_rad": angle}
