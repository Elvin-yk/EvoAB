"""Build a serial-arm chain from the MuJoCo model at its zero-joint reference."""

import mujoco
import numpy as np

from evoab.embody.kinematics import KinematicArm


def arm_chain(model: mujoco.MjModel, reference: mujoco.MjData, *, site: int, dofs: np.ndarray,
              qpos: np.ndarray, limits: np.ndarray) -> KinematicArm:
    joints = model.dof_jntid[dofs]
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, reference.site_xmat[site])
    return KinematicArm.from_reference(qpos, limits, reference.xanchor[joints], reference.xaxis[joints],
                                      reference.site_xpos[site], quaternion,
                                      joint_names=tuple(model.joint(int(j)).name for j in joints))
