"""Build a serial-arm chain from a MuJoCo model at its zero-joint reference."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from evoab.embody.kinematics import KinematicArm

if TYPE_CHECKING:
    import mujoco


def arm_chain(
    model: mujoco.MjModel,
    reference: mujoco.MjData,
    *,
    site: int,
    dofs: np.ndarray,
    qpos: np.ndarray,
    limits: np.ndarray,
) -> KinematicArm:
    import mujoco

    joints = model.dof_jntid[dofs]
    for joint_id in joints:
        if model.jnt_type[int(joint_id)] != mujoco.mjtJoint.mjJNT_HINGE:
            name = model.joint(int(joint_id)).name
            raise ValueError(f"arm_chain requires revolute (hinge) joints; {name!r} is not a hinge joint")
    if not np.allclose(reference.qpos[qpos], 0.0, atol=1e-9):
        raise ValueError("arm_chain requires reference MjData evaluated at zero arm joint angles")
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, reference.site_xmat[site])
    return KinematicArm.from_reference(
        qpos, limits, reference.xanchor[joints], reference.xaxis[joints],
        reference.site_xpos[site], quaternion,
        joint_names=tuple(model.joint(int(j)).name for j in joints),
    )
