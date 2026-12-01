"""OpenArm 2.0 with the Enactic MuJoCo backend."""

from evoab.embody.backend import RobotBackend

MUJOCO = RobotBackend("openarm", "mujoco", "openarm_mujoco", __name__, False)


def get_integration_spec():
    from evoab.envs.gripper import DIRECT_IK_TOOL_MODULES
    from evoab.envs.simulation import build_simulation_spec

    spec = build_simulation_spec(MUJOCO.integration)
    spec.tool_modules = DIRECT_IK_TOOL_MODULES
    return spec
