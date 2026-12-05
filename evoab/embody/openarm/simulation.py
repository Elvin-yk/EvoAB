"""OpenArm 2.0 MuJoCo client integration."""

from evoab.embody.openarm import MUJOCO


def get_integration_spec():
    from evoab.envs.episode_tools import BASE_MODULE, NAVIGATION_MODULE
    from evoab.envs.gripper import DIRECT_IK_TOOL_MODULES
    from evoab.envs.simulation import build_simulation_spec

    spec = build_simulation_spec(MUJOCO.integration)
    spec.tool_modules = (*DIRECT_IK_TOOL_MODULES, BASE_MODULE, NAVIGATION_MODULE)
    return spec
