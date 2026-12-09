"""OpenArm 2.0 backends; native dependencies load on the service host."""

from evoab.embody.backend import RobotBackend

MUJOCO = RobotBackend("openarm", "mujoco", "openarm_mujoco", __name__ + ".simulation", False, default_port=18792)
MOBILE_MUJOCO = RobotBackend(
    "openarm_mobile", "mujoco", "openarm_mobile_mujoco", __name__ + ".mobile_simulation", False, default_port=18795
)
HARDWARE = RobotBackend("openarm", "hardware", "openarm", __name__ + ".hardware", True, default_port=18791)
GAZEBO = RobotBackend("openarm", "gazebo", "openarm_gazebo", __name__, False, default_port=18794)
BACKENDS = (MUJOCO, MOBILE_MUJOCO, HARDWARE, GAZEBO)


def reach_instruction(side: str) -> str:
    return (f"Measure the starting pose of the {side} wrist. Raise it by 4 cm along "
            "arm_origin +Z while keeping its orientation. Verify and report the measured "
            "lift. The target tolerances are 5 mm and 0.05 rad.")


def get_integration_spec():
    from evoab.envs.gripper import DIRECT_IK_TOOL_MODULES
    from evoab.envs.simulation import build_simulation_spec

    spec = build_simulation_spec(GAZEBO.integration)
    spec.tool_modules = DIRECT_IK_TOOL_MODULES
    spec.deployment_module = __name__ + ".deployment"
    return spec
