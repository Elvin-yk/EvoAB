"""OpenArm 2.0 with the Enactic MuJoCo backend."""

from evoab.embody.backend import RobotBackend

MUJOCO = RobotBackend("openarm", "mujoco", "openarm_mujoco", __name__ + ".simulation", False)
