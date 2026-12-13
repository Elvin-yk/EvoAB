"""Client integration spec for physical OpenArm 2.0 hardware episodes."""

from evoab.embody.openarm import HARDWARE


def get_integration_spec():
    from evoab.embody.runtime.registration import build_hardware_integration_spec
    from evoab.envs.episode_tools import BASE_MODULE, NAVIGATION_MODULE

    spec = build_hardware_integration_spec(HARDWARE)
    spec.tool_modules = (*spec.tool_modules, BASE_MODULE, NAVIGATION_MODULE)
    return spec
