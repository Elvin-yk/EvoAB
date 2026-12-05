"""Galaxea R1 Lite and its prepared episode backends."""

from evoab.embody.backend import RobotBackend

HARDWARE = RobotBackend("r1_lite", "hardware", "r1_lite", __name__, True, default_port=18790)
MUJOCO = RobotBackend("r1_lite", "mujoco", "r1_lite_mujoco", __name__ + ".simulation", False, default_port=18790)
BACKENDS = (MUJOCO, HARDWARE)


def get_integration_spec():
    from evoab.agent.context.prompt import Prompt, register_prompt_builder
    from evoab.envs.gripper import DIRECT_IK_TOOL_MODULES, build_gripper_spec, validate_gripper_cli
    from evoab.envs.prepared_episode import PreparedEpisodeSession

    @register_prompt_builder(HARDWARE.integration)
    def prompt(context):
        return Prompt(
            user=context.task or (context.episode.instruction if context.episode else ""),
            system=(
                f"You control the `{HARDWARE.integration}` physical robot through the declared tools. "
                "Follow safety bounds, verify effects from live observations, and never replay uncertain motion."
            ),
        )

    def validate(args):
        validate_gripper_cli(args)
        if args.deploy or args.action_model_url:
            raise ValueError("R1 Lite hardware requires a prepared --env-url and local EvoAB control")

    spec = build_gripper_spec(name=HARDWARE.integration, create_session=PreparedEpisodeSession,
                              validate_cli=validate, tool_modules=DIRECT_IK_TOOL_MODULES)
    spec.allow_automatic_retry = False
    return spec
