"""Shared fixed-base MuJoCo embodiment adapters, kinematics, and tabletop scoring."""


def get_integration_spec():
    from evoab.envs.gripper import DIRECT_IK_TOOL_MODULES, build_gripper_spec, create_session
    from evoab.envs.gripper import validate_gripper_cli

    def validate(args):
        validate_gripper_cli(args)
        if args.action_model_url:
            raise ValueError("Fixed-base robot debugging supports direct control")

    return build_gripper_spec(name="robot_sim", create_session=create_session,
                              tool_modules=DIRECT_IK_TOOL_MODULES, validate_cli=validate)
