"""Compose Direct gripper tools with independent scene and hybrid providers."""
from __future__ import annotations

import argparse
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evoab.envs.base import IntegrationSpec
from evoab.envs.composition import ToolModule
from evoab.envs.episode_tools import EPISODE_MODULE, SCENE_MODULE, SKILLS_MODULE
from evoab.envs.hybrid import (
    HYBRID_MODULE, HybridOptions, add_hybrid_cli_args, validate_hybrid_cli,
)
from evoab.envs.prepared_episode import PreparedEpisodeSession
from evoab.tools.gripper.chunks import ChunkConfig
from evoab.tools.gripper.provider import GripperTools
from evoab.tools.gripper import provider as gripper
from evoab.tools.clean import RESULT_NOTES


class GripperModuleOptions(BaseModel):
    """Configuration options for the gripper motion capability (including ``move_chunk``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    chunk_representation: Literal["abs_eef", "delta_eef", "joint_abs"] = "abs_eef"
    chunk_horizon: tuple[int, int] = (3, 15)
    chunk_step_limits: tuple[float, float] = (0.02, 0.1)
    chunk_joint_step_limit_rad: float = Field(default=0.05, gt=0)

    @model_validator(mode="after")
    def valid_ranges(self):
        low, high = self.chunk_horizon
        if not 1 <= low <= high <= 64:
            raise ValueError("chunk_horizon must satisfy 1 <= MIN <= MAX <= 64")
        if min(self.chunk_step_limits) <= 0:
            raise ValueError("chunk_step_limits must be positive")
        return self

    def to_chunk_config(self) -> ChunkConfig:
        return ChunkConfig(
            representation=self.chunk_representation,
            min_horizon=self.chunk_horizon[0],
            max_horizon=self.chunk_horizon[1],
            translation_limit_m=float(self.chunk_step_limits[0]),
            rotation_limit_rad=float(self.chunk_step_limits[1]),
            joint_step_limit_rad=float(self.chunk_joint_step_limit_rad),
        )


class GripperOptions(HybridOptions):
    run_id: str | None = None
    task: str | None = None


def add_gripper_cli_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Gripper episode")
    group.add_argument("--run-id", help="Optional expected episode identity")
    group.add_argument("--task", help="Optional expected native task identity")
    add_hybrid_cli_args(parser)


def validate_gripper_cli(args: Any) -> None:
    validate_hybrid_cli(args)
    if args.sam3_url:
        address = urlsplit(args.sam3_url)
        if address.scheme not in {"http", "https"} or not address.hostname or address.query or address.fragment:
            raise ValueError("Perception endpoint must be an absolute HTTP(S) base URL")


def gripper_module(names=gripper.NAMES) -> ToolModule:
    description = ("Use move for pose/gripper/hold targets and move_chunk for direct control-step action chunks."
                   if "move" in names else "Check kinematic feasibility from the measured pose.")
    return ToolModule(
        "gripper",
        lambda session, selection: GripperTools(
            session.episode,
            names=selection.tools or names,
            chunk_config=selection.options.to_chunk_config(),
        ),
        gripper.tool_policies(names),
        tools=names,
        options=GripperModuleOptions,
        compact_prompt_contributions=RESULT_NOTES,
        label="Motion & Direct Control",
        description=description,
    )


GRIPPER_MODULE = gripper_module()
GRIPPER_IK_MODULE = gripper_module((*gripper.NAMES, gripper.CHECK_MOVE_FEASIBILITY))

#: Modules a Direct gripper environment can assemble; recipes select among them.
DIRECT_TOOL_MODULES = (SKILLS_MODULE, SCENE_MODULE, GRIPPER_MODULE, EPISODE_MODULE)
DIRECT_IK_TOOL_MODULES = (SKILLS_MODULE, SCENE_MODULE, GRIPPER_IK_MODULE, EPISODE_MODULE)
#: Gripper environments with an actor binding also offer Hybrid collaboration.
HYBRID_TOOL_MODULES = (SKILLS_MODULE, SCENE_MODULE, GRIPPER_MODULE, HYBRID_MODULE, EPISODE_MODULE)


def create_session(context, *, requirements_loader=None, binding_factory=None):
    return PreparedEpisodeSession(context, binding_factory=binding_factory,
                                  requirements_loader=requirements_loader)


def build_gripper_spec(*, name, create_session, tool_modules=DIRECT_TOOL_MODULES,
                       add_cli_args=add_gripper_cli_args,
                       validate_cli=validate_gripper_cli, config_model=GripperOptions):
    return IntegrationSpec(name=name, create_session=create_session,
        add_cli_args=add_cli_args, tool_modules=tool_modules,
        validate_cli=validate_cli, config_model=config_model)
