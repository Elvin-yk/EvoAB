"""Operator-installed profiles for fixed-base robot debugging."""

import os
import re
from pathlib import Path
import tomllib
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, PositiveInt, model_validator

Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")]
Name = Annotated[str, Field(min_length=1)]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class Runtime(Settings):
    python: Path
    env: dict[str, str] = Field(default_factory=dict)


class ArmMapping(Settings):
    joints: list[Name] = Field(min_length=1)
    actuators: list[Name] = Field(min_length=1)
    ee_site: Name
    gripper_joints: list[Name] = Field(min_length=1)
    gripper_actuator: Name
    gripper_closed: FiniteFloat | None = None
    gripper_open: FiniteFloat | None = None
    grasp_site_description: Name | None = None


class RobotModel(Settings):
    control_hz: FiniteFloat = Field(default=20, gt=0)
    keyframe: Name = "home"
    calibrated: bool = True
    hardware_config: Path | None = None
    cameras: dict[Name, Name]
    arms: dict[Identifier, ArmMapping] = Field(min_length=1, max_length=2)

    @model_validator(mode="after")
    def check_bindings(self):
        if "scene" not in self.cameras:
            raise ValueError("Map a scene camera")
        joints, actuators = set(), set()
        for arm in self.arms.values():
            if len(arm.joints) != len(arm.actuators):
                raise ValueError("Each arm joint needs a corresponding position actuator")
            for used, names in ((joints, arm.joints + arm.gripper_joints),
                                (actuators, arm.actuators + [arm.gripper_actuator])):
                if len(set(names)) != len(names) or used.intersection(names):
                    raise ValueError("Joint and actuator bindings must be unique across arms")
                used.update(names)
        return self


class Task(Settings):
    id: Identifier
    title: Name
    scene_xml: Path
    instruction: Name
    max_steps: PositiveInt = 1200
    evaluator: str | None = None


class Profile(Settings):
    id: Identifier
    title: Name
    simulator: Literal["mujoco"]
    robot: Name
    runtime: Runtime
    robot_model: RobotModel
    tasks: list[Task] = Field(min_length=1)

    def task(self, task_id: str) -> Task:
        for task in self.tasks:
            if task.id == task_id:
                return task
        raise ValueError(f"Unknown task {task_id!r} in robot profile {self.id!r}")


def directory() -> Path:
    root = Path(os.environ.get("EVOAB_CONFIG_DIR") or Path.home() / ".config/evoab").expanduser()
    return root / "robots"


def load_profile(profile_id: str) -> Profile:
    if not isinstance(profile_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", profile_id):
        raise ValueError("Invalid robot simulation profile ID")
    path = directory() / f"{profile_id}.toml"

    def asset(value: Path) -> Path:
        filename = path.parent / value.expanduser()
        if not filename.is_file():
            raise ValueError(f"Missing file: {value}")
        return filename.absolute()

    try:
        with path.open("rb") as stream:
            profile = Profile.model_validate(tomllib.load(stream))
    except FileNotFoundError as error:
        raise ValueError(f"{path.name}: profile file not found") from error
    except (OSError, ValueError) as error:
        raise ValueError(f"{path.name}: {error}") from error
    if profile.id != profile_id or len({t.id for t in profile.tasks}) != len(profile.tasks):
        raise ValueError("Match the profile ID to its filename and give each task a unique ID")
    profile.runtime.python = asset(profile.runtime.python)
    if not os.access(profile.runtime.python, os.X_OK):
        raise ValueError("runtime.python must be executable")
    if profile.robot_model.hardware_config:
        profile.robot_model.hardware_config = asset(profile.robot_model.hardware_config)
    for task in profile.tasks:
        task.scene_xml = asset(task.scene_xml)
        if task.evaluator is not None:
            filename, _, function = task.evaluator.rpartition(":")
            if not filename or not function.isidentifier():
                raise ValueError("evaluator must be a Python file and function (file.py:function)")
            task.evaluator = f"{asset(Path(filename))}:{function}"
    return profile


def catalog() -> list[dict]:
    rows = []
    for path in sorted(directory().glob("*.toml")):
        try:
            p = load_profile(path.stem)
        except ValueError as error:
            rows.append({"id": path.stem, "error": str(error)})
            continue
        rows.append({"id": p.id, "title": p.title, "robot": p.robot,
                     "cameras": list(p.robot_model.cameras),
                     "tasks": [t.model_dump(include={"id", "title", "instruction", "max_steps"}) for t in p.tasks]})
    return rows
