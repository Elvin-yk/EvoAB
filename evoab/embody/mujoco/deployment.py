"""Own one profile-selected robot debug service for the evaluation supervisor."""

from pathlib import Path

from evoab.embody.mujoco.manifest import load_profile
from evoab.envs.docker.process import OwnedProcess, free_port
from evoab.envs.protocol.contracts import EpisodeInfo
from evoab.records.artifacts.run import write_json_atomic


class RobotSimDeployment:
    def __init__(self, args, output: Path, run_id: str):
        self.args = args
        self.output = output
        self.run_id = run_id
        self.process = None
        self.record = {"owned": True, "runtime": "mujoco", "profile": args.robot_sim,
                       "task": args.task, "run_id": run_id, "state": "starting"}

    def start(self) -> None:
        profile = load_profile(self.args.robot_sim)
        task = profile.task(self.args.task)
        port = free_port()
        self.url = f"http://127.0.0.1:{port}"
        command = [profile.runtime.python, "-m", "evoab.embody.mujoco.runner",
                   "--task", task.id, "--seed", str(self.args.seed),
                   "--run-id", self.run_id, "--port", str(port), "--output-dir", self.output / "environment"]
        self.process = OwnedProcess(command, environment=profile.runtime.env, log_path=self.output / "service.log",
                                    shutdown_timeout=self.args.shutdown_timeout_s)
        # Pin the resolved host profile before the runtime can change HOME or its config directory.
        self.process.start(input_data=profile.model_dump_json().encode())
        self.record.update(pid=self.process.process.pid, url=self.url)
        write_json_atomic(self.output / "deployment.json", self.record)
        self.info = self.process.wait_ready(self.url, {
            "integration": "robot_sim", "episode_id": self.run_id, "metadata.robot_sim": profile.id,
            "metadata.task_id": task.id, "metadata.seed": self.args.seed,
            "environment.metadata.physical_hardware": False,
        }, timeout=self.args.startup_timeout_s)
        info = EpisodeInfo.model_validate(self.info)
        if info.environment.metadata.get("physical_hardware") is not False or not info.episode_instance_id:
            raise ValueError("Expected a nonphysical robot simulation with a unique instance ID")
        self.args.episode_instance_id = info.episode_instance_id
        self.record.update(state="ready", episode_instance_id=info.episode_instance_id)
        write_json_atomic(self.output / "deployment.json", self.record)

    def close(self) -> None:
        if self.process is not None:
            self.process.close()
        self.record.update(state="closed", closed=True)
        if self.process is not None and self.process.process is not None:
            self.record.update(service_exit_code=self.process.process.returncode, forced_cleanup=self.process.forced)
        write_json_atomic(self.output / "deployment.json", self.record)
