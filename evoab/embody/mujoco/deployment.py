"""Own one profile-selected robot debug service for the evaluation supervisor."""

from pathlib import Path
import time

from evoab.embody.mujoco.manifest import load_profile
from evoab.envs.docker.process import OwnedProcess, defer_cancellation_signals, free_port
from evoab.envs.protocol.contracts import EpisodeInfo
from evoab.records.artifacts.run import write_json_atomic


class RobotSimDeployment:
    def __init__(self, args, output: Path, run_id: str):
        self.args = args
        self.output = Path(output)
        self.run_id = run_id
        self.process = None
        self._closed = False
        self.record = {"owned": True, "runtime": "mujoco", "profile": args.robot_sim,
                       "task": args.task, "run_id": run_id, "state": "starting", "started_at": time.time()}

    def _save(self) -> None:
        write_json_atomic(self.output / "deployment.json", self.record)

    def start(self) -> None:
        if self._closed:
            raise RuntimeError("Deployment is closed")
        self.output.mkdir(parents=True, exist_ok=True)
        self._save()
        try:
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
            self._save()
            self.info = self.process.wait_ready(self.url, {
                "integration": "robot_sim", "episode_id": self.run_id, "metadata.robot_sim": profile.id,
                "metadata.task_id": task.id, "metadata.seed": self.args.seed,
                "environment.metadata.physical_hardware": False,
            }, timeout=self.args.startup_timeout_s)
            info = EpisodeInfo.model_validate(self.info)
            if info.environment.metadata.get("physical_hardware") is not False or not info.episode_instance_id:
                raise ValueError("Expected a nonphysical robot simulation with a unique instance ID")
            self.args.episode_instance_id = info.episode_instance_id
            self.record.update(state="ready", ready_at=time.time(), episode_instance_id=info.episode_instance_id)
            self._save()
        except KeyboardInterrupt:
            # Preserve state="starting" so trace inspection reports an interrupted startup.
            with defer_cancellation_signals():
                try:
                    self.close()
                except Exception:
                    pass
            raise
        except Exception as error:
            with defer_cancellation_signals():
                self.record.update(state="failed", failed_at=time.time(), error=str(error), error_type=type(error).__name__)
                try:
                    self.close()
                except Exception:
                    pass
                finally:
                    self._save()
            raise

    def close(self) -> None:
        if self._closed:
            return
        with defer_cancellation_signals():
            closed = False
            try:
                if self.process is not None:
                    self.process.close()
                closed = True
            except Exception as error:
                self.record.update(
                    closed=False,
                    cleanup_error=str(error),
                    cleanup_error_type=type(error).__name__,
                )
                raise
            finally:
                if closed:
                    self.record["closed"] = True
                    self.record.pop("cleanup_error", None)
                    self.record.pop("cleanup_error_type", None)
                    self._closed = True
                if self.process is not None and self.process.process is not None:
                    self.record.update(
                        service_exit_code=self.process.process.returncode,
                        forced_cleanup=self.process.forced,
                    )
                self._save()
