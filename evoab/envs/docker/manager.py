"""Launch prepared service containers with explicit ownership and bounded cleanup."""
from __future__ import annotations

import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from uuid import uuid4

from evoab.records.artifacts.run import write_json_atomic
from .config import adapter_for, DeploymentConfig
from .process import (
    OwnedProcess, cancellation_signals, defer_cancellation_signals, gpu_environment, require_free_port,
)
from .runtime import runtime_for


class Deployment:
    """An owned service handle. External URLs never create this handle."""

    def __init__(self, args, adapter, output, run_id):
        self.args, self.adapter, self.output, self.run_id = args, adapter, Path(output), run_id
        self._closed = False
        self.process = None
        self.info = None
        self.url = None
        self.record = dict(run_id=run_id, state='preparing', owned=True, started_at=time.time())
        self.container = None

    def save(self):
        write_json_atomic(self.output / 'deployment.json', self.record)

    def start(self):
        if self._closed:
            raise RuntimeError("Deployment is closed")
        if self.info is not None:
            return self
        self.output.mkdir(parents=True, exist_ok=True)
        self.save()
        deadline = time.monotonic() + self.args.startup_timeout_s
        try:
            recipe = self.adapter.recipe(self.args)
            runtime = runtime_for(self.args, recipe, self.adapter)
            self.adapter.verify(runtime)
            plan = self.adapter.plan(self.args, runtime, self.output, self.run_id)
            from .container import wrap_plan
            self.container = f"evoab-{self.run_id}"[:63]
            self.container_python = runtime.python
            plan = wrap_plan(plan, runtime, gpu_index=self.args.deploy_gpu, name=self.container)
            self.record.update(container=self.container, image=runtime.data["container"]["image"])
            self.url = plan.url
            require_free_port(plan.url)
            self.record.update(runtime=runtime.name, recipe_digest=runtime.recipe_digest,
                               runtime_manifest=str(runtime.root / 'runtime.json'), url=plan.url,
                               expected=plan.expected, state='starting', container_started_at=time.time())
            self.save()
            environment = {**plan.environment, **gpu_environment(self.args.deploy_gpu),
                           'PYTHONPATH': '', 'PYTHONNOUSERSITE': '1'}
            self.process = OwnedProcess(plan.command, environment=environment, cwd=plan.cwd,
                log_path=self.output / 'service.log', shutdown_timeout=self.args.shutdown_timeout_s)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Runtime validation exhausted the startup budget')
            self.process.start()
            self.info = self.process.wait_ready(plan.url, plan.expected, remaining)
            self.record.update(state='ready', ready_at=time.time(), pid=self.process.process.pid, identity=self.info)
            self.save()
            return self
        except BaseException as error:
            self.record.update(state='failed', failed_at=time.time(), error=str(error), error_type=type(error).__name__)
            try:
                self.close()
            finally:
                self.save()
            raise

    def close(self):
        if self._closed:
            return
        errors = []
        if self.process is not None and self.process.process is not None:
            try:
                self.process.close()
            except Exception as error:
                errors.append(error)
            else:
                self.record.update(closed=True, forced_cleanup=self.process.forced,
                                   service_exit_code=self.process.process.returncode)
        if self.container is not None:
            from .container import hand_back, remove
            try:
                remove(self.container)
                hand_back(self.container_python, self.output)
            except Exception as error:
                errors.append(error)
        if errors:
            self.record.update(
                closed=False,
                cleanup_error='; '.join(str(error) for error in errors),
                cleanup_error_type=type(errors[0]).__name__,
            )
        else:
            self.record.pop('cleanup_error', None)
            self.record.pop('cleanup_error_type', None)
            self.record['closed'] = True
            self._closed = True
        self.save()
        if errors:
            raise errors[0]

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()


def start_deployment(config: DeploymentConfig) -> Deployment:
    """Start a prepared service container; the caller owns close() or its context manager."""
    args = config.resolve()
    output, run_id = output_directory(args, 'env')
    return Deployment(args, adapter_for(args), output, run_id).start()


def output_directory(args, role):
    run_id = getattr(args, 'run_id', None) or f'{role}_{int(time.time())}_{uuid4().hex[:8]}'
    # An identity can be arbitrary protocol text; it must never control a filesystem path.
    output = Path(args.output_dir).expanduser().resolve() / f'{role}_{int(time.time())}_{uuid4().hex[:8]}'
    output.mkdir(parents=True, exist_ok=False)
    return output, run_id


def deploy(args, adapter):
    output, run_id = output_directory(args, 'env')
    with cancellation_signals(), Deployment(args, adapter, output, run_id) as service:
        print(json.dumps(dict(url=service.url, run_id=run_id, output_dir=str(output))), flush=True)
        if getattr(args, 'check', False):
            print(json.dumps(dict(check='ready', task=(service.info or {}).get('task'))), flush=True)
            return 0
        return service.process.wait()


def evaluator_entry():
    """Private process entry: resolved secrets travel through stdin, never argv or disk."""
    from argparse import Namespace
    from evoab.session import run
    from evoab.records.telemetry.logging import configure_logging
    from evoab.recipe.compiler import restore_compiled
    args = Namespace(**json.load(sys.stdin))
    restore_compiled(args)
    configure_logging(args.log_level)
    run(args)


def run_evaluation(args, *, service_factory=None):
    output, run_id = output_directory(args, args.integration)
    args._session_dir = str(output)
    child = None
    monitor = None
    obs_proxy = None
    service = None
    if service_factory is not None:
        service = service_factory(args, output, run_id)
    elif args.deploy == 'local':
        service = Deployment(args, adapter_for(args), output, run_id)
    status = dict(state='deploying', episode_exit_code=None)
    code = 1
    with cancellation_signals():
        try:
            if getattr(args, 'monitor', False):
                from evoab.apps.web.runtime import LiveMonitor
                monitor = LiveMonitor(args, output).start()
                monitor.update(state='deploying')
                args._monitor_parent = True
            if service is not None:
                args.run_id = run_id
                service.start()
                args.env_url = service.url
                args._episode_identity = service.info
                args._deployment = dict(manifest='deployment.json', owned=True, runtime=service.record['runtime'])
            if getattr(args, 'obs_pipeline', None) and not getattr(args, '_obs_proxied', False):
                from evoab.envs.observation.toolpackage import ObservationProxyServer, load_pipeline_config

                obs_proxy = ObservationProxyServer(
                    upstream_url=args.env_url,
                    config=load_pipeline_config(args.obs_pipeline),
                    archive_dir=output / 'obs_toolpackage',
                    accounting_dir=output,
                    default_sam3_url=getattr(args, 'sam3_url', None),
                )
                obs_proxy.start()
                args._upstream_env_url = args.env_url
                args.env_url = obs_proxy.url
                args._obs_proxied = True
                status['obs_proxy_url'] = obs_proxy.url
            if monitor is not None:
                monitor.attach(args.env_url)
            # The episode runs in an EvoAB child process; resolved settings travel through stdin.
            command = [sys.executable, '-c',
                'from evoab.envs.docker.manager import evaluator_entry; evaluator_entry()']
            from evoab.recipe.compiler import portable_args
            input_data = json.dumps(portable_args(args), default=str).encode()
            child = OwnedProcess(command, log_path=None, shutdown_timeout=args.shutdown_timeout_s)
            # Parent survives episode timeout to release its own environment process group.
            child.start(input_data=input_data)
            status['state'] = 'evaluating'
            deadline = time.monotonic() + args.episode_timeout_s if args.episode_timeout_s else None
            while True:
                if service is not None and service.process.process.poll() is not None:
                    status.update(state='environment_failed', error='Owned environment exited during evaluation')
                    code = 1
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    code = 124
                    status['state'] = 'episode_timeout'
                    break
                try:
                    code = child.process.wait(timeout=.1)
                    status['state'] = 'finished'
                    break
                except subprocess.TimeoutExpired:
                    continue
        except KeyboardInterrupt:
            code = 130
            status['state'] = 'cancelled'
        except (ValueError, OSError, RuntimeError, TimeoutError) as error:
            status.update(state='deployment_failed', error=str(error))
            print(f'Local deployment failed: {error}; see {output}', file=sys.stderr)
        finally:
            with defer_cancellation_signals():
                cleanup_errors = []
                for label, closer in (
                    ('episode', (lambda: child.close(sig=signal.SIGINT)) if child is not None else None),
                    ('observation_proxy', obs_proxy.close if obs_proxy is not None else None),
                    ('deployment', service.close if service is not None else None),
                ):
                    if closer is None:
                        continue
                    try:
                        closer()
                    except Exception as error:
                        cleanup_errors.append(f'{label}: {error}')
                status['episode_exit_code'] = code
                if cleanup_errors:
                    status['run_state'] = status['state']
                    status['state'] = 'cleanup_failed'
                    status['cleanup_error'] = '; '.join(cleanup_errors)
                    if code == 0:
                        code = 1
                write_json_atomic(output / 'supervisor.json', status)
                if monitor is not None:
                    monitor.close(status['state'], status.get('cleanup_error') or status.get('error'))
    print(f'Run artifacts: {output}', flush=True)
    return code if code >= 0 else 128 - code
