#!/usr/bin/env python3
"""Offline checks for shared CLI/Studio build network, reasoning efforts, and artifact layout."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evoab.apps.web.archive import ArchivedSnapshots
from evoab.apps.workbench import launcher
from evoab.apps.workbench.service import Workbench
from evoab.cli import build_parser
from evoab.config import REASONING_EFFORTS
from evoab.envs.docker.network import CHINA_MIRRORS, _probe_hub, _redact_proxy, resolve_build_network
from evoab.records.artifacts.store import ArtifactStore


class BuildNetworkTests(unittest.TestCase):
    def test_auto_forwards_verified_unauthenticated_proxies_per_protocol(self):
        probed: list[dict[str, str]] = []

        def probe(proxies: dict[str, str]) -> bool:
            probed.append(dict(proxies))
            return proxies.get("https") == "http://172.16.0.13:5848" or proxies.get("http") == "http://172.16.0.13:5848"

        net = resolve_build_network(
            {
                "http_proxy": "http://172.16.0.13:5848",
                "https_proxy": "http://172.16.0.13:5848",
                "no_proxy": "localhost,127.0.0.1",
            },
            probe=probe,
        )
        self.assertEqual(net.mode, "proxy")
        self.assertEqual(net.label, "host proxy (http://172.16.0.13:5848)")
        self.assertEqual(
            probed,
            [{"https": "http://172.16.0.13:5848"}, {"http": "http://172.16.0.13:5848"}],
        )
        args = net.docker_build_args()
        self.assertIn("https_proxy=http://172.16.0.13:5848", args)
        self.assertIn("http_proxy=http://172.16.0.13:5848", args)
        self.assertIn("no_proxy=localhost,127.0.0.1", args)
        self.assertEqual(net.build_vars, {})

    def test_drops_dead_http_proxy_when_only_https_proxy_passes(self):
        net = resolve_build_network(
            {
                "http_proxy": "http://127.0.0.1:7890",
                "https_proxy": "http://172.16.0.13:5848",
                "no_proxy": "localhost",
            },
            probe=lambda proxies: proxies.get("https") == "http://172.16.0.13:5848",
        )
        self.assertEqual(net.mode, "proxy")
        self.assertEqual(net.proxy_vars, {"https_proxy": "http://172.16.0.13:5848", "no_proxy": "localhost"})
        self.assertNotIn("http_proxy", net.proxy_vars)

    def test_verifies_http_proxy_independently_of_https_proxy(self):
        http_only_env = {
            "http_proxy": "http://172.16.0.13:5848",
            "no_proxy": "localhost",
        }
        direct = resolve_build_network(
            http_only_env,
            probe=lambda proxies: not proxies or proxies.get("http") == "http://172.16.0.13:5848",
        )
        self.assertEqual(direct.mode, "direct")
        self.assertEqual(direct.label, "public package and model hubs; HTTP proxy (http://172.16.0.13:5848)")
        self.assertEqual(direct.proxy_vars, {"http_proxy": "http://172.16.0.13:5848", "no_proxy": "localhost"})
        self.assertEqual(direct.build_vars, {})

        dead_https_env = {
            "http_proxy": "http://172.16.0.13:5848",
            "https_proxy": "http://127.0.0.1:7890",
            "no_proxy": "localhost",
        }
        mirrors = resolve_build_network(
            dead_https_env,
            probe=lambda proxies: proxies.get("http") == "http://172.16.0.13:5848",
        )
        self.assertEqual(mirrors.mode, "mirrors")
        self.assertEqual(
            mirrors.label,
            "mainland China mirrors (Tsinghua, hf-mirror); HTTP proxy (http://172.16.0.13:5848)",
        )
        self.assertEqual(mirrors.proxy_vars, {"http_proxy": "http://172.16.0.13:5848", "no_proxy": "localhost"})
        self.assertNotIn("https_proxy", mirrors.proxy_vars)
        self.assertEqual(mirrors.build_vars, CHINA_MIRRORS)

        custom = resolve_build_network(
            {
                "http_proxy": "http://172.16.0.13:5848",
                "HF_ENDPOINT": "https://mirror.example.com",
            },
            probe=lambda proxies: proxies.get("http") == "http://172.16.0.13:5848",
        )
        self.assertEqual(custom.mode, "custom")
        self.assertEqual(custom.proxy_vars, {"http_proxy": "http://172.16.0.13:5848"})
        self.assertEqual(custom.build_vars, {"HF_ENDPOINT": "https://mirror.example.com"})

    def test_malformed_ipv6_proxy_is_ignored_and_valid_ipv6_works(self):
        self.assertEqual(_redact_proxy("http://[::1"), "<redacted>")
        self.assertEqual(_redact_proxy("[::1"), "<redacted>")
        self.assertEqual(_redact_proxy("http://[::1]:8080"), "http://[::1]:8080")

        malformed = resolve_build_network(
            {"https_proxy": "http://[::1"},
            probe=lambda proxies: not proxies,
        )
        self.assertEqual(malformed.mode, "direct")
        self.assertEqual(malformed.proxy_vars, {})

        valid_ipv6 = resolve_build_network(
            {"https_proxy": "http://[::1]:8080"},
            probe=lambda proxies: proxies.get("https") == "http://[::1]:8080",
        )
        self.assertEqual(valid_ipv6.mode, "proxy")
        self.assertEqual(valid_ipv6.label, "host proxy (http://[::1]:8080)")
        self.assertEqual(valid_ipv6.proxy_vars, {"https_proxy": "http://[::1]:8080"})

    def test_skips_auto_probe_for_credentialed_proxy_and_redacts_all_forms(self):
        probed: list[dict[str, str]] = []

        def probe(proxies: dict[str, str]) -> bool:
            probed.append(dict(proxies))
            return not proxies

        auto = resolve_build_network(
            {"https_proxy": "http://alice:secret@proxy.example:8080"},
            probe=probe,
        )
        self.assertEqual(auto.mode, "direct")
        self.assertEqual(auto.proxy_vars, {})
        self.assertEqual(probed, [{}])

        with self.assertLogs("evoab.envs.docker.network", level="WARNING") as logs:
            forced_schemeless = resolve_build_network(
                {
                    "EVOAB_CONTAINER_BUILD_PROXY": "1",
                    "https_proxy": "alice:token@proxy.example:8080",
                },
                probe=lambda _: (_ for _ in ()).throw(AssertionError("probe should not run when forced")),
            )
        self.assertEqual(forced_schemeless.mode, "proxy")
        self.assertEqual(forced_schemeless.label, "host proxy (proxy.example:8080)")
        self.assertNotIn("alice", forced_schemeless.label)
        self.assertNotIn("token", forced_schemeless.label)
        warning_text = "\n".join(logs.output)
        self.assertIn("https_proxy", warning_text)
        self.assertNotIn("alice", warning_text)
        self.assertNotIn("token", warning_text)

        with self.assertNoLogs("evoab.envs.docker.network", level="WARNING"):
            resolve_build_network(
                {
                    "EVOAB_CONTAINER_BUILD_PROXY": "1",
                    "https_proxy": "http://proxy.example:8080",
                },
                probe=lambda _: (_ for _ in ()).throw(AssertionError("probe should not run when forced")),
            )

        self.assertEqual(_redact_proxy("http://alice:token@proxy.example:8080/x?k=v"), "http://proxy.example:8080/x")
        self.assertEqual(_redact_proxy("alice:token@proxy.example:8080"), "proxy.example:8080")
        self.assertEqual(_redact_proxy("alice:token@[::1]:8080"), "[::1]:8080")
        self.assertEqual(_redact_proxy("alice:token@bad:notaport"), "<redacted>")
        self.assertEqual(_redact_proxy("not a url"), "<redacted>")

    def test_probe_ignores_no_proxy_bypass_and_handles_http_redirect(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import os
        import socket
        import threading

        # Reserve an unused loopback port so the dead-proxy probe fails immediately.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            dead_port = sock.getsockname()[1]

        with patch.dict(os.environ, {"no_proxy": "huggingface.co", "NO_PROXY": "huggingface.co"}):
            self.assertFalse(_probe_hub({"https": f"http://127.0.0.1:{dead_port}"}))
            self.assertFalse(_probe_hub({"https": f"http://alice:secret@127.0.0.1:{dead_port}"}))

        class ProxyStub(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_HEAD(self):
                self.send_response(307)
                self.send_header("Location", "https://huggingface.co/api/health")
                self.end_headers()

        server = ThreadingHTTPServer(("127.0.0.1", 0), ProxyStub)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.dict(os.environ, {"no_proxy": "huggingface.co", "NO_PROXY": "huggingface.co"}):
                self.assertTrue(_probe_hub({"http": f"http://127.0.0.1:{port}"}))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_ignores_dead_host_proxy_and_falls_back_to_direct_or_mirrors(self):
        dead_env = {"http_proxy": "http://127.0.0.1:7890", "https_proxy": "http://127.0.0.1:7890"}
        direct = resolve_build_network(dead_env, probe=lambda proxies: not proxies)
        self.assertEqual(direct.mode, "direct")
        self.assertEqual(direct.proxy_vars, {})
        self.assertEqual(direct.build_vars, {})

        mirrors = resolve_build_network(dead_env, probe=lambda _: False)
        self.assertEqual(mirrors.mode, "mirrors")
        self.assertEqual(mirrors.proxy_vars, {})
        self.assertEqual(mirrors.build_vars, CHINA_MIRRORS)
        self.assertIn(f"HF_ENDPOINT={CHINA_MIRRORS['HF_ENDPOINT']}", mirrors.docker_build_args())

    def test_explicit_proxy_and_mirror_overrides(self):
        forced = resolve_build_network(
            {"EVOAB_CONTAINER_BUILD_PROXY": "1", "https_proxy": "http://proxy:8080"},
            probe=lambda _: (_ for _ in ()).throw(AssertionError("probe should not run when forced")),
        )
        self.assertEqual(forced.mode, "proxy")

        disabled = resolve_build_network(
            {"EVOAB_CONTAINER_BUILD_PROXY": "0", "https_proxy": "http://proxy:8080"},
            probe=lambda proxies: not proxies,
        )
        self.assertEqual(disabled.mode, "direct")
        self.assertEqual(disabled.proxy_vars, {})

        custom = resolve_build_network(
            {"HF_ENDPOINT": "https://mirror.example.com"},
            probe=lambda _: (_ for _ in ()).throw(AssertionError("probe should not run with custom mirror")),
        )
        self.assertEqual(custom.mode, "custom")
        self.assertEqual(custom.build_vars, {"HF_ENDPOINT": "https://mirror.example.com"})

        with self.assertRaises(ValueError):
            resolve_build_network({"EVOAB_CONTAINER_BUILD_PROXY": "maybe"})

    def test_workbench_prepare_and_system_check_share_docker_network_resolver(self):
        with TemporaryDirectory() as directory:
            bench = Workbench(Path(directory))
            with patch("evoab.apps.workbench.benchmarks.start_setup", return_value=42) as start_setup:
                bench.prepare("libero")
                _, kwargs = start_setup.call_args
                self.assertNotIn("environment", kwargs)

            fake_net = resolve_build_network(
                {"https_proxy": "http://172.16.0.13:5848"},
                probe=lambda proxies: bool(proxies),
            )
            with patch("evoab.envs.docker.network.resolve_build_network", return_value=fake_net):
                report = bench.system_check()
            network_check = next(item for item in report["checks"] if item["key"] == "network")
            self.assertTrue(network_check["ok"])
            self.assertEqual(network_check["detail"], "host proxy (http://172.16.0.13:5848)")


class ReasoningEffortParityTests(unittest.TestCase):
    def test_cli_config_and_studio_share_one_reasoning_effort_list(self):
        self.assertEqual(launcher.REASONING_EFFORTS, REASONING_EFFORTS)
        parser = build_parser()
        run_parser = next(action.choices["run"] for action in parser._actions if getattr(action, "dest", None) == "command")
        effort_action = next(action for action in run_parser._actions if action.dest == "reasoning_effort")
        self.assertEqual(tuple(effort_action.choices), REASONING_EFFORTS)
        self.assertIn("minimal", REASONING_EFFORTS)
        self.assertIn("max", REASONING_EFFORTS)


class ArtifactLayoutTests(unittest.TestCase):
    def test_artifact_store_creates_subdirectories_lazily(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            store = ArtifactStore(root)
            try:
                self.assertFalse((root / "images").exists())
                self.assertFalse((root / "artifacts").exists())

                meta = store.put_json({"hello": "world"})
                path = store.local_path(meta["artifact_id"])
                self.assertTrue(path.is_file())
                self.assertTrue((root / "artifacts").is_dir())
                self.assertFalse((root / "images").exists())

                png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
                img_ref = store.put_bytes(png, "image/png")
                img_path = store.local_path(img_ref["artifact_id"])
                self.assertEqual(img_path.parent, root / "images")
                self.assertTrue(img_path.is_file())
            finally:
                store.close()

    def test_archived_snapshots_reads_flat_environment_store(self):
        with TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run_001"
            env_dir = run_dir / "environment"
            store = ArtifactStore(env_dir)
            try:
                png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
                img_ref = store.put_bytes(png, "image/png")
                store.local_path(img_ref["artifact_id"])
                snap_ref = store.put_json({
                    "artifact_type": "environment_snapshot",
                    "schema_version": 2,
                    "episode_id": "ep-1",
                    "sampled_step": 0,
                    "captured_at": 1.0,
                    "cameras": {"front": {"rgb": img_ref}},
                })
                store.local_path(snap_ref["artifact_id"])
            finally:
                store.close()

            self.assertTrue((env_dir / "images").is_dir())
            self.assertTrue((env_dir / "artifacts").is_dir())
            self.assertFalse((env_dir / "artifacts" / "artifacts").exists())

            archive = ArchivedSnapshots(run_dir)
            archive.load(
                events=[],
                identity={"episode_id": "ep-1", "environment": {"metadata": {"image_recording_stride": 8}}},
            )
            self.assertEqual(len(archive.records), 1)
            key = archive.records[0]["cameras"]["front"]["path"]
            resolved = archive.path(key)
            self.assertIsNotNone(resolved)
            self.assertEqual(resolved.parent, env_dir / "images")


class DockerDeploymentSafetyTests(unittest.TestCase):
    def test_wrap_plan_maps_cuda_visible_devices_and_allows_cpu_only_containers(self):
        import os
        from types import SimpleNamespace
        from evoab.envs.docker.config import LaunchPlan, Runtime
        from evoab.envs.docker.container import runtime_python, wrap_plan
        from evoab.envs.docker.process import selected_gpu_device

        python_gpu = runtime_python("evoab/libero:env-test", "/opt/venv/bin/python", code=False)
        plan = LaunchPlan((python_gpu, "-m", "evoab.envs.libero.server"), "http://127.0.0.1:18790", {})
        gpu_runtime = Runtime("libero", python_gpu, "dig", "0.1", Path("/tmp/r"),
                              data={"container": {"image": "evoab/libero:env-test", "gpu": True}})
        cpu_runtime = Runtime("custom-cpu", python_gpu, "dig", "0.1", Path("/tmp/r"),
                              data={"container": {"image": "evoab/custom-cpu:env-test", "gpu": False}})

        with patch("evoab.envs.docker.container.docker", return_value="/usr/bin/docker"):
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,3"}, clear=False):
                self.assertEqual(selected_gpu_device(0), "2")
                self.assertEqual(selected_gpu_device(1), "3")
                wrapped0 = wrap_plan(plan, gpu_runtime, gpu_index=0, name="evoab-test-0", cidfile="/tmp/c0.cid")
                wrapped1 = wrap_plan(plan, gpu_runtime, gpu_index=1, name="evoab-test-1", cidfile="/tmp/c1.cid")
                self.assertIn("device=2", wrapped0.command)
                self.assertIn("device=3", wrapped1.command)
                self.assertIn("--cidfile", wrapped0.command)

            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-aaa,GPU-bbb"}, clear=False):
                wrapped_uuid = wrap_plan(plan, gpu_runtime, gpu_index=1, name="evoab-test-uuid")
                self.assertIn("device=GPU-bbb", wrapped_uuid.command)

            # CPU-only container (gpu=False) must succeed even when no GPUs are visible.
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False):
                wrapped_cpu = wrap_plan(plan, cpu_runtime, gpu_index=0, name="evoab-cpu")
                self.assertNotIn("--gpus", wrapped_cpu.command)
                self.assertNotIn("--runtime=nvidia", wrapped_cpu.command)

    def test_deployment_cleanup_never_removes_uncreated_container_and_uses_cidfile(self):
        import os
        from types import SimpleNamespace
        from evoab.envs.docker.config import LaunchPlan, Runtime
        from evoab.envs.docker.container import runtime_python
        from evoab.envs.docker.manager import Deployment, _container_name

        # Arbitrary protocol text produces valid unique Docker container names.
        name_a = _container_name("weird/id with spaces!@#")
        name_b = _container_name("weird/id with spaces!@#")
        self.assertNotEqual(name_a, name_b)
        self.assertRegex(name_a, r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$")

        with TemporaryDirectory() as directory:
            out = Path(directory) / "run_port_conflict"
            python_cpu = runtime_python("evoab/custom:env-test", "/usr/bin/python3", code=False)
            runtime = Runtime("custom-cpu", python_cpu, "dig", "0.1", Path(directory) / "rt",
                              data={"container": {"image": "evoab/custom:env-test", "gpu": False}})
            adapter = SimpleNamespace(
                recipe=lambda _args: SimpleNamespace(name="custom-cpu"),
                verify=lambda _rt: {"ok": True},
                plan=lambda _args, rt, _out, _rid: LaunchPlan((rt.python, "-V"), "http://127.0.0.1:18799", {}),
            )
            args = SimpleNamespace(startup_timeout_s=10.0, shutdown_timeout_s=5.0, deploy_gpu=0)
            dep = Deployment(args, adapter, out, "shared-run-id")
            with patch("evoab.envs.docker.manager.runtime_for", return_value=runtime), \
                 patch("evoab.envs.docker.container.docker", return_value="/usr/bin/docker"), \
                 patch("evoab.envs.docker.manager.require_free_port", side_effect=RuntimeError("port busy")), \
                 patch("evoab.envs.docker.container.remove") as mock_remove, \
                 patch("evoab.envs.docker.container.hand_back") as mock_hand_back, \
                 patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False):
                with self.assertRaisesRegex(RuntimeError, "port busy"):
                    dep.start()
            mock_remove.assert_not_called()
            mock_hand_back.assert_not_called()

            # When Docker DOES write a cidfile, close() removes only that exact container ID.
            out2 = Path(directory) / "run_with_cid"
            dep2 = Deployment(args, adapter, out2, "shared-run-id")
            out2.mkdir(parents=True, exist_ok=True)
            cid_path = out2 / "container.cid"
            cid_path.write_text("deadbeef1234567890\n", encoding="utf-8")
            dep2.container = "evoab-shared-run-id-12345678"
            dep2.container_python = python_cpu
            dep2.container_cidfile = cid_path
            dep2._started = True
            with patch("evoab.envs.docker.container.remove") as mock_remove2, \
                 patch("evoab.envs.docker.container.hand_back") as mock_hand_back2:
                dep2.close()
            mock_remove2.assert_called_once_with("deadbeef1234567890")
            mock_hand_back2.assert_called_once_with(python_cpu, out2)
            self.assertEqual(dep2.record["container_id"], "deadbeef1234567890")


if __name__ == "__main__":
    unittest.main()
