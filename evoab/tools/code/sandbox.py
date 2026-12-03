"""OS-level isolation for the persistent ``run_code`` Python worker.

Untrusted model-generated code must never read host model credentials
(``EVOAB_AGENT_HOME``, ``~/.config/evoab/agent/config.json``, API-key env vars),
mutate host files outside the episode scratch/image workspace, or exfiltrate
data over external networks.

Isolation layers applied together:
1. Minimal allowlisted environment (no inherited ``os.environ``; ``HOME``,
   ``XDG_CONFIG_HOME`` and ``TMPDIR`` point inside ``<workspace>/.worker_*``).
2. Kernel-enforced sandbox:
   - macOS: ``/usr/bin/sandbox-exec`` Seatbelt profile blocking outbound network
     except ``localhost:<bridge_port>``, blocking writes outside workspace/images,
     and blocking reads of ``$HOME`` (except explicit Python/repo/workspace roots)
     plus an unconditional final deny on credential paths.
   - Linux: Landlock LSM (``PR_SET_NO_NEW_PRIVS`` + ``landlock_restrict_self``)
     restricting filesystem access to an explicit allowlist (excluding host
     credential paths) and, on ABI >= 4, restricting TCP connections solely to
     ``bridge_port`` (with loopback socket guard on ABI 1-3); falls back to
     ``bwrap`` when Landlock is unavailable.
   - Fails closed if no OS kernel sandbox is available.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import shutil
import site
import socket
import sys
from typing import Any
from urllib.parse import urlparse

SANDBOX_SPEC_ENV = "EVOAB_CODE_SANDBOX_SPEC"

# Linux Landlock ABI constants (identical syscall numbers on x86_64 and aarch64).
_PR_SET_NO_NEW_PRIVS = 38
_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
_LANDLOCK_RULE_PATH_BENEATH = 1
_LANDLOCK_RULE_NET_PORT = 2

_FS_EXECUTE = 1 << 0
_FS_WRITE_FILE = 1 << 1
_FS_READ_FILE = 1 << 2
_FS_READ_DIR = 1 << 3
_FS_REMOVE_DIR = 1 << 4
_FS_REMOVE_FILE = 1 << 5
_FS_MAKE_CHAR = 1 << 6
_FS_MAKE_DIR = 1 << 7
_FS_MAKE_REG = 1 << 8
_FS_MAKE_SOCK = 1 << 9
_FS_MAKE_FIFO = 1 << 10
_FS_MAKE_BLOCK = 1 << 11
_FS_MAKE_SYM = 1 << 12
_FS_REFER = 1 << 13
_FS_TRUNCATE = 1 << 14

_FS_RO = _FS_EXECUTE | _FS_READ_FILE | _FS_READ_DIR
_FS_RW_V1 = (1 << 13) - 1

_NET_BIND_TCP = 1 << 0
_NET_CONNECT_TCP = 1 << 1


class SandboxUnavailableError(RuntimeError):
    """Raised when the host lacks a kernel sandbox to isolate ``run_code``."""


@dataclass(frozen=True)
class WorkerLaunch:
    argv: list[str]
    env: dict[str, str]


def parse_bridge_port(bridge_url: str | None) -> int | None:
    if not bridge_url:
        return None
    parsed = urlparse(bridge_url)
    return parsed.port


def _path_variants(path: Path) -> list[Path]:
    """Return both expanded and symlink-resolved variants (e.g. /var and /private/var)."""
    expanded = path.expanduser()
    resolved = expanded.resolve()
    return [resolved] if expanded == resolved else [expanded, resolved]


def credential_deny_paths() -> tuple[Path, ...]:
    """Host credential directories that model-generated code must never read."""
    real_home = Path.home()
    candidates = [
        real_home / ".config" / "evoab",
        real_home / ".config",
        real_home / ".ssh",
        real_home / ".aws",
        real_home / ".gnupg",
        real_home / ".netrc",
        real_home / ".kube",
        real_home / ".docker",
    ]
    if agent_home := os.environ.get("EVOAB_AGENT_HOME"):
        candidates.insert(0, Path(agent_home))
    seen: set[Path] = set()
    out: list[Path] = []
    for candidate in candidates:
        for variant in _path_variants(candidate):
            if variant not in seen:
                seen.add(variant)
                out.append(variant)
    return tuple(out)


def _overlaps_deny(path: Path, deny_paths: tuple[Path, ...]) -> bool:
    """True when ``path`` is inside or an ancestor of a credential directory."""
    resolved = path.resolve()
    for denied in deny_paths:
        denied_resolved = denied.resolve()
        if resolved == denied_resolved or resolved.is_relative_to(denied_resolved) or denied_resolved.is_relative_to(resolved):
            return True
    return False


def _runtime_read_roots(
    workspace_dir: Path,
    image_dir: Path,
    repo_root: Path,
    deny_paths: tuple[Path, ...],
) -> list[Path]:
    """Directories the Python interpreter needs to read to execute stdlib + evoab."""
    real_home = Path.home().resolve()
    candidates: list[Path] = [
        workspace_dir,
        image_dir,
        repo_root,
        Path(sys.prefix),
        Path(sys.base_prefix),
        Path(sys.exec_prefix),
        Path(sys.base_exec_prefix),
        Path(sys.executable).parent.parent,
        Path(sys.executable).resolve().parent.parent,
    ]
    try:
        for sp in site.getsitepackages():
            candidates.append(Path(sp))
    except AttributeError:
        pass

    roots: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        for variant in _path_variants(candidate):
            if not variant.exists():
                continue
            resolved = variant.resolve()
            if resolved == real_home or resolved == Path("/"):
                continue
            if _overlaps_deny(resolved, deny_paths):
                continue
            if variant not in seen:
                seen.add(variant)
                roots.append(variant)
    return roots


def build_worker_env(
    workspace_dir: Path,
    image_dir: Path,
    *,
    repo_root: Path,
    bridge_url: str | None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Construct a minimal allowlisted environment with zero inherited host secrets."""
    worker_home = workspace_dir / ".worker_home"
    worker_cfg = worker_home / ".config"
    worker_tmp = workspace_dir / ".worker_tmp"
    worker_cfg.mkdir(parents=True, exist_ok=True)
    worker_tmp.mkdir(parents=True, exist_ok=True)

    python_bin = str(Path(sys.executable).parent)
    env: dict[str, str] = {
        "PATH": os.pathsep.join([python_bin, "/usr/local/bin", "/usr/bin", "/bin"]),
        "PYTHONPATH": str(repo_root),
        "HOME": str(worker_home),
        "XDG_CONFIG_HOME": str(worker_cfg),
        "TMPDIR": str(worker_tmp),
        "TEMP": str(worker_tmp),
        "TMP": str(worker_tmp),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "EVOAB_CODE_IMAGES": str(image_dir),
    }
    if bridge_url:
        env["EVOAB_CODE_URL"] = bridge_url
    for key in ("LANG", "LC_ALL", "LC_CTYPE"):
        if value := os.environ.get(key):
            env[key] = value
    if extra_env:
        env.update(extra_env)
    return env


def _sb_quote(path: Path) -> str:
    escaped = str(path).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def build_seatbelt_profile(
    workspace_dir: Path,
    image_dir: Path,
    *,
    repo_root: Path,
    bridge_port: int | None,
    deny_paths: tuple[Path, ...],
) -> str:
    """Build a macOS Seatbelt profile isolating credentials, writes and network."""
    real_home_variants = _path_variants(Path.home())
    rw_variants = [*_path_variants(workspace_dir), *_path_variants(image_dir)]
    ro_roots = _runtime_read_roots(workspace_dir, image_dir, repo_root, deny_paths)

    net_rules = ['(deny network*)']
    if bridge_port is not None:
        net_rules.append(f'(allow network-outbound (remote ip "localhost:{int(bridge_port)}"))')

    write_allow = " ".join(f"(subpath {_sb_quote(p)})" for p in rw_variants)
    home_deny = " ".join(f"(subpath {_sb_quote(p)})" for p in real_home_variants)
    read_allow = " ".join(f"(subpath {_sb_quote(p)})" for p in ro_roots)
    cred_deny = " ".join(f"(subpath {_sb_quote(p)})" for p in deny_paths)

    lines = [
        "(version 1)",
        "(allow default)",
        *net_rules,
        "(deny file-write*)",
        f'(allow file-write* {write_allow} (literal "/dev/null"))',
        f"(deny file-read-data {home_deny})",
    ]
    if read_allow:
        lines.append(f"(allow file-read-data {read_allow})")
    if cred_deny:
        lines.append(f"(deny file-read* {cred_deny})")
    return "\n".join(lines) + "\n"


def linux_landlock_abi() -> int:
    """Return the active Linux Landlock ABI version, or 0 if unavailable."""
    if not sys.platform.startswith("linux"):
        return 0
    if platform.machine() not in {"x86_64", "aarch64", "arm64"}:
        return 0
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        abi = libc.syscall(_SYS_LANDLOCK_CREATE_RULESET, None, 0, _LANDLOCK_CREATE_RULESET_VERSION)
        return int(abi) if abi > 0 else 0
    except OSError:
        return 0


def _bwrap_command(
    workspace_dir: Path,
    image_dir: Path,
    *,
    repo_root: Path,
    deny_paths: tuple[Path, ...],
) -> list[str] | None:
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return None
    real_home = Path.home().resolve()
    cmd = [bwrap, "--die-with-parent", "--ro-bind", "/", "/"]
    # Mask real $HOME and every credential directory with an empty tmpfs first.
    masked: list[Path] = [real_home]
    for p in deny_paths:
        resolved = p.resolve()
        if resolved.exists() and resolved.is_dir() and not resolved.is_relative_to(real_home):
            masked.append(resolved)
    for target in dict.fromkeys(masked):
        cmd.extend(["--tmpfs", str(target)])
    # Re-expose ONLY explicit runtime read roots that lived under real_home.
    for root in _runtime_read_roots(workspace_dir, image_dir, repo_root, deny_paths):
        resolved = root.resolve()
        if resolved.is_relative_to(real_home):
            cmd.extend(["--ro-bind", str(resolved), str(resolved)])
    cmd.extend(["--bind", str(workspace_dir.resolve()), str(workspace_dir.resolve())])
    cmd.extend(["--bind", str(image_dir.resolve()), str(image_dir.resolve())])
    cmd.extend([sys.executable, "-u", "-m", "evoab.tools.code.worker"])
    return cmd


def prepare_worker_launch(
    workspace_dir: Path,
    image_dir: Path,
    *,
    repo_root: Path,
    bridge_url: str | None,
    extra_env: dict[str, str] | None = None,
) -> WorkerLaunch:
    """Prepare the sandboxed command and clean environment for the persistent worker."""
    workspace_dir = workspace_dir.resolve()
    image_dir = image_dir.resolve()
    repo_root = repo_root.resolve()
    workspace_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    deny_paths = credential_deny_paths()
    bridge_port = parse_bridge_port(bridge_url)
    env = build_worker_env(
        workspace_dir,
        image_dir,
        repo_root=repo_root,
        bridge_url=bridge_url,
        extra_env=extra_env,
    )

    if sys.platform == "darwin":
        sandbox_exec = shutil.which("sandbox-exec") or "/usr/bin/sandbox-exec"
        if not Path(sandbox_exec).is_file():
            raise SandboxUnavailableError("macOS sandbox-exec is required to isolate run_code")
        profile = build_seatbelt_profile(
            workspace_dir,
            image_dir,
            repo_root=repo_root,
            bridge_port=bridge_port,
            deny_paths=deny_paths,
        )
        return WorkerLaunch(
            argv=[sandbox_exec, "-p", profile, sys.executable, "-u", "-m", "evoab.tools.code.worker"],
            env=env,
        )

    if sys.platform.startswith("linux"):
        abi = linux_landlock_abi()
        if abi >= 1:
            ro_paths = [
                "/usr",
                "/lib",
                "/lib64",
                "/bin",
                "/sbin",
                "/etc",
                "/proc/self",
                "/dev/null",
                "/dev/urandom",
                "/dev/zero",
                *(str(p.resolve()) for p in _runtime_read_roots(workspace_dir, image_dir, repo_root, deny_paths)),
            ]
            spec = {
                "mode": "landlock",
                "ro_paths": list(dict.fromkeys(p for p in ro_paths if Path(p).exists())),
                "rw_paths": list(dict.fromkeys([str(workspace_dir), str(image_dir)])),
                "bridge_port": bridge_port,
            }
            env[SANDBOX_SPEC_ENV] = json.dumps(spec)
            return WorkerLaunch(
                argv=[sys.executable, "-u", "-m", "evoab.tools.code.worker"],
                env=env,
            )
        bwrap_argv = _bwrap_command(workspace_dir, image_dir, repo_root=repo_root, deny_paths=deny_paths)
        if bwrap_argv is not None:
            env[SANDBOX_SPEC_ENV] = json.dumps({"mode": "socket_only", "bridge_port": bridge_port})
            return WorkerLaunch(argv=bwrap_argv, env=env)
        raise SandboxUnavailableError(
            "run_code isolation on Linux requires Landlock LSM (kernel >= 5.13) or bubblewrap (bwrap)"
        )

    raise SandboxUnavailableError(f"Unsupported platform for isolated run_code worker: {sys.platform}")


def _install_loopback_socket_guard(bridge_port: int | None) -> None:
    """Restrict Python socket connections solely to localhost:<bridge_port>."""
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex

    def _check_address(address: Any) -> None:
        if bridge_port is None:
            raise PermissionError("Outbound network access is disabled inside run_code")
        if isinstance(address, tuple) and len(address) >= 2:
            host, port = address[0], address[1]
            if str(host) in {"127.0.0.1", "localhost", "::1"} and int(port) == int(bridge_port):
                return
        raise PermissionError("Outbound network access outside the local robot bridge is disabled inside run_code")

    def _guarded_connect(self, address):
        _check_address(address)
        return orig_connect(self, address)

    def _guarded_connect_ex(self, address):
        _check_address(address)
        return orig_connect_ex(self, address)

    socket.socket.connect = _guarded_connect  # type: ignore[assignment]
    socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[assignment]


class _LandlockRulesetAttrV1(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _LandlockRulesetAttrV4(ctypes.Structure):
    _fields_ = [
        ("handled_access_fs", ctypes.c_uint64),
        ("handled_access_net", ctypes.c_uint64),
    ]


class _LandlockPathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
    ]


class _LandlockNetPortAttr(ctypes.Structure):
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("port", ctypes.c_uint64),
    ]


def _apply_linux_landlock(ro_paths: list[str], rw_paths: list[str], bridge_port: int | None) -> None:
    abi = linux_landlock_abi()
    if abi < 1:
        raise SandboxUnavailableError("Linux Landlock LSM is unavailable in this kernel")

    libc = ctypes.CDLL(None, use_errno=True)
    handled_fs = _FS_RW_V1
    if abi >= 2:
        handled_fs |= _FS_REFER
    if abi >= 3:
        handled_fs |= _FS_TRUNCATE

    if abi >= 4:
        attr = _LandlockRulesetAttrV4(
            handled_access_fs=handled_fs,
            handled_access_net=_NET_BIND_TCP | _NET_CONNECT_TCP,
        )
    else:
        attr = _LandlockRulesetAttrV1(handled_access_fs=handled_fs)

    ruleset_fd = libc.syscall(_SYS_LANDLOCK_CREATE_RULESET, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    if ruleset_fd < 0:
        err = ctypes.get_errno()
        raise SandboxUnavailableError(f"landlock_create_ruleset failed: {os.strerror(err)}")

    o_path = getattr(os, "O_PATH", os.O_RDONLY) | getattr(os, "O_CLOEXEC", 0)
    try:
        def _add_path(raw_path: str, access: int) -> None:
            if not os.path.exists(raw_path):
                return
            fd = os.open(raw_path, o_path)
            try:
                is_dir = os.path.isdir(raw_path)
                effective = access if is_dir else (access & (_FS_EXECUTE | _FS_READ_FILE | _FS_WRITE_FILE | (_FS_TRUNCATE if abi >= 3 else 0)))
                if not effective:
                    return
                rule = _LandlockPathBeneathAttr(allowed_access=effective, parent_fd=fd)
                rc = libc.syscall(_SYS_LANDLOCK_ADD_RULE, ruleset_fd, _LANDLOCK_RULE_PATH_BENEATH, ctypes.byref(rule), 0)
                if rc != 0:
                    err = ctypes.get_errno()
                    raise SandboxUnavailableError(f"landlock_add_rule({raw_path}) failed: {os.strerror(err)}")
            finally:
                os.close(fd)

        for path in ro_paths:
            _add_path(path, _FS_RO)
        for path in rw_paths:
            _add_path(path, handled_fs)

        if abi >= 4 and bridge_port is not None:
            net_rule = _LandlockNetPortAttr(allowed_access=_NET_CONNECT_TCP, port=int(bridge_port))
            rc = libc.syscall(_SYS_LANDLOCK_ADD_RULE, ruleset_fd, _LANDLOCK_RULE_NET_PORT, ctypes.byref(net_rule), 0)
            if rc != 0:
                err = ctypes.get_errno()
                raise SandboxUnavailableError(f"landlock_add_rule(net:{bridge_port}) failed: {os.strerror(err)}")

        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            err = ctypes.get_errno()
            raise SandboxUnavailableError(f"prctl(PR_SET_NO_NEW_PRIVS) failed: {os.strerror(err)}")
        if libc.syscall(_SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0) != 0:
            err = ctypes.get_errno()
            raise SandboxUnavailableError(f"landlock_restrict_self failed: {os.strerror(err)}")
    finally:
        os.close(ruleset_fd)

    if abi < 4:
        _install_loopback_socket_guard(bridge_port)


def apply_worker_sandbox_from_env() -> None:
    """Activate worker-side isolation before any model code runs, then scrub the spec env var."""
    raw = os.environ.pop(SANDBOX_SPEC_ENV, None)
    if not raw:
        return
    spec = json.loads(raw)
    mode = spec.get("mode")
    if mode == "landlock":
        _apply_linux_landlock(
            list(spec.get("ro_paths") or ()),
            list(spec.get("rw_paths") or ()),
            spec.get("bridge_port"),
        )
    elif mode == "socket_only":
        _install_loopback_socket_guard(spec.get("bridge_port"))
    else:
        raise SandboxUnavailableError(f"Unknown sandbox mode: {mode!r}")
