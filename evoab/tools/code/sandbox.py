"""OS-level kernel isolation preparation for ``run_code`` workers (no ``preexec_fn``).

Isolation is applied BEFORE any workspace file can be imported or executed:
1. Minimal allowlisted environment (no inherited host secrets; ``HOME``,
   ``XDG_CONFIG_HOME`` and ``TMPDIR`` live under ``<workspace>/.worker_*``).
2. Trusted entrypoint ``python -P -u /trusted/abs/path/launcher.py`` spawned
   with read-only ``cwd=repo_root`` (safe in multithreaded hosts because
   ``preexec_fn`` is never used).
3. Kernel enforcement:
   - macOS: ``/usr/bin/sandbox-exec`` Seatbelt profile with ``(deny network*)``
     (bridge uses an inherited AF_UNIX socketpair FD), write allowlist strictly
     limited to workspace/images, and unconditional deny on host credential paths.
   - Linux: ``launcher.py`` reads the sandbox spec from an inherited read-only
     pipe FD before importing worker code and applies ``unshare(CLONE_NEWUSER|CLONE_NEWNET)``,
     Landlock LSM (narrow ``/etc`` files only; pre-validated against credential
     overlap), and ``seccomp-BPF`` blocking all network syscalls, file metadata
     mutation syscalls (``chmod``/``chown``/``xattr``/``utimensat``), and
     ``truncate`` (on Landlock ABI < 3).
   - Fails closed if OS kernel isolation cannot be established.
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
import sys

_SYS_LANDLOCK_CREATE_RULESET = 444
_LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
_SUPPORTED_LINUX_ARCH = frozenset({"x86_64", "aarch64", "arm64"})

# Narrow non-credential /etc files required by glibc/Python runtime (never whole /etc).
_LINUX_ETC_RO_PATHS = (
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/hosts",
    "/etc/nsswitch.conf",
    "/etc/localtime",
    "/etc/timezone",
)


class SandboxUnavailableError(RuntimeError):
    """Raised when the host lacks kernel isolation to sandbox ``run_code``."""


@dataclass(frozen=True)
class WorkerLaunch:
    argv: list[str]
    env: dict[str, str]
    cwd: str
    sandbox_spec_bytes: bytes | None = None


def _path_variants(path: Path) -> list[Path]:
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
    resolved = path.resolve()
    for denied in deny_paths:
        denied_resolved = denied.resolve()
        if (
            resolved == denied_resolved
            or resolved.is_relative_to(denied_resolved)
            or denied_resolved.is_relative_to(resolved)
        ):
            return True
    return False


def _assert_no_credential_overlap(paths: list[Path], deny_paths: tuple[Path, ...], *, label: str) -> None:
    for path in paths:
        if _overlaps_deny(path, deny_paths):
            raise SandboxUnavailableError(
                f"Refusing to launch run_code worker: {label} path {path} overlaps a host credential directory"
            )


def _runtime_read_roots(
    workspace_dir: Path,
    image_dir: Path,
    repo_root: Path,
    deny_paths: tuple[Path, ...],
) -> list[Path]:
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
    bridge_fd: int | None,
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
        "PYTHONSAFEPATH": "1",
        "EVOAB_CODE_WORKSPACE": str(workspace_dir),
        "EVOAB_CODE_IMAGES": str(image_dir),
    }
    if bridge_fd is not None:
        env["EVOAB_CODE_BRIDGE_FD"] = str(int(bridge_fd))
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
    deny_paths: tuple[Path, ...],
) -> str:
    """Build a macOS Seatbelt profile with zero network, scoped writes and credential denial."""
    real_home_variants = _path_variants(Path.home())
    rw_variants = [*_path_variants(workspace_dir), *_path_variants(image_dir)]
    ro_roots = _runtime_read_roots(workspace_dir, image_dir, repo_root, deny_paths)
    _assert_no_credential_overlap(rw_variants, deny_paths, label="workspace")
    _assert_no_credential_overlap(ro_roots, deny_paths, label="runtime")

    write_allow = " ".join(f"(subpath {_sb_quote(p)})" for p in rw_variants)
    home_deny = " ".join(f"(subpath {_sb_quote(p)})" for p in real_home_variants)
    read_allow = " ".join(f"(subpath {_sb_quote(p)})" for p in ro_roots)
    cred_deny = " ".join(f"(subpath {_sb_quote(p)})" for p in deny_paths)

    lines = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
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
    if platform.machine() not in _SUPPORTED_LINUX_ARCH:
        return 0
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        abi = libc.syscall(_SYS_LANDLOCK_CREATE_RULESET, None, 0, _LANDLOCK_CREATE_RULESET_VERSION)
        return int(abi) if abi > 0 else 0
    except OSError:
        return 0


def prepare_worker_launch(
    workspace_dir: Path,
    image_dir: Path,
    *,
    repo_root: Path,
    bridge_fd: int | None,
    extra_env: dict[str, str] | None = None,
) -> WorkerLaunch:
    """Prepare the sandboxed launcher argv, read-only cwd, clean env and optional Linux spec."""
    workspace_dir = workspace_dir.resolve()
    image_dir = image_dir.resolve()
    repo_root = repo_root.resolve()
    workspace_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    deny_paths = credential_deny_paths()
    launcher_script = Path(__file__).resolve().with_name("launcher.py")
    if not launcher_script.is_file():
        raise SandboxUnavailableError(f"Trusted sandbox launcher missing: {launcher_script}")

    env = build_worker_env(
        workspace_dir,
        image_dir,
        repo_root=repo_root,
        bridge_fd=bridge_fd,
        extra_env=extra_env,
    )
    python_argv = [sys.executable, "-P", "-u", str(launcher_script)]

    if sys.platform == "darwin":
        sandbox_exec = shutil.which("sandbox-exec") or "/usr/bin/sandbox-exec"
        if not Path(sandbox_exec).is_file():
            raise SandboxUnavailableError("macOS sandbox-exec is required to isolate run_code")
        profile = build_seatbelt_profile(
            workspace_dir,
            image_dir,
            repo_root=repo_root,
            deny_paths=deny_paths,
        )
        return WorkerLaunch(
            argv=[sandbox_exec, "-p", profile, *python_argv],
            env=env,
            cwd=str(repo_root),
            sandbox_spec_bytes=None,
        )

    if sys.platform.startswith("linux"):
        arch_key = platform.machine()
        abi = linux_landlock_abi()
        if abi < 1 or arch_key not in _SUPPORTED_LINUX_ARCH:
            raise SandboxUnavailableError(
                "run_code isolation on Linux requires Landlock LSM (kernel >= 5.13) and seccomp-BPF on x86_64/aarch64"
            )
        fixed_ro = [
            Path(p) for p in (
                "/usr",
                "/lib",
                "/lib64",
                "/bin",
                "/sbin",
                "/proc/self",
                "/dev/null",
                "/dev/urandom",
                "/dev/zero",
                *_LINUX_ETC_RO_PATHS,
            )
            if Path(p).exists()
        ]
        _assert_no_credential_overlap(fixed_ro, deny_paths, label="system")
        runtime_ro = _runtime_read_roots(workspace_dir, image_dir, repo_root, deny_paths)
        _assert_no_credential_overlap(runtime_ro, deny_paths, label="runtime")
        rw_paths_objs = [workspace_dir, image_dir]
        _assert_no_credential_overlap(rw_paths_objs, deny_paths, label="workspace")

        spec = {
            "mode": "linux_landlock_seccomp",
            "abi": abi,
            "arch": arch_key,
            "ro_paths": list(dict.fromkeys(str(p.resolve()) for p in (*fixed_ro, *runtime_ro) if p.exists())),
            "rw_paths": list(dict.fromkeys(str(p.resolve()) for p in rw_paths_objs)),
        }
        return WorkerLaunch(
            argv=python_argv,
            env=env,
            cwd=str(repo_root),
            sandbox_spec_bytes=json.dumps(spec).encode("utf-8"),
        )

    raise SandboxUnavailableError(f"Unsupported platform for isolated run_code worker: {sys.platform}")
