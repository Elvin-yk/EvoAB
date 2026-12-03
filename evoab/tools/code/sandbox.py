"""OS-level kernel isolation for the persistent ``run_code`` Python worker.

Untrusted model-generated code must never read host model credentials
(``EVOAB_AGENT_HOME``, ``~/.config/evoab/agent/config.json``, API-key env vars),
mutate or truncate host files outside the episode scratch/image workspace,
hijack Python startup from the writable workspace, or open outbound network
connections (TCP, UDP, raw, or unauthorized local ports).

Isolation layers applied BEFORE Python executes any code:
1. Minimal allowlisted environment (zero inherited host secrets; ``HOME``,
   ``XDG_CONFIG_HOME`` and ``TMPDIR`` live inside ``<workspace>/.worker_*``).
2. Trusted entrypoint: ``python -P -u /trusted/abs/path/worker.py`` launched
   with read-only ``cwd=repo_root`` (``-P`` disables cwd/script sys.path
   prepending; worker only ``chdir``s into ``workspace_dir`` after isolation).
3. Kernel-enforced sandbox before ``execve``:
   - macOS: ``/usr/bin/sandbox-exec`` Seatbelt profile with ``(deny network*)``
     (zero network access — bridge uses an inherited pre-connected AF_UNIX
     socketpair FD), write allowlist strictly limited to workspace/images, and
     read deny on ``$HOME`` + unconditional final deny on all credential paths.
   - Linux: ``preexec_fn`` running before ``execve`` applies:
     (a) ``unshare(CLONE_NEWUSER | CLONE_NEWNET)`` (empty network namespace),
     (b) Linux Landlock LSM with a minimal read-only allowlist (narrow ``/etc``
         files only, never whole ``/etc``; pre-validated not to overlap any
         credential directory) and read-write ONLY on workspace/images,
     (c) ``seccomp-BPF`` (``PR_SET_NO_NEW_PRIVS`` + ``SECCOMP_MODE_FILTER``)
         returning ``EPERM`` on all network creation/outbound syscalls
         (``socket``, ``socketpair``, ``connect``, ``sendto``, ``sendmsg``,
         ``sendmmsg``, ``bind``, ``listen``) and on ``truncate`` (closing the
         Landlock ABI 1-2 standalone-truncate gap while ABI >= 3 also enforces
         ``LANDLOCK_ACCESS_FS_TRUNCATE`` natively).
   - Fails closed if OS kernel isolation cannot be established.
"""

from __future__ import annotations

from collections.abc import Callable
import ctypes
from dataclasses import dataclass
import errno
import os
from pathlib import Path
import platform
import shutil
import site
import sys

# Linux kernel constants (x86_64 and aarch64).
_CLONE_NEWUSER = 0x10000000
_CLONE_NEWNET = 0x40000000
_PR_SET_NO_NEW_PRIVS = 38
_PR_SET_SECCOMP = 22
_SECCOMP_MODE_FILTER = 2

_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
_LANDLOCK_RULE_PATH_BENEATH = 1

_FS_EXECUTE = 1 << 0
_FS_WRITE_FILE = 1 << 1
_FS_READ_FILE = 1 << 2
_FS_READ_DIR = 1 << 3
_FS_REFER = 1 << 13
_FS_TRUNCATE = 1 << 14
_FS_RO = _FS_EXECUTE | _FS_READ_FILE | _FS_READ_DIR
_FS_RW_V1 = (1 << 13) - 1

# BPF instruction opcodes for seccomp-BPF.
_BPF_LD = 0x00
_BPF_W = 0x00
_BPF_ABS = 0x20
_BPF_JMP = 0x05
_BPF_JEQ = 0x10
_BPF_K = 0x00
_BPF_RET = 0x06
_SECCOMP_RET_ALLOW = 0x7FFF0000
_SECCOMP_RET_ERRNO = 0x00050000
_SECCOMP_RET_KILL_PROCESS = 0x80000000

_AUDIT_ARCH = {
    "x86_64": 0xC000003E,
    "aarch64": 0xC00000B7,
    "arm64": 0xC00000B7,
}
_DENIED_NET_SYSCALLS = {
    "x86_64": (
        41,   # socket
        42,   # connect
        44,   # sendto
        46,   # sendmsg
        49,   # bind
        50,   # listen
        53,   # socketpair
        307,  # sendmmsg
    ),
    "aarch64": (
        198,  # socket
        199,  # socketpair
        200,  # bind
        201,  # listen
        203,  # connect
        206,  # sendto
        211,  # sendmsg
        269,  # sendmmsg
    ),
}
_TRUNCATE_SYSCALL = {
    "x86_64": 76,   # truncate
    "aarch64": 45,  # truncate
}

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
    preexec_fn: Callable[[], None] | None = None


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
    """True when ``path`` is inside, equal to, or an ancestor of any credential path."""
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
    if platform.machine() not in _AUDIT_ARCH:
        return 0
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        abi = libc.syscall(_SYS_LANDLOCK_CREATE_RULESET, None, 0, _LANDLOCK_CREATE_RULESET_VERSION)
        return int(abi) if abi > 0 else 0
    except OSError:
        return 0


class _LandlockRulesetAttrV1(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _LandlockPathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
    ]


class _SockFilter(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint16),
        ("jt", ctypes.c_uint8),
        ("jf", ctypes.c_uint8),
        ("k", ctypes.c_uint32),
    ]


class _SockFprog(ctypes.Structure):
    _fields_ = [
        ("len", ctypes.c_uint16),
        ("filter", ctypes.POINTER(_SockFilter)),
    ]


def _install_linux_seccomp(arch_key: str, *, deny_truncate: bool) -> None:
    """Install a seccomp-BPF filter blocking all network syscalls (and truncate on ABI < 3)."""
    audit_arch = _AUDIT_ARCH[arch_key]
    norm_arch = "aarch64" if arch_key in {"aarch64", "arm64"} else "x86_64"
    denied = list(_DENIED_NET_SYSCALLS[norm_arch])
    if deny_truncate:
        denied.append(_TRUNCATE_SYSCALL[norm_arch])

    # struct seccomp_data offsets: nr=0, arch=4
    insns: list[_SockFilter] = [
        # Load architecture and kill process on foreign/compat ABI.
        _SockFilter(_BPF_LD | _BPF_W | _BPF_ABS, 0, 0, 4),
        _SockFilter(_BPF_JMP | _BPF_JEQ | _BPF_K, 1, 0, audit_arch),
        _SockFilter(_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_KILL_PROCESS),
        # Load syscall nr.
        _SockFilter(_BPF_LD | _BPF_W | _BPF_ABS, 0, 0, 0),
    ]
    n = len(denied)
    for idx, nr in enumerate(denied):
        # On match, jump straight to the EPERM return instruction placed right after the ALLOW return.
        jump_to_eperm = (n - idx)
        insns.append(_SockFilter(_BPF_JMP | _BPF_JEQ | _BPF_K, jump_to_eperm, 0, nr))
    insns.append(_SockFilter(_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_ALLOW))
    insns.append(_SockFilter(_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_ERRNO | errno.EPERM))

    arr = (_SockFilter * len(insns))(*insns)
    prog = _SockFprog(len=len(insns), filter=arr)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise SandboxUnavailableError(f"prctl(PR_SET_NO_NEW_PRIVS) failed: {os.strerror(err)}")
    if libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.byref(prog), 0, 0) != 0:
        err = ctypes.get_errno()
        raise SandboxUnavailableError(f"prctl(PR_SET_SECCOMP) failed: {os.strerror(err)}")


def _make_linux_preexec(ro_paths: list[str], rw_paths: list[str], abi: int, arch_key: str) -> Callable[[], None]:
    """Return a preexec_fn that enforces CLONE_NEWNET, Landlock LSM and seccomp-BPF before execve."""

    def _apply() -> None:
        libc = ctypes.CDLL(None, use_errno=True)
        # 1. Detach into an isolated empty network namespace when user namespaces are allowed.
        #    Even if unshare is restricted by container policy, seccomp-BPF below enforces
        #    kernel-level EPERM on all socket/connect/sendto/sendmsg/bind/listen syscalls.
        libc.unshare(_CLONE_NEWUSER | _CLONE_NEWNET)

        # 2. Enforce Landlock filesystem allowlist before execve.
        handled_fs = _FS_RW_V1
        if abi >= 2:
            handled_fs |= _FS_REFER
        if abi >= 3:
            handled_fs |= _FS_TRUNCATE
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
                    file_mask = _FS_EXECUTE | _FS_READ_FILE | _FS_WRITE_FILE | (_FS_TRUNCATE if abi >= 3 else 0)
                    effective = access if is_dir else (access & file_mask)
                    if not effective:
                        return
                    rule = _LandlockPathBeneathAttr(allowed_access=effective, parent_fd=fd)
                    rc = libc.syscall(
                        _SYS_LANDLOCK_ADD_RULE, ruleset_fd, _LANDLOCK_RULE_PATH_BENEATH, ctypes.byref(rule), 0
                    )
                    if rc != 0:
                        err = ctypes.get_errno()
                        raise SandboxUnavailableError(f"landlock_add_rule({raw_path}) failed: {os.strerror(err)}")
                finally:
                    os.close(fd)

            for path in ro_paths:
                _add_path(path, _FS_RO)
            for path in rw_paths:
                _add_path(path, handled_fs)

            if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
                err = ctypes.get_errno()
                raise SandboxUnavailableError(f"prctl(PR_SET_NO_NEW_PRIVS) failed: {os.strerror(err)}")
            if libc.syscall(_SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0) != 0:
                err = ctypes.get_errno()
                raise SandboxUnavailableError(f"landlock_restrict_self failed: {os.strerror(err)}")
        finally:
            os.close(ruleset_fd)

        # 3. Install seccomp-BPF blocking all network syscalls (+ truncate on Landlock ABI < 3).
        _install_linux_seccomp(arch_key, deny_truncate=(abi < 3))

    return _apply


def prepare_worker_launch(
    workspace_dir: Path,
    image_dir: Path,
    *,
    repo_root: Path,
    bridge_fd: int | None,
    extra_env: dict[str, str] | None = None,
) -> WorkerLaunch:
    """Prepare the sandboxed command, read-only cwd, preexec_fn and clean env for a worker."""
    workspace_dir = workspace_dir.resolve()
    image_dir = image_dir.resolve()
    repo_root = repo_root.resolve()
    workspace_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    deny_paths = credential_deny_paths()
    worker_script = Path(__file__).resolve().with_name("worker.py")
    if not worker_script.is_file():
        raise SandboxUnavailableError(f"Trusted worker entrypoint missing: {worker_script}")

    env = build_worker_env(
        workspace_dir,
        image_dir,
        repo_root=repo_root,
        bridge_fd=bridge_fd,
        extra_env=extra_env,
    )
    python_argv = [sys.executable, "-P", "-u", str(worker_script)]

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
            preexec_fn=None,
        )

    if sys.platform.startswith("linux"):
        arch_key = platform.machine()
        abi = linux_landlock_abi()
        if abi < 1 or arch_key not in _AUDIT_ARCH:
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
        # Verify EVERY fixed and dynamic read/write rule before launching so an operator-configured
        # EVOAB_AGENT_HOME (e.g. under /etc or workspace) can never be exposed by any rule.
        _assert_no_credential_overlap(fixed_ro, deny_paths, label="system")
        runtime_ro = _runtime_read_roots(workspace_dir, image_dir, repo_root, deny_paths)
        _assert_no_credential_overlap(runtime_ro, deny_paths, label="runtime")
        rw_paths_objs = [workspace_dir, image_dir]
        _assert_no_credential_overlap(rw_paths_objs, deny_paths, label="workspace")

        ro_paths = list(dict.fromkeys(str(p.resolve()) for p in (*fixed_ro, *runtime_ro) if p.exists()))
        rw_paths = list(dict.fromkeys(str(p.resolve()) for p in rw_paths_objs))
        return WorkerLaunch(
            argv=python_argv,
            env=env,
            cwd=str(repo_root),
            preexec_fn=_make_linux_preexec(ro_paths, rw_paths, abi, arch_key),
        )

    raise SandboxUnavailableError(f"Unsupported platform for isolated run_code worker: {sys.platform}")
