"""Trusted standalone sandbox launcher for ``run_code`` workers.

Invoked via ``python -P -u /trusted/abs/path/launcher.py`` from a read-only
working directory (no ``preexec_fn`` in the multithreaded parent process).
Uses only Python stdlib before kernel isolation is enforced, then emits a
single ``{"ready": true}`` JSON line and transfers control to ``worker.main``.
"""

from __future__ import annotations

import ctypes
import errno
import json
import os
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
_LANDLOCK_RULE_PATH_BENEATH = 1

_FS_EXECUTE = 1 << 0
_FS_WRITE_FILE = 1 << 1
_FS_READ_FILE = 1 << 2
_FS_READ_DIR = 1 << 3
_FS_REFER = 1 << 13
_FS_TRUNCATE = 1 << 14
_FS_RO = _FS_EXECUTE | _FS_READ_FILE | _FS_READ_DIR
_FS_RW_V1 = (1 << 13) - 1

# seccomp-BPF opcodes and return actions.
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

# All network creation/outbound syscalls + all host file metadata-mutation syscalls.
_DENIED_SYSCALLS = {
    "x86_64": (
        # Network creation / outbound (TCP, UDP, raw, UNIX).
        41,   # socket
        42,   # connect
        44,   # sendto
        46,   # sendmsg
        49,   # bind
        50,   # listen
        53,   # socketpair
        307,  # sendmmsg
        # File metadata mutations (permissions, ownership, xattrs, timestamps).
        90,   # chmod
        91,   # fchmod
        92,   # chown
        93,   # fchown
        94,   # lchown
        132,  # utime
        188,  # setxattr
        189,  # lsetxattr
        190,  # fsetxattr
        197,  # removexattr
        198,  # lremovexattr
        199,  # fremovexattr
        235,  # utimes
        260,  # fchownat
        261,  # futimesat
        268,  # fchmodat
        280,  # utimensat
        452,  # fchmodat2
    ),
    "aarch64": (
        # Network creation / outbound.
        198,  # socket
        199,  # socketpair
        200,  # bind
        201,  # listen
        203,  # connect
        206,  # sendto
        211,  # sendmsg
        269,  # sendmmsg
        # File metadata mutations.
        5,    # setxattr
        6,    # lsetxattr
        7,    # fsetxattr
        14,   # removexattr
        15,   # lremovexattr
        16,   # fremovexattr
        52,   # fchmod
        53,   # fchmodat
        54,   # fchownat
        55,   # fchown
        88,   # utimensat
        452,  # fchmodat2
    ),
}
_TRUNCATE_SYSCALL = {
    "x86_64": 76,   # truncate
    "aarch64": 45,  # truncate
}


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


def _install_seccomp(arch_key: str, *, deny_truncate: bool) -> None:
    audit_arch = _AUDIT_ARCH[arch_key]
    norm_arch = "aarch64" if arch_key in {"aarch64", "arm64"} else "x86_64"
    denied = list(_DENIED_SYSCALLS[norm_arch])
    if deny_truncate:
        denied.append(_TRUNCATE_SYSCALL[norm_arch])

    insns: list[_SockFilter] = [
        _SockFilter(_BPF_LD | _BPF_W | _BPF_ABS, 0, 0, 4),
        _SockFilter(_BPF_JMP | _BPF_JEQ | _BPF_K, 1, 0, audit_arch),
        _SockFilter(_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_KILL_PROCESS),
        _SockFilter(_BPF_LD | _BPF_W | _BPF_ABS, 0, 0, 0),
    ]
    n = len(denied)
    for idx, nr in enumerate(denied):
        insns.append(_SockFilter(_BPF_JMP | _BPF_JEQ | _BPF_K, n - idx, 0, nr))
    insns.append(_SockFilter(_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_ALLOW))
    insns.append(_SockFilter(_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_ERRNO | errno.EPERM))

    arr = (_SockFilter * len(insns))(*insns)
    prog = _SockFprog(len=len(insns), filter=arr)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise RuntimeError(f"prctl(PR_SET_NO_NEW_PRIVS) failed: {os.strerror(ctypes.get_errno())}")
    if libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.byref(prog), 0, 0) != 0:
        raise RuntimeError(f"prctl(PR_SET_SECCOMP) failed: {os.strerror(ctypes.get_errno())}")


def _apply_linux_isolation(spec: dict) -> None:
    abi = int(spec["abi"])
    arch_key = str(spec["arch"])
    ro_paths = list(spec["ro_paths"])
    rw_paths = list(spec["rw_paths"])

    libc = ctypes.CDLL(None, use_errno=True)
    # 1. Detach into an empty user+network namespace when permitted by host policy.
    #    Even when user namespaces are disabled, Landlock + seccomp-BPF below enforce
    #    kernel-level FS, metadata-mutation, truncate, and network isolation.
    libc.unshare(_CLONE_NEWUSER | _CLONE_NEWNET)

    # 2. Enforce Landlock filesystem allowlist.
    handled_fs = _FS_RW_V1
    if abi >= 2:
        handled_fs |= _FS_REFER
    if abi >= 3:
        handled_fs |= _FS_TRUNCATE
    attr = _LandlockRulesetAttrV1(handled_access_fs=handled_fs)
    ruleset_fd = libc.syscall(_SYS_LANDLOCK_CREATE_RULESET, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    if ruleset_fd < 0:
        raise RuntimeError(f"landlock_create_ruleset failed: {os.strerror(ctypes.get_errno())}")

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
                    raise RuntimeError(f"landlock_add_rule({raw_path}) failed: {os.strerror(ctypes.get_errno())}")
            finally:
                os.close(fd)

        for path in ro_paths:
            _add_path(path, _FS_RO)
        for path in rw_paths:
            _add_path(path, handled_fs)

        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise RuntimeError(f"prctl(PR_SET_NO_NEW_PRIVS) failed: {os.strerror(ctypes.get_errno())}")
        if libc.syscall(_SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0) != 0:
            raise RuntimeError(f"landlock_restrict_self failed: {os.strerror(ctypes.get_errno())}")
    finally:
        os.close(ruleset_fd)

    # 3. Install seccomp-BPF blocking all network, metadata-mutation, and ABI<3 truncate syscalls.
    _install_seccomp(arch_key, deny_truncate=(abi < 3))


def main() -> int:
    raw_fd = os.environ.pop("EVOAB_CODE_SANDBOX_FD", None)
    if raw_fd is not None:
        fd = int(raw_fd)
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            spec = json.load(handle)
        mode = spec.get("mode")
        if mode == "linux_landlock_seccomp":
            _apply_linux_isolation(spec)
        else:
            raise RuntimeError(f"Unsupported sandbox launcher mode: {mode!r}")

    # Kernel isolation is now active; import trusted worker from read-only PYTHONPATH.
    from evoab.tools.code.worker import main as worker_main

    return worker_main(emit_ready=True)


if __name__ == "__main__":
    raise SystemExit(main())
