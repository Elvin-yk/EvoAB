"""Portable repository, output, and OpenArm asset path resolution for Park4RUA."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
BUNDLED_ASSETS_ROOT: Path = Path(__file__).resolve().parent / "assets"
DEFAULT_OUTPUTS_ROOT: Path = REPO_ROOT / "outputs" / "park4rua"

_REQUIRED_URDF_REL = Path("openarm_v2.0") / "urdf" / "example" / "v2.urdf"
_REQUIRED_GRIPPER_COL_REL = (
    Path("openarm_description") / "assets" / "end_effector" / "pinch_gripper" / "meshes" / "collision"
)


def _has_complete_openarm_assets(root: Path) -> bool:
    return (root / _REQUIRED_URDF_REL).is_file() and (root / _REQUIRED_GRIPPER_COL_REL).is_dir()


def resolve_repo_path(path: str | Path) -> Path:
    """Resolve a path; relative paths are anchored to REPO_ROOT so CWD never breaks caches/outputs."""
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p)


def resolve_assets_root(explicit: str | Path | None = None) -> Path:
    """Locate a complete OpenArm 2.0 + pinch-gripper collision asset root without hardcoded host paths.

    Resolution order:
    1. Explicit `--assets-root` / config value (must contain both openarm_v2.0 and openarm_description).
    2. `OPENARM_ASSETS_ROOT` environment variable (matches EvoAB validation convention).
    3. Repository-bundled minimal collision assets (`scripts/park4rua/assets`).
    4. Repository parent directory (`REPO_ROOT.parent`) and `~/projects`.
    """
    if explicit is not None and str(explicit).strip():
        root = resolve_repo_path(explicit)
        if not _has_complete_openarm_assets(root):
            raise FileNotFoundError(
                f"Incomplete OpenArm assets at explicit assets_root={root}. "
                f"Expected {_REQUIRED_URDF_REL} and {_REQUIRED_GRIPPER_COL_REL}."
            )
        return root

    env_val = os.environ.get("OPENARM_ASSETS_ROOT", "").strip()
    if env_val:
        root = Path(env_val).expanduser()
        if not _has_complete_openarm_assets(root):
            raise FileNotFoundError(
                f"Incomplete OpenArm assets at OPENARM_ASSETS_ROOT={root}. "
                f"Expected {_REQUIRED_URDF_REL} and {_REQUIRED_GRIPPER_COL_REL}."
            )
        return root

    candidates = (
        BUNDLED_ASSETS_ROOT,
        REPO_ROOT.parent,
        Path.home() / "projects",
    )
    for cand in candidates:
        if _has_complete_openarm_assets(cand):
            return cand

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not find complete OpenArm 2.0 + openarm_description collision assets. "
        f"Searched: [{searched}]. Set OPENARM_ASSETS_ROOT or pass --assets-root."
    )
