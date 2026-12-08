"""Offline precomputation of 3D convex-hull bundles (.npz) from URDF collision assets."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import math
import os
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np

from evoab.embody.convex_hull import BUNDLE_FORMAT_VERSION, _parse_urdf_vec, _rpy_matrix

_JOINT_FIXED = 0
_JOINT_REVOLUTE = 1
_JOINT_PRISMATIC = 2

_CYLINDER_SEGMENTS = 24
_SPHERE_RINGS = 12
_SPHERE_SECTORS = 24

# Sibling opposing gripper jaws intentionally meet when a gripper closes.
STOCK_EXCLUDED_PAIRS: dict[str, tuple[tuple[str, str], ...]] = {
    "openarm": (
        ("openarm_left_ee_link1", "openarm_left_ee_link2"),
        ("openarm_right_ee_link1", "openarm_right_ee_link2"),
    ),
    "r1_lite": (
        ("left_gripper_finger_link1", "left_gripper_finger_link2"),
        ("right_gripper_finger_link1", "right_gripper_finger_link2"),
    ),
}

STOCK_DEFAULT_JOINTS: dict[str, dict[str, float]] = {
    "openarm": {
        "openarm_left_joint4": math.pi / 2.0,
        "openarm_right_joint4": math.pi / 2.0,
    },
    "r1_lite": {},
}

# Slice OpenArm's I-beam pedestal strictly along Z transitions so the union of
# convex sub-hulls tightly encloses the mesh without filling the waist workspace.
STOCK_Z_CUTS: dict[str, dict[str, tuple[float, ...]]] = {
    "openarm": {
        "openarm_body_link0": (0.065, 0.25, 0.612),
    },
    "r1_lite": {},
}


def _parse_stl_triangles(raw: bytes, path: Path) -> np.ndarray:
    if len(raw) >= 84:
        count = struct.unpack_from("<I", raw, 80)[0]
        if 84 + count * 50 == len(raw) and count > 0:
            dtype = np.dtype([
                ("normal", "<f4", (3,)),
                ("v", "<f4", (3, 3)),
                ("attr", "<u2"),
            ])
            records = np.frombuffer(raw, dtype=dtype, offset=84, count=count)
            tris = np.asarray(records["v"], dtype=np.float64)
            if not np.isfinite(tris).all():
                raise ValueError(f"STL mesh contains non-finite vertices: {path}")
            return tris
    text = raw.decode("utf-8", errors="strict")
    verts: list[tuple[float, float, float]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("vertex "):
            parts = stripped.split()
            if len(parts) != 4:
                raise ValueError(f"Malformed ASCII STL vertex in {path}: {line!r}")
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if not verts or len(verts) % 3 != 0:
        raise ValueError(f"Invalid or empty STL mesh: {path}")
    tris = np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)
    if not np.isfinite(tris).all():
        raise ValueError(f"STL mesh contains non-finite vertices: {path}")
    return tris


def _parse_obj_triangles(raw: bytes, path: Path) -> np.ndarray:
    text = raw.decode("utf-8", errors="strict")
    verts: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("v "):
            parts = stripped.split()
            if len(parts) < 4:
                raise ValueError(f"Malformed OBJ vertex in {path}: {line!r}")
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif stripped.startswith("f "):
            tokens = stripped.split()[1:]
            if len(tokens) < 3:
                continue
            indices = []
            for tok in tokens:
                idx = int(tok.split("/")[0])
                indices.append(idx - 1 if idx > 0 else len(verts) + idx)
            for k in range(1, len(indices) - 1):
                tris.append((indices[0], indices[k], indices[k + 1]))
    if not verts:
        raise ValueError(f"Empty OBJ mesh: {path}")
    v_arr = np.asarray(verts, dtype=np.float64)
    if not np.isfinite(v_arr).all():
        raise ValueError(f"OBJ mesh contains non-finite vertices: {path}")
    if tris:
        return v_arr[np.asarray(tris, dtype=np.int32)]
    return np.repeat(v_arr[:, None, :], 3, axis=1)


def _box_triangles(size: np.ndarray) -> np.ndarray:
    hx, hy, hz = 0.5 * size
    verts = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ], dtype=np.float64)
    faces = (
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
        (1, 2, 6), (1, 6, 5), (3, 0, 4), (3, 4, 7),
    )
    return verts[np.asarray(faces, dtype=np.int32)]


def _cylinder_triangles(radius: float, length: float) -> np.ndarray:
    n = _CYLINDER_SEGMENTS
    outer = radius / math.cos(math.pi / n)
    hz = 0.5 * length
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    xs, ys = outer * np.cos(angles), outer * np.sin(angles)
    top_c = np.array([0.0, 0.0, hz], dtype=np.float64)
    bot_c = np.array([0.0, 0.0, -hz], dtype=np.float64)
    top = np.column_stack((xs, ys, np.full(n, hz)))
    bot = np.column_stack((xs, ys, np.full(n, -hz)))
    tris = []
    for i in range(n):
        j = (i + 1) % n
        tris.extend(((top_c, top[i], top[j]), (bot_c, bot[j], bot[i]),
                     (bot[i], bot[j], top[j]), (bot[i], top[j], top[i])))
    return np.asarray(tris, dtype=np.float64)


def _sphere_points(radius: float) -> np.ndarray:
    scale = radius / (math.cos(math.pi / _SPHERE_SECTORS) * math.cos(math.pi / (2.0 * _SPHERE_RINGS)))
    pts = [[0.0, 0.0, scale], [0.0, 0.0, -scale]]
    for r in range(1, _SPHERE_RINGS):
        phi = math.pi * r / _SPHERE_RINGS
        sp, cp = math.sin(phi), math.cos(phi)
        for s in range(_SPHERE_SECTORS):
            theta = 2.0 * math.pi * s / _SPHERE_SECTORS
            pts.append([scale * sp * math.cos(theta), scale * sp * math.sin(theta), scale * cp])
    arr = np.asarray(pts, dtype=np.float64)
    return np.repeat(arr[:, None, :], 3, axis=1)


def _resolve_mesh_path(
    urdf_path: Path, filename: str, packages: Mapping[str, Path], link_name: str,
) -> Path:
    if filename.startswith("file://"):
        candidate = Path(filename.removeprefix("file://"))
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Missing collision mesh for link {link_name!r}: {filename}")
    if filename.startswith("package://"):
        remainder = filename.removeprefix("package://")
        if "/" not in remainder:
            raise ValueError(f"Invalid package URI for link {link_name!r}: {filename}")
        pkg, rel = remainder.split("/", 1)
        candidates: list[Path] = []
        if pkg in packages:
            candidates.append(packages[pkg] / rel)
        for env_var in ("AMENT_PREFIX_PATH", "ROS_PACKAGE_PATH"):
            for entry in os.environ.get(env_var, "").split(os.pathsep):
                if entry:
                    candidates.append(Path(entry) / "share" / pkg / rel)
                    candidates.append(Path(entry) / pkg / rel)
        for parent in (urdf_path.parent, *urdf_path.parent.parents):
            if parent.name == pkg:
                candidates.append(parent / rel)
            candidates.append(parent / pkg / rel)
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"Missing collision mesh for link {link_name!r}: {filename}")
    candidate = Path(filename)
    if not candidate.is_absolute():
        candidate = urdf_path.parent / candidate
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"Missing collision mesh for link {link_name!r}: {filename}")


def _clip_polygon_z(poly: list[np.ndarray], z_val: float, keep_above: bool) -> list[np.ndarray]:
    if not poly:
        return []
    out: list[np.ndarray] = []
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        da = float(a[2] - z_val) if keep_above else float(z_val - a[2])
        db = float(b[2] - z_val) if keep_above else float(z_val - b[2])
        if da >= -1e-12:
            out.append(a)
            if db < -1e-12:
                out.append(a + (da / (da - db)) * (b - a))
        elif db >= -1e-12:
            out.append(a + (da / (da - db)) * (b - a))
    return out


def _slice_triangles_z(tris: np.ndarray, cuts: Sequence[float]) -> list[np.ndarray]:
    zmin = float(tris[:, :, 2].min()) - 1e-6
    zmax = float(tris[:, :, 2].max()) + 1e-6
    bounds = [zmin, *(float(c) for c in sorted(cuts) if zmin < c < zmax), zmax]
    groups: list[np.ndarray] = []
    for idx, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        is_first = idx == 0
        is_last = idx == len(bounds) - 2
        pts: list[np.ndarray] = []
        for tri in tris:
            tz = tri[:, 2]
            if (tz.max() < lo - 1e-12 if is_first else tz.max() <= lo + 1e-6):
                continue
            if (tz.min() > hi + 1e-12 if is_last else tz.min() >= hi - 1e-6):
                continue
            clipped = _clip_polygon_z([tri[0], tri[1], tri[2]], lo, True)
            clipped = _clip_polygon_z(clipped, hi, False)
            if clipped:
                pts.extend(clipped)
        if pts:
            groups.append(np.asarray(pts, dtype=np.float64))
    return groups


def _compute_hull_and_adjacency(points: np.ndarray) -> tuple[np.ndarray, list[list[int]]]:
    try:
        from scipy.spatial import ConvexHull, QhullError
    except ImportError as error:
        raise ImportError(
            "Offline convex hull precomputation requires scipy (install evoab[benchmarks] or scipy)."
        ) from error

    unique = np.unique(points, axis=0)
    if len(unique) < 4:
        adj = [[j for j in range(len(unique)) if j != i] for i in range(len(unique))]
        return unique, adj
    try:
        hull = ConvexHull(unique)
    except QhullError:
        adj = [[j for j in range(len(unique)) if j != i] for i in range(len(unique))]
        return unique, adj

    used = sorted(int(i) for i in hull.vertices.tolist())
    remap = {old: new for new, old in enumerate(used)}
    hv = unique[used]
    adj_sets: list[set[int]] = [set() for _ in range(len(used))]
    for simplex in hull.simplices:
        mapped = [remap[int(i)] for i in simplex if int(i) in remap]
        for a in range(len(mapped)):
            for b in range(a + 1, len(mapped)):
                u, v = mapped[a], mapped[b]
                if u != v:
                    adj_sets[u].add(v)
                    adj_sets[v].add(u)
    return hv, [sorted(s) for s in adj_sets]


def _bounding_sphere(verts: np.ndarray) -> tuple[np.ndarray, float]:
    """Tight bounding sphere via centroid vs AABB-midpoint comparison."""
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    c_mid = 0.5 * (lo + hi)
    r_mid = float(np.linalg.norm(verts - c_mid, axis=1).max())
    c_mean = verts.mean(axis=0)
    r_mean = float(np.linalg.norm(verts - c_mean, axis=1).max())
    if r_mid <= r_mean:
        return c_mid, r_mid
    return c_mean, r_mean


def build_bundle_from_urdf(
    *,
    embodiment: str,
    urdf_path: Path,
    output_path: Path,
    source_name: str,
    source_revision: str,
    packages: Mapping[str, Path] = (),  # type: ignore[assignment]
    root_link: str | None = None,
    excluded_pairs: Sequence[tuple[str, str]] = (),
    default_joints: Mapping[str, float] = (),  # type: ignore[assignment]
    z_cuts: Mapping[str, Sequence[float]] = (),  # type: ignore[assignment]
) -> dict[str, int | str]:
    """Precompute a compact ``.npz`` convex hull bundle from a URDF and its meshes."""
    urdf_path = Path(urdf_path).expanduser().resolve(strict=True)
    pkg_map = {name: Path(path).expanduser().resolve(strict=True) for name, path in dict(packages).items()}
    root = ET.parse(urdf_path).getroot()

    links_by_name = {link.attrib["name"]: link for link in root.findall("link")}
    child_links = {j.find("child").attrib["link"] for j in root.findall("joint")}
    if root_link is None:
        roots = [name for name in links_by_name if name not in child_links]
        if len(roots) != 1:
            raise ValueError(f"Expected exactly one URDF root link, found {roots}")
        root_link = roots[0]
    elif root_link not in links_by_name:
        raise ValueError(f"Configured root link {root_link!r} is absent from {urdf_path}")

    children_by_parent: dict[str, list[ET.Element]] = {}
    for joint in root.findall("joint"):
        parent = joint.find("parent").attrib["link"]
        children_by_parent.setdefault(parent, []).append(joint)

    link_names: list[str] = [root_link]
    link_index: dict[str, int] = {root_link: 0}
    ordered_joints: list[ET.Element] = []
    queue = [root_link]
    while queue:
        parent = queue.pop(0)
        for joint in children_by_parent.get(parent, ()):
            child = joint.find("child").attrib["link"]
            if child in link_index:
                raise ValueError(f"Cycle detected in URDF at link {child!r}")
            link_index[child] = len(link_names)
            link_names.append(child)
            ordered_joints.append(joint)
            queue.append(child)

    n_j = len(ordered_joints)
    j_names = [j.attrib["name"] for j in ordered_joints]
    j_idx_map = {name: i for i, name in enumerate(j_names)}
    j_types = np.empty(n_j, dtype=np.int8)
    j_parent = np.empty(n_j, dtype=np.int32)
    j_child = np.empty(n_j, dtype=np.int32)
    j_xyz = np.empty((n_j, 3), dtype=np.float64)
    j_rot = np.empty((n_j, 3, 3), dtype=np.float64)
    j_axis = np.zeros((n_j, 3), dtype=np.float64)
    j_limits = np.zeros((n_j, 2), dtype=np.float64)
    j_defaults = np.zeros(n_j, dtype=np.float64)
    j_mimic_idx = np.full(n_j, -1, dtype=np.int32)
    j_mimic_mult = np.ones(n_j, dtype=np.float64)
    j_mimic_off = np.zeros(n_j, dtype=np.float64)

    defaults_dict = dict(default_joints)
    unknown_defaults = set(defaults_dict) - set(j_idx_map)
    if unknown_defaults:
        raise ValueError(f"Unknown default joint names: {sorted(unknown_defaults)}")

    for i, joint in enumerate(ordered_joints):
        jname = joint.attrib["name"]
        jtype = joint.attrib["type"]
        if jtype == "fixed":
            j_types[i] = _JOINT_FIXED
        elif jtype in ("revolute", "continuous"):
            j_types[i] = _JOINT_REVOLUTE
        elif jtype == "prismatic":
            j_types[i] = _JOINT_PRISMATIC
        else:
            raise ValueError(f"Unsupported URDF joint type {jtype!r} on {jname!r}")
        j_parent[i] = link_index[joint.find("parent").attrib["link"]]
        j_child[i] = link_index[joint.find("child").attrib["link"]]
        origin = joint.find("origin")
        j_xyz[i] = _parse_urdf_vec(origin, "xyz", "0 0 0")
        j_rot[i] = _rpy_matrix(_parse_urdf_vec(origin, "rpy", "0 0 0"))
        if j_types[i] != _JOINT_FIXED:
            axis = _parse_urdf_vec(joint.find("axis"), "xyz", "1 0 0")
            norm = float(np.linalg.norm(axis))
            if norm <= 1e-12:
                raise ValueError(f"Zero axis on joint {jname!r}")
            j_axis[i] = axis / norm
            lim = joint.find("limit")
            if lim is not None and "lower" in lim.attrib and "upper" in lim.attrib:
                j_limits[i] = (float(lim.attrib["lower"]), float(lim.attrib["upper"]))
            else:
                j_limits[i] = (-math.inf, math.inf)
            j_defaults[i] = float(defaults_dict.get(jname, 0.0))
            mimic = joint.find("mimic")
            if mimic is not None:
                ref = mimic.attrib["joint"]
                if ref not in j_idx_map:
                    raise ValueError(f"Mimic joint {jname!r} references unknown joint {ref!r}")
                j_mimic_idx[i] = j_idx_map[ref]
                j_mimic_mult[i] = float(mimic.attrib.get("multiplier", "1.0"))
                j_mimic_off[i] = float(mimic.attrib.get("offset", "0.0"))

    for i in range(n_j):
        if j_mimic_idx[i] >= 0:
            ref = int(j_mimic_idx[i])
            j_defaults[i] = j_defaults[ref] * j_mimic_mult[i] + j_mimic_off[i]

    z_cuts_dict = dict(z_cuts)
    hull_link_idx: list[int] = []
    all_verts: list[np.ndarray] = []
    v_offsets: list[int] = [0]
    adj_indptr: list[int] = [0]
    adj_indices: list[int] = []
    s_centers: list[np.ndarray] = []
    s_radii: list[float] = []
    a_centers: list[np.ndarray] = []
    a_halves: list[np.ndarray] = []

    for l_idx, lname in enumerate(link_names):
        link = links_by_name[lname]
        cuts = z_cuts_dict.get(lname)
        for col in link.findall("collision"):
            origin = col.find("origin")
            c_xyz = _parse_urdf_vec(origin, "xyz", "0 0 0")
            c_rot = _rpy_matrix(_parse_urdf_vec(origin, "rpy", "0 0 0"))
            geom = col.find("geometry")
            if geom is None or len(geom) == 0:
                raise ValueError(f"Missing geometry inside collision element of link {lname!r}")
            shape = geom[0]
            if shape.tag == "mesh":
                mesh_path = _resolve_mesh_path(urdf_path, shape.attrib["filename"], pkg_map, lname)
                raw = mesh_path.read_bytes()
                suffix = mesh_path.suffix.lower()
                if suffix == ".stl":
                    tris = _parse_stl_triangles(raw, mesh_path)
                elif suffix == ".obj":
                    tris = _parse_obj_triangles(raw, mesh_path)
                else:
                    raise ValueError(f"Unsupported collision mesh format {suffix!r} for link {lname!r}")
                scale = _parse_urdf_vec(shape, "scale", "1 1 1")
                tris = (tris * scale) @ c_rot.T + c_xyz
            elif shape.tag == "box":
                tris = _box_triangles(_parse_urdf_vec(shape, "size", "")) @ c_rot.T + c_xyz
            elif shape.tag == "cylinder":
                tris = _cylinder_triangles(
                    float(shape.attrib["radius"]), float(shape.attrib["length"])
                ) @ c_rot.T + c_xyz
            elif shape.tag == "sphere":
                tris = _sphere_points(float(shape.attrib["radius"])) @ c_rot.T + c_xyz
            else:
                raise ValueError(f"Unsupported collision geometry tag {shape.tag!r} on link {lname!r}")

            point_groups = _slice_triangles_z(tris, cuts) if cuts else [tris.reshape(-1, 3)]
            for pts in point_groups:
                hv, adj = _compute_hull_and_adjacency(pts)
                sc, sr = _bounding_sphere(hv)
                lo, hi = hv.min(axis=0), hv.max(axis=0)
                hull_link_idx.append(l_idx)
                all_verts.append(hv)
                v_offsets.append(v_offsets[-1] + len(hv))
                for nbrs in adj:
                    adj_indices.extend(nbrs)
                    adj_indptr.append(len(adj_indices))
                s_centers.append(sc)
                s_radii.append(sr)
                a_centers.append(0.5 * (lo + hi))
                a_halves.append(0.5 * (hi - lo))

    if not hull_link_idx:
        raise ValueError(f"URDF {urdf_path} defines no collision geometries under {root_link!r}")

    uf: dict[int, int] = {}

    def find(x: int) -> int:
        while uf.get(x, x) != x:
            x = uf[x]
        return x

    for i in range(n_j):
        if j_types[i] == _JOINT_FIXED:
            ra, rb = find(int(j_parent[i])), find(int(j_child[i]))
            if ra != rb:
                uf[rb] = ra

    adjacent = {
        frozenset((find(int(j_parent[i])), find(int(j_child[i]))))
        for i in range(n_j)
        if j_types[i] != _JOINT_FIXED
    }
    excluded = {frozenset((a, b)) for a, b in excluded_pairs}
    check_pairs = [
        (i, j)
        for i in range(len(hull_link_idx))
        for j in range(i + 1, len(hull_link_idx))
        if find(hull_link_idx[i]) != find(hull_link_idx[j])
        and frozenset((find(hull_link_idx[i]), find(hull_link_idx[j]))) not in adjacent
        and frozenset((link_names[hull_link_idx[i]], link_names[hull_link_idx[j]])) not in excluded
    ]

    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        format_version=np.array(BUNDLE_FORMAT_VERSION, dtype=np.int32),
        embodiment=np.array(embodiment),
        source_name=np.array(source_name),
        source_revision=np.array(source_revision),
        root_link=np.array(root_link),
        link_names=np.array(link_names),
        joint_names=np.array(j_names),
        joint_types=j_types,
        joint_parent_link=j_parent,
        joint_child_link=j_child,
        joint_origin_xyz=j_xyz,
        joint_origin_rot=j_rot,
        joint_axis=j_axis,
        joint_limits=j_limits,
        joint_defaults=j_defaults,
        joint_mimic_index=j_mimic_idx,
        joint_mimic_multiplier=j_mimic_mult,
        joint_mimic_offset=j_mimic_off,
        hull_link_index=np.asarray(hull_link_idx, dtype=np.int32),
        hull_vertices=np.vstack(all_verts).astype(np.float64),
        hull_vertex_offsets=np.asarray(v_offsets, dtype=np.int32),
        hull_adj_indptr=np.asarray(adj_indptr, dtype=np.int32),
        hull_adj_indices=np.asarray(adj_indices, dtype=np.int32),
        hull_sphere_center=np.asarray(s_centers, dtype=np.float64),
        hull_sphere_radius=np.asarray(s_radii, dtype=np.float64),
        hull_aabb_center=np.asarray(a_centers, dtype=np.float64),
        hull_aabb_half=np.asarray(a_halves, dtype=np.float64),
        check_pairs=np.asarray(check_pairs, dtype=np.int32).reshape(-1, 2),
    )
    return {
        "embodiment": embodiment,
        "output": str(output_path),
        "bytes": output_path.stat().st_size,
        "links": len(link_names),
        "hulls": len(hull_link_idx),
        "vertices": v_offsets[-1],
        "pairs": len(check_pairs),
    }


def _parse_package_arg(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(f"Expected NAME=PATH for --package, got {raw!r}")
    name, path = raw.split("=", 1)
    return name, Path(path)


def _parse_pair_arg(raw: str) -> tuple[str, str]:
    if "," not in raw:
        raise argparse.ArgumentTypeError(f"Expected LINK_A,LINK_B for --exclude-pair, got {raw!r}")
    a, b = raw.split(",", 1)
    return a.strip(), b.strip()


def _parse_z_cut_arg(raw: str) -> tuple[str, tuple[float, ...]]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(f"Expected LINK=Z1,Z2 for --z-cut, got {raw!r}")
    link, values = raw.split("=", 1)
    return link.strip(), tuple(float(tok) for tok in values.split(",") if tok.strip())


def main(argv: Sequence[str] | None = None) -> None:
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embodiment", required=True, help="Robot embodiment id (e.g. openarm, r1_lite)")
    parser.add_argument("--urdf", type=Path, required=True, help="Expanded URDF file path")
    parser.add_argument("--output", type=Path, required=True, help="Destination .npz bundle path")
    parser.add_argument("--source-name", default="custom", help="Upstream description source name")
    parser.add_argument("--source-revision", default="local", help="Upstream commit/tag revision")
    parser.add_argument("--root-link", help="Optional URDF root link (default: unique URDF root)")
    parser.add_argument("--package", type=_parse_package_arg, action="append", default=[],
                        help="ROS package:// mapping as NAME=PATH")
    parser.add_argument("--exclude-pair", type=_parse_pair_arg, action="append", default=[],
                        help="Additional excluded link pair as LINK_A,LINK_B")
    parser.add_argument("--z-cut", type=_parse_z_cut_arg, action="append", default=[],
                        help="Optional Z-plane convex slicing as LINK=Z1,Z2")
    parser.add_argument("--no-stock-defaults", action="store_true",
                        help="Do not apply built-in stock exclusions, default joints or Z-cuts")
    args = parser.parse_args(argv)

    excluded = list(args.exclude_pair)
    defaults: dict[str, float] = {}
    z_cuts: dict[str, tuple[float, ...]] = {}
    if not args.no_stock_defaults:
        excluded = [*STOCK_EXCLUDED_PAIRS.get(args.embodiment, ()), *excluded]
        defaults.update(STOCK_DEFAULT_JOINTS.get(args.embodiment, {}))
        z_cuts.update(STOCK_Z_CUTS.get(args.embodiment, {}))
    for link, cuts in args.z_cut:
        z_cuts[link] = cuts

    summary = build_bundle_from_urdf(
        embodiment=args.embodiment,
        urdf_path=args.urdf,
        output_path=args.output,
        source_name=args.source_name,
        source_revision=args.source_revision,
        packages=dict(args.package),
        root_link=args.root_link,
        excluded_pairs=excluded,
        default_joints=defaults,
        z_cuts=z_cuts,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
