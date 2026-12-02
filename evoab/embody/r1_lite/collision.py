"""Pure-NumPy URDF self-collision checking for R1 Lite arm paths."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
from typing import Literal
import xml.etree.ElementTree as ET

import numpy as np
from numpy.typing import ArrayLike

from evoab.envs.protocol.contracts import RequestRejected
from evoab.tools.gripper.pose import rpy_to_quaternion

_EPS = 1e-12
_RAY_DIR = np.array([1.0, 1.37e-4, 2.71e-4], dtype=np.float64)
_RAY_DIR /= np.linalg.norm(_RAY_DIR)
_CYLINDER_SEGMENTS = 24
_LEAF_TRIANGLES = 16
_PRISMATIC_STEP_M = 0.01
_MAX_SEGMENT_SAMPLES = 256


def _rotation_matrix(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    if angle == 0.0:
        return np.eye(3, dtype=np.float64)
    half = 0.5 * angle
    quat = np.array([math.cos(half), *(math.sin(half) * axis)], dtype=np.float64)
    return _rotation_matrix(quat)


def _parse_vector(element: ET.Element | None, attribute: str, default: str) -> np.ndarray:
    raw = default if element is None else element.get(attribute, default)
    try:
        values = np.array([float(item) for item in raw.split()], dtype=np.float64)
    except ValueError as error:
        raise ValueError(f"Expected three finite URDF values for {attribute}, got {raw!r}") from error
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError(f"Expected three finite URDF values for {attribute}, got {raw!r}")
    return values


def _parse_positive(element: ET.Element, attribute: str, link_name: str) -> float:
    raw = element.get(attribute)
    if raw is None:
        raise ValueError(f"Missing {attribute!r} on collision geometry for link {link_name!r}")
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"Invalid {attribute!r} on collision geometry for link {link_name!r}: {raw!r}") from error
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"Non-positive {attribute!r} on collision geometry for link {link_name!r}: {raw!r}")
    return value


def _origin_rt(origin: ET.Element | None) -> tuple[np.ndarray, np.ndarray]:
    xyz = _parse_vector(origin, "xyz", "0 0 0")
    rpy = _parse_vector(origin, "rpy", "0 0 0")
    return _rotation_matrix(rpy_to_quaternion(rpy)), xyz


def _box_triangles(size: np.ndarray) -> np.ndarray:
    hx, hy, hz = 0.5 * size
    verts = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ], dtype=np.float64)
    faces = (
        (0, 2, 1), (0, 3, 2),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (2, 3, 7), (2, 7, 6),
        (1, 2, 6), (1, 6, 5),
        (3, 0, 4), (3, 4, 7),
    )
    return verts[np.asarray(faces, dtype=int)]


def _cylinder_triangles(radius: float, length: float) -> np.ndarray:
    n = _CYLINDER_SEGMENTS
    # Circumscribe slightly so the polygonal prism encloses the true circular cross-section.
    outer = radius / math.cos(math.pi / n)
    hz = 0.5 * length
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    xs, ys = outer * np.cos(angles), outer * np.sin(angles)
    top_center = np.array([0.0, 0.0, hz], dtype=np.float64)
    bot_center = np.array([0.0, 0.0, -hz], dtype=np.float64)
    top_ring = np.column_stack((xs, ys, np.full(n, hz)))
    bot_ring = np.column_stack((xs, ys, np.full(n, -hz)))
    tris = []
    for i in range(n):
        j = (i + 1) % n
        tris.append((top_center, top_ring[i], top_ring[j]))
        tris.append((bot_center, bot_ring[j], bot_ring[i]))
        tris.append((bot_ring[i], bot_ring[j], top_ring[j]))
        tris.append((bot_ring[i], top_ring[j], top_ring[i]))
    return np.asarray(tris, dtype=np.float64)


@dataclass(frozen=True)
class _SphereSolid:
    center: np.ndarray
    radius: float


def _resolve_mesh_path(urdf_path: Path, filename: str, link_name: str) -> Path:
    if filename.startswith("file://"):
        candidate = Path(filename.removeprefix("file://"))
        if candidate.is_file():
            return candidate
        raise ValueError(f"Missing collision mesh for link {link_name!r}: {filename}")
    if filename.startswith("package://"):
        remainder = filename.removeprefix("package://")
        parts = remainder.split("/", 1)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"Invalid package URI for link {link_name!r}: {filename}")
        package, relative = parts
        roots: list[Path] = []
        for parent in (urdf_path.parent, *urdf_path.parent.parents):
            if parent.name == package:
                roots.append(parent)
            roots.append(parent / package)
        for env_var in ("AMENT_PREFIX_PATH", "ROS_PACKAGE_PATH"):
            for entry in os.environ.get(env_var, "").split(os.pathsep):
                if not entry:
                    continue
                base = Path(entry)
                roots.append(base / "share" / package)
                roots.append(base / package)
        roots.append(urdf_path.parent)
        for root in roots:
            candidate = root / relative
            if candidate.is_file():
                return candidate
        raise ValueError(f"Missing collision mesh for link {link_name!r}: {filename}")
    candidate = Path(filename)
    if not candidate.is_absolute():
        candidate = urdf_path.parent / candidate
    if candidate.is_file():
        return candidate
    raise ValueError(f"Missing collision mesh for link {link_name!r}: {filename}")


def _parse_stl(raw: bytes, mesh_path: Path) -> np.ndarray:
    if len(raw) >= 84:
        count = struct.unpack_from("<I", raw, 80)[0]
        if count > 0 and len(raw) == 84 + count * 50:
            tris = np.ndarray((count, 3, 3), dtype="<f4", buffer=raw, offset=96, strides=(50, 12, 4))
            return np.array(tris, dtype=np.float64, copy=True)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"Corrupt or unreadable binary STL collision mesh: {mesh_path}") from error
    vertices: list[list[float]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("vertex "):
            parts = stripped.split()
            if len(parts) != 4:
                raise ValueError(f"Malformed ASCII STL vertex in {mesh_path}: {line!r}")
            vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not vertices or len(vertices) % 3 != 0:
        raise ValueError(f"Empty or malformed ASCII STL collision mesh: {mesh_path}")
    return np.asarray(vertices, dtype=np.float64).reshape(-1, 3, 3)


def _parse_obj(raw: bytes, mesh_path: Path) -> np.ndarray:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"Unreadable OBJ collision mesh: {mesh_path}") from error
    verts: list[list[float]] = []
    tris: list[tuple[list[float], list[float], list[float]]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("v "):
            parts = stripped.split()
            if len(parts) < 4:
                raise ValueError(f"Malformed OBJ vertex in {mesh_path}: {line!r}")
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif stripped.startswith("f "):
            tokens = stripped.split()[1:]
            if len(tokens) < 3:
                continue
            indices = []
            for token in tokens:
                raw_idx = int(token.split("/", 1)[0])
                idx = raw_idx - 1 if raw_idx > 0 else len(verts) + raw_idx
                if not 0 <= idx < len(verts):
                    raise ValueError(f"Out-of-range OBJ face index in {mesh_path}: {token!r}")
                indices.append(idx)
            v0 = verts[indices[0]]
            for k in range(1, len(indices) - 1):
                tris.append((v0, verts[indices[k]], verts[indices[k + 1]]))
    if not tris:
        raise ValueError(f"OBJ collision mesh contains no triangles: {mesh_path}")
    return np.asarray(tris, dtype=np.float64)


def _load_mesh_triangles(mesh_el: ET.Element, urdf_path: Path, link_name: str) -> np.ndarray:
    filename = mesh_el.get("filename")
    if not filename:
        raise ValueError(f"Missing mesh filename on collision geometry for link {link_name!r}")
    mesh_path = _resolve_mesh_path(urdf_path, filename, link_name)
    scale = _parse_vector(mesh_el, "scale", "1 1 1")
    if np.any(scale <= 0.0):
        raise ValueError(f"Non-positive mesh scale on collision geometry for link {link_name!r}")
    try:
        raw = mesh_path.read_bytes()
    except OSError as error:
        raise ValueError(f"Cannot read collision mesh for link {link_name!r}: {mesh_path}") from error
    suffix = mesh_path.suffix.lower()
    if suffix == ".stl":
        tris = _parse_stl(raw, mesh_path)
    elif suffix == ".obj":
        tris = _parse_obj(raw, mesh_path)
    else:
        raise ValueError(f"Unsupported collision mesh format {suffix!r} for link {link_name!r}: {mesh_path}")
    if tris.size == 0 or not np.isfinite(tris).all():
        raise ValueError(f"Collision mesh for link {link_name!r} has empty or non-finite vertices: {mesh_path}")
    scaled = tris * scale
    areas = np.linalg.norm(np.cross(scaled[:, 1] - scaled[:, 0], scaled[:, 2] - scaled[:, 0]), axis=1)
    valid = scaled[areas > _EPS]
    if valid.size == 0:
        raise ValueError(f"Collision mesh for link {link_name!r} contains only degenerate triangles: {mesh_path}")
    return valid


def _collision_element_shape(
    collision_el: ET.Element, urdf_path: Path, link_name: str,
) -> tuple[np.ndarray | None, _SphereSolid | None]:
    geometry = collision_el.find("geometry")
    if geometry is None or len(geometry) != 1:
        raise ValueError(f"Malformed <collision> geometry for link {link_name!r}")
    shape = geometry[0]
    rot, pos = _origin_rt(collision_el.find("origin"))
    if shape.tag == "sphere":
        return None, _SphereSolid(center=pos, radius=_parse_positive(shape, "radius", link_name))
    if shape.tag == "box":
        size = _parse_vector(shape, "size", "")
        if np.any(size <= 0.0):
            raise ValueError(f"Non-positive box size for link {link_name!r}")
        tris = _box_triangles(size)
    elif shape.tag == "cylinder":
        tris = _cylinder_triangles(
            _parse_positive(shape, "radius", link_name),
            _parse_positive(shape, "length", link_name),
        )
    elif shape.tag == "mesh":
        tris = _load_mesh_triangles(shape, urdf_path, link_name)
    else:
        raise ValueError(f"Unsupported URDF collision geometry {shape.tag!r} for link {link_name!r}")
    return tris @ rot.T + pos, None


@dataclass(frozen=True)
class _BVHNode:
    bmin: np.ndarray
    bmax: np.ndarray
    center: np.ndarray
    half: np.ndarray
    left: _BVHNode | None = None
    right: _BVHNode | None = None
    triangles: np.ndarray | None = None
    tri_min: np.ndarray | None = None
    tri_max: np.ndarray | None = None


def _build_bvh(triangles: np.ndarray) -> _BVHNode:
    tri_min = triangles.min(axis=1)
    tri_max = triangles.max(axis=1)
    bmin = tri_min.min(axis=0)
    bmax = tri_max.max(axis=0)
    center = 0.5 * (bmin + bmax)
    half = 0.5 * (bmax - bmin)
    if len(triangles) <= _LEAF_TRIANGLES:
        return _BVHNode(bmin, bmax, center, half, triangles=triangles, tri_min=tri_min, tri_max=tri_max)
    centroids = 0.5 * (tri_min + tri_max)
    axis = int(np.argmax(centroids.max(axis=0) - centroids.min(axis=0)))
    order = np.argsort(centroids[:, axis])
    mid = len(order) // 2
    if mid == 0 or mid == len(order):
        return _BVHNode(bmin, bmax, center, half, triangles=triangles, tri_min=tri_min, tri_max=tri_max)
    return _BVHNode(
        bmin, bmax, center, half,
        left=_build_bvh(triangles[order[:mid]]),
        right=_build_bvh(triangles[order[mid:]]),
    )


@dataclass(frozen=True)
class _LinkMesh:
    name: str
    bvh: _BVHNode | None
    solids: tuple[_BVHNode, ...]
    spheres: tuple[_SphereSolid, ...]
    sample_points: np.ndarray


def _obb_aabb_overlap(
    a_center: np.ndarray,
    a_half: np.ndarray,
    b_center: np.ndarray,
    b_half: np.ndarray,
    rot_ab: np.ndarray,
    pos_ab: np.ndarray,
    margin: float,
) -> bool:
    """Exact 15-axis SAT test between A's AABB and B's OBB in A's local frame."""
    t = rot_ab @ b_center + pos_ab - a_center
    abs_r = np.abs(rot_ab) + _EPS
    ha = a_half + margin
    hb = b_half

    # 3 axes of A
    if abs(t[0]) > ha[0] + abs_r[0, 0] * hb[0] + abs_r[0, 1] * hb[1] + abs_r[0, 2] * hb[2]:
        return False
    if abs(t[1]) > ha[1] + abs_r[1, 0] * hb[0] + abs_r[1, 1] * hb[1] + abs_r[1, 2] * hb[2]:
        return False
    if abs(t[2]) > ha[2] + abs_r[2, 0] * hb[0] + abs_r[2, 1] * hb[1] + abs_r[2, 2] * hb[2]:
        return False

    # 3 axes of B
    if abs(t[0] * rot_ab[0, 0] + t[1] * rot_ab[1, 0] + t[2] * rot_ab[2, 0]) > (
        ha[0] * abs_r[0, 0] + ha[1] * abs_r[1, 0] + ha[2] * abs_r[2, 0] + hb[0]
    ):
        return False
    if abs(t[0] * rot_ab[0, 1] + t[1] * rot_ab[1, 1] + t[2] * rot_ab[2, 1]) > (
        ha[0] * abs_r[0, 1] + ha[1] * abs_r[1, 1] + ha[2] * abs_r[2, 1] + hb[1]
    ):
        return False
    if abs(t[0] * rot_ab[0, 2] + t[1] * rot_ab[1, 2] + t[2] * rot_ab[2, 2]) > (
        ha[0] * abs_r[0, 2] + ha[1] * abs_r[1, 2] + ha[2] * abs_r[2, 2] + hb[2]
    ):
        return False

    # 9 edge cross-product axes A_i x B_j
    if abs(t[2] * rot_ab[1, 0] - t[1] * rot_ab[2, 0]) > (
        ha[1] * abs_r[2, 0] + ha[2] * abs_r[1, 0] + hb[1] * abs_r[0, 2] + hb[2] * abs_r[0, 1]
    ):
        return False
    if abs(t[2] * rot_ab[1, 1] - t[1] * rot_ab[2, 1]) > (
        ha[1] * abs_r[2, 1] + ha[2] * abs_r[1, 1] + hb[0] * abs_r[0, 2] + hb[2] * abs_r[0, 0]
    ):
        return False
    if abs(t[2] * rot_ab[1, 2] - t[1] * rot_ab[2, 2]) > (
        ha[1] * abs_r[2, 2] + ha[2] * abs_r[1, 2] + hb[0] * abs_r[0, 1] + hb[1] * abs_r[0, 0]
    ):
        return False
    if abs(t[0] * rot_ab[2, 0] - t[2] * rot_ab[0, 0]) > (
        ha[0] * abs_r[2, 0] + ha[2] * abs_r[0, 0] + hb[1] * abs_r[1, 2] + hb[2] * abs_r[1, 1]
    ):
        return False
    if abs(t[0] * rot_ab[2, 1] - t[2] * rot_ab[0, 1]) > (
        ha[0] * abs_r[2, 1] + ha[2] * abs_r[0, 1] + hb[0] * abs_r[1, 2] + hb[2] * abs_r[1, 0]
    ):
        return False
    if abs(t[0] * rot_ab[2, 2] - t[2] * rot_ab[0, 2]) > (
        ha[0] * abs_r[2, 2] + ha[2] * abs_r[0, 2] + hb[0] * abs_r[1, 1] + hb[1] * abs_r[1, 0]
    ):
        return False
    if abs(t[1] * rot_ab[0, 0] - t[0] * rot_ab[1, 0]) > (
        ha[0] * abs_r[1, 0] + ha[1] * abs_r[0, 0] + hb[1] * abs_r[2, 2] + hb[2] * abs_r[2, 1]
    ):
        return False
    if abs(t[1] * rot_ab[0, 1] - t[0] * rot_ab[1, 1]) > (
        ha[0] * abs_r[1, 1] + ha[1] * abs_r[0, 1] + hb[0] * abs_r[2, 2] + hb[2] * abs_r[2, 0]
    ):
        return False
    if abs(t[1] * rot_ab[0, 2] - t[0] * rot_ab[1, 2]) > (
        ha[0] * abs_r[1, 2] + ha[1] * abs_r[0, 2] + hb[0] * abs_r[2, 1] + hb[1] * abs_r[2, 0]
    ):
        return False
    return True


def _orient2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _point_in_tri2d(p: np.ndarray, t: np.ndarray) -> bool:
    o0 = _orient2d(t[0], t[1], p)
    o1 = _orient2d(t[1], t[2], p)
    o2 = _orient2d(t[2], t[0], p)
    has_neg = (o0 < -_EPS) or (o1 < -_EPS) or (o2 < -_EPS)
    has_pos = (o0 > _EPS) or (o1 > _EPS) or (o2 > _EPS)
    return not (has_neg and has_pos)


def _segments_intersect_2d(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> bool:
    if (max(a0[0], a1[0]) < min(b0[0], b1[0]) - _EPS or max(b0[0], b1[0]) < min(a0[0], a1[0]) - _EPS
            or max(a0[1], a1[1]) < min(b0[1], b1[1]) - _EPS or max(b0[1], b1[1]) < min(a0[1], a1[1]) - _EPS):
        return False
    o1 = _orient2d(a0, a1, b0)
    o2 = _orient2d(a0, a1, b1)
    o3 = _orient2d(b0, b1, a0)
    o4 = _orient2d(b0, b1, a1)
    if (o1 * o2 < -_EPS) and (o3 * o4 < -_EPS):
        return True
    for o, p, q, r in ((o1, a0, a1, b0), (o2, a0, a1, b1), (o3, b0, b1, a0), (o4, b0, b1, a1)):
        if abs(o) <= _EPS and (
            min(p[0], q[0]) - _EPS <= r[0] <= max(p[0], q[0]) + _EPS
            and min(p[1], q[1]) - _EPS <= r[1] <= max(p[1], q[1]) + _EPS
        ):
            return True
    return False


def _coplanar_tris_intersect(t1: np.ndarray, t2: np.ndarray, normal: np.ndarray) -> bool:
    drop = int(np.argmax(np.abs(normal)))
    keep = [i for i in range(3) if i != drop]
    p1 = t1[:, keep]
    p2 = t2[:, keep]
    for i in range(3):
        a0, a1 = p1[i], p1[(i + 1) % 3]
        for j in range(3):
            if _segments_intersect_2d(a0, a1, p2[j], p2[(j + 1) % 3]):
                return True
    return _point_in_tri2d(p1[0], p2) or _point_in_tri2d(p2[0], p1)


def _plane_interval(coords: np.ndarray, dists: np.ndarray) -> tuple[float, float]:
    """Interval of a triangle along its intersection line with another plane."""
    pos = [i for i in range(3) if dists[i] > _EPS]
    neg = [i for i in range(3) if dists[i] < -_EPS]
    zero = [i for i in range(3) if abs(dists[i]) <= _EPS]
    points: list[float] = [float(coords[i]) for i in zero]
    for i in pos:
        for j in neg:
            denom = dists[i] - dists[j]
            points.append(float(coords[i] + (coords[j] - coords[i]) * (dists[i] / denom)))
    return min(points), max(points)


def _tri_tri_intersect(t1: np.ndarray, t2: np.ndarray) -> bool:
    """Exact Möller 3D triangle-triangle intersection test."""
    n1 = np.cross(t1[1] - t1[0], t1[2] - t1[0])
    n1_len = float(np.linalg.norm(n1))
    if n1_len <= _EPS:
        return False
    n1 = n1 / n1_len
    d2 = (t2 - t1[0]) @ n1
    if (d2[0] > _EPS and d2[1] > _EPS and d2[2] > _EPS) or (d2[0] < -_EPS and d2[1] < -_EPS and d2[2] < -_EPS):
        return False

    n2 = np.cross(t2[1] - t2[0], t2[2] - t2[0])
    n2_len = float(np.linalg.norm(n2))
    if n2_len <= _EPS:
        return False
    n2 = n2 / n2_len
    d1 = (t1 - t2[0]) @ n2
    if (d1[0] > _EPS and d1[1] > _EPS and d1[2] > _EPS) or (d1[0] < -_EPS and d1[1] < -_EPS and d1[2] < -_EPS):
        return False

    direction = np.cross(n1, n2)
    if float(direction @ direction) <= _EPS * _EPS:
        return _coplanar_tris_intersect(t1, t2, n1)

    axis = int(np.argmax(np.abs(direction)))
    lo1, hi1 = _plane_interval(t1[:, axis], d1)
    lo2, hi2 = _plane_interval(t2[:, axis], d2)
    return max(lo1, lo2) <= min(hi1, hi2) + _EPS


def _point_segment_dist_sq(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    if denom <= _EPS:
        diff = p - a
        return float(diff @ diff)
    t = min(1.0, max(0.0, float((p - a) @ ab) / denom))
    diff = a + t * ab - p
    return float(diff @ diff)


def _point_triangle_dist_sq(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Exact squared distance from point p to 3D triangle (a, b, c) (Ericson §5.1.5)."""
    ab = b - a
    ac = c - a
    cross = np.cross(ab, ac)
    if float(cross @ cross) <= _EPS * _EPS:
        return min(
            _point_segment_dist_sq(p, a, b),
            _point_segment_dist_sq(p, b, c),
            _point_segment_dist_sq(p, c, a),
        )
    ap = p - a
    d1 = float(ab @ ap)
    d2 = float(ac @ ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return float(ap @ ap)

    bp = p - b
    d3 = float(ab @ bp)
    d4 = float(ac @ bp)
    if d3 >= 0.0 and d4 <= d3:
        return float(bp @ bp)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        diff = a + v * ab - p
        return float(diff @ diff)

    cp = p - c
    d5 = float(ab @ cp)
    d6 = float(ac @ cp)
    if d6 >= 0.0 and d5 <= d6:
        return float(cp @ cp)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        diff = a + w * ac - p
        return float(diff @ diff)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        diff = b + w * (c - b) - p
        return float(diff @ diff)

    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    diff = a + v * ab + w * ac - p
    return float(diff @ diff)


def _segment_segment_dist_sq(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    """Exact squared distance between two 3D line segments (Ericson §5.1.9)."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(d1 @ d1)
    e = float(d2 @ d2)
    f = float(d2 @ r)
    if a <= _EPS and e <= _EPS:
        return float(r @ r)
    if a <= _EPS:
        s = 0.0
        t = min(1.0, max(0.0, f / e))
    else:
        c = float(d1 @ r)
        if e <= _EPS:
            t = 0.0
            s = min(1.0, max(0.0, -c / a))
        else:
            b = float(d1 @ d2)
            denom = a * e - b * b
            s = min(1.0, max(0.0, (b * f - c * e) / denom)) if denom > _EPS else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = min(1.0, max(0.0, -c / a))
            elif t > 1.0:
                t = 1.0
                s = min(1.0, max(0.0, (b - c) / a))
    diff = (p1 + s * d1) - (p2 + t * d2)
    return float(diff @ diff)


def _tri_tri_within_margin(t1: np.ndarray, t2: np.ndarray, margin_sq: float) -> bool:
    if _tri_tri_intersect(t1, t2):
        return True
    if margin_sq <= 0.0:
        return False
    for p in t1:
        if _point_triangle_dist_sq(p, t2[0], t2[1], t2[2]) <= margin_sq:
            return True
    for p in t2:
        if _point_triangle_dist_sq(p, t1[0], t1[1], t1[2]) <= margin_sq:
            return True
    for i in range(3):
        a0, a1 = t1[i], t1[(i + 1) % 3]
        for j in range(3):
            if _segment_segment_dist_sq(a0, a1, t2[j], t2[(j + 1) % 3]) <= margin_sq:
                return True
    return False


def _ray_hits_aabb(origin: np.ndarray, inv_dir: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> bool:
    t1 = (bmin - origin) * inv_dir
    t2 = (bmax - origin) * inv_dir
    tmin = max(min(t1[0], t2[0]), min(t1[1], t2[1]), min(t1[2], t2[2]))
    tmax = min(max(t1[0], t2[0]), max(t1[1], t2[1]), max(t1[2], t2[2]))
    return tmax >= max(0.0, tmin)


def _point_in_bvh(point: np.ndarray, root: _BVHNode) -> bool:
    """Ray-casting parity test for a point inside a closed triangle mesh."""
    if np.any(point < root.bmin) or np.any(point > root.bmax):
        return False
    inv_dir = 1.0 / _RAY_DIR
    hits = 0
    stack = [root]
    while stack:
        node = stack.pop()
        if not _ray_hits_aabb(point, inv_dir, node.bmin, node.bmax):
            continue
        if node.triangles is not None:
            e1 = node.triangles[:, 1] - node.triangles[:, 0]
            e2 = node.triangles[:, 2] - node.triangles[:, 0]
            h = np.cross(_RAY_DIR, e2)
            det = np.einsum("ij,ij->i", e1, h)
            valid = np.abs(det) > _EPS
            if not np.any(valid):
                continue
            inv_det = np.zeros_like(det)
            inv_det[valid] = 1.0 / det[valid]
            s = point - node.triangles[:, 0]
            u = inv_det * np.einsum("ij,ij->i", s, h)
            q = np.cross(s, e1)
            v = inv_det * np.einsum("ij,j->i", q, _RAY_DIR)
            t = inv_det * np.einsum("ij,ij->i", e2, q)
            hits += int(np.count_nonzero(valid & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > _EPS)))
        else:
            assert node.left is not None and node.right is not None
            stack.append(node.left)
            stack.append(node.right)
    return (hits % 2) == 1


def _leaves_collide(
    node_a: _BVHNode,
    node_b: _BVHNode,
    rot_ab: np.ndarray,
    pos_ab: np.ndarray,
    margin: float,
    margin_sq: float,
) -> bool:
    assert node_a.triangles is not None and node_b.triangles is not None
    assert node_a.tri_min is not None and node_a.tri_max is not None
    tris_b = node_b.triangles @ rot_ab.T + pos_ab
    b_min = tris_b.min(axis=1)
    b_max = tris_b.max(axis=1)
    overlap = (
        (node_a.tri_min[:, None, 0] <= b_max[None, :, 0] + margin)
        & (node_a.tri_max[:, None, 0] >= b_min[None, :, 0] - margin)
        & (node_a.tri_min[:, None, 1] <= b_max[None, :, 1] + margin)
        & (node_a.tri_max[:, None, 1] >= b_min[None, :, 1] - margin)
        & (node_a.tri_min[:, None, 2] <= b_max[None, :, 2] + margin)
        & (node_a.tri_max[:, None, 2] >= b_min[None, :, 2] - margin)
    )
    pair_a, pair_b = np.nonzero(overlap)
    for ia, ib in zip(pair_a.tolist(), pair_b.tolist()):
        if _tri_tri_within_margin(node_a.triangles[ia], tris_b[ib], margin_sq):
            return True
    return False


def _point_aabb_dist_sq(point: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> float:
    clamped = np.minimum(np.maximum(point, bmin), bmax)
    diff = point - clamped
    return float(diff @ diff)


def _sphere_hits_mesh(center: np.ndarray, radius: float, mesh: _LinkMesh, margin: float) -> bool:
    """Exact collision test between an analytical sphere (in mesh's local frame) and a link mesh."""
    if mesh.bvh is None:
        return False
    reach = radius + margin
    reach_sq = reach * reach
    if _point_aabb_dist_sq(center, mesh.bvh.bmin, mesh.bvh.bmax) > reach_sq:
        return False
    stack = [mesh.bvh]
    while stack:
        node = stack.pop()
        if _point_aabb_dist_sq(center, node.bmin, node.bmax) > reach_sq:
            continue
        if node.triangles is not None:
            assert node.tri_min is not None and node.tri_max is not None
            clamped = np.minimum(np.maximum(center[None, :], node.tri_min), node.tri_max)
            d2 = np.einsum("ij,ij->i", clamped - center[None, :], clamped - center[None, :])
            for idx in np.flatnonzero(d2 <= reach_sq).tolist():
                tri = node.triangles[idx]
                if _point_triangle_dist_sq(center, tri[0], tri[1], tri[2]) <= reach_sq:
                    return True
        else:
            assert node.left is not None and node.right is not None
            stack.append(node.left)
            stack.append(node.right)
    # Catch sphere center completely inside one of the link's closed solids, or mesh solid inside sphere.
    if any(_point_in_bvh(center, solid) for solid in mesh.solids):
        return True
    for pt in mesh.sample_points:
        diff = pt - center
        if float(diff @ diff) <= reach_sq:
            return True
    return False


def _meshes_collide(
    mesh_a: _LinkMesh,
    mesh_b: _LinkMesh,
    rot_ab: np.ndarray,
    pos_ab: np.ndarray,
    margin: float,
) -> bool:
    rot_ba = rot_ab.T
    pos_ba = -(rot_ba @ pos_ab)

    # 1. Exact analytical sphere-vs-sphere checks.
    for sa in mesh_a.spheres:
        for sb in mesh_b.spheres:
            cb_in_a = rot_ab @ sb.center + pos_ab
            diff = sa.center - cb_in_a
            reach = sa.radius + sb.radius + margin
            if float(diff @ diff) <= reach * reach:
                return True

    # 2. Exact analytical sphere-vs-triangle-mesh checks.
    if mesh_a.bvh is not None:
        for sb in mesh_b.spheres:
            if _sphere_hits_mesh(rot_ab @ sb.center + pos_ab, sb.radius, mesh_a, margin):
                return True
    if mesh_b.bvh is not None:
        for sa in mesh_a.spheres:
            if _sphere_hits_mesh(rot_ba @ sa.center + pos_ba, sa.radius, mesh_b, margin):
                return True

    # 3. Triangle-mesh vs triangle-mesh checks (merged BVH for surface crossings, per-solid union for containment).
    if mesh_a.bvh is None or mesh_b.bvh is None:
        return False
    if not _obb_aabb_overlap(
        mesh_a.bvh.center, mesh_a.bvh.half, mesh_b.bvh.center, mesh_b.bvh.half, rot_ab, pos_ab, margin,
    ):
        return False
    margin_sq = margin * margin
    stack = [(mesh_a.bvh, mesh_b.bvh)]
    while stack:
        na, nb = stack.pop()
        if not _obb_aabb_overlap(na.center, na.half, nb.center, nb.half, rot_ab, pos_ab, margin):
            continue
        a_leaf = na.triangles is not None
        b_leaf = nb.triangles is not None
        if a_leaf and b_leaf:
            if _leaves_collide(na, nb, rot_ab, pos_ab, margin, margin_sq):
                return True
        elif a_leaf or (not b_leaf and float(nb.half.max()) > float(na.half.max())):
            assert nb.left is not None and nb.right is not None
            stack.append((na, nb.left))
            stack.append((na, nb.right))
        else:
            assert na.left is not None and na.right is not None
            stack.append((na.left, nb))
            stack.append((na.right, nb))

    # Catch complete containment of any <collision> solid inside another when no surface triangles cross.
    for pt_b in mesh_b.sample_points:
        pt_b_in_a = rot_ab @ pt_b + pos_ab
        if any(_point_in_bvh(pt_b_in_a, solid) for solid in mesh_a.solids):
            return True
    for pt_a in mesh_a.sample_points:
        pt_a_in_b = rot_ba @ pt_a + pos_ba
        if any(_point_in_bvh(pt_a_in_b, solid) for solid in mesh_b.solids):
            return True
    return False


@dataclass(frozen=True)
class _TreeJoint:
    parent_idx: int
    child_idx: int
    origin_rot: np.ndarray
    origin_pos: np.ndarray
    joint_type: Literal["fixed", "revolute", "prismatic"]
    axis: np.ndarray | None
    qpos_idx: int | None


@dataclass(frozen=True)
class _CandidatePair:
    idx_a: int
    idx_b: int
    name_a: str
    name_b: str
    arms: frozenset[str]
    primary_arm: str


class SelfCollisionModel:
    """Evaluates URDF self-collisions across both arms (including held arms) and the torso."""

    def __init__(
        self,
        num_links: int,
        joints: tuple[_TreeJoint, ...],
        meshes: dict[int, _LinkMesh],
        pairs: tuple[_CandidatePair, ...],
        arm_qpos: dict[str, np.ndarray],
        prismatic_qpos: np.ndarray,
    ) -> None:
        self._num_links = num_links
        self._joints = joints
        self._meshes = meshes
        self._pairs = pairs
        self._arm_qpos = {side: np.asarray(indices, dtype=int) for side, indices in arm_qpos.items()}
        self._all_arm_qpos = np.concatenate(list(self._arm_qpos.values()))
        self._prismatic_qpos = np.asarray(prismatic_qpos, dtype=int)

    @property
    def pair_names(self) -> set[tuple[str, str]]:
        return {(pair.name_a, pair.name_b) for pair in self._pairs}

    def _link_transforms(self, seed: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        rots = [np.eye(3, dtype=np.float64)] * self._num_links
        poss = [np.zeros(3, dtype=np.float64)] * self._num_links
        for joint in self._joints:
            parent_r = rots[joint.parent_idx]
            parent_p = poss[joint.parent_idx]
            child_p = parent_p + parent_r @ joint.origin_pos
            child_r = parent_r @ joint.origin_rot
            if joint.qpos_idx is not None and joint.axis is not None:
                val = float(seed[joint.qpos_idx])
                if joint.joint_type == "revolute":
                    child_r = child_r @ _axis_angle_matrix(joint.axis, val)
                elif joint.joint_type == "prismatic":
                    child_p = child_p + child_r @ (joint.axis * val)
            rots[joint.child_idx] = child_r
            poss[joint.child_idx] = child_p
        return rots, poss

    def first_collision(
        self,
        start_seed: np.ndarray,
        end_seed: np.ndarray,
        *,
        moving_arms: Collection[str],
        step_rad: float,
        margin_m: float = 0.0,
    ) -> tuple[float, tuple[str, str], str] | None:
        moving = frozenset(moving_arms)
        if not moving:
            return None
        active_pairs = [pair for pair in self._pairs if pair.arms & moving]
        if not active_pairs:
            return None
        max_arm_delta = float(np.max(np.abs(end_seed[self._all_arm_qpos] - start_seed[self._all_arm_qpos])))
        max_prism_delta = (
            float(np.max(np.abs(end_seed[self._prismatic_qpos] - start_seed[self._prismatic_qpos])))
            if self._prismatic_qpos.size
            else 0.0
        )
        if max_arm_delta > 0.0 or max_prism_delta > 0.0:
            arm_steps = math.ceil(max_arm_delta / step_rad) if max_arm_delta > 0.0 else 0
            prism_steps = math.ceil(max_prism_delta / _PRISMATIC_STEP_M) if max_prism_delta > 0.0 else 0
            # Always sample at least the midpoint on any non-zero segment so contacts strictly between
            # endpoints are not skipped when max_delta <= step_rad.
            steps = max(2, arm_steps, prism_steps)
        else:
            steps = 1
        if steps > _MAX_SEGMENT_SAMPLES:
            raise RequestRejected(
                f"Self-collision segment check requires {steps} samples, exceeding budget {_MAX_SEGMENT_SAMPLES}"
            )
        blamed_default = next(iter(moving)) if len(moving) == 1 else None
        for step_index in range(steps + 1):
            fraction = step_index / steps
            seed = start_seed if step_index == 0 else (
                end_seed if step_index == steps else start_seed + fraction * (end_seed - start_seed)
            )
            rots, poss = self._link_transforms(seed)
            for pair in active_pairs:
                ra, pa = rots[pair.idx_a], poss[pair.idx_a]
                rb, pb = rots[pair.idx_b], poss[pair.idx_b]
                rot_ab = ra.T @ rb
                pos_ab = ra.T @ (pb - pa)
                if _meshes_collide(self._meshes[pair.idx_a], self._meshes[pair.idx_b], rot_ab, pos_ab, margin_m):
                    arm = blamed_default or pair.primary_arm
                    return fraction, (pair.name_a, pair.name_b), arm
        return None


def _parse_srdf_exclusions(srdf: Path) -> set[frozenset[str]]:
    if not srdf.is_file():
        raise ValueError(f"Missing SRDF self-collision exclusion file: {srdf}")
    try:
        root = ET.parse(srdf).getroot()
    except (ET.ParseError, OSError) as error:
        raise ValueError(f"Cannot parse SRDF file {srdf}: {error}") from error
    if root.tag != "robot":
        raise ValueError(f"Expected <robot> root element in SRDF {srdf}, got <{root.tag}>")
    excluded: set[frozenset[str]] = set()
    for elem in root.findall("disable_collisions"):
        link1, link2 = elem.get("link1"), elem.get("link2")
        if not link1 or not link2:
            raise ValueError(f"Malformed <disable_collisions> entry in SRDF {srdf}")
        excluded.add(frozenset((link1, link2)))
    return excluded


def _lowest_common_ancestor(parent_of: Mapping[str, str], links: Collection[str]) -> str | None:
    chains: list[list[str]] = []
    for link in links:
        chain = [link]
        cur = link
        while cur in parent_of:
            cur = parent_of[cur]
            chain.append(cur)
        chains.append(list(reversed(chain)))
    if not chains:
        return None
    lca = None
    for level in zip(*chains):
        if len(set(level)) == 1:
            lca = level[0]
        else:
            break
    return lca


def load_self_collision_model(
    urdf: Path,
    arm_qpos: Mapping[str, ArrayLike],
    joint_names: Mapping[str, list[str]],
    *,
    srdf: Path | None = None,
    extra_joint_qpos: Mapping[str, int] | None = None,
    required_links: Collection[str] = (),
) -> SelfCollisionModel:
    """Build a self-collision model from a URDF's <collision> elements and optional SRDF."""
    if not urdf.is_file():
        raise ValueError(f"Missing URDF file for self-collision checking: {urdf}")
    try:
        robot = ET.parse(urdf).getroot()
    except (ET.ParseError, OSError) as error:
        raise ValueError(f"Cannot parse URDF for self-collision checking ({urdf}): {error}") from error

    srdf_excluded = _parse_srdf_exclusions(srdf) if srdf is not None else set()

    link_elements = {link.attrib["name"]: link for link in robot.findall("link") if "name" in link.attrib}
    if not link_elements:
        raise ValueError(f"URDF {urdf} defines no links for self-collision checking")

    arm_joint_to_qpos: dict[str, tuple[str, int]] = {}
    first_arm_joints: dict[str, str] = {}
    for side, names in joint_names.items():
        qpos = np.asarray(arm_qpos[side], dtype=int)
        if len(qpos) != len(names):
            raise ValueError(f"Arm {side!r} qpos length does not match configured joint names")
        if names:
            first_arm_joints[side] = names[0]
        for name, q_idx in zip(names, qpos.tolist(), strict=True):
            arm_joint_to_qpos[name] = (side, q_idx)

    extra_qpos = dict(extra_joint_qpos or {})
    children_by_parent: dict[str, list[ET.Element]] = {}
    parent_of: dict[str, str] = {}
    child_links: set[str] = set()
    active_child_links: dict[str, str] = {}
    arm_mount_parents: list[str] = []
    for joint in robot.findall("joint"):
        parent_el, child_el = joint.find("parent"), joint.find("child")
        if parent_el is None or child_el is None:
            continue
        parent = parent_el.attrib["link"]
        child = child_el.attrib["link"]
        children_by_parent.setdefault(parent, []).append(joint)
        parent_of[child] = parent
        child_links.add(child)
        jname = joint.attrib.get("name", "")
        if jname in arm_joint_to_qpos:
            active_child_links[child] = arm_joint_to_qpos[jname][0]
        if jname in first_arm_joints.values():
            arm_mount_parents.append(parent)

    all_urdf_joints = {j.attrib.get("name", "") for j in robot.findall("joint")}
    missing_joints = (set(arm_joint_to_qpos) | set(extra_qpos)) - all_urdf_joints
    if missing_joints:
        raise ValueError(f"URDF {urdf} is missing joints for self-collision checking: {sorted(missing_joints)}")

    roots = sorted(link_elements.keys() - child_links)
    if len(roots) != 1:
        raise ValueError(f"Expected a single URDF root link for self-collision checking, found {roots}")

    # Topological BFS order from the root link.
    link_index: dict[str, int] = {roots[0]: 0}
    link_names: list[str] = [roots[0]]
    arm_chain: dict[str, tuple[str, ...]] = {roots[0]: ()}
    arm_side: dict[str, str | None] = {roots[0]: None}
    tree_joints: list[_TreeJoint] = []
    prismatic_qpos: list[int] = []
    queue = [roots[0]]
    while queue:
        parent = queue.pop(0)
        for joint in children_by_parent.get(parent, ()):
            child = joint.find("child").attrib["link"]
            if child not in link_elements or child in link_index:
                continue
            link_index[child] = len(link_names)
            link_names.append(child)
            jname = joint.attrib["name"]
            urdf_type = joint.attrib.get("type", "fixed")
            origin_rot, origin_pos = _origin_rt(joint.find("origin"))
            joint_type: Literal["fixed", "revolute", "prismatic"] = "fixed"
            axis = None
            qpos_idx = None
            side = arm_side[parent]
            chain = arm_chain[parent]
            if jname in arm_joint_to_qpos:
                side, qpos_idx = arm_joint_to_qpos[jname]
                joint_type = "revolute"
                raw_axis = _parse_vector(joint.find("axis"), "xyz", "1 0 0")
                norm = float(np.linalg.norm(raw_axis))
                if norm == 0.0:
                    raise ValueError(f"Joint {jname!r} has a zero axis in {urdf}")
                axis = raw_axis / norm
                chain = (*chain, jname)
            elif jname in extra_qpos:
                qpos_idx = int(extra_qpos[jname])
                if urdf_type not in ("prismatic", "revolute"):
                    raise ValueError(f"Extra collision joint {jname!r} must be prismatic or revolute, got {urdf_type!r}")
                joint_type = urdf_type
                raw_axis = _parse_vector(joint.find("axis"), "xyz", "1 0 0")
                norm = float(np.linalg.norm(raw_axis))
                if norm == 0.0:
                    raise ValueError(f"Joint {jname!r} has a zero axis in {urdf}")
                axis = raw_axis / norm
                if joint_type == "prismatic":
                    prismatic_qpos.append(qpos_idx)
            arm_chain[child] = chain
            arm_side[child] = side
            tree_joints.append(_TreeJoint(
                parent_idx=link_index[parent],
                child_idx=link_index[child],
                origin_rot=origin_rot,
                origin_pos=origin_pos,
                joint_type=joint_type,
                axis=axis,
                qpos_idx=qpos_idx,
            ))
            queue.append(child)

    meshes: dict[int, _LinkMesh] = {}
    for name, idx in link_index.items():
        collisions = link_elements[name].findall("collision")
        if not collisions:
            continue
        tri_blocks: list[np.ndarray] = []
        spheres: list[_SphereSolid] = []
        for el in collisions:
            tris, sphere = _collision_element_shape(el, urdf, name)
            if tris is not None:
                tri_blocks.append(tris)
            if sphere is not None:
                spheres.append(sphere)
        solids = tuple(_build_bvh(block) for block in tri_blocks)
        merged_bvh = _build_bvh(np.concatenate(tri_blocks, axis=0)) if tri_blocks else None
        samples = (
            np.asarray([block[0, 0] for block in tri_blocks], dtype=np.float64)
            if tri_blocks
            else np.empty((0, 3), dtype=np.float64)
        )
        meshes[idx] = _LinkMesh(
            name=name, bvh=merged_bvh, solids=solids, spheres=tuple(spheres), sample_points=samples,
        )

    torso_lca = _lowest_common_ancestor(parent_of, arm_mount_parents)
    required: set[str] = set(active_child_links) | set(required_links)
    if torso_lca is not None:
        required.add(torso_lca)
    missing_collision = sorted(
        link for link in required if link not in link_index or link_index[link] not in meshes
    )
    if missing_collision:
        raise ValueError(
            "URDF is missing <collision> geometry required for self-collision checking on links: "
            + ", ".join(missing_collision)
        )
    has_torso_collision = any(arm_side[name] is None and link_index[name] in meshes for name in link_index)
    if not has_torso_collision:
        raise ValueError(
            f"URDF {urdf} is missing <collision> geometry on base/torso links required for self-collision checking"
        )

    collidable = sorted(meshes.keys(), key=lambda i: link_names[i])
    pairs: list[_CandidatePair] = []
    for pos_a, idx_a in enumerate(collidable):
        name_a = link_names[idx_a]
        chain_a = set(arm_chain[name_a])
        side_a = arm_side[name_a]
        for idx_b in collidable[pos_a + 1:]:
            name_b = link_names[idx_b]
            if frozenset((name_a, name_b)) in srdf_excluded:
                continue
            # Exclude static pairs, rigidly coupled links (0 arm joints), and 1-joint hinged neighbors.
            if len(chain_a ^ set(arm_chain[name_b])) <= 1:
                continue
            sides = frozenset(side for side in (side_a, arm_side[name_b]) if side is not None)
            if not sides:
                continue
            primary = "left" if "left" in sides else sorted(sides)[0]
            pairs.append(_CandidatePair(
                idx_a=idx_a, idx_b=idx_b, name_a=name_a, name_b=name_b, arms=sides, primary_arm=primary,
            ))

    if not pairs:
        raise ValueError(f"URDF {urdf} produced no non-adjacent self-collision link pairs to check")

    return SelfCollisionModel(
        num_links=len(link_names),
        joints=tuple(tree_joints),
        meshes=meshes,
        pairs=tuple(pairs),
        arm_qpos=arm_qpos,
        prismatic_qpos=np.asarray(prismatic_qpos, dtype=int),
    )
