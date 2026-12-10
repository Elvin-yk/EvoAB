"""Offline-precomputed 3D convex-hull self-collision checking for robot embodiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import heapq
from importlib.resources import as_file, files
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

BUNDLE_FORMAT_VERSION = 1
SUPPORTED_EMBODIMENTS: tuple[str, ...] = ("openarm", "r1_lite")
MAX_SAMPLE_DELTA_RAD = 0.05
MAX_PRISMATIC_DELTA_M = 0.01

_JOINT_FIXED = 0
_JOINT_REVOLUTE = 1
_JOINT_PRISMATIC = 2

_EPS = 1e-12
_GJK_TOL = 1e-8
_GJK_MAX_ITER = 64
_EPA_TOL = 1e-6
_EPA_MAX_ITER = 64
_HILL_CLIMB_THRESHOLD = 16

_REQUIRED_BUNDLE_KEYS = frozenset({
    "format_version",
    "embodiment",
    "source_name",
    "source_revision",
    "root_link",
    "link_names",
    "joint_names",
    "joint_types",
    "joint_parent_link",
    "joint_child_link",
    "joint_origin_xyz",
    "joint_origin_rot",
    "joint_axis",
    "joint_limits",
    "joint_defaults",
    "joint_mimic_index",
    "joint_mimic_multiplier",
    "joint_mimic_offset",
    "hull_link_index",
    "hull_vertices",
    "hull_vertex_offsets",
    "hull_adj_indptr",
    "hull_adj_indices",
    "hull_sphere_center",
    "hull_sphere_radius",
    "hull_aabb_center",
    "hull_aabb_half",
    "check_pairs",
})

_CARDINAL_DIRS: tuple[tuple[float, float, float], ...] = (
    (1.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, -1.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.0, 0.0, -1.0),
)


@dataclass(frozen=True)
class ConvexHullCollision:
    """First detected self-collision or margin violation between two robot links."""

    links: tuple[str, str]
    clearance_m: float
    segment_fraction: float


class ConvexHullShape:
    """Link-local convex polyhedron storing extreme vertices and adjacency."""

    __slots__ = (
        "link_name",
        "link_index",
        "vertices",
        "verts_py",
        "neighbors",
        "use_hill_climb",
        "sphere_center",
        "sphere_radius",
        "aabb_center",
        "aabb_half",
    )

    def __init__(
        self,
        link_name: str,
        link_index: int,
        vertices: np.ndarray,
        neighbors: tuple[tuple[int, ...], ...],
        sphere_center: np.ndarray,
        sphere_radius: float,
        aabb_center: np.ndarray,
        aabb_half: np.ndarray,
    ) -> None:
        self.link_name = link_name
        self.link_index = link_index
        self.vertices = vertices
        self.verts_py: tuple[tuple[float, float, float], ...] = tuple(
            (float(v[0]), float(v[1]), float(v[2])) for v in vertices
        )
        self.neighbors = neighbors
        self.use_hill_climb = len(self.verts_py) >= _HILL_CLIMB_THRESHOLD and all(neighbors)
        self.sphere_center = sphere_center
        self.sphere_radius = float(sphere_radius)
        self.aabb_center = aabb_center
        self.aabb_half = aabb_half

    def support_local(self, dx: float, dy: float, dz: float, hint: int = 0) -> tuple[tuple[float, float, float], int]:
        """Return the extreme local vertex maximizing dot(v, d) and its index."""
        verts = self.verts_py
        if self.use_hill_climb:
            neighbors = self.neighbors
            best_i = hint
            vx, vy, vz = verts[best_i]
            best_d = vx * dx + vy * dy + vz * dz
            while True:
                moved = False
                for ni in neighbors[best_i]:
                    nx, ny, nz = verts[ni]
                    nd = nx * dx + ny * dy + nz * dz
                    if nd > best_d + 1e-15:
                        best_d = nd
                        best_i = ni
                        moved = True
                if not moved:
                    return verts[best_i], best_i
        best_i = 0
        vx, vy, vz = verts[0]
        best_d = vx * dx + vy * dy + vz * dz
        for i in range(1, len(verts)):
            vx, vy, vz = verts[i]
            d = vx * dx + vy * dy + vz * dz
            if d > best_d:
                best_d = d
                best_i = i
        return verts[best_i], best_i


def _support_diff(
    sa: ConvexHullShape,
    ra: tuple[tuple[float, float, float], ...],
    ta: tuple[float, float, float],
    sb: ConvexHullShape,
    rb: tuple[tuple[float, float, float], ...],
    tb: tuple[float, float, float],
    dx: float,
    dy: float,
    dz: float,
    ha: int,
    hb: int,
) -> tuple[tuple[float, float, float], int, int]:
    """Support point of Minkowski difference A - B in world direction d."""
    r0a, r1a, r2a = ra
    lax = r0a[0] * dx + r1a[0] * dy + r2a[0] * dz
    lay = r0a[1] * dx + r1a[1] * dy + r2a[1] * dz
    laz = r0a[2] * dx + r1a[2] * dy + r2a[2] * dz
    pa, ha = sa.support_local(lax, lay, laz, ha)
    wax = r0a[0] * pa[0] + r0a[1] * pa[1] + r0a[2] * pa[2] + ta[0]
    way = r1a[0] * pa[0] + r1a[1] * pa[1] + r1a[2] * pa[2] + ta[1]
    waz = r2a[0] * pa[0] + r2a[1] * pa[1] + r2a[2] * pa[2] + ta[2]

    r0b, r1b, r2b = rb
    lbx = -(r0b[0] * dx + r1b[0] * dy + r2b[0] * dz)
    lby = -(r0b[1] * dx + r1b[1] * dy + r2b[1] * dz)
    lbz = -(r0b[2] * dx + r1b[2] * dy + r2b[2] * dz)
    pb, hb = sb.support_local(lbx, lby, lbz, hb)
    wbx = r0b[0] * pb[0] + r0b[1] * pb[1] + r0b[2] * pb[2] + tb[0]
    wby = r1b[0] * pb[0] + r1b[1] * pb[1] + r1b[2] * pb[2] + tb[1]
    wbz = r2b[0] * pb[0] + r2b[1] * pb[1] + r2b[2] * pb[2] + tb[2]

    return (wax - wbx, way - wby, waz - wbz), ha, hb


def _sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _closest_on_segment(
    a: tuple[float, float, float], b: tuple[float, float, float],
) -> tuple[list[tuple[float, float, float]], tuple[float, float, float]]:
    ab = _sub(b, a)
    denom = _dot(ab, ab)
    if denom <= _EPS * _EPS:
        return [a], a
    t = -_dot(a, ab) / denom
    if t <= 0.0:
        return [a], a
    if t >= 1.0:
        return [b], b
    return [a, b], (a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2])


def _closest_on_triangle(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
) -> tuple[list[tuple[float, float, float]], tuple[float, float, float]]:
    """Closest point to the origin on triangle (a, b, c) via Ericson Voronoi regions."""
    ab = _sub(b, a)
    ac = _sub(c, a)
    ao = (-a[0], -a[1], -a[2])
    d1 = _dot(ab, ao)
    d2 = _dot(ac, ao)
    if d1 <= 0.0 and d2 <= 0.0:
        return [a], a

    bo = (-b[0], -b[1], -b[2])
    d3 = _dot(ab, bo)
    d4 = _dot(ac, bo)
    if d3 >= 0.0 and d4 <= d3:
        return [b], b

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        denom = d1 - d3
        v = d1 / denom if denom > 0.0 else 0.0
        return [a, b], (a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2])

    co = (-c[0], -c[1], -c[2])
    d5 = _dot(ab, co)
    d6 = _dot(ac, co)
    if d6 >= 0.0 and d5 <= d6:
        return [c], c

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        denom = d2 - d6
        w = d2 / denom if denom > 0.0 else 0.0
        return [a, c], (a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2])

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        denom = (d4 - d3) + (d5 - d6)
        w = (d4 - d3) / denom if denom > 0.0 else 0.0
        return [b, c], (b[0] + w * (c[0] - b[0]), b[1] + w * (c[1] - b[1]), b[2] + w * (c[2] - b[2]))

    denom = va + vb + vc
    if denom <= _EPS * _EPS:
        candidates = (
            _closest_on_segment(a, b),
            _closest_on_segment(a, c),
            _closest_on_segment(b, c),
        )
        return min(candidates, key=lambda item: _dot(item[1], item[1]))
    inv = 1.0 / denom
    v = vb * inv
    w = vc * inv
    return [a, b, c], (
        a[0] + v * ab[0] + w * ac[0],
        a[1] + v * ab[1] + w * ac[1],
        a[2] + v * ab[2] + w * ac[2],
    )


def _closest_on_tetrahedron(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
    d: tuple[float, float, float],
) -> tuple[list[tuple[float, float, float]], tuple[float, float, float]]:
    """Closest point to the origin on tetrahedron (a, b, c, d)."""
    faces = ((a, b, c, d), (a, c, d, b), (a, d, b, c), (b, d, c, a))
    vol = _dot(_cross(_sub(b, a), _sub(c, a)), _sub(d, a))
    degenerate = abs(vol) <= 1e-18
    best_simplex: list[tuple[float, float, float]] | None = None
    best_point = (0.0, 0.0, 0.0)
    best_sq = math.inf
    for p0, p1, p2, opp in faces:
        n = _cross(_sub(p1, p0), _sub(p2, p0))
        if _dot(n, _sub(opp, p0)) > 0.0:
            n = (-n[0], -n[1], -n[2])
        if degenerate or _dot(n, (-p0[0], -p0[1], -p0[2])) > 0.0:
            simp, pt = _closest_on_triangle(p0, p1, p2)
            sq = _dot(pt, pt)
            if sq < best_sq:
                best_sq = sq
                best_simplex = simp
                best_point = pt
    if best_simplex is None:
        return [a, b, c, d], (0.0, 0.0, 0.0)
    return best_simplex, best_point


def _reduce_simplex(
    simplex: list[tuple[float, float, float]],
) -> tuple[list[tuple[float, float, float]], tuple[float, float, float]]:
    n = len(simplex)
    if n == 1:
        return simplex, simplex[0]
    if n == 2:
        return _closest_on_segment(simplex[0], simplex[1])
    if n == 3:
        return _closest_on_triangle(simplex[0], simplex[1], simplex[2])
    return _closest_on_tetrahedron(simplex[0], simplex[1], simplex[2], simplex[3])


def _make_epa_face_oriented(
    verts: list[tuple[float, float, float]],
    i0: int,
    i1: int,
    i2: int,
) -> tuple[float, tuple[float, float, float], tuple[int, int, int]] | None:
    """Build an outward EPA face assuming (i0, i1, i2) is CCW viewed from outside."""
    v0, v1, v2 = verts[i0], verts[i1], verts[i2]
    n = _cross(_sub(v1, v0), _sub(v2, v0))
    norm = math.sqrt(_dot(n, n))
    if norm <= 1e-15:
        return None
    inv = 1.0 / norm
    normal = (n[0] * inv, n[1] * inv, n[2] * inv)
    dist = _dot(normal, v0)
    if dist < -1e-9:
        return None
    return (max(0.0, dist), normal, (i0, i1, i2))


def _perp_direction(v: tuple[float, float, float]) -> tuple[float, float, float]:
    ax, ay, az = abs(v[0]), abs(v[1]), abs(v[2])
    ref = (1.0, 0.0, 0.0) if ax <= ay and ax <= az else ((0.0, 1.0, 0.0) if ay <= az else (0.0, 0.0, 1.0))
    return _cross(v, ref)


def _epa_penetration(
    simplex: list[tuple[float, float, float]],
    sa: ConvexHullShape,
    ra: tuple[tuple[float, float, float], ...],
    ta: tuple[float, float, float],
    sb: ConvexHullShape,
    rb: tuple[tuple[float, float, float], ...],
    tb: tuple[float, float, float],
    ha: int,
    hb: int,
) -> float:
    """Compute exact penetration depth (>= 0) when origin lies in A - B."""
    verts = list(simplex)

    if len(verts) == 1:
        for d in _CARDINAL_DIRS:
            w, ha, hb = _support_diff(sa, ra, ta, sb, rb, tb, d[0], d[1], d[2], ha, hb)
            if _dot(_sub(w, verts[0]), _sub(w, verts[0])) > 1e-18:
                verts.append(w)
                break
        if len(verts) < 2:
            return 0.0

    if len(verts) == 2:
        ab = _sub(verts[1], verts[0])
        u = _perp_direction(ab)
        v = _cross(ab, u)
        for d in (u, (-u[0], -u[1], -u[2]), v, (-v[0], -v[1], -v[2])):
            if _dot(d, d) <= 1e-24:
                continue
            w, ha, hb = _support_diff(sa, ra, ta, sb, rb, tb, d[0], d[1], d[2], ha, hb)
            cr = _cross(ab, _sub(w, verts[0]))
            if _dot(cr, cr) > 1e-20:
                verts.append(w)
                break
        if len(verts) < 3:
            return 0.0

    faces: list[tuple[float, tuple[float, float, float], tuple[int, int, int]]] = []
    if len(verts) == 3:
        n = _cross(_sub(verts[1], verts[0]), _sub(verts[2], verts[0]))
        norm = math.sqrt(_dot(n, n))
        if norm <= 1e-15:
            return 0.0
        n_unit = (n[0] / norm, n[1] / norm, n[2] / norm)
        wp, ha, hb = _support_diff(sa, ra, ta, sb, rb, tb, n_unit[0], n_unit[1], n_unit[2], ha, hb)
        if _dot(wp, n_unit) <= _EPA_TOL:
            return 0.0
        wm, ha, hb = _support_diff(sa, ra, ta, sb, rb, tb, -n_unit[0], -n_unit[1], -n_unit[2], ha, hb)
        if _dot(wm, n_unit) >= -_EPA_TOL:
            return 0.0
        verts.extend((wp, wm))
        # Six-face bipyramid around triangle (0, 1, 2) strictly brackets origin along ±n.
        raw_tris = ((0, 1, 3), (1, 2, 3), (2, 0, 3), (1, 0, 4), (2, 1, 4), (0, 2, 4))
    else:
        a, b, c, d = verts
        vol = _dot(_cross(_sub(b, a), _sub(c, a)), _sub(d, a))
        if abs(vol) <= 1e-18:
            return 0.0
        if vol > 0.0:
            verts[1], verts[2] = verts[2], verts[1]
        raw_tris = ((0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2))

    # All initial triangles now have consistent outward CCW winding around the origin.
    heap: list[tuple[float, int]] = []
    alive: list[bool] = []
    for i0, i1, i2 in raw_tris:
        face = _make_epa_face_oriented(verts, i0, i1, i2)
        if face is None:
            return 0.0
        idx = len(faces)
        faces.append(face)
        alive.append(True)
        heapq.heappush(heap, (face[0], idx))

    best_dist = 0.0
    for _ in range(_EPA_MAX_ITER):
        while heap and not alive[heap[0][1]]:
            heapq.heappop(heap)
        if not heap:
            break
        dist, fidx = heapq.heappop(heap)
        best_dist = dist
        _, normal, _ = faces[fidx]
        w, ha, hb = _support_diff(sa, ra, ta, sb, rb, tb, normal[0], normal[1], normal[2], ha, hb)
        support_dist = _dot(w, normal)
        if support_dist - dist <= _EPA_TOL:
            return max(0.0, dist)
        if any(_dot(_sub(w, prev), _sub(w, prev)) <= 1e-22 for prev in verts):
            return max(0.0, dist)

        visible: list[int] = [fidx]
        for idx, is_alive in enumerate(alive):
            if not is_alive or idx == fidx:
                continue
            fdist, fnorm, _ = faces[idx]
            if _dot(fnorm, w) - fdist > 1e-11:
                visible.append(idx)

        edge_counts: dict[tuple[int, int], int] = {}
        for idx in visible:
            i0, i1, i2 = faces[idx][2]
            for e0, e1 in ((i0, i1), (i1, i2), (i2, i0)):
                rev = (e1, e0)
                if rev in edge_counts:
                    edge_counts[rev] -= 1
                    if edge_counts[rev] == 0:
                        del edge_counts[rev]
                else:
                    edge_counts[(e0, e1)] = edge_counts.get((e0, e1), 0) + 1

        if not edge_counts or any(count != 1 for count in edge_counts.values()):
            return max(0.0, best_dist)

        w_idx = len(verts)
        verts.append(w)
        new_faces: list[tuple[float, tuple[float, float, float], tuple[int, int, int]]] = []
        valid = True
        for e0, e1 in edge_counts:
            nf = _make_epa_face_oriented(verts, e0, e1, w_idx)
            if nf is None:
                valid = False
                break
            new_faces.append(nf)
        if not valid:
            return max(0.0, best_dist)

        for idx in visible:
            alive[idx] = False
        for nf in new_faces:
            idx = len(faces)
            faces.append(nf)
            alive.append(True)
            heapq.heappush(heap, (nf[0], idx))

    return max(0.0, best_dist)


def convex_hull_clearance(
    sa: ConvexHullShape,
    ra: tuple[tuple[float, float, float], ...],
    ta: tuple[float, float, float],
    sb: ConvexHullShape,
    rb: tuple[tuple[float, float, float], ...],
    tb: tuple[float, float, float],
    *,
    margin_m: float = 0.0,
    exact_distance: bool = False,
) -> tuple[bool, float]:
    """Evaluate exact 3D GJK/EPA signed clearance between two placed convex hulls.

    When ``exact_distance`` is False, returns ``(False, lower_bound)`` immediately
    once a separating plane certifies ``distance > margin_m``. When colliding or
    within ``margin_m`` (or ``exact_distance`` is True), returns
    ``(clearance <= margin_m, signed_clearance_m)``.
    """
    sca, scb = sa.sphere_center, sb.sphere_center
    r0a, r1a, r2a = ra
    r0b, r1b, r2b = rb
    dx = (ta[0] + r0a[0] * sca[0] + r0a[1] * sca[1] + r0a[2] * sca[2]) - (
        tb[0] + r0b[0] * scb[0] + r0b[1] * scb[1] + r0b[2] * scb[2]
    )
    dy = (ta[1] + r1a[0] * sca[0] + r1a[1] * sca[1] + r1a[2] * sca[2]) - (
        tb[1] + r1b[0] * scb[0] + r1b[1] * scb[1] + r1b[2] * scb[2]
    )
    dz = (ta[2] + r2a[0] * sca[0] + r2a[1] * sca[1] + r2a[2] * sca[2]) - (
        tb[2] + r2b[0] * scb[0] + r2b[1] * scb[1] + r2b[2] * scb[2]
    )
    if dx * dx + dy * dy + dz * dz <= _EPS:
        dx, dy, dz = 1.0, 0.0, 0.0

    w, ha, hb = _support_diff(sa, ra, ta, sb, rb, tb, dx, dy, dz, 0, 0)
    simplex: list[tuple[float, float, float]] = [w]
    v = w

    for _ in range(_GJK_MAX_ITER):
        v_sq = _dot(v, v)
        if v_sq <= _EPS * _EPS:
            depth = _epa_penetration(simplex, sa, ra, ta, sb, rb, tb, ha, hb)
            return True, -depth

        v_norm = math.sqrt(v_sq)
        w, ha, hb = _support_diff(sa, ra, ta, sb, rb, tb, -v[0], -v[1], -v[2], ha, hb)
        wv = _dot(w, v)
        if not exact_distance and wv > margin_m * v_norm + 1e-12:
            return False, wv / v_norm

        if v_norm - (wv / v_norm) <= _GJK_TOL * max(1.0, v_norm):
            if v_norm <= _GJK_TOL:
                depth = _epa_penetration(simplex, sa, ra, ta, sb, rb, tb, ha, hb)
                return True, -depth
            return v_norm <= margin_m, v_norm

        if any(_dot(_sub(w, prev), _sub(w, prev)) <= 1e-22 for prev in simplex):
            if v_norm <= _GJK_TOL:
                depth = _epa_penetration(simplex, sa, ra, ta, sb, rb, tb, ha, hb)
                return True, -depth
            return v_norm <= margin_m, v_norm

        simplex.append(w)
        simplex, v = _reduce_simplex(simplex)
        if len(simplex) == 4 and _dot(v, v) <= _EPS * _EPS:
            depth = _epa_penetration(simplex, sa, ra, ta, sb, rb, tb, ha, hb)
            return True, -depth

    v_norm = math.sqrt(_dot(v, v))
    if v_norm <= _GJK_TOL:
        depth = _epa_penetration(simplex, sa, ra, ta, sb, rb, tb, ha, hb)
        return True, -depth
    return v_norm <= margin_m, v_norm


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    """Intrinsic ZYX / extrinsic XYZ rotation matrix matching URDF rpy convention."""
    cr, sr = math.cos(float(rpy[0])), math.sin(float(rpy[0]))
    cp, sp = math.cos(float(rpy[1])), math.sin(float(rpy[1]))
    cy, sy = math.cos(float(rpy[2])), math.sin(float(rpy[2]))
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)


def _rodrigues(outer: np.ndarray, cross: np.ndarray, identity: np.ndarray, angle: float) -> np.ndarray:
    c = math.cos(angle)
    s = math.sin(angle)
    return c * identity + (1.0 - c) * outer + s * cross


def _parse_urdf_vec(element: ET.Element | None, attr: str, default: str) -> np.ndarray:
    raw = default if element is None else element.get(attr, default)
    values = np.array([float(tok) for tok in raw.split()], dtype=np.float64)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError(f"Expected three finite URDF values for {attr}, got {raw!r}")
    return values


def _compute_affected_hulls(
    n_links: int,
    joint_types: np.ndarray,
    joint_parent_link: np.ndarray,
    joint_child_link: np.ndarray,
    joint_mimic_index: np.ndarray,
    hull_link_index: np.ndarray,
) -> tuple[int, ...]:
    """Compute per-joint bitmask of hulls moved when that joint changes."""
    n_joints = len(joint_types)
    children_of: list[list[int]] = [[] for _ in range(n_links)]
    for j in range(n_joints):
        children_of[int(joint_parent_link[j])].append(j)
    link_hulls: list[int] = [0] * n_links
    for h_idx, l_idx in enumerate(hull_link_index):
        link_hulls[int(l_idx)] |= 1 << h_idx

    subtree_mask = [0] * n_joints
    for j in range(n_joints - 1, -1, -1):
        child = int(joint_child_link[j])
        mask = link_hulls[child]
        for cj in children_of[child]:
            mask |= subtree_mask[cj]
        subtree_mask[j] = mask

    for j in range(n_joints):
        ref = int(joint_mimic_index[j])
        if ref >= 0:
            subtree_mask[ref] |= subtree_mask[j]
    return tuple(subtree_mask)


@dataclass(frozen=True)
class ConvexHullBundle:
    """Validated kinematic tree and precomputed link convex hulls for one embodiment."""

    embodiment: str
    source_name: str
    source_revision: str
    root_link: str
    link_names: tuple[str, ...]
    joint_names: tuple[str, ...]
    joint_types: np.ndarray
    joint_parent_link: np.ndarray
    joint_child_link: np.ndarray
    joint_origin_xyz: np.ndarray
    joint_origin_rot: np.ndarray
    joint_axis: np.ndarray
    joint_limits: np.ndarray
    joint_defaults: np.ndarray
    joint_mimic_index: np.ndarray
    joint_mimic_multiplier: np.ndarray
    joint_mimic_offset: np.ndarray
    hulls: tuple[ConvexHullShape, ...]
    hull_link_index: np.ndarray
    hull_sphere_center: np.ndarray
    hull_sphere_radius: np.ndarray
    hull_aabb_center: np.ndarray
    hull_aabb_half: np.ndarray
    check_pairs: np.ndarray
    joint_index: Mapping[str, int]
    actuated_indices: tuple[int, ...]
    mimic_indices: tuple[int, ...]
    affected_hull_masks: tuple[int, ...]
    pair_a: np.ndarray
    pair_b: np.ndarray
    pair_radius_sum: np.ndarray
    pair_bitmasks: tuple[int, ...]
    rotation_terms: tuple[tuple[np.ndarray, np.ndarray] | None, ...]

    def with_urdf_kinematics(
        self,
        robot: ET.Element,
        *,
        root_link: str,
        required_links: Sequence[str] = (),
    ) -> ConvexHullBundle:
        """Bind these precomputed link convex hulls onto a calibrated URDF tree."""
        urdf_links = {link.attrib["name"]: link for link in robot.findall("link")}
        if root_link not in urdf_links:
            raise ValueError(f"URDF does not contain configured root link {root_link!r}")

        children_by_parent: dict[str, list[ET.Element]] = {}
        for joint in robot.findall("joint"):
            parent = joint.find("parent").attrib["link"]
            children_by_parent.setdefault(parent, []).append(joint)

        # Traverse topologically from root_link so parent transforms precede children.
        link_names_list: list[str] = [root_link]
        link_idx_map: dict[str, int] = {root_link: 0}
        ordered_joints: list[ET.Element] = []
        stack = [root_link]
        while stack:
            parent = stack.pop(0)
            for joint in children_by_parent.get(parent, ()):
                child = joint.find("child").attrib["link"]
                if child in link_idx_map:
                    raise ValueError(f"Cycle detected in URDF at link {child!r}")
                link_idx_map[child] = len(link_names_list)
                link_names_list.append(child)
                ordered_joints.append(joint)
                stack.append(child)

        hulls_by_link: dict[str, list[ConvexHullShape]] = {}
        for hull in self.hulls:
            hulls_by_link.setdefault(hull.link_name, []).append(hull)

        missing_required = [name for name in required_links if name not in link_idx_map]
        if missing_required:
            raise ValueError(
                f"URDF is missing required {self.embodiment!r} collision links: {sorted(missing_required)}"
            )
        missing_hulls = [
            name for name in link_names_list
            if urdf_links[name].findall("collision") and name not in hulls_by_link
        ]
        if missing_hulls:
            raise ValueError(
                f"Convex hull bundle for {self.embodiment!r} is missing URDF collision links: "
                f"{sorted(missing_hulls)}. Rebuild a custom bundle with evoab.embody.convex_hull_builder."
            )

        n_j = len(ordered_joints)
        j_names = tuple(j.attrib["name"] for j in ordered_joints)
        j_index = {name: i for i, name in enumerate(j_names)}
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

        old_defaults = {
            name: float(self.joint_defaults[i]) for i, name in enumerate(self.joint_names)
        }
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
                raise ValueError(f"Unsupported URDF joint type {jtype!r} on joint {jname!r}")
            j_parent[i] = link_idx_map[joint.find("parent").attrib["link"]]
            j_child[i] = link_idx_map[joint.find("child").attrib["link"]]
            origin = joint.find("origin")
            j_xyz[i] = _parse_urdf_vec(origin, "xyz", "0 0 0")
            j_rot[i] = _rpy_matrix(_parse_urdf_vec(origin, "rpy", "0 0 0"))
            if j_types[i] != _JOINT_FIXED:
                axis = _parse_urdf_vec(joint.find("axis"), "xyz", "1 0 0")
                norm = float(np.linalg.norm(axis))
                if norm <= _EPS:
                    raise ValueError(f"Joint {jname!r} has a zero axis")
                j_axis[i] = axis / norm
                lim = joint.find("limit")
                if lim is not None and "lower" in lim.attrib and "upper" in lim.attrib:
                    j_limits[i] = (float(lim.attrib["lower"]), float(lim.attrib["upper"]))
                else:
                    j_limits[i] = (-math.inf, math.inf)
                j_defaults[i] = old_defaults.get(jname, 0.0)
                mimic = joint.find("mimic")
                if mimic is not None:
                    ref_name = mimic.attrib["joint"]
                    if ref_name not in j_index:
                        raise ValueError(f"Mimic joint {jname!r} references unknown joint {ref_name!r}")
                    j_mimic_idx[i] = j_index[ref_name]
                    j_mimic_mult[i] = float(mimic.attrib.get("multiplier", "1.0"))
                    j_mimic_off[i] = float(mimic.attrib.get("offset", "0.0"))

        new_hulls: list[ConvexHullShape] = []
        old_to_new: dict[int, int] = {}
        for old_idx, hull in enumerate(self.hulls):
            if hull.link_name in link_idx_map:
                old_to_new[old_idx] = len(new_hulls)
                new_hulls.append(ConvexHullShape(
                    hull.link_name,
                    link_idx_map[hull.link_name],
                    hull.vertices,
                    hull.neighbors,
                    hull.sphere_center,
                    hull.sphere_radius,
                    hull.aabb_center,
                    hull.aabb_half,
                ))
        if not new_hulls:
            raise ValueError(f"URDF rooted at {root_link!r} matched no convex hulls for {self.embodiment!r}")

        # Retain only check pairs that remain valid and non-rigidly coupled in the calibrated URDF.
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
        pairs_list = []
        for a_old, b_old in self.check_pairs:
            ai = old_to_new.get(int(a_old))
            bi = old_to_new.get(int(b_old))
            if ai is None or bi is None:
                continue
            ga = find(new_hulls[ai].link_index)
            gb = find(new_hulls[bi].link_index)
            if ga == gb or frozenset((ga, gb)) in adjacent:
                continue
            pairs_list.append((ai, bi) if ai < bi else (bi, ai))

        pairs_arr = np.asarray(pairs_list, dtype=np.int32).reshape(-1, 2)
        return _finalize_bundle(
            embodiment=self.embodiment,
            source_name=self.source_name,
            source_revision=self.source_revision,
            root_link=root_link,
            link_names=tuple(link_names_list),
            joint_names=j_names,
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
            hulls=tuple(new_hulls),
            check_pairs=pairs_arr,
        )


def _finalize_bundle(
    *,
    embodiment: str,
    source_name: str,
    source_revision: str,
    root_link: str,
    link_names: tuple[str, ...],
    joint_names: tuple[str, ...],
    joint_types: np.ndarray,
    joint_parent_link: np.ndarray,
    joint_child_link: np.ndarray,
    joint_origin_xyz: np.ndarray,
    joint_origin_rot: np.ndarray,
    joint_axis: np.ndarray,
    joint_limits: np.ndarray,
    joint_defaults: np.ndarray,
    joint_mimic_index: np.ndarray,
    joint_mimic_multiplier: np.ndarray,
    joint_mimic_offset: np.ndarray,
    hulls: tuple[ConvexHullShape, ...],
    check_pairs: np.ndarray,
) -> ConvexHullBundle:
    hull_link_index = np.asarray([h.link_index for h in hulls], dtype=np.int32)
    hull_sphere_center = np.asarray([h.sphere_center for h in hulls], dtype=np.float64).reshape(-1, 3)
    hull_sphere_radius = np.asarray([h.sphere_radius for h in hulls], dtype=np.float64)
    hull_aabb_center = np.asarray([h.aabb_center for h in hulls], dtype=np.float64).reshape(-1, 3)
    hull_aabb_half = np.asarray([h.aabb_half for h in hulls], dtype=np.float64).reshape(-1, 3)

    joint_index = {name: i for i, name in enumerate(joint_names)}
    actuated = tuple(
        i for i in range(len(joint_names))
        if joint_types[i] != _JOINT_FIXED and joint_mimic_index[i] < 0
    )
    mimics = tuple(
        i for i in range(len(joint_names))
        if joint_types[i] != _JOINT_FIXED and joint_mimic_index[i] >= 0
    )
    affected = _compute_affected_hulls(
        len(link_names), joint_types, joint_parent_link, joint_child_link,
        joint_mimic_index, hull_link_index,
    )
    pair_a = check_pairs[:, 0].copy() if len(check_pairs) else np.empty(0, dtype=np.int32)
    pair_b = check_pairs[:, 1].copy() if len(check_pairs) else np.empty(0, dtype=np.int32)
    pair_radius_sum = (
        hull_sphere_radius[pair_a] + hull_sphere_radius[pair_b]
        if len(check_pairs) else np.empty(0, dtype=np.float64)
    )
    pair_bitmasks = tuple((1 << int(a)) | (1 << int(b)) for a, b in check_pairs)

    rot_terms: list[tuple[np.ndarray, np.ndarray] | None] = []
    for i in range(len(joint_names)):
        if joint_types[i] == _JOINT_REVOLUTE:
            x, y, z = joint_axis[i]
            outer = np.outer(joint_axis[i], joint_axis[i])
            cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
            rot_terms.append((outer, cross))
        else:
            rot_terms.append(None)

    return ConvexHullBundle(
        embodiment=embodiment,
        source_name=source_name,
        source_revision=source_revision,
        root_link=root_link,
        link_names=link_names,
        joint_names=joint_names,
        joint_types=joint_types,
        joint_parent_link=joint_parent_link,
        joint_child_link=joint_child_link,
        joint_origin_xyz=joint_origin_xyz,
        joint_origin_rot=joint_origin_rot,
        joint_axis=joint_axis,
        joint_limits=joint_limits,
        joint_defaults=joint_defaults,
        joint_mimic_index=joint_mimic_index,
        joint_mimic_multiplier=joint_mimic_multiplier,
        joint_mimic_offset=joint_mimic_offset,
        hulls=hulls,
        hull_link_index=hull_link_index,
        hull_sphere_center=hull_sphere_center,
        hull_sphere_radius=hull_sphere_radius,
        hull_aabb_center=hull_aabb_center,
        hull_aabb_half=hull_aabb_half,
        check_pairs=check_pairs,
        joint_index=joint_index,
        actuated_indices=actuated,
        mimic_indices=mimics,
        affected_hull_masks=affected,
        pair_a=pair_a,
        pair_b=pair_b,
        pair_radius_sum=pair_radius_sum,
        pair_bitmasks=pair_bitmasks,
        rotation_terms=tuple(rot_terms),
    )


def _read_bundle_npz(path: Path, *, expected_embodiment: str | None) -> ConvexHullBundle:
    if not path.is_file():
        raise FileNotFoundError(f"Precomputed convex hull bundle not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as data:
            missing = _REQUIRED_BUNDLE_KEYS - set(data.files)
            if missing:
                raise ValueError(f"Convex hull bundle {path} is missing keys: {sorted(missing)}")
            version = int(data["format_version"].item())
            if version != BUNDLE_FORMAT_VERSION:
                raise ValueError(
                    f"Unsupported convex hull bundle version {version} in {path} "
                    f"(expected {BUNDLE_FORMAT_VERSION})"
                )
            embodiment = str(data["embodiment"].item())
            if expected_embodiment is not None and embodiment != expected_embodiment:
                raise ValueError(
                    f"Convex hull bundle {path} is for embodiment {embodiment!r}, "
                    f"expected {expected_embodiment!r}"
                )
            source_name = str(data["source_name"].item())
            source_revision = str(data["source_revision"].item())
            root_link = str(data["root_link"].item())
            link_names = tuple(str(x) for x in data["link_names"].tolist())
            joint_names = tuple(str(x) for x in data["joint_names"].tolist())
            joint_types = np.asarray(data["joint_types"], dtype=np.int8)
            joint_parent_link = np.asarray(data["joint_parent_link"], dtype=np.int32)
            joint_child_link = np.asarray(data["joint_child_link"], dtype=np.int32)
            joint_origin_xyz = np.asarray(data["joint_origin_xyz"], dtype=np.float64)
            joint_origin_rot = np.asarray(data["joint_origin_rot"], dtype=np.float64)
            joint_axis = np.asarray(data["joint_axis"], dtype=np.float64)
            joint_limits = np.asarray(data["joint_limits"], dtype=np.float64)
            joint_defaults = np.asarray(data["joint_defaults"], dtype=np.float64)
            joint_mimic_index = np.asarray(data["joint_mimic_index"], dtype=np.int32)
            joint_mimic_multiplier = np.asarray(data["joint_mimic_multiplier"], dtype=np.float64)
            joint_mimic_offset = np.asarray(data["joint_mimic_offset"], dtype=np.float64)
            hull_link_index = np.asarray(data["hull_link_index"], dtype=np.int32)
            hull_vertices = np.asarray(data["hull_vertices"], dtype=np.float64)
            hull_vertex_offsets = np.asarray(data["hull_vertex_offsets"], dtype=np.int32)
            hull_adj_indptr = np.asarray(data["hull_adj_indptr"], dtype=np.int32)
            hull_adj_indices = np.asarray(data["hull_adj_indices"], dtype=np.int32)
            hull_sphere_center = np.asarray(data["hull_sphere_center"], dtype=np.float64)
            hull_sphere_radius = np.asarray(data["hull_sphere_radius"], dtype=np.float64)
            hull_aabb_center = np.asarray(data["hull_aabb_center"], dtype=np.float64)
            hull_aabb_half = np.asarray(data["hull_aabb_half"], dtype=np.float64)
            check_pairs = np.asarray(data["check_pairs"], dtype=np.int32)
    except (OSError, ValueError, KeyError) as error:
        if isinstance(error, (FileNotFoundError, ValueError)):
            raise
        raise ValueError(f"Failed to read convex hull bundle {path}: {error}") from error

    n_links = len(link_names)
    n_joints = len(joint_names)
    n_hulls = len(hull_link_index)
    if n_links == 0 or n_hulls == 0:
        raise ValueError(f"Convex hull bundle {path} contains no links or hulls")
    for label, arr, expected_shape in (
        ("joint_types", joint_types, (n_joints,)),
        ("joint_parent_link", joint_parent_link, (n_joints,)),
        ("joint_child_link", joint_child_link, (n_joints,)),
        ("joint_origin_xyz", joint_origin_xyz, (n_joints, 3)),
        ("joint_origin_rot", joint_origin_rot, (n_joints, 3, 3)),
        ("joint_axis", joint_axis, (n_joints, 3)),
        ("joint_limits", joint_limits, (n_joints, 2)),
        ("joint_defaults", joint_defaults, (n_joints,)),
        ("joint_mimic_index", joint_mimic_index, (n_joints,)),
        ("joint_mimic_multiplier", joint_mimic_multiplier, (n_joints,)),
        ("joint_mimic_offset", joint_mimic_offset, (n_joints,)),
        ("hull_vertex_offsets", hull_vertex_offsets, (n_hulls + 1,)),
        ("hull_sphere_center", hull_sphere_center, (n_hulls, 3)),
        ("hull_sphere_radius", hull_sphere_radius, (n_hulls,)),
        ("hull_aabb_center", hull_aabb_center, (n_hulls, 3)),
        ("hull_aabb_half", hull_aabb_half, (n_hulls, 3)),
    ):
        if arr.shape != expected_shape:
            raise ValueError(f"Invalid shape for {label} in {path}: {arr.shape} != {expected_shape}")
    if hull_vertices.ndim != 2 or hull_vertices.shape[1] != 3:
        raise ValueError(f"Invalid hull_vertices shape in {path}: {hull_vertices.shape}")
    if check_pairs.ndim != 2 or check_pairs.shape[1] != 2:
        raise ValueError(f"Invalid check_pairs shape in {path}: {check_pairs.shape}")
    if len(hull_adj_indptr) != len(hull_vertices) + 1:
        raise ValueError(f"Invalid hull_adj_indptr length in {path}")
    for label, arr in (
        ("joint_origin_xyz", joint_origin_xyz),
        ("joint_origin_rot", joint_origin_rot),
        ("joint_axis", joint_axis),
        ("joint_defaults", joint_defaults),
        ("joint_mimic_multiplier", joint_mimic_multiplier),
        ("joint_mimic_offset", joint_mimic_offset),
        ("hull_vertices", hull_vertices),
        ("hull_sphere_center", hull_sphere_center),
        ("hull_sphere_radius", hull_sphere_radius),
        ("hull_aabb_center", hull_aabb_center),
        ("hull_aabb_half", hull_aabb_half),
    ):
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in {label} in {path}")
    if int(hull_vertex_offsets[0]) != 0 or int(hull_vertex_offsets[-1]) != len(hull_vertices):
        raise ValueError(f"Corrupt hull_vertex_offsets bounds in {path}")
    if np.any((hull_vertex_offsets < 0) | (hull_vertex_offsets > len(hull_vertices))):
        raise ValueError(f"Out-of-range hull_vertex_offsets in {path}")
    if int(hull_adj_indptr[0]) != 0 or int(hull_adj_indptr[-1]) != len(hull_adj_indices):
        raise ValueError(f"Corrupt hull_adj_indptr bounds in {path}")
    if np.any(hull_adj_indptr[1:] < hull_adj_indptr[:-1]):
        raise ValueError(f"Non-monotonic hull_adj_indptr in {path}")
    if np.any((hull_link_index < 0) | (hull_link_index >= n_links)):
        raise ValueError(f"Out-of-range hull_link_index in {path}")
    if len(check_pairs) and np.any((check_pairs < 0) | (check_pairs >= n_hulls)):
        raise ValueError(f"Out-of-range check_pairs index in {path}")
    if np.any(hull_sphere_radius < 0.0) or np.any(hull_aabb_half < 0.0):
        raise ValueError(f"Negative hull bounding radius or extent in {path}")
    if n_joints and np.any((joint_types < _JOINT_FIXED) | (joint_types > _JOINT_PRISMATIC)):
        raise ValueError(f"Invalid joint_types in {path}; expected values in (0, 1, 2)")
    if n_joints and (
        np.any((joint_parent_link < 0) | (joint_parent_link >= n_links))
        or np.any((joint_child_link < 0) | (joint_child_link >= n_links))
    ):
        raise ValueError(f"Out-of-range joint link index in {path}")
    if n_joints and np.any((joint_mimic_index < -1) | (joint_mimic_index >= n_joints)):
        raise ValueError(f"Out-of-range joint_mimic_index in {path}")
    visited_links: set[int] = {0}
    for j in range(n_joints):
        p_link = int(joint_parent_link[j])
        c_link = int(joint_child_link[j])
        if p_link not in visited_links:
            raise ValueError(f"Non-topological joint order at joint {j} ({joint_names[j]!r}) in {path}")
        if c_link in visited_links:
            raise ValueError(f"Duplicate or cyclic child link at joint {j} ({joint_names[j]!r}) in {path}")
        visited_links.add(c_link)
        mimic_ref = int(joint_mimic_index[j])
        if mimic_ref == j:
            raise ValueError(f"Self-referencing joint_mimic_index at joint {j} ({joint_names[j]!r}) in {path}")
        if mimic_ref >= 0 and (
            int(joint_types[mimic_ref]) == _JOINT_FIXED or int(joint_mimic_index[mimic_ref]) >= 0
        ):
            raise ValueError(
                f"Invalid mimic reference {mimic_ref} at joint {j} ({joint_names[j]!r}) in {path}"
            )
    if len(visited_links) != n_links:
        raise ValueError(f"Unreachable links in kinematic tree of {path}")

    hulls: list[ConvexHullShape] = []
    for h_idx in range(n_hulls):
        v_start = int(hull_vertex_offsets[h_idx])
        v_end = int(hull_vertex_offsets[h_idx + 1])
        if v_end <= v_start:
            raise ValueError(f"Empty convex hull at index {h_idx} in {path}")
        verts = hull_vertices[v_start:v_end]
        local_count = v_end - v_start
        neighbors: list[tuple[int, ...]] = []
        for g_vi in range(v_start, v_end):
            a0 = int(hull_adj_indptr[g_vi])
            a1 = int(hull_adj_indptr[g_vi + 1])
            row = tuple(int(x) for x in hull_adj_indices[a0:a1].tolist())
            if any(x < 0 or x >= local_count for x in row):
                raise ValueError(f"Out-of-range adjacency index in hull {h_idx} of {path}")
            neighbors.append(row)
        l_idx = int(hull_link_index[h_idx])
        hulls.append(ConvexHullShape(
            link_names[l_idx],
            l_idx,
            verts,
            tuple(neighbors),
            hull_sphere_center[h_idx],
            float(hull_sphere_radius[h_idx]),
            hull_aabb_center[h_idx],
            hull_aabb_half[h_idx],
        ))

    return _finalize_bundle(
        embodiment=embodiment,
        source_name=source_name,
        source_revision=source_revision,
        root_link=root_link,
        link_names=link_names,
        joint_names=joint_names,
        joint_types=joint_types,
        joint_parent_link=joint_parent_link,
        joint_child_link=joint_child_link,
        joint_origin_xyz=joint_origin_xyz,
        joint_origin_rot=joint_origin_rot,
        joint_axis=joint_axis,
        joint_limits=joint_limits,
        joint_defaults=joint_defaults,
        joint_mimic_index=joint_mimic_index,
        joint_mimic_multiplier=joint_mimic_multiplier,
        joint_mimic_offset=joint_mimic_offset,
        hulls=tuple(hulls),
        check_pairs=check_pairs,
    )


@lru_cache(maxsize=16)
def _load_packaged_bundle(embodiment: str) -> ConvexHullBundle:
    if embodiment not in SUPPORTED_EMBODIMENTS:
        raise ValueError(
            f"Unsupported robot embodiment {embodiment!r}. "
            f"Supported embodiments: {', '.join(SUPPORTED_EMBODIMENTS)}"
        )
    resource = files("evoab.embody").joinpath("convex_hulls", f"{embodiment}.npz")
    with as_file(resource) as path:
        return _read_bundle_npz(path, expected_embodiment=embodiment)


@lru_cache(maxsize=16)
def _load_custom_bundle(
    resolved_path: str,
    expected_embodiment: str | None,
    mtime_ns: int,
    size: int,
) -> ConvexHullBundle:
    del mtime_ns, size
    return _read_bundle_npz(Path(resolved_path), expected_embodiment=expected_embodiment)


def load_convex_hull_bundle(
    embodiment: str, *, bundle_path: Path | None = None,
) -> ConvexHullBundle:
    """Load and cache the offline-precomputed convex hull bundle for an embodiment."""
    if bundle_path is None:
        return _load_packaged_bundle(embodiment)
    resolved = Path(bundle_path).expanduser().resolve()
    try:
        st = resolved.stat()
    except FileNotFoundError:
        raise FileNotFoundError(f"Precomputed convex hull bundle not found: {resolved}") from None
    return _load_custom_bundle(str(resolved), embodiment, st.st_mtime_ns, st.st_size)


def supported_embodiments() -> tuple[str, ...]:
    """Return robot embodiment identifiers with packaged precomputed convex hulls."""
    return SUPPORTED_EMBODIMENTS


class CheckConvexHullCollision:
    """Fast 3D convex-hull self-collision checker for ``openarm`` and ``r1_lite``.

    Loads offline-precomputed link convex hulls (packaged ``.npz`` bundles or a
    custom ``bundle_path``), runs vectorized bounding-sphere and world-AABB
    broadphase culling, and evaluates candidate link pairs using exact 3D
    GJK/EPA clearance with zero non-NumPy runtime dependencies.
    """

    def __init__(
        self,
        embodiment: str,
        *,
        bundle_path: Path | None = None,
        margin_m: float = 0.0,
        max_sample_delta_rad: float = MAX_SAMPLE_DELTA_RAD,
        max_prismatic_delta_m: float = MAX_PRISMATIC_DELTA_M,
    ) -> None:
        bundle = load_convex_hull_bundle(embodiment, bundle_path=bundle_path)
        self._init_from_bundle(
            bundle,
            margin_m=margin_m,
            max_sample_delta_rad=max_sample_delta_rad,
            max_prismatic_delta_m=max_prismatic_delta_m,
        )

    @classmethod
    def from_bundle(
        cls,
        bundle: ConvexHullBundle,
        *,
        margin_m: float = 0.0,
        max_sample_delta_rad: float = MAX_SAMPLE_DELTA_RAD,
        max_prismatic_delta_m: float = MAX_PRISMATIC_DELTA_M,
    ) -> CheckConvexHullCollision:
        instance = cls.__new__(cls)
        instance._init_from_bundle(
            bundle,
            margin_m=margin_m,
            max_sample_delta_rad=max_sample_delta_rad,
            max_prismatic_delta_m=max_prismatic_delta_m,
        )
        return instance

    def _init_from_bundle(
        self,
        bundle: ConvexHullBundle,
        *,
        margin_m: float,
        max_sample_delta_rad: float,
        max_prismatic_delta_m: float,
    ) -> None:
        if not math.isfinite(margin_m) or margin_m < 0.0:
            raise ValueError(f"margin_m must be finite and nonnegative, got {margin_m!r}")
        if not math.isfinite(max_sample_delta_rad) or max_sample_delta_rad <= 0.0:
            raise ValueError("max_sample_delta_rad must be finite and positive")
        if not math.isfinite(max_prismatic_delta_m) or max_prismatic_delta_m <= 0.0:
            raise ValueError("max_prismatic_delta_m must be finite and positive")
        self.bundle = bundle
        self.embodiment = bundle.embodiment
        self.margin_m = float(margin_m)
        self.max_sample_delta_rad = float(max_sample_delta_rad)
        self.max_prismatic_delta_m = float(max_prismatic_delta_m)
        self._identity = np.eye(3, dtype=np.float64)
        self._pair_thresh_sq = (bundle.pair_radius_sum + self.margin_m) ** 2

    def _encode_joint_state(self, joint_state: Mapping[str, float]) -> np.ndarray:
        bundle = self.bundle
        q = bundle.joint_defaults.copy()
        j_index = bundle.joint_index
        explicit_mimics: set[int] = set()
        for name, raw in joint_state.items():
            idx = j_index.get(name)
            if idx is None:
                raise ValueError(f"Unknown joint {name!r} for embodiment {self.embodiment!r}")
            if bundle.joint_types[idx] == _JOINT_FIXED:
                raise ValueError(f"Cannot assign angle to fixed joint {name!r}")
            value = float(raw)
            if not math.isfinite(value):
                raise ValueError(f"Joint {name!r} requires a finite value, got {raw!r}")
            q[idx] = value
            if bundle.joint_mimic_index[idx] >= 0:
                explicit_mimics.add(idx)
        for idx in bundle.mimic_indices:
            if idx not in explicit_mimics:
                ref = int(bundle.joint_mimic_index[idx])
                q[idx] = q[ref] * bundle.joint_mimic_multiplier[idx] + bundle.joint_mimic_offset[idx]
        return q

    def _forward_kinematics(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bundle = self.bundle
        n_links = len(bundle.link_names)
        rots = np.empty((n_links, 3, 3), dtype=np.float64)
        pos = np.empty((n_links, 3), dtype=np.float64)
        rots[0] = self._identity
        pos[0] = 0.0
        j_types = bundle.joint_types
        j_parent = bundle.joint_parent_link
        j_child = bundle.joint_child_link
        j_xyz = bundle.joint_origin_xyz
        j_rot = bundle.joint_origin_rot
        j_axis = bundle.joint_axis
        rot_terms = bundle.rotation_terms
        identity = self._identity
        for j in range(len(j_types)):
            p = int(j_parent[j])
            c = int(j_child[j])
            rp = rots[p]
            r = rp @ j_rot[j]
            t = pos[p] + rp @ j_xyz[j]
            jt = int(j_types[j])
            if jt == _JOINT_REVOLUTE:
                angle = float(q[j])
                if angle != 0.0:
                    outer, cross = rot_terms[j]  # type: ignore[misc]
                    r = r @ _rodrigues(outer, cross, identity, angle)
            elif jt == _JOINT_PRISMATIC:
                disp = float(q[j])
                if disp != 0.0:
                    t = t + r @ (j_axis[j] * disp)
            rots[c] = r
            pos[c] = t
        return rots, pos

    def _check_vector(
        self, q: np.ndarray, *, fraction: float, active_mask: int | None = None,
    ) -> ConvexHullCollision | None:
        bundle = self.bundle
        if len(bundle.check_pairs) == 0:
            return None
        rots, pos = self._forward_kinematics(q)
        hl = bundle.hull_link_index
        h_rot = rots[hl]
        h_pos = pos[hl]

        # Stage 1: vectorized bounding-sphere broadphase.
        centers = np.einsum("hij,hj->hi", h_rot, bundle.hull_sphere_center) + h_pos
        diff = centers[bundle.pair_a] - centers[bundle.pair_b]
        dist_sq = np.einsum("ij,ij->i", diff, diff)
        candidates = np.flatnonzero(dist_sq <= self._pair_thresh_sq)
        if len(candidates) == 0:
            return None

        # Stage 2: vectorized world-space AABB broadphase on surviving candidates.
        a_idx = bundle.pair_a[candidates]
        b_idx = bundle.pair_b[candidates]
        ac = np.einsum("hij,hj->hi", h_rot, bundle.hull_aabb_center) + h_pos
        ah = np.einsum("hij,hj->hi", np.abs(h_rot), bundle.hull_aabb_half)
        margin = self.margin_m
        aabb_hit = np.all(np.abs(ac[a_idx] - ac[b_idx]) <= ah[a_idx] + ah[b_idx] + margin, axis=1)
        candidates = candidates[aabb_hit]
        if len(candidates) == 0:
            return None

        # Stage 3: exact 3D GJK/EPA narrowphase.
        hulls = bundle.hulls
        pair_a = bundle.pair_a
        pair_b = bundle.pair_b
        bitmasks = bundle.pair_bitmasks
        cached_tf: dict[int, tuple[tuple[tuple[float, float, float], ...], tuple[float, float, float]]] = {}

        def hull_tf(hi: int) -> tuple[tuple[tuple[float, float, float], ...], tuple[float, float, float]]:
            item = cached_tf.get(hi)
            if item is None:
                rm = h_rot[hi]
                tv = h_pos[hi]
                item = (
                    (
                        (float(rm[0, 0]), float(rm[0, 1]), float(rm[0, 2])),
                        (float(rm[1, 0]), float(rm[1, 1]), float(rm[1, 2])),
                        (float(rm[2, 0]), float(rm[2, 1]), float(rm[2, 2])),
                    ),
                    (float(tv[0]), float(tv[1]), float(tv[2])),
                )
                cached_tf[hi] = item
            return item

        for p_idx in candidates.tolist():
            if active_mask is not None and not (bitmasks[p_idx] & active_mask):
                continue
            ia = int(pair_a[p_idx])
            ib = int(pair_b[p_idx])
            ra, ta = hull_tf(ia)
            rb, tb = hull_tf(ib)
            hit, clearance = convex_hull_clearance(
                hulls[ia], ra, ta, hulls[ib], rb, tb,
                margin_m=margin, exact_distance=False,
            )
            if hit:
                return ConvexHullCollision(
                    links=(hulls[ia].link_name, hulls[ib].link_name),
                    clearance_m=float(clearance),
                    segment_fraction=float(fraction),
                )
        return None

    def check_state(self, joint_state: Mapping[str, float]) -> ConvexHullCollision | None:
        """Check a single joint state for convex-hull self-collision."""
        q = self._encode_joint_state(joint_state)
        return self._check_vector(q, fraction=0.0)

    def check_segment(
        self, start: Mapping[str, float], end: Mapping[str, float],
    ) -> ConvexHullCollision | None:
        """Check a linearly interpolated joint segment, including both endpoints."""
        q0 = self._encode_joint_state(start)
        q1 = self._encode_joint_state(end)
        delta = q1 - q0

        bundle = self.bundle
        intervals = 1
        active_mask = 0
        for j in range(len(delta)):
            dj = abs(float(delta[j]))
            if dj == 0.0:
                continue
            jt = int(bundle.joint_types[j])
            if jt == _JOINT_REVOLUTE:
                steps = math.ceil(dj / self.max_sample_delta_rad)
                if steps > intervals:
                    intervals = steps
                active_mask |= bundle.affected_hull_masks[j]
            elif jt == _JOINT_PRISMATIC:
                steps = math.ceil(dj / self.max_prismatic_delta_m)
                if steps > intervals:
                    intervals = steps
                active_mask |= bundle.affected_hull_masks[j]

        hit = self._check_vector(q0, fraction=0.0, active_mask=None)
        if hit is not None or active_mask == 0:
            return hit

        for step in range(1, intervals + 1):
            fraction = step / intervals
            q = q0 + fraction * delta
            hit = self._check_vector(q, fraction=fraction, active_mask=active_mask)
            if hit is not None:
                return hit
        return None

    def min_clearance(self, joint_state: Mapping[str, float]) -> tuple[float, tuple[str, str]]:
        """Return exact minimum signed surface clearance (m) and closest link pair."""
        bundle = self.bundle
        if len(bundle.check_pairs) == 0:
            raise ValueError(f"Convex hull bundle for {self.embodiment!r} defines no collision pairs")
        q = self._encode_joint_state(joint_state)
        rots, pos = self._forward_kinematics(q)
        hl = bundle.hull_link_index
        h_rot = rots[hl]
        h_pos = pos[hl]
        centers = np.einsum("hij,hj->hi", h_rot, bundle.hull_sphere_center) + h_pos
        diff = centers[bundle.pair_a] - centers[bundle.pair_b]
        sphere_gap = np.sqrt(np.einsum("ij,ij->i", diff, diff)) - bundle.pair_radius_sum
        order = np.argsort(sphere_gap)

        hulls = bundle.hulls
        best_gap = math.inf
        best_pair = (hulls[int(bundle.pair_a[0])].link_name, hulls[int(bundle.pair_b[0])].link_name)
        for p_idx in order.tolist():
            if sphere_gap[p_idx] >= best_gap:
                break
            ia = int(bundle.pair_a[p_idx])
            ib = int(bundle.pair_b[p_idx])
            rma, tva = h_rot[ia], h_pos[ia]
            rmb, tvb = h_rot[ib], h_pos[ib]
            ra = (
                (float(rma[0, 0]), float(rma[0, 1]), float(rma[0, 2])),
                (float(rma[1, 0]), float(rma[1, 1]), float(rma[1, 2])),
                (float(rma[2, 0]), float(rma[2, 1]), float(rma[2, 2])),
            )
            rb = (
                (float(rmb[0, 0]), float(rmb[0, 1]), float(rmb[0, 2])),
                (float(rmb[1, 0]), float(rmb[1, 1]), float(rmb[1, 2])),
                (float(rmb[2, 0]), float(rmb[2, 1]), float(rmb[2, 2])),
            )
            ta = (float(tva[0]), float(tva[1]), float(tva[2]))
            tb = (float(tvb[0]), float(tvb[1]), float(tvb[2]))
            _, gap = convex_hull_clearance(
                hulls[ia], ra, ta, hulls[ib], rb, tb,
                margin_m=0.0, exact_distance=True,
            )
            if gap < best_gap:
                best_gap = gap
                best_pair = (hulls[ia].link_name, hulls[ib].link_name)
        return float(best_gap), best_pair
