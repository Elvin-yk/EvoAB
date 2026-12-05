"""Depth-image projection into base_link sector and corridor clearances."""

from __future__ import annotations

import math

import numpy as np

from evoab.envs.protocol.snapshots import CameraFrame
from evoab.tools.navigation.contracts import BaseNavigationConfig

FORWARD_SECTORS = (
    ("front", -math.radians(25.0), math.radians(25.0)),
    ("front_left", math.radians(25.0), math.radians(70.0)),
    ("front_right", -math.radians(70.0), -math.radians(25.0)),
)
BLIND_SECTORS = ("left", "right", "rear")
MIN_SECTOR_POINTS = 5


def obstacle_points_base(
    frame: CameraFrame,
    config: BaseNavigationConfig,
    *,
    min_obstacle_height_m: float | None = None,
    max_range_m: float | None = None,
) -> np.ndarray:
    """Back-project calibrated depth into obstacle points [N, 3] in base_link."""
    if frame.depth_m is None or frame.intrinsic_K is None or frame.T_world_from_optical is None:
        raise ValueError("Clearance computation requires aligned depth and camera calibration")
    depth = np.asarray(frame.depth_m, dtype=np.float64)
    intrinsic = np.asarray(frame.intrinsic_K, dtype=np.float64)
    extrinsic = np.asarray(frame.T_world_from_optical, dtype=np.float64)
    if intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0:
        raise ValueError("Camera focal lengths must be positive")

    stride = config.pixel_stride
    h, w = depth.shape
    rows = np.arange(0, h, stride, dtype=np.float64)
    cols = np.arange(0, w, stride, dtype=np.float64)
    grid_c, grid_r = np.meshgrid(cols, rows)
    z = depth[::stride, ::stride]

    range_limit = config.max_range_m if max_range_m is None else float(max_range_m)
    valid = np.isfinite(z) & (z > 0.05) & (z <= range_limit)
    if not valid.any():
        return np.empty((0, 3), dtype=np.float64)

    z_v = z[valid]
    x_opt = (grid_c[valid] - intrinsic[0, 2]) * z_v / intrinsic[0, 0]
    y_opt = (grid_r[valid] - intrinsic[1, 2]) * z_v / intrinsic[1, 1]
    pts_opt = np.stack((x_opt, y_opt, z_v), axis=1)
    pts_base = pts_opt @ extrinsic[:3, :3].T + extrinsic[:3, 3]

    min_h = config.min_obstacle_height_m if min_obstacle_height_m is None else float(min_obstacle_height_m)
    z_low = config.floor_z_base_m + min_h
    z_high = config.floor_z_base_m + config.max_obstacle_height_m
    horiz_dist = np.hypot(pts_base[:, 0], pts_base[:, 1])

    # Keep obstacle-band points outside the robot's own chassis/arm self-filter cylinder.
    keep = (
        (pts_base[:, 2] >= z_low)
        & (pts_base[:, 2] <= z_high)
        & (horiz_dist >= config.self_filter_radius_m)
        & (pts_base[:, 0] > 0.05)
    )
    return pts_base[keep]


def _robust_min_distance(distances: np.ndarray) -> float | None:
    if len(distances) < MIN_SECTOR_POINTS:
        return None
    # Use a low percentile (3rd percentile, capped at 5th smallest point) to resist single-pixel depth noise.
    k = min(max(1, int(0.03 * len(distances))), 5)
    return float(np.partition(distances, k)[k])


def _front_surface_yaw_rad(points: np.ndarray) -> float | None:
    """Estimate the dyaw_rad needed to square base_link perpendicular to a planar front surface."""
    if len(points) < 20:
        return None
    angles = np.arctan2(points[:, 1], points[:, 0])
    in_cone = np.abs(angles) <= math.radians(35.0)
    if in_cone.sum() < 20:
        return None
    pts = points[in_cone]
    ang = angles[in_cone]
    radii = np.hypot(pts[:, 0], pts[:, 1])

    # Extract the front-most contour point per 2-degree azimuth bin (ignores tabletop interior behind the edge).
    bins = np.floor((ang + math.radians(35.0)) / math.radians(2.0)).astype(np.int64)
    edge_pts = []
    for b in np.unique(bins):
        idx = np.where(bins == b)[0]
        if len(idx) < 2:
            continue
        r_bin = radii[idx]
        # Take near-front point (5th percentile within bin) to suppress single-pixel noise.
        k = min(max(0, int(0.05 * len(idx))), len(idx) - 1)
        nearest_local = idx[int(np.argpartition(r_bin, k)[k])]
        edge_pts.append(pts[nearest_local, :2])
    if len(edge_pts) < 8:
        return None

    contour = np.asarray(edge_pts, dtype=np.float64)
    contour_r = np.hypot(contour[:, 0], contour[:, 1])
    # Keep front-most surface cluster (exclude far background walls).
    contour = contour[contour_r <= float(contour_r.min()) + 0.35]
    if len(contour) < 8:
        return None

    mean = contour.mean(axis=0)
    centered = contour - mean
    _, svals, vt = np.linalg.svd(centered, full_matrices=False)
    # Tangent is vt[0], normal is vt[1]; verify sufficient edge span and planar linearity.
    along_span = float(np.ptp(centered @ vt[0]))
    rms_residual = float(svals[1] / math.sqrt(len(contour)))
    if along_span < 0.18 or rms_residual > 0.025:
        return None

    normal = vt[1].copy()
    if normal[0] < 0.0:
        normal = -normal
    return round(math.atan2(float(normal[1]), float(normal[0])), 4)


def compute_depth_clearance(
    frame: CameraFrame,
    config: BaseNavigationConfig,
    *,
    camera: str | None = None,
    min_obstacle_height_m: float | None = None,
    max_range_m: float | None = None,
) -> dict:
    """Compute base-edge sector clearances in base_link from a head RGB-D frame."""
    points = obstacle_points_base(
        frame, config, min_obstacle_height_m=min_obstacle_height_m, max_range_m=max_range_m
    )
    sectors: dict[str, float | None] = {name: None for name, _, _ in FORWARD_SECTORS}
    sectors.update({name: None for name in BLIND_SECTORS})

    if len(points):
        angles = np.arctan2(points[:, 1], points[:, 0])
        edge_dist = np.maximum(0.0, np.hypot(points[:, 0], points[:, 1]) - config.base_radius_m)
        for name, lo, hi in FORWARD_SECTORS:
            mask = (angles >= lo) & (angles <= hi)
            if mask.any():
                val = _robust_min_distance(edge_dist[mask])
                if val is not None:
                    sectors[name] = round(val, 4)

    observed_values = [v for name, _, _ in FORWARD_SECTORS if (v := sectors[name]) is not None]
    min_clearance = round(min(observed_values), 4) if observed_values else None
    front_yaw = _front_surface_yaw_rad(points)
    return {
        "frame": "base_link",
        "source": "head_rgbd",
        "camera": camera or config.camera,
        "base_radius_m": config.base_radius_m,
        "max_range_m": config.max_range_m if max_range_m is None else float(max_range_m),
        "sectors_m": sectors,
        "min_clearance_m": min_clearance,
        "front_surface_yaw_rad": front_yaw,
        "blind_sectors": list(BLIND_SECTORS),
        "obstacle_point_count": int(len(points)),
    }


def corridor_clearance(
    frame: CameraFrame,
    config: BaseNavigationConfig,
    direction_xy: tuple[float, float],
) -> tuple[float | None, bool, dict]:
    """Return (clearance_m, in_blind_sector, clearance_summary) along a body-frame motion vector."""
    summary = compute_depth_clearance(frame, config)
    dx, dy = direction_xy
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return None, False, summary

    ux, uy = dx / norm, dy / norm
    heading = math.atan2(uy, ux)
    # Head RGB-D covers roughly [-70 deg, +70 deg]; motion outside that cone enters a blind sector.
    if abs(heading) > math.radians(70.0):
        return None, True, summary

    points = obstacle_points_base(frame, config)
    if not len(points):
        return None, False, summary

    along = points[:, 0] * ux + points[:, 1] * uy
    lateral = np.abs(-points[:, 0] * uy + points[:, 1] * ux)
    half_width = config.base_radius_m + config.corridor_lateral_margin_m
    in_corridor = (along > 0.0) & (lateral <= half_width)
    if not in_corridor.any():
        return None, False, summary

    edge_along = np.maximum(0.0, along[in_corridor] - config.base_radius_m)
    dist = _robust_min_distance(edge_along)
    return (round(dist, 4) if dist is not None else None), False, summary
