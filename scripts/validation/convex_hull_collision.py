"""Validate offline-precomputed 3D convex-hull self-collision checking and move feasibility.

Run standalone for offline geometry, bundle fail-closed, builder round-trip, and
offline OpenArm / R1 Lite regressions. Add RuboClaw to PYTHONPATH for OpenArm IK
checks. Pass ``--r1-native-root`` (and optionally ``--openarm-description``) in a
MuJoCo runtime to run live simulator ``check_move_feasibility`` rejection cases
and end-to-end latency measurements.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np

from evoab.embody import CheckConvexHullCollision, ConvexHullCollision
from evoab.embody.convex_hull import (
    BUNDLE_FORMAT_VERSION,
    ConvexHullShape,
    _load_packaged_bundle,
    convex_hull_clearance,
    load_convex_hull_bundle,
    supported_embodiments,
)
from evoab.embody.convex_hull_builder import build_bundle_from_urdf
from evoab.embody.feasibility import check_pose_path
from evoab.embody.openarm.adapter import OpenArmAdapter
from evoab.embody.openarm.kinematics import OpenArmKinematics
from evoab.embody.r1_lite.interface import ARMS, arm_joints
from evoab.embody.r1_lite.kinematics import (
    KinematicsConfig,
    KinematicArm,
    PosePathIK,
    load_hardware_kinematics,
    load_stock_kinematics,
)
from evoab.embody.r1_lite.self_collision import make_r1_collision, r1_finger_joint_state
from evoab.envs.prepared_episode import Episode
from evoab.envs.protocol.client import EnvironmentClient
from evoab.envs.protocol.contracts import (
    ArmDescription,
    ArmState,
    EnvironmentDescription,
    EnvironmentState,
    EpisodeInfo,
    Pose,
    RequestRejected,
    StateMeasurement,
)
from evoab.envs.protocol.service import EnvironmentService
from evoab.tools.gripper.pose import quaternion_to_rpy
from evoab.tools.gripper.provider import GripperTools


def _pose6(position, quaternion) -> tuple[float, float, float, float, float, float]:
    rpy = quaternion_to_rpy(quaternion)
    return (
        float(position[0]), float(position[1]), float(position[2]),
        float(rpy[0]), float(rpy[1]), float(rpy[2]),
    )

HAS_SCIPY = importlib.util.find_spec("scipy") is not None
HAS_OPENARM_IK = (
    importlib.util.find_spec("robot_runtime") is not None
    and importlib.util.find_spec("robot_runtime.openarm_ik") is not None
)
HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None

R1_HOME: dict[str, list[float]] = {
    "left": [0.0, 1.0, -1.4, 0.0, 0.4, 0.0],
    "right": [0.0, 1.0, -1.4, 0.0, 0.4, 0.0],
}
R1_OPEN_FINGERS: dict[str, float] = r1_finger_joint_state({"left": 1.0, "right": 1.0})
OPENARM_HOME: list[float] = [0.0, 0.0, 0.0, math.pi / 2.0, 0.0, 0.0, 0.0]

# Identity 3x3 rotation in pure-Python tuple layout used by convex_hull_clearance.
_EYE = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _make_box_shape(name: str, hx: float, hy: float, hz: float) -> ConvexHullShape:
    verts = np.array(
        [[sx, sy, sz] for sx in (-hx, hx) for sy in (-hy, hy) for sz in (-hz, hz)],
        dtype=np.float64,
    )
    neighbors = tuple(tuple(j for j in range(8) if bin(i ^ j).count("1") == 1) for i in range(8))
    radius = math.sqrt(hx * hx + hy * hy + hz * hz)
    return ConvexHullShape(
        name, 0, verts, neighbors,
        np.zeros(3, dtype=np.float64), radius,
        np.zeros(3, dtype=np.float64), np.array([hx, hy, hz], dtype=np.float64),
    )


def _rot_z(angle: float) -> tuple[tuple[float, float, float], ...]:
    c, s = math.cos(angle), math.sin(angle)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def _write_binary_stl(path: Path, tris: np.ndarray) -> None:
    with path.open("wb") as handle:
        handle.write(b"binary stl fixture".ljust(80, b"\0"))
        handle.write(struct.pack("<I", len(tris)))
        for tri in tris:
            handle.write(struct.pack("<3f", 0.0, 0.0, 1.0))
            for vertex in tri:
                handle.write(struct.pack("<3f", float(vertex[0]), float(vertex[1]), float(vertex[2])))
            handle.write(struct.pack("<H", 0))


def _write_ascii_stl(path: Path, tris: np.ndarray) -> None:
    lines = ["solid fixture"]
    for tri in tris:
        lines.append("  facet normal 0 0 1")
        lines.append("    outer loop")
        for v in tri:
            lines.append(f"      vertex {v[0]} {v[1]} {v[2]}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid fixture")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _box_tris(hx: float, hy: float, hz: float, z0: float = 0.0) -> np.ndarray:
    v = np.array([
        [-hx, -hy, z0 - hz], [hx, -hy, z0 - hz], [hx, hy, z0 - hz], [-hx, hy, z0 - hz],
        [-hx, -hy, z0 + hz], [hx, -hy, z0 + hz], [hx, hy, z0 + hz], [-hx, hy, z0 + hz],
    ], dtype=np.float64)
    faces = (
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
        (1, 2, 6), (1, 6, 5), (3, 0, 4), (3, 4, 7),
    )
    return v[np.asarray(faces, dtype=np.int32)]


def _interp_pose(a: Pose, b: Pose, fraction: float) -> Pose:
    pos = (1.0 - fraction) * np.asarray(a.position) + fraction * np.asarray(b.position)
    qa = np.asarray(a.quaternion, dtype=np.float64)
    qb = np.asarray(b.quaternion, dtype=np.float64)
    if float(np.dot(qa, qb)) < 0.0:
        qb = -qb
    quat = (1.0 - fraction) * qa + fraction * qb
    quat /= float(np.linalg.norm(quat))
    return Pose(position=pos.tolist(), quaternion=quat.tolist())


def _r1_state(left: list[float], right: list[float], *, open_fingers: bool = True) -> dict[str, float]:
    state: dict[str, float] = {}
    for side, values in (("left", left), ("right", right)):
        for name, value in zip(arm_joints(side), values, strict=True):
            state[name] = value
    if open_fingers:
        state.update(R1_OPEN_FINGERS)
    return state


def _inprocess_gripper_tools(backend, integration: str, description: EnvironmentDescription) -> GripperTools:
    info = EpisodeInfo(
        episode_id="convex-hull-fixture",
        integration=integration,
        task="fixture",
        capabilities=["pose"],
        environment=description,
    )
    artifacts = Mock()
    artifacts.put_json.return_value = {"id": "fixture"}
    service = EnvironmentService(backend, info, artifacts)
    client = Mock(uncertain=False)
    client.record.return_value = {"state": backend.read_state().model_dump()}
    client.measure_state.side_effect = service.measure_state
    client.check_pose_path.side_effect = service.check_pose_path
    episode = Episode(client, service.info(), ".", artifacts=artifacts)
    tools = GripperTools(episode)
    tools._fixture_service = service  # type: ignore[attr-defined]
    return tools


class GeometryTests(unittest.TestCase):
    def test_box_separated_touching_and_overlapping_clearance(self):
        a = _make_box_shape("a", 0.5, 0.5, 0.5)
        b = _make_box_shape("b", 0.5, 0.5, 0.5)

        hit, dist = convex_hull_clearance(a, _EYE, (0.0, 0.0, 0.0), b, _EYE, (1.25, 0.0, 0.0), exact_distance=True)
        self.assertFalse(hit)
        self.assertAlmostEqual(dist, 0.25, places=6)

        hit_m, _ = convex_hull_clearance(a, _EYE, (0.0, 0.0, 0.0), b, _EYE, (1.25, 0.0, 0.0), margin_m=0.3)
        self.assertTrue(hit_m)
        hit_m_clear, _ = convex_hull_clearance(a, _EYE, (0.0, 0.0, 0.0), b, _EYE, (1.25, 0.0, 0.0), margin_m=0.2)
        self.assertFalse(hit_m_clear)

        hit_touch, dist_touch = convex_hull_clearance(
            a, _EYE, (0.0, 0.0, 0.0), b, _EYE, (1.0, 0.0, 0.0), exact_distance=True,
        )
        self.assertTrue(hit_touch)
        self.assertAlmostEqual(dist_touch, 0.0, places=5)

        hit_pen, dist_pen = convex_hull_clearance(
            a, _EYE, (0.0, 0.0, 0.0), b, _EYE, (0.7, 0.1, -0.05), exact_distance=True,
        )
        self.assertTrue(hit_pen)
        self.assertAlmostEqual(dist_pen, -0.3, places=5)

        # Diagonal separation between two axis-aligned boxes: vertex-to-vertex.
        hit_diag, dist_diag = convex_hull_clearance(
            a, _EYE, (0.0, 0.0, 0.0), b, _EYE, (1.3, 1.4, 0.0), exact_distance=True,
        )
        self.assertFalse(hit_diag)
        self.assertAlmostEqual(dist_diag, 0.5, places=6)

        # Rotated box corner pointing along +X reaches sqrt(2)/2 ~= 0.70710678.
        rz = _rot_z(math.pi / 4.0)
        hit_rot, dist_rot = convex_hull_clearance(
            a, rz, (0.0, 0.0, 0.0), b, _EYE, (1.5, 0.0, 0.0), exact_distance=True,
        )
        self.assertFalse(hit_rot)
        self.assertAlmostEqual(dist_rot, 1.0 - math.sqrt(0.5), places=5)

    def test_hill_climbing_support_matches_bruteforce_for_all_packaged_hulls(self):
        rng = np.random.default_rng(7)
        dirs = rng.normal(size=(40, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        for embodiment in supported_embodiments():
            bundle = load_convex_hull_bundle(embodiment)
            for hull in bundle.hulls:
                for d in dirs:
                    hint = int(rng.integers(len(hull.verts_py)))
                    pt, _ = hull.support_local(float(d[0]), float(d[1]), float(d[2]), hint)
                    got = pt[0] * d[0] + pt[1] * d[1] + pt[2] * d[2]
                    ref = float((hull.vertices @ d).max())
                    self.assertAlmostEqual(got, ref, places=10)


class BundleAndFailClosedTests(unittest.TestCase):
    def test_packaged_bundles_load_fast_and_expose_metadata(self):
        self.assertEqual(supported_embodiments(), ("openarm", "r1_lite"))
        _load_packaged_bundle.cache_clear()
        for embodiment in ("openarm", "r1_lite"):
            t0 = time.perf_counter()
            checker = CheckConvexHullCollision(embodiment)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(elapsed_ms, 200.0)
            self.assertEqual(checker.embodiment, embodiment)
            self.assertGreater(len(checker.bundle.hulls), 10)
            self.assertGreater(len(checker.bundle.check_pairs), 50)

    def test_invalid_embodiment_and_corrupt_or_missing_bundles_fail_explicitly(self):
        with self.assertRaises(ValueError):
            CheckConvexHullCollision("nonexistent_robot")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                CheckConvexHullCollision("r1_lite", bundle_path=root / "missing.npz")

            bad_zip = root / "corrupt.npz"
            bad_zip.write_bytes(b"not a valid npz file")
            with self.assertRaises(ValueError):
                CheckConvexHullCollision("r1_lite", bundle_path=bad_zip)

            incomplete = root / "incomplete.npz"
            np.savez(incomplete, format_version=np.array(BUNDLE_FORMAT_VERSION, dtype=np.int32))
            with self.assertRaises(ValueError):
                CheckConvexHullCollision("r1_lite", bundle_path=incomplete)

            # Copy packaged r1_lite bundle and mutate version / embodiment / finiteness.
            src = Path(__file__).resolve().parents[2] / "evoab/embody/convex_hulls/r1_lite.npz"
            with np.load(src, allow_pickle=False) as raw:
                payload = {k: raw[k].copy() for k in raw.files}

            wrong_ver = root / "wrong_version.npz"
            np.savez(wrong_ver, **{**payload, "format_version": np.array(99, dtype=np.int32)})
            with self.assertRaises(ValueError):
                CheckConvexHullCollision("r1_lite", bundle_path=wrong_ver)

            with self.assertRaises(ValueError):
                CheckConvexHullCollision("openarm", bundle_path=src)

            nan_verts = payload["hull_vertices"].copy()
            nan_verts[0, 0] = math.nan
            bad_nan = root / "nan_verts.npz"
            np.savez(bad_nan, **{**payload, "hull_vertices": nan_verts})
            with self.assertRaises(ValueError):
                CheckConvexHullCollision("r1_lite", bundle_path=bad_nan)

            # Invalid joint_types must be rejected.
            bad_jtypes = payload["joint_types"].copy()
            bad_jtypes[0] = 9
            bad_jt_path = root / "bad_jtypes.npz"
            np.savez(bad_jt_path, **{**payload, "joint_types": bad_jtypes})
            with self.assertRaises(ValueError):
                CheckConvexHullCollision("r1_lite", bundle_path=bad_jt_path)

            # Self-referencing mimic joint must be rejected.
            bad_mimic = payload["joint_mimic_index"].copy()
            bad_mimic[0] = 0
            bad_mimic_path = root / "bad_mimic.npz"
            np.savez(bad_mimic_path, **{**payload, "joint_mimic_index": bad_mimic})
            with self.assertRaises(ValueError):
                CheckConvexHullCollision("r1_lite", bundle_path=bad_mimic_path)

            # Non-topological joint order must be rejected (child before parent).
            rev = np.arange(len(payload["joint_names"]) - 1, -1, -1)
            bad_topo_path = root / "bad_topo.npz"
            topo_payload = dict(payload)
            for key in (
                "joint_names", "joint_types", "joint_parent_link", "joint_child_link",
                "joint_origin_xyz", "joint_origin_rot", "joint_axis", "joint_limits",
                "joint_defaults", "joint_mimic_index", "joint_mimic_multiplier", "joint_mimic_offset",
            ):
                topo_payload[key] = payload[key][rev]
            np.savez(bad_topo_path, **topo_payload)
            with self.assertRaises(ValueError):
                CheckConvexHullCollision("r1_lite", bundle_path=bad_topo_path)

            # Non-monotonic hull_adj_indptr must be rejected.
            bad_indptr = payload["hull_adj_indptr"].copy()
            bad_indptr[1] = bad_indptr[2] + 1
            bad_indptr_path = root / "bad_indptr.npz"
            np.savez(bad_indptr_path, **{**payload, "hull_adj_indptr": bad_indptr})
            with self.assertRaises(ValueError):
                CheckConvexHullCollision("r1_lite", bundle_path=bad_indptr_path)

            # Overwriting a custom bundle at the same path must invalidate the cache.
            mutable_path = root / "mutable.npz"
            np.savez(mutable_path, **{**payload, "source_revision": np.array("rev-1")})
            first = CheckConvexHullCollision("r1_lite", bundle_path=mutable_path)
            self.assertEqual(first.bundle.source_revision, "rev-1")
            np.savez(mutable_path, **{**payload, "source_revision": np.array("rev-2-longer")})
            second = CheckConvexHullCollision("r1_lite", bundle_path=mutable_path)
            self.assertEqual(second.bundle.source_revision, "rev-2-longer")

    def test_invalid_joint_states_and_missing_urdf_links_fail_explicitly(self):
        checker = CheckConvexHullCollision("r1_lite")
        with self.assertRaises(ValueError):
            checker.check_state({"unknown_joint": 0.0})
        with self.assertRaises(ValueError):
            checker.check_state({"left_arm_base_joint": 0.0})
        with self.assertRaises(ValueError):
            checker.check_state({"left_arm_joint1": math.nan})
        with self.assertRaises(ValueError):
            checker.check_segment({"left_arm_joint1": 0.0}, {"left_arm_joint1": math.inf})
        with self.assertRaises(ValueError):
            CheckConvexHullCollision("r1_lite", margin_m=-0.01)

        minimal_urdf = ET.fromstring(
            "<robot name='tiny'><link name='base_link'><collision><geometry><box size='0.1 0.1 0.1'/>"
            "</geometry></collision></link><link name='unmodeled_link'><collision><geometry>"
            "<box size='0.1 0.1 0.1'/></geometry></collision></link>"
            "<joint name='j' type='fixed'><parent link='base_link'/><child link='unmodeled_link'/></joint></robot>"
        )
        with self.assertRaises(ValueError):
            make_r1_collision(minimal_urdf, root_link="base_link")

    def test_kinematics_config_rejects_legacy_capsule_field(self):
        with self.assertRaises(ValueError):
            KinematicsConfig(
                urdf=Path("robot.urdf"),
                base_link="base_link",
                tip_links={"left": "left_gripper_link", "right": "right_gripper_link"},
                capsule_self_collision=True,  # type: ignore[call-arg]
            )
        cfg = KinematicsConfig(
            urdf=Path("robot.urdf"),
            base_link="base_link",
            tip_links={"left": "left_gripper_link", "right": "right_gripper_link"},
        )
        self.assertTrue(cfg.self_collision)
        self.assertIsNone(cfg.collision_bundle)

    @unittest.skipUnless(HAS_SCIPY, "scipy required for offline convex hull building")
    def test_offline_builder_round_trip_and_z_slicing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Dumbbell-shaped binary STL (wide bottom/top, narrow middle) sliced in Z.
            dumbbell = np.concatenate((
                _box_tris(0.20, 0.20, 0.05, z0=0.05),
                _box_tris(0.03, 0.03, 0.20, z0=0.30),
                _box_tris(0.20, 0.20, 0.05, z0=0.55),
            ))
            _write_binary_stl(root / "base.stl", dumbbell)
            _write_ascii_stl(root / "tip.stl", _box_tris(0.05, 0.05, 0.05, z0=0.0))
            urdf = root / "test.urdf"
            urdf.write_text(
                """<robot name="test_bot">
  <link name="base">
    <collision><geometry><mesh filename="base.stl"/></geometry></collision>
  </link>
  <link name="mid">
    <collision><geometry><cylinder radius="0.01" length="0.02"/></geometry></collision>
  </link>
  <link name="tip">
    <collision><geometry><mesh filename="tip.stl"/></geometry></collision>
  </link>
  <joint name="j1" type="prismatic">
    <parent link="base"/><child link="mid"/>
    <origin xyz="0.12 0 0.30"/>
    <axis xyz="0 1 0"/><limit lower="-1" upper="1"/>
  </joint>
  <joint name="j2" type="prismatic">
    <parent link="mid"/><child link="tip"/>
    <origin xyz="0 0 0"/>
    <axis xyz="1 0 0"/><limit lower="-1" upper="1"/>
  </joint>
</robot>""",
                encoding="utf-8",
            )
            bundle_path = root / "test_bot.npz"
            summary = build_bundle_from_urdf(
                embodiment="test_bot",
                urdf_path=urdf,
                output_path=bundle_path,
                source_name="unit_test",
                source_revision="0",
                z_cuts={"base": (0.10, 0.50)},
            )
            self.assertEqual(summary["hulls"], 5)  # 3 base slices + mid + tip
            checker = CheckConvexHullCollision("test_bot", bundle_path=bundle_path)
            # At x=0.12, z=0.30 the tip (half=0.05 -> x in [0.07, 0.17]) clears the narrow waist (x <= 0.03)!
            self.assertIsNone(checker.check_state({"j1": 0.0, "j2": 0.0}))
            clearance, pair = checker.min_clearance({"j1": 0.0, "j2": 0.0})
            self.assertEqual(pair, ("base", "tip"))
            self.assertAlmostEqual(clearance, 0.04, places=5)
            # Moving across the waist from y=-0.3 to y=+0.3 at x=0 hits midway with clear endpoints!
            self.assertIsNone(checker.check_state({"j1": -0.3, "j2": -0.12}))
            self.assertIsNone(checker.check_state({"j1": 0.3, "j2": -0.12}))
            hit = checker.check_segment({"j1": -0.3, "j2": -0.12}, {"j1": 0.3, "j2": -0.12})
            self.assertIsInstance(hit, ConvexHullCollision)
            assert hit is not None
            self.assertEqual(hit.links, ("base", "tip"))
            self.assertLessEqual(hit.clearance_m, 0.0)
            self.assertGreater(hit.segment_fraction, 0.0)
            self.assertLess(hit.segment_fraction, 1.0)


class R1LiteOfflineTests(unittest.TestCase):
    def test_nominal_poses_clear_open_and_closed(self):
        checker = CheckConvexHullCollision("r1_lite")
        self.assertIsNone(checker.check_state({}))
        self.assertIsNone(checker.check_state(R1_OPEN_FINGERS))
        self.assertIsNone(checker.check_state(_r1_state(R1_HOME["left"], R1_HOME["right"], open_fingers=False)))
        self.assertIsNone(checker.check_state(_r1_state(R1_HOME["left"], R1_HOME["right"], open_fingers=True)))

    def test_detects_same_arm_inter_arm_head_and_torso_collisions(self):
        checker = CheckConvexHullCollision("r1_lite")
        # 1. Same-arm fold at zero posture when wrist joint4 folds inward.
        same = checker.check_state({"left_arm_joint4": 0.6})
        self.assertIsNotNone(same)
        assert same is not None
        self.assertTrue(all(link.startswith("left_") for link in same.links))
        self.assertLess(same.clearance_m, 0.0)

        # 2. Inter-arm collision (both arms swing inward toward centerline).
        inter = checker.check_segment(
            _r1_state(R1_HOME["left"], R1_HOME["right"]),
            _r1_state([-1.1, 1.35, -1.35, 0.0, 0.0, 0.0], [1.1, 1.35, -1.35, 0.0, 0.0, 0.0]),
        )
        self.assertIsNotNone(inter)
        assert inter is not None
        self.assertTrue(any(l.startswith("left_") for l in inter.links))
        self.assertTrue(any(l.startswith("right_") for l in inter.links))
        self.assertLess(inter.clearance_m, 0.0)

        # 3. Intermediate inter-arm collision between two collision-free endpoints (right crosses held left).
        held_left = [-1.15, 1.35, -1.35, 0.0, 0.0, 0.0]
        r_above = [1.15, 0.65, -1.35, 0.0, 0.0, 0.0]
        r_below = [1.15, 2.05, -1.35, 0.0, 0.0, 0.0]
        self.assertIsNone(checker.check_state(_r1_state(held_left, r_above)))
        self.assertIsNone(checker.check_state(_r1_state(held_left, r_below)))
        mid_hit = checker.check_segment(_r1_state(held_left, r_above), _r1_state(held_left, r_below))
        self.assertIsNotNone(mid_hit)
        assert mid_hit is not None
        self.assertGreater(mid_hit.segment_fraction, 0.0)
        self.assertLess(mid_hit.segment_fraction, 1.0)

        # 4. Left arm/finger into head camera on upper torso.
        head = checker.check_segment(
            _r1_state(R1_HOME["left"], R1_HOME["right"]),
            _r1_state([-1.38, 1.15, -1.23, 0.2, 0.0, 0.0], R1_HOME["right"]),
        )
        self.assertIsNotNone(head)
        assert head is not None
        self.assertIn("camera_head_left_link", head.links)

        # 5. Torso fold into chassis base.
        torso = checker.check_state({"torso_joint2": -2.7})
        self.assertIsNotNone(torso)
        assert torso is not None
        self.assertIn("torso_link3", torso.links)

    def test_pose_path_ik_reports_self_collision_and_honors_flag(self):
        checker = CheckConvexHullCollision("r1_lite")
        # Minimal 2-arm stub using the real PosePathIK and real CheckConvexHullCollision.
        dummy = KinematicArm.from_reference(
            [0, 1, 2, 3, 4, 5], [[-3.5, 3.5]] * 6,
            [[0, 0, 0]] * 6, [[0, 0, 1]] * 6, [1, 0, 0], [1, 0, 0, 0],
        )
        dummy_r = KinematicArm.from_reference(
            [6, 7, 8, 9, 10, 11], [[-3.5, 3.5]] * 6,
            [[0, 0, 0]] * 6, [[0, 0, 1]] * 6, [1, 0, 0], [1, 0, 0, 0],
        )
        initial = np.array(R1_HOME["left"] + R1_HOME["right"], dtype=np.float64)
        target_l = np.array([-1.38, 1.15, -1.23, 0.2, 0.0, 0.0], dtype=np.float64)
        target_r = np.array(R1_HOME["right"], dtype=np.float64)
        ik = PosePathIK(initial, {"left": dummy, "right": dummy_r}, collision=checker)
        start_poses = {"left": Pose(position=[0.2, 0.3, 1.5], quaternion=[1, 0, 0, 0]),
                       "right": Pose(position=[0.2, -0.3, 1.5], quaternion=[1, 0, 0, 0])}
        waypoints = [{"left": Pose(position=[0.1, 0.1, 1.4], quaternion=[1, 0, 0, 0]),
                      "right": start_poses["right"]}]

        def fake_solve(side, pose, *, seed, waypoint_index=0):
            return target_l if side == "left" else target_r

        ik.solve = fake_solve  # type: ignore[method-assign]
        failure = ik.check_path(waypoints, initial, start_poses, held_joints=R1_OPEN_FINGERS)
        self.assertIsNotNone(failure)
        assert failure is not None
        self.assertEqual(failure.reason, "self_collision")
        self.assertEqual(failure.arm, "left")
        self.assertEqual(failure.waypoint_index, 0)
        self.assertIn("camera_head_left_link", failure.collision_links)
        self.assertLessEqual(failure.collision_clearance_m, 0.0)
        self.assertIsNone(
            ik.check_path(waypoints, initial, start_poses, check_self_collision=False, held_joints=R1_OPEN_FINGERS)
        )
        np.testing.assert_array_equal(initial, R1_HOME["left"] + R1_HOME["right"])


class OpenArmOfflineTests(unittest.TestCase):
    def test_nominal_poses_and_z_sliced_torso_are_collision_free(self):
        checker = CheckConvexHullCollision("openarm")
        self.assertIsNone(checker.check_state({}))
        self.assertIsNone(checker.check_state({
            "openarm_left_joint4": 0.0,
            "openarm_right_joint4": 0.0,
            "openarm_left_finger_joint1": math.pi / 4.0,
            "openarm_right_finger_joint1": -math.pi / 4.0,
        }))
        self.assertIsNone(checker.check_state({
            "openarm_left_joint4": 0.0,
            "openarm_right_joint4": 0.0,
            "openarm_left_joint3": 0.79,
        }))
        clr, _ = checker.min_clearance({})
        self.assertGreater(clr, 0.01)

    def test_detects_torso_inter_arm_and_same_arm_collisions(self):
        checker = CheckConvexHullCollision("openarm")
        # 1. Torso collision: swing hanging left arm inward across centerline into column.
        torso = checker.check_state({
            "openarm_left_joint4": 0.0,
            "openarm_left_joint2": 0.17,
        })
        self.assertIsNotNone(torso)
        assert torso is not None
        self.assertIn("openarm_body_link0", torso.links)

        # 2. Inter-arm collision: left arm rotates inward into right arm at home.
        inter = checker.check_segment({}, {"openarm_left_joint3": 0.85})
        self.assertIsNotNone(inter)
        assert inter is not None
        self.assertTrue(any(l.startswith("openarm_left_") for l in inter.links))
        self.assertTrue(any(l.startswith("openarm_right_") for l in inter.links))

        # 3. Same-arm collision (includes finger link ee_link2 vs base_link).
        q_same = [-0.529, -1.442, -1.223, 2.423, 1.466, -0.727, 1.396]
        same = checker.check_state({f"openarm_left_joint{i+1}": q_same[i] for i in range(7)})
        self.assertIsNotNone(same)
        assert same is not None
        self.assertTrue(all(l.startswith("openarm_left_") for l in same.links))

    def test_openarm_held_joints_validation_fails_closed(self):
        from evoab.embody.openarm.self_collision import validate_openarm_held_joints

        full = {
            **{f"openarm_right_joint{i+1}": 0.0 for i in range(7)},
            "openarm_left_finger_joint1": 0.0,
            "openarm_right_finger_joint1": 0.0,
        }
        self.assertEqual(validate_openarm_held_joints(("left",), full), full)
        # Empty dict, missing one held-arm joint, missing finger, non-mapping, bool, NaN all fail.
        with self.assertRaises(ValueError):
            validate_openarm_held_joints(("left",), {})
        with self.assertRaises(ValueError):
            validate_openarm_held_joints(("left",), None)
        with self.assertRaises(ValueError):
            validate_openarm_held_joints(("left",), ["not", "a", "mapping"])
        missing_arm = dict(full)
        missing_arm.pop("openarm_right_joint7")
        with self.assertRaises(ValueError):
            validate_openarm_held_joints(("left",), missing_arm)
        missing_finger = dict(full)
        missing_finger.pop("openarm_right_finger_joint1")
        with self.assertRaises(ValueError):
            validate_openarm_held_joints(("left",), missing_finger)
        with self.assertRaises(ValueError):
            validate_openarm_held_joints(("left",), {**full, "openarm_right_joint1": True})
        with self.assertRaises(ValueError):
            validate_openarm_held_joints(("left",), {**full, "openarm_right_joint1": math.nan})

        # Dual-arm active mode still requires both pinch finger joints.
        dual_fingers = {"openarm_left_finger_joint1": -0.2, "openarm_right_finger_joint1": -0.1}
        self.assertEqual(validate_openarm_held_joints(("left", "right"), dual_fingers), dual_fingers)
        with self.assertRaises(ValueError):
            validate_openarm_held_joints(("left", "right"), {"openarm_left_finger_joint1": -0.2})

    @unittest.skipUnless(HAS_OPENARM_IK, "RuboClaw robot_runtime.openarm_ik not on PYTHONPATH")
    def test_openarm_ik_and_tool_feasibility_integration(self):
        from robot_runtime.openarm_ik import arm as oa_arm, fk as oa_fk

        def pose_at(side: str, q: list[float]) -> Pose:
            p = oa_fk(side, q)
            return Pose(position=p[:3], quaternion=p[3:])

        lh = list(oa_arm("left").home)
        rh = list(oa_arm("right").home)
        full_joints = {
            **{f"openarm_left_joint{i+1}": lh[i] for i in range(7)},
            "openarm_left_finger_joint1": 0.0,
            **{f"openarm_right_joint{i+1}": rh[i] for i in range(7)},
            "openarm_right_finger_joint1": 0.0,
        }

        # Feasible small move for both sides with full measured held_joints.
        for side in ("left", "right"):
            home = list(oa_arm(side).home)
            goal = home.copy()
            goal[3] += 0.02
            failure = OpenArmKinematics(side).check_joint_pose_path(
                {side: home},
                [{side: pose_at(side, home)}, {side: pose_at(side, goal)}],
                held_joints=full_joints,
            )
            self.assertIsNone(failure)

        # Unreachable target retains ik_no_solution.
        failure_ik = OpenArmKinematics("right").check_joint_pose_path(
            {"right": rh},
            [{"right": Pose(position=(10.0, 0.0, 0.0), quaternion=(1.0, 0.0, 0.0, 0.0))}],
            held_joints=full_joints,
        )
        self.assertIsNotNone(failure_ik)
        assert failure_ik is not None
        self.assertEqual(failure_ik.reason, "ik_no_solution")

        # Adapter rejects missing or partial bimanual joint_positions (fail-closed) and rejects torso collision via tool.
        lp = oa_fk("left", lh)
        sample_full = {
            "joints": lh, "finger_rad": 0.0, "joint_positions": full_joints,
            "controller_ready": True, "pose": list(lp), "sim_time_ns": 100,
        }
        native = Mock(side_effect=lambda op, *a: {"sample": dict(sample_full), "joint_target": lh})
        adapter = OpenArmAdapter(native, "left", "fixture-run")
        tools = _inprocess_gripper_tools(adapter, "openarm_gazebo", adapter.description)
        self.addCleanup(tools._fixture_service.close)

        out = tools.check_move_feasibility(
            targets=[{"arm": "left", "pose": _pose6([0.10, 0.02, -0.20], lp[3:])}],
            max_steps=24,
        )
        self.assertFalse(out.extra["kinematically_feasible"])
        self.assertEqual(out.extra["failure"]["reason"], "self_collision")
        self.assertIn("openarm_body_link0", out.extra["failure"]["collision_links"])

        # Missing or partial joint_positions must fail explicitly rather than falling back to defaults.
        for bad_label, bad_map in (
            ("missing", None),
            ("empty", {}),
            ("partial_other_arm", {k: v for k, v in full_joints.items() if k != "openarm_right_joint4"}),
            ("missing_finger", {k: v for k, v in full_joints.items() if k != "openarm_right_finger_joint1"}),
        ):
            with self.subTest(bad_joint_positions=bad_label):
                sample_incomplete = dict(sample_full)
                if bad_map is None:
                    sample_incomplete.pop("joint_positions")
                else:
                    sample_incomplete["joint_positions"] = bad_map
                native_bad = Mock(side_effect=lambda op, *a: {"sample": dict(sample_incomplete), "joint_target": lh})
                adapter_bad = OpenArmAdapter(native_bad, "left", f"fixture-{bad_label}")
                tools_bad = _inprocess_gripper_tools(adapter_bad, "openarm_gazebo", adapter_bad.description)
                self.addCleanup(tools_bad._fixture_service.close)
                with self.assertRaises(RequestRejected):
                    tools_bad.check_move_feasibility(
                        targets=[{"arm": "left", "pose": _pose6(lp[:3], lp[3:])}],
                    )


class LatencyTests(unittest.TestCase):
    def test_warm_checks_are_far_below_500ms(self):
        oa = CheckConvexHullCollision("openarm")
        r1 = CheckConvexHullCollision("r1_lite")
        r1_h = _r1_state(R1_HOME["left"], R1_HOME["right"])
        t0 = time.perf_counter()
        for _ in range(50):
            oa.check_segment({}, {"openarm_left_joint1": 0.5, "openarm_left_joint4": 1.2})
            r1.check_segment(r1_h, _r1_state([0.4, 1.2, -1.1, 0.0, 0.4, 0.0], R1_HOME["right"]))
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
        self.assertLess(avg_ms, 50.0)


def run_r1_lite_live_mujoco(native_root: Path) -> dict:
    """Boot live R1 Lite MuJoCo HTTP service and run check_move_feasibility cases."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    url = f"http://127.0.0.1:{port}"
    repo_root = Path(__file__).resolve().parents[2]

    with tempfile.TemporaryDirectory(prefix="r1-hull-sim-") as tmp:
        out_dir = Path(tmp)
        log_path = out_dir / "server.log"
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                [
                    sys.executable, "-B", "-m", "evoab.embody.r1_lite.mujoco_sim",
                    "--native-root", str(native_root),
                    "--task", "stack_blocks",
                    "--seed", "0",
                    "--run-id", "convex-hull-sim",
                    "--output-dir", str(out_dir / "env"),
                    "--port", str(port),
                    "--pose-path-ik",
                ],
                cwd=str(repo_root),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                deadline = time.monotonic() + 45.0
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError(log_path.read_text(encoding="utf-8"))
                    try:
                        with urllib.request.urlopen(f"{url}/info", timeout=2.0) as resp:
                            if resp.status == 200:
                                break
                    except OSError:
                        if time.monotonic() > deadline:
                            raise TimeoutError("R1 Lite MuJoCo server did not start in time")
                        threading.Event().wait(0.2)

                client = EnvironmentClient(url)
                try:
                    info = client.connect()
                    artifacts = Mock()
                    artifacts.put_json.return_value = {"id": "live"}
                    episode = Episode(client, info, str(out_dir), artifacts=artifacts)
                    tools = GripperTools(episode)
                    before = client.measure_state().state

                    # Warm one call before latency distribution sampling.
                    lp = before.arms["left"].control_pose
                    cases = [
                        (
                            "r1_feasible_small_lift",
                            True,
                            {"targets": [{"arm": "left", "pose": _pose6(
                                [lp.position[0], lp.position[1], lp.position[2] + 0.03],
                                lp.quaternion,
                            )}]},
                        ),
                        (
                            "r1_inter_arm_fingers",
                            False,
                            {"targets": [
                                {"arm": "left", "pose": _pose6(
                                    [0.23, 0.0, 1.49],
                                    [math.sqrt(1.0 - 0.52269 ** 2), 0.0, 0.0, -0.52269],
                                )},
                                {"arm": "right", "pose": _pose6(
                                    [0.23, 0.0, 1.49],
                                    [math.sqrt(1.0 - 0.52269 ** 2), 0.0, 0.0, 0.52269],
                                )},
                            ], "max_steps": 24},
                        ),
                        (
                            "r1_arm_vs_head_camera",
                            False,
                            {"targets": [{"arm": "left", "pose": _pose6(
                                [0.1352, 0.10949, 1.44917],
                                [0.76993, 0.03711, 0.04496, -0.63545],
                            )}], "max_steps": 24},
                        ),
                    ]
                    records = []
                    for name, expect_ok, kwargs in cases:
                        t0 = time.perf_counter()
                        res = tools.check_move_feasibility(**kwargs)
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        extra = res.extra
                        assert extra["kinematically_feasible"] is expect_ok, (name, extra)
                        if not expect_ok:
                            assert extra["failure"]["reason"] == "self_collision", (name, extra)
                        assert elapsed_ms < 500.0, (name, elapsed_ms)
                        records.append({
                            "case": name,
                            "kinematically_feasible": extra["kinematically_feasible"],
                            "solved_waypoints": extra["solved_waypoints"],
                            "failure": extra.get("failure"),
                            "latency_ms": round(elapsed_ms, 2),
                        })

                    # Verify repeated end-to-end HTTP latency across 20 calls before moving.
                    timings = []
                    for _ in range(20):
                        t0 = time.perf_counter()
                        tools.check_move_feasibility(**cases[1][2])
                        timings.append((time.perf_counter() - t0) * 1000.0)

                    after = client.measure_state().state
                    assert after.state_version == before.state_version == 0
                    assert after.native_steps == before.native_steps == 0
                    for side in ARMS:
                        np.testing.assert_allclose(after.arms[side].joints, before.arms[side].joints, atol=1e-12)

                    # Move right arm near centerline and left arm partway inward via real move(),
                    # then verify single-arm preflight rejects left crossing into the held right arm.
                    tools.move(
                        targets=[{"arm": "right", "pose": _pose6(
                            [0.23, 0.0, 1.49],
                            [math.sqrt(1.0 - 0.52269 ** 2), 0.0, 0.0, 0.52269],
                        )}],
                        max_steps=24,
                    )
                    tools.move(
                        targets=[{"arm": "left", "pose": _pose6(
                            [0.23, 0.22, 1.49],
                            [math.sqrt(1.0 - 0.35 ** 2), 0.0, 0.0, -0.35],
                        )}],
                        max_steps=24,
                    )
                    parked = client.measure_state().state
                    assert parked.native_steps > 0
                    t0 = time.perf_counter()
                    held_res = tools.check_move_feasibility(
                        targets=[{"arm": "left", "pose": _pose6(
                            [0.23, -0.04, 1.49],
                            [math.sqrt(1.0 - 0.52269 ** 2), 0.0, 0.0, -0.52269],
                        )}],
                        max_steps=24,
                    )
                    held_ms = (time.perf_counter() - t0) * 1000.0
                    held_extra = held_res.extra
                    assert held_extra["kinematically_feasible"] is False, held_extra
                    assert held_extra["failure"]["reason"] == "self_collision", held_extra
                    assert held_ms < 500.0, held_ms
                    after_parked = client.measure_state().state
                    assert after_parked.state_version == parked.state_version
                    assert after_parked.native_steps == parked.native_steps
                    records.append({
                        "case": "r1_left_vs_held_right_after_move",
                        "kinematically_feasible": held_extra["kinematically_feasible"],
                        "solved_waypoints": held_extra["solved_waypoints"],
                        "failure": held_extra["failure"],
                        "latency_ms": round(held_ms, 2),
                    })

                    # Also verify same-arm self-fold through R1LiteWithPoseCheck from a collision-free folded start.
                    import mujoco
                    from evoab.embody.r1_lite.mujoco_sim import FINGER_TRAVEL, R1LiteWithPoseCheck

                    sim_fold = R1LiteWithPoseCheck(native_root / "galaxea_sim/assets/r1_lite", "fold", 0, 1200)
                    qs = [0.786, 0.857, -0.48, 0.811, 0.311, 1.271]
                    qe = [0.786, 0.857, -0.48, 1.111, 0.311, 1.271]
                    sim_fold.data.qpos[sim_fold.arms["left"].qpos] = qs
                    sim_fold.data.ctrl[sim_fold.arms["left"].drives] = qs
                    sim_fold.data.qpos[sim_fold.arms["left"].finger_qpos] = FINGER_TRAVEL
                    mujoco.mj_forward(sim_fold.model, sim_fold.data)
                    fold_goal = sim_fold.preflight.poses(
                        sim_fold.preflight.seed_from_joints({"left": qe, "right": R1_HOME["right"]})
                    )["left"]
                    fold_tools = _inprocess_gripper_tools(sim_fold, "r1_lite_mujoco", sim_fold.description)
                    try:
                        q_before = sim_fold.data.qpos.copy()
                        t0 = time.perf_counter()
                        fold_res = fold_tools.check_move_feasibility(
                            targets=[{"arm": "left", "pose": _pose6(fold_goal.position, fold_goal.quaternion)}],
                            max_steps=24,
                        )
                        fold_ms = (time.perf_counter() - t0) * 1000.0
                        np.testing.assert_array_equal(sim_fold.data.qpos, q_before)
                    finally:
                        fold_tools._fixture_service.close()
                    fold_extra = fold_res.extra
                    assert fold_extra["kinematically_feasible"] is False, fold_extra
                    assert fold_extra["failure"]["reason"] == "self_collision", fold_extra
                    assert all(lk.startswith("left_") for lk in fold_extra["failure"]["collision_links"]), fold_extra
                    records.append({
                        "case": "r1_same_arm_self_fold",
                        "kinematically_feasible": fold_extra["kinematically_feasible"],
                        "solved_waypoints": fold_extra["solved_waypoints"],
                        "failure": fold_extra["failure"],
                        "latency_ms": round(fold_ms, 2),
                    })
                    return {
                        "backend": "r1_lite_mujoco_http",
                        "read_only_verified": True,
                        "cases": records,
                        "e2e_http_latency_ms": {
                            "mean": round(statistics.mean(timings), 2),
                            "p95": round(sorted(timings)[int(0.95 * len(timings))], 2),
                            "max": round(max(timings), 2),
                        },
                    }
                finally:
                    client.close()
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def run_openarm_mujoco_sim(openarm_description: Path) -> dict:
    """Cross-check OpenArmAdapter + check_move_feasibility against MuJoCo v2.urdf."""
    import mujoco
    from robot_runtime.openarm_ik import fk as oa_fk

    urdf_path = openarm_description / "assets/robot/openarm_v2.0/urdf/example/v2.urdf"
    robot = ET.parse(urdf_path).getroot()
    assets: dict[str, bytes] = {}
    for mesh in robot.findall(".//mesh"):
        fn = mesh.attrib["filename"].replace("package://openarm_description/", "")
        if fn.endswith(".dae"):
            continue
        mesh.attrib["filename"] = fn
        assets[fn] = (openarm_description / fn).read_bytes()
    for link in robot.findall("link"):
        for vis in list(link.findall("visual")):
            link.remove(vis)
    ET.SubElement(ET.SubElement(robot, "mujoco"), "compiler", strippath="false", fusestatic="false")
    model = mujoco.MjSpec.from_string(ET.tostring(robot, encoding="unicode"), assets=assets).compile()
    data = mujoco.MjData(model)

    def set_sim(ql: list[float], qr: list[float], fl: float = 0.0, fr: float = 0.0) -> dict:
        data.qpos[:] = 0.0
        for i in range(7):
            data.qpos[model.jnt_qposadr[model.joint(f"openarm_left_joint{i+1}").id]] = ql[i]
            data.qpos[model.jnt_qposadr[model.joint(f"openarm_right_joint{i+1}").id]] = qr[i]
        for s, fval in (("left", fl), ("right", fr)):
            data.qpos[model.jnt_qposadr[model.joint(f"openarm_{s}_finger_joint1").id]] = fval
            data.qpos[model.jnt_qposadr[model.joint(f"openarm_{s}_finger_joint2").id]] = fval
        mujoco.mj_forward(model, data)
        body_id = model.body("openarm_left_ee_base_link").id
        pos = data.xpos[body_id] - np.array([0.0, 0.0, 0.698])
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, data.xmat[body_id])
        jmap = {
            **{f"openarm_left_joint{i+1}": float(ql[i]) for i in range(7)},
            "openarm_left_finger_joint1": float(fl),
            **{f"openarm_right_joint{i+1}": float(qr[i]) for i in range(7)},
            "openarm_right_finger_joint1": float(fr),
        }
        return {
            "joints": list(ql),
            "finger_rad": float(fl),
            "joint_positions": jmap,
            "controller_ready": True,
            "pose": [*pos.tolist(), *quat.tolist()],
            "sim_time_ns": int(round(data.time * 1e9)),
        }

    def run_case(name: str, ql_start: list[float], qr_start: list[float], target: Pose, expect_ok: bool, steps: int = 24) -> dict:
        snapshot = set_sim(ql_start, qr_start)
        before_q = data.qpos.copy()
        before_t = float(data.time)
        adapter = OpenArmAdapter(
            lambda op, *a: {"sample": dict(snapshot), "joint_target": list(ql_start)},
            "left",
            f"oa-{name}",
        )
        tools = _inprocess_gripper_tools(adapter, "openarm_gazebo", adapter.description)
        try:
            t0 = time.perf_counter()
            res = tools.check_move_feasibility(
                targets=[{"arm": "left", "pose": _pose6(target.position, target.quaternion)}],
                max_steps=steps,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            tools._fixture_service.close()
        np.testing.assert_array_equal(data.qpos, before_q)
        assert data.time == before_t
        extra = res.extra
        assert extra["kinematically_feasible"] is expect_ok, (name, extra)
        if not expect_ok:
            assert extra["failure"]["reason"] == "self_collision", (name, extra)
        assert elapsed_ms < 500.0, (name, elapsed_ms)
        return {
            "case": name,
            "kinematically_feasible": extra["kinematically_feasible"],
            "solved_waypoints": extra["solved_waypoints"],
            "failure": extra.get("failure"),
            "latency_ms": round(elapsed_ms, 2),
        }

    lp0 = oa_fk("left", OPENARM_HOME)
    p_lift = Pose(position=[lp0[0], lp0[1], lp0[2] + 0.04], quaternion=lp0[3:])
    p_torso = Pose(position=[0.10, 0.02, -0.20], quaternion=lp0[3:])
    p_inter_raw = oa_fk("left", [0.0, 0.0, 0.80, math.pi / 2.0, 0.0, 0.0, 0.0])
    p_inter = Pose(position=p_inter_raw[:3], quaternion=p_inter_raw[3:])
    q_fold_start = [-1.7, -2.038, 0.796, 2.398, 1.343, -0.097, 1.172]
    q_fold_end = [-1.7, -2.038, 0.796, 2.398, 1.343, -0.097, 1.422]
    p_fold_raw = oa_fk("left", q_fold_end)
    p_fold = Pose(position=p_fold_raw[:3], quaternion=p_fold_raw[3:])

    cases = [
        run_case("openarm_feasible_lift", OPENARM_HOME, OPENARM_HOME, p_lift, True, steps=24),
        run_case("openarm_arm_vs_torso", OPENARM_HOME, OPENARM_HOME, p_torso, False, steps=24),
        run_case("openarm_inter_arm", OPENARM_HOME, OPENARM_HOME, p_inter, False, steps=24),
        run_case("openarm_same_arm_fold", q_fold_start, OPENARM_HOME, p_fold, False, steps=24),
    ]
    return {
        "backend": "openarm_adapter_with_mujoco_v2_urdf",
        "read_only_verified": True,
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r1-native-root", type=Path, help="Pinned GalaxeaManipSim checkout for live MuJoCo checks")
    parser.add_argument("--openarm-description", type=Path,
                        help="Pinned openarm_description checkout for MuJoCo v2.urdf cross-checks")
    parser.add_argument("--report-json", type=Path, help="Optional file path to save simulation results JSON")
    args, remaining = parser.parse_known_args()

    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)

    report: dict = {}
    if args.r1_native_root is not None:
        if not HAS_MUJOCO:
            raise SystemExit("--r1-native-root requires mujoco in the active interpreter")
        report["r1_lite"] = run_r1_lite_live_mujoco(args.r1_native_root)
    if args.openarm_description is not None:
        if not (HAS_MUJOCO and HAS_OPENARM_IK):
            raise SystemExit("--openarm-description requires mujoco and robot_runtime.openarm_ik")
        report["openarm"] = run_openarm_mujoco_sim(args.openarm_description)
    if report:
        text = json.dumps(report, indent=2)
        print(text)
        if args.report_json is not None:
            args.report_json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
