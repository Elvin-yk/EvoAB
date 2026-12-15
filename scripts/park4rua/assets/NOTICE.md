# Bundled OpenArm 2.0 Minimal Collision Assets

This directory contains the minimal physics-collision subset (1.25 MB total) of
OpenArm 2.0 and Enactic OpenArm pinch-gripper assets required to run headless
MuJoCo Park4RUA training and verification directly after cloning `feat/park4rua`
without external host paths.

## Contents and Attribution

- `openarm_v2.0/urdf/example/v2.urdf` and `openarm_v2.0/meshes/{arm,body}/collision/*.stl`:
  OpenArm 2.0 kinematic URDF and arm/torso collision meshes (visual-only 7.77 MB
  `body_link0.stl` omitted; all physics collision geoms preserved verbatim).
- `openarm_description/assets/end_effector/pinch_gripper/meshes/collision/**`:
  Convex collision meshes from upstream `enactic/openarm_description`
  (commit `e36b9fda795ecaad8c0ef8c71a34f2fd4dd9f532`, see
  `openarm_description/LICENSE.txt`).

Override with a full local checkout at any time by setting `OPENARM_ASSETS_ROOT`
or passing `--assets-root`.
