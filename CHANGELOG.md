# Changelog

## 0.1.0 — 2026-12-14
- Initial public release.
- `photo_to_pose.py`: photo → MediaPipe 3D landmarks → Genesis 8 Female
  `.duf` pose preset (51 rotation channels), fully offline.
- `sam3d_to_duf.py`: bridge from SAM 3D Body BVH output to the same
  `.duf` writer.
- Regression tests: exact A-pose returns 0 degrees; forward kinematics
  reproduces reference landmarks.
- MIT license.
