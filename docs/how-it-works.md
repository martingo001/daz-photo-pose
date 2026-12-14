# How it works

1. **Detection.** MediaPipe Pose Landmarker returns 33 3D body landmarks
   from a single reference photo, running locally.
2. **Bone directions.** Landmark pairs define each bone's direction in
   camera space; parent-relative rotations are computed per joint.
3. **Axis conversion.** Rotations are expressed in Daz Studio's axis
   conventions for Genesis 8 Female (bend / twist / side-side), with
   joint limits respected where known.
4. **Pose preset.** The result is written as a native `.duf` pose preset
   with 51 rotation channels. Applying it in Daz Studio poses the
   selected figure in place.

Known limitations: single-photo depth is estimated, fingers are not yet
mapped, and extreme foreshortening reduces fidelity. The SAM 3D Body
bridge (`sam3d_to_duf.py`) exists for higher-fidelity extraction when a
BVH is available.
