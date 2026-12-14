# Examples

Workflow used in production for an independent 3D comic:

1. Take or find a reference photo of the pose you need.
2. Run `python photo_to_pose.py reference.jpg -o panel_pose.duf`.
3. In Daz Studio, select Genesis 8 Female and open `panel_pose.duf`
   with Merge.
4. Fine-tune hands and head by hand; render the panel.

Tips:
- Full-body photos with visible joints work best.
- Avoid heavy occlusion (arms behind the torso, cropped legs).
- A plain background improves landmark detection.
