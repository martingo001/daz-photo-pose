# Genesis 8 axis map (verified in Daz Studio)

Verified empirically on a Genesis 8 Female figure in Daz Studio 4.24/6.26
(December 2026) by applying test rotations bone by bone and reading back
the viewport. This is the map the bridge code relies on; Daz's axis
conventions are not documented per bone, and guessing them is why the
first version of this tool left forearms straight.

## Arms

| Bone | Bend (flexion) | Twist | Side-side |
|---|---|---|---|
| Shoulder (lShldrBend) | X locked near 0 | — | Z: raising the arm sideways. Left arm positive Z raises, right arm negative Z raises |
| Forearm (lForearmBend) | **Y, not X.** Negative Y flexes the elbow on the left; mirrored sign on the right | — | — |
| Hand | X bends wrist | Y twists | Z side-side |

Key lesson: the elbow does **not** bend on X. A bridge that writes elbow
flexion into the X channel produces a pose where upper arms move but
forearms stay rigid — the single most visible failure mode.

## Legs

| Bone | Bend | Side-side | Twist |
|---|---|---|---|
| Thigh (lThighBend) | X: negative swings leg forward | Z: positive abducts left leg, mirrored on right | Y |
| Shin (lShin) | X: positive bends the knee backward | — | — |
| Foot | X: dorsiflexion | — | Y/Z small |

## Spine and head

| Bone | Bend | Twist | Side-side |
|---|---|---|---|
| Abdomen / Chest | X forward/back | Y twist | Z lateral |
| Neck / Head | X nod | Y turn | Z tilt |

## Signs and mirroring

- Left and right limbs mirror on Z (side-side) and on forearm Y.
- Always verify a new target figure (G8M, G9) with a one-bone test pose
  before trusting this table: apply 45 degrees on one channel, screenshot,
  compare.

## Pending

- Apply this map inside `photo_to_pose.py` / `sam3d_to_duf.py` (currently
  documented here, partially encoded).
- Verify Genesis 8 Male and Genesis 9 with the same one-bone test.
