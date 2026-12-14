"""Rest-pose validation for photo_to_pose.py.

Builds synthetic MediaPipe landmarks of a person standing in the exact
Genesis 8 rest pose (A-pose) and checks that photo_to_pose.compute_pose
returns ~0 degrees on every bone. If this fails, the frame math is wrong;
if it passes and a real photo still looks wrong in Daz, the rest-pose
assumption (or a rotation order) is what needs correcting.

Run:  python test_rest_pose.py
"""
import sys
import numpy as np

sys.path.insert(0, ".")
import photo_to_pose as p2p


def build_rest_landmarks():
    """Landmarks in the right-handed figure frame (origin: hip midpoint),
    then negated to MediaPipe world coords (left-handed: +X = person's
    left, +Y = down, +Z = into the screen)."""
    J = np.zeros((33, 3))
    # hips / shoulders
    J[p2p.LEFT_HIP] = (-0.095, 0.0, 0.0)
    J[p2p.RIGHT_HIP] = (0.095, 0.0, 0.0)
    J[p2p.LEFT_SHOULDER] = (-0.19, 0.50, 0.0)
    J[p2p.RIGHT_SHOULDER] = (0.19, 0.50, 0.0)
    # head
    J[p2p.LEFT_EAR] = (-0.08, 0.78, 0.0)
    J[p2p.RIGHT_EAR] = (0.08, 0.78, 0.0)
    J[p2p.NOSE] = (0.0, 0.78, 0.09)
    # arms: joints placed along the rest-pose bone directions
    for side, s in (("l", -1), ("r", 1)):
        sh = J[p2p.LEFT_SHOULDER if side == "l" else p2p.RIGHT_SHOULDER]
        el_i = p2p.LEFT_ELBOW if side == "l" else p2p.RIGHT_ELBOW
        wr_i = p2p.LEFT_WRIST if side == "l" else p2p.RIGHT_WRIST
        ix_i = p2p.LEFT_INDEX if side == "l" else p2p.RIGHT_INDEX
        pk_i = p2p.LEFT_PINKY if side == "l" else p2p.RIGHT_PINKY
        el = sh + 0.28 * p2p.rest_dir("%sShldr" % side)
        wr = el + 0.26 * p2p.rest_dir("%sForearm" % side)
        fg = wr + 0.17 * p2p.rest_dir("%sHand" % side)
        J[el_i], J[wr_i] = el, wr
        J[ix_i] = fg + np.array([0.0, 0.0, 0.02])
        J[pk_i] = fg + np.array([0.0, 0.0, -0.02])
    # legs
    for side in ("l", "r"):
        hip_i = p2p.LEFT_HIP if side == "l" else p2p.RIGHT_HIP
        kn_i = p2p.LEFT_KNEE if side == "l" else p2p.RIGHT_KNEE
        an_i = p2p.LEFT_ANKLE if side == "l" else p2p.RIGHT_ANKLE
        ft_i = p2p.LEFT_FOOT_INDEX if side == "l" else p2p.RIGHT_FOOT_INDEX
        he_i = p2p.LEFT_HEEL if side == "l" else p2p.RIGHT_HEEL
        kn = J[hip_i] + 0.42 * p2p.rest_dir("%sThigh" % side)
        an = kn + 0.40 * p2p.rest_dir("%sShin" % side)
        ft = an + 0.20 * p2p.rest_dir("%sFoot" % side)
        J[kn_i], J[an_i], J[ft_i] = kn, an, ft
        J[he_i] = an + np.array([0.0, -0.02, -0.05])
    # MediaPipe world coords are left-handed: negate everything.
    return -J


def main():
    pts = build_rest_landmarks()
    res = p2p.compute_pose(pts, [1.0] * 33)
    worst = 0.0
    print("Rest-pose check (all angles should be ~0):")
    for bone, ang in res.angles.items():
        m = float(np.max(np.abs(ang)))
        worst = max(worst, m)
        print("  %-13s x=%6.2f y=%6.2f z=%6.2f" % (bone, *ang))
    print("warnings:", res.warnings)
    print("frame check:", res.frame_check)
    print("worst |angle| = %.3f deg" % worst)
    assert worst < 2.0, "rest pose does not come back as zero!"
    print("REST-POSE TEST PASSED")


if __name__ == "__main__":
    main()
