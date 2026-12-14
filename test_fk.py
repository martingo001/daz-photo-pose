"""Forward-kinematics check for photo_to_pose.py.

Loads the angles actually written in test_pose.duf, applies them to the
Genesis 8 rest pose (chaining parent -> child with each bone's rest
offset, exactly as Daz Studio composes rotations), and compares the
resulting bone directions with the directions MediaPipe measured in
test_photo.jpg. If they match, the .duf file itself — Euler orders,
signs, rounding, dropped near-zero channels — reproduces the photo's
pose. This is the strongest check possible without Daz Studio.

Run:  LD_LIBRARY_PATH=/usr/local/lib python test_fk.py
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
import photo_to_pose as p2p


def angles_from_duf(path):
    d = json.load(open(path))
    ang = {b: np.zeros(3) for b in p2p.BONE_ORDER}
    ax = {"x": 0, "y": 1, "z": 2}
    for a in d["scene"]["animations"]:
        url = a["url"]  # name://@selection/<bone>:?rotation/<axis>/value
        parts = url.split("/")
        bone = parts[3].split(":")[0]
        axis = parts[4]
        ang[bone][ax[axis]] = a["keys"][0][1]
    return ang


def main():
    pts, vis = p2p.detect_world_landmarks("test_photo.jpg",
                                          "pose_landmarker_full.task")
    res = p2p.compute_pose(pts, vis)
    ang = angles_from_duf("test_pose.duf")

    # Forward kinematics from the .duf angles, starting at the rest pose.
    G = {}
    worst_dir, worst_mat = 0.0, 0.0
    print("FK check: .duf angles applied to rest pose vs MediaPipe:")
    for bone in p2p.BONE_ORDER:
        parent = res.parent[bone]
        Gr_b = res.G_rest[bone]
        Gr_p = res.G_rest[parent] if parent else np.eye(3)
        Go_p = G[parent] if parent else np.eye(3)
        G[bone] = Go_p @ (Gr_p.T @ Gr_b) @ p2p.euler_to_mat(
            ang[bone], p2p.BONE_ORDER[bone])
        # compare bone +Y direction (the segment direction) and full frame
        d_fk = G[bone] @ np.array([0.0, 1.0, 0.0])
        d_obs = res.G_obs[bone] @ np.array([0.0, 1.0, 0.0])
        err_dir = float(np.degrees(np.arccos(
            np.clip(np.dot(d_fk, d_obs), -1, 1))))
        err_mat = float(np.max(np.abs(G[bone] - res.G_obs[bone])))
        worst_dir = max(worst_dir, err_dir)
        worst_mat = max(worst_mat, err_mat)
        print("  %-13s direction error %6.2f deg   frame max |d| %.4f"
              % (bone, err_dir, err_mat))
    print("worst direction error: %.2f deg" % worst_dir)
    assert worst_dir < 1.0, "FK does not reproduce the observed pose!"
    print("FK TEST PASSED: the .duf reproduces the photo's pose")


if __name__ == "__main__":
    main()
