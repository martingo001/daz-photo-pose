#!/usr/bin/env python3
"""
photo_to_pose.py — FREE pose-to-Daz prototype for Martin's TG comic.

Photo in  ->  MediaPipe Pose (BlazePose, 33 landmarks, 3D world coords)
          ->  joint rotations for a Genesis 8 Female rig
          ->  .duf pose preset out (load it in Daz Studio on the selected G8F)

FREE / open-source only: MediaPipe (Apache 2.0) + NumPy (BSD).
No paid product, no network calls at run time (the .task model file is
downloaded once and lives next to this script).

USAGE (on the PC):
    python photo_to_pose.py foto.jpg -o mi_pose.duf
    python photo_to_pose.py foto.jpg -o mi_pose.duf --model pose_landmarker_heavy.task

Then in Daz Studio: select the Genesis 8 Female figure, double-click the
.duf in the Content Library (or File > Open... and merge). The pose applies
to the selected figure only; it does not move the figure in the scene.

HOW IT WORKS (short version)
----------------------------
1. MediaPipe returns 33 landmarks in *world* coordinates (meters, origin
   at the midpoint of the hips).
2. A "figure frame" is built from the landmarks themselves, so nothing
   depends on which way MediaPipe points its axes:
       R = right_hip - left_hip   (the figure's right)
       U = shoulder_mid - hip_mid (up)
       F = R x U                  (forward, out of the chest)
   All joint positions are expressed in this (R, U, F) frame, which matches
   the Daz figure frame: +X = figure's right, +Y = up, +Z = front.
   Sanity check built in: the nose must sit *forward* of the ears
   (nose . F > 0); if not, the frame is mirrored and the script warns.
   (MediaPipe world landmarks are left-handed — +X is the person's left,
   +Y is down, +Z is into the screen — so the script negates all three
   components first. Verified on the test photo, 2026-12-10: hips->shoulders
   is (0,-1,0) in raw world coords and the nose is at -Z from the ears.)
3. For every bone, a 3D orientation frame is built from its segment
   direction (parent joint -> child joint, i.e. the bone's local +Y axis)
   plus a hint vector. The same construction is done for the Genesis 8
   rest pose (A-pose). The bone's local rotation is then
       Rot(b) = G_rest(b)^-1 . G_rest(parent) . G_obs(parent)^-1 . G_obs(b)
   and is written out as Euler angles in degrees, using each bone's own
   Daz rotation order.
4. The .duf is written in the exact structure Daz Studio expects for a
   pose preset (verified against the Diffeomorphic DAZ Importer source,
   export_tools/pose_preset.py + preset.py, which saves presets Daz loads):
       { "file_version": "0.6.0.0",
         "asset_info": { "id": ..., "type": "preset_pose", ... },
         "scene": { "animations": [
             { "url": "name://@selection/<bone>:?rotation/<x|y|z>/value",
               "keys": [[0, <degrees>]] }, ... ] } }
   The "name://@selection/..." URLs resolve against the figure selected
   in Daz when the preset is applied, so no figure path is hard-coded.

VERIFIED vs ASSUMED — read this before trusting the output
-----------------------------------------------------------
VERIFIED (from real sources, see README.md):
  * MediaPipe Pose: 33 landmarks, world coords in meters, origin at hip
    midpoint (Google AI Edge docs).
  * .duf pose preset structure above (Diffeomorphic import_daz source).
  * G8 bone names: hip, abdomenLower/Upper, chestLower/Upper, neckLower/
    Upper, head, l/rCollar, l/rShldr, l/rForearm, l/rHand, l/rThigh,
    l/rShin, l/rFoot (Daz rig + Diffeomorphic bone_data.py).
  * Rotation orders: collar YZX, shoulder YXZ, hand YXZ, thigh YZX,
    everything else XYZ (Diffeomorphic bone_data.py RotationModes, which
    mirrors the .dsf rotation_order values).
ASSUMED (not yet proven — the in-Daz test will confirm or correct):
  * Daz figure frame: +X figure's right, +Y up, +Z front.
  * G8 rest pose = A-pose with arms ~13 deg out from the body.
  * Left/right bone rest frames are symmetric (built with the same rule
    on both sides). If Daz mirrors some rest frames, a few rotations may
    come out with flipped signs — visible immediately in Daz, fixable by
    flipping the sign for that bone in BONE_ORDER below.
  * Euler convention: R = R_axis1 . R_axis2 . R_axis3 for order "123"
    (matches Blender's to_euler / Daz rotation-order semantics).
NOT TESTED IN DAZ STUDIO YET. This script has only been tested on this
machine: MediaPipe runs, the .duf parses as JSON and the angles are
plausible for the test photo. Loading it onto the real G8F protagonist
in Daz is the next step, on Martin's PC.

LIMITS (honest):
  * Hands: only wrist + finger-base landmarks exist, so fingers are left
    at rest and the hand simply continues the forearm (no palm-orientation
    estimate — the knuckle line is too noisy to use).
  * Twist (roll around a limb's own axis) is only partly captured; the
    frame hints estimate it, they do not measure it.
  * Front-facing / three-quarter photos work best. Side views, crossed
    arms, hands hidden behind the body, sitting poses and occluded joints
    give wrong or zeroed bones — fix by hand in Daz afterwards.
  * One person per photo (the largest/most confident detection is used).
  * No root translation is written: the figure stays where it is in the
    scene; only joint rotations are posed.
"""

import argparse
import json
import math
import os
import sys
from datetime import datetime

import numpy as np

# --------------------------------------------------------------------------
# MediaPipe landmark indices (Google AI Edge docs, Pose Landmarker)
# --------------------------------------------------------------------------
NOSE = 0
LEFT_EYE_INNER, LEFT_EYE, LEFT_EYE_OUTER = 1, 2, 3
RIGHT_EYE_INNER, RIGHT_EYE, RIGHT_EYE_OUTER = 4, 5, 6
LEFT_EAR, RIGHT_EAR = 7, 8
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_PINKY, RIGHT_PINKY = 17, 18
LEFT_INDEX, RIGHT_INDEX = 19, 20
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28
LEFT_HEEL, RIGHT_HEEL = 29, 30
LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX = 31, 32

# --------------------------------------------------------------------------
# Genesis 8 bone rotation orders (Diffeomorphic bone_data.py RotationModes;
# default XYZ is the Daz node default). Used when decomposing each bone's
# local rotation matrix into Euler angles for the .duf.
# --------------------------------------------------------------------------
BONE_ORDER = {
    "hip": "XYZ",
    "abdomenLower": "XYZ", "abdomenUpper": "XYZ",
    "chestLower": "XYZ", "chestUpper": "XYZ",
    "neckLower": "XYZ", "neckUpper": "XYZ", "head": "XYZ",
    "lCollar": "YZX", "rCollar": "YZX",
    "lShldr": "YXZ", "rShldr": "YXZ",
    "lForearm": "XYZ", "rForearm": "XYZ",
    "lHand": "YXZ", "rHand": "YXZ",
    "lThigh": "YZX", "rThigh": "YZX",
    "lShin": "XYZ", "rShin": "XYZ",
    "lFoot": "XYZ", "rFoot": "XYZ",
}

# Spine / neck split weights (how the total torso / neck bend is shared).
SPINE_WEIGHTS = [("abdomenLower", 0.15), ("abdomenUpper", 0.20),
                 ("chestLower", 0.30), ("chestUpper", 0.35)]
NECK_WEIGHTS = [("neckLower", 0.30), ("neckUpper", 0.30), ("head", 0.40)]

# Genesis 8 rest pose (A-pose) segment directions in the figure frame
# (+X = figure's right, +Y = up, +Z = front). Bone local +Y points from
# parent joint toward child joint.
ARM_OUT = 0.225  # sin(~13 deg): how far the arms hang out from the body


def rest_dir(bone):
    """Rest direction (unit vector) of a bone's +Y axis in figure space."""
    if bone in ("abdomenLower", "abdomenUpper", "chestLower", "chestUpper",
                "neckLower", "neckUpper", "head"):
        return np.array([0.0, 1.0, 0.0])
    if bone in ("lThigh", "rThigh", "lShin", "rShin"):
        return np.array([0.0, -1.0, 0.0])
    if bone in ("lFoot", "rFoot"):
        return np.array([0.0, -0.15, 0.99])
    if bone == "lCollar":
        return np.array([-0.98, 0.18, 0.0])
    if bone == "rCollar":
        return np.array([0.98, 0.18, 0.0])
    if bone in ("lShldr", "lForearm", "lHand"):
        return np.array([-ARM_OUT, -math.sqrt(1 - ARM_OUT ** 2), 0.0])
    if bone in ("rShldr", "rForearm", "rHand"):
        return np.array([ARM_OUT, -math.sqrt(1 - ARM_OUT ** 2), 0.0])
    if bone == "hip":
        return np.array([0.0, 1.0, 0.0])
    raise ValueError("unknown bone %s" % bone)


# Hint vectors used to fix the roll of each segment frame (the direction the
# frame is "facing"). Every bone uses figure-forward F: in the rest pose
# each parent bone's Z axis IS forward, so this mirrors the rule used for
# the observed frames (child roll follows the parent bone's Z axis).
def hint_for(bone, F, U):
    return F


# --------------------------------------------------------------------------
# Small rotation helpers (NumPy only)
# --------------------------------------------------------------------------
def norm(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def frame_from_y(y, hint, alt_hint):
    """Orthonormal basis (columns X, Y, Z) with Y = y and Z as close as
    possible to `hint` (the hint's component along Y is removed first).
    Right-handed: X = Y x Z. This makes the frame's Z point "forward"
    when the hint is the figure's forward direction, matching the Daz
    figure frame (X = figure's right, Y = up, Z = front)."""
    y = norm(y)
    z = hint - np.dot(hint, y) * y
    if np.linalg.norm(z) < 1e-6:
        z = alt_hint - np.dot(alt_hint, y) * y
    z = norm(z)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def mat_to_euler(R, order):
    """Rotation matrix -> Euler angles in degrees.

    Convention: R = R_axis1(a1) . R_axis2(a2) . R_axis3(a3), i.e. intrinsic
    rotations applied in the listed order (Blender/Daz rotation-order
    semantics). Only the orders used by the G8 rig are implemented.
    """
    if order == "XYZ":
        # R = Rx(x) Ry(y) Rz(z):  R02 = sin(y)
        y = math.asin(max(-1.0, min(1.0, R[0, 2])))
        if abs(math.cos(y)) > 1e-6:
            x = math.atan2(-R[1, 2], R[2, 2])
            z = math.atan2(-R[0, 1], R[0, 0])
        else:  # gimbal lock: fold z into x
            z = 0.0
            x = math.atan2(R[1, 0], R[1, 1])
        return np.degrees([x, y, z])
    if order == "YXZ":
        # R = Ry(y) Rx(x) Rz(z):  R12 = -sin(x)
        x = math.asin(max(-1.0, min(1.0, -R[1, 2])))
        if abs(math.cos(x)) > 1e-6:
            y = math.atan2(R[0, 2], R[2, 2])
            z = math.atan2(R[1, 0], R[1, 1])
        else:
            z = 0.0
            y = math.atan2(-R[2, 0], R[0, 0])
        return np.degrees([x, y, z])
    if order == "YZX":
        # R = Ry(y) Rz(z) Rx(x):  R10 = sin(z)
        z = math.asin(max(-1.0, min(1.0, R[1, 0])))
        if abs(math.cos(z)) > 1e-6:
            y = math.atan2(-R[2, 0], R[0, 0])
            x = math.atan2(-R[1, 2], R[1, 1])
        else:
            y = 0.0
            x = math.atan2(R[2, 1], -R[0, 1])
        return np.degrees([x, y, z])
    raise ValueError("unsupported rotation order %s" % order)


def euler_to_mat(angles_deg, order):
    """Inverse of mat_to_euler (used only by the built-in self-test).
    angles_deg is (x, y, z); R = R_order[0] . R_order[1] . R_order[2]."""
    vals = {"X": angles_deg[0], "Y": angles_deg[1], "Z": angles_deg[2]}
    mats = []
    for ax in order:
        ang = math.radians(vals[ax])
        c, s = math.cos(ang), math.sin(ang)
        if ax == "X":
            mats.append(np.array([[1, 0, 0], [0, c, -s], [0, s, c]]))
        elif ax == "Y":
            mats.append(np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]))
        else:
            mats.append(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))
    R = mats[0] @ mats[1] @ mats[2]
    return R


def rot_from_axis_angle(axis, angle):
    """Rotation matrix for a rotation of `angle` radians about `axis`."""
    axis = norm(axis)
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def frac_rotation(R, w):
    """R^w: same rotation axis, angle scaled by w (for splitting a bend
    across several spine/neck bones)."""
    cos_a = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    angle = math.acos(cos_a)
    if angle < 1e-9:
        return np.eye(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    axis = axis / (2 * math.sin(angle))
    return rot_from_axis_angle(axis, angle * w)


# --------------------------------------------------------------------------
# MediaPipe
# --------------------------------------------------------------------------
def detect_world_landmarks(image_path, model_path):
    import mediapipe as mp

    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    with PoseLandmarker.create_from_options(options) as landmarker:
        mp_image = mp.Image.create_from_file(image_path)
        result = landmarker.detect(mp_image)
    if not result.pose_world_landmarks:
        raise RuntimeError("No person detected in %s" % image_path)
    lm = result.pose_world_landmarks[0]
    vis = result.pose_landmarks[0] if result.pose_landmarks else None
    pts = np.array([[p.x, p.y, p.z] for p in lm], dtype=float)
    visibility = ([p.visibility for p in vis] if vis is not None
                  else [1.0] * len(lm))
    return pts, visibility


# --------------------------------------------------------------------------
# Pose -> G8 bone rotations
# --------------------------------------------------------------------------
class PoseResult:
    def __init__(self):
        self.angles = {}   # bone -> (x, y, z) degrees, in bone order
        self.warnings = []
        self.frame_check = {}
        self.G_obs = {}    # bone -> global orientation frame (observed)
        self.G_rest = {}   # bone -> global orientation frame (rest pose)
        self.parent = {}   # bone -> parent bone (None for hip)


def compute_pose(pts, visibility):
    """pts: (33, 3) world landmarks (meters). Returns PoseResult."""
    res = PoseResult()

    # --- handedness fix (VERIFIED on the test photo, 2026-12-10) ---------
    # MediaPipe world landmarks are LEFT-handed: +X = the person's left
    # (= image right), +Y = DOWN, +Z = INTO the screen (away from the
    # camera). Evidence from the test photo: hips->shoulders is (0,-1,0),
    # left shoulder is at +X, and the nose sits at -Z relative to the ears
    # (i.e. toward the camera). Negating all three components re-expresses
    # the same points in a right-handed frame: +X = person's right,
    # +Y = up, +Z = forward (toward the camera) — the Daz figure frame.
    pts = -np.asarray(pts, dtype=float)

    def P(i):
        return pts[i]

    def mid(a, b):
        return (pts[a] + pts[b]) / 2.0

    def visible(i, thresh=0.5):
        return visibility[i] >= thresh

    # --- repair depth of occluded joints ---------------------------------
    # A joint MediaPipe cannot see (visibility < 0.5) usually still has a
    # good image-plane position but an unreliable depth (z). Replace its z
    # with the z of the nearest trusted joint (in x,y); the bone direction
    # then stays in the body plane instead of flying backwards. Joints
    # with visibility < 0.2 are treated as missing and zero their bones.
    pts = pts.copy()
    trusted = [i for i in range(33) if visibility[i] >= 0.5]
    for i in range(33):
        if 0.2 <= visibility[i] < 0.5 and trusted:
            j = min(trusted,
                    key=lambda k: (pts[i, 0] - pts[k, 0]) ** 2
                    + (pts[i, 1] - pts[k, 1]) ** 2)
            pts[i, 2] = pts[j, 2]
            res.warnings.append(
                "landmark %d repaired: low visibility (%.2f), depth taken "
                "from landmark %d" % (i, visibility[i], j))

    # --- figure frame, built from the landmarks themselves ---------------
    hip_mid = mid(LEFT_HIP, RIGHT_HIP)
    shoulder_mid = mid(LEFT_SHOULDER, RIGHT_SHOULDER)
    R_axis = norm(P(RIGHT_HIP) - P(LEFT_HIP))   # figure's right
    U_axis = norm(shoulder_mid - hip_mid)       # up
    F_axis = norm(np.cross(R_axis, U_axis))      # forward, out of the chest
    # re-orthogonalise: R could be slightly off-perpendicular to U
    R_axis = norm(np.cross(U_axis, F_axis))
    basis = np.column_stack([R_axis, U_axis, F_axis])  # world -> figure frame

    def to_fig(v):
        return basis.T @ v

    # sanity: nose must be forward of the ears (else the frame is mirrored)
    nose_fwd = float(np.dot(to_fig(P(NOSE) - mid(LEFT_EAR, RIGHT_EAR)),
                            np.array([0.0, 0.0, 1.0])))
    res.frame_check = {
        "up_axis_world": [round(float(x), 3) for x in U_axis],
        "nose_forward_of_ears_m": round(nose_fwd, 3),
    }
    if nose_fwd < 0:
        res.warnings.append(
            "WARNING: nose is BEHIND the ear plane (%.3f m) — the figure "
            "frame looks mirrored; left/right may be swapped. Check the "
            "photo (selfie cameras mirror!) and re-run with --mirror."
            % nose_fwd)

    # --- joint positions in figure frame (origin: hip midpoint) ----------
    J = {}
    for i in range(33):
        J[i] = to_fig(P(i) - hip_mid)
    J["shoulder_mid"] = to_fig(shoulder_mid - hip_mid)
    J["hip_mid"] = np.zeros(3)
    J["head_center"] = (J[LEFT_EAR] + J[RIGHT_EAR]) / 2.0
    # Collar origin (chest top): on the spine, below the shoulder line by
    # exactly the amount that makes a neutral pose match the rest collar
    # direction (which rises asin(0.18) ~ 10.4 deg): drop = half shoulder
    # width * tan(10.4 deg). This keeps collar ~0 / shoulder ~0 for a
    # neutral pose whatever the person's proportions (see test_rest_pose.py).
    _spine = norm(J["shoulder_mid"] - J["hip_mid"])
    _half_w = 0.5 * np.linalg.norm(J[LEFT_SHOULDER] - J[RIGHT_SHOULDER])
    J["chest_top"] = (J["shoulder_mid"]
                      - _half_w * (0.18 / 0.98) * _spine)
    # neck base: between shoulder line and head centre
    J["neck_base"] = J["shoulder_mid"] + 0.30 * (J["head_center"]
                                                 - J["shoulder_mid"])

    # --- global orientation frames ---------------------------------------
    # Rest frames: same construction from the rest-pose directions.
    Fv, Uv = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])

    def rest_frame(bone):
        return frame_from_y(rest_dir(bone), Fv, Uv)

    def obs_frame(direction, bone):
        return frame_from_y(direction, Fv, Uv)

    # pelvis frame: Y = spine direction, forward = hip_line x spine
    # (right-handed: right x up = forward). Same for the chest, using the
    # shoulder line. Both frames then equal the figure frame for a neutral
    # upright pose, and their difference is the real torso twist/bend.
    spine_dir = norm(J["shoulder_mid"] - J["hip_mid"])
    hip_line = norm(J[RIGHT_HIP] - J[LEFT_HIP])
    shoulder_line = norm(J[RIGHT_SHOULDER] - J[LEFT_SHOULDER])
    P_obs = frame_from_y(spine_dir,
                         norm(np.cross(hip_line, spine_dir)), Fv)
    S_obs = frame_from_y(spine_dir,
                         norm(np.cross(shoulder_line, spine_dir)), Fv)

    # global orientations of every bone (observed)
    G_obs = {"hip": P_obs}
    # spine: interpolate pelvis -> chest with the split weights
    R_torso = P_obs.T @ S_obs
    cum, G = 0.0, P_obs
    for bone, w in SPINE_WEIGHTS:
        cum += w
        G = P_obs @ frac_rotation(R_torso, cum)
        G_obs[bone] = G
    chest = G_obs["chestUpper"]
    # neck/head: total head-vs-chest rotation, split over neck bones + head
    head_dir = norm(J["head_center"] - J["neck_base"])
    H_obs = frame_from_y(head_dir, Fv, Uv)
    R_neck = chest.T @ H_obs
    cum, G = 0.0, chest
    for bone, w in NECK_WEIGHTS:
        cum += w
        G = chest @ frac_rotation(R_neck, cum)
        G_obs[bone] = G

    def limb(side, sh, el, wr, hip_i, knee_i, ankle_i, foot_i,
             collar, shldr, forearm, hand, thigh, shin, foot):
        # Each child bone's frame uses its PARENT bone's Z axis as the hint,
        # so the frame's roll follows the parent: a hinge joint (elbow,
        # knee, ankle) then bends on a single Euler axis instead of
        # splitting across two. The rest frames mirror this rule (a parent
        # at rest has Z = figure-forward, so the rest hints are all F).
        # collar: chest -> shoulder
        cdir = norm(J[sh] - J["chest_top"])
        G_obs[collar] = obs_frame(cdir, collar)
        # upper arm: shoulder -> elbow
        G_obs[shldr] = obs_frame(norm(J[el] - J[sh]), shldr)
        # forearm: elbow -> wrist, roll follows the upper arm
        G_obs[forearm] = frame_from_y(norm(J[wr] - J[el]),
                                      G_obs[shldr][:, 2], Fv)
        # hand: wrist -> finger bases, roll follows the forearm. The
        # knuckle line is too noisy to estimate palm orientation, so the
        # hand simply continues the forearm (fingers are posed by hand
        # in Daz anyway).
        finger_mid = (J[LEFT_INDEX if side == "l" else RIGHT_INDEX]
                      + J[LEFT_PINKY if side == "l" else RIGHT_PINKY]) / 2.0
        G_obs[hand] = frame_from_y(norm(finger_mid - J[wr]),
                                   G_obs[forearm][:, 2], Fv)
        # thigh: hip -> knee
        G_obs[thigh] = obs_frame(norm(J[knee_i] - J[hip_i]), thigh)
        # shin: knee -> ankle, roll follows the thigh
        G_obs[shin] = frame_from_y(norm(J[ankle_i] - J[knee_i]),
                                   G_obs[thigh][:, 2], Fv)
        # foot: ankle -> foot index, roll follows the shin
        G_obs[foot] = frame_from_y(norm(J[foot_i] - J[ankle_i]),
                                   G_obs[shin][:, 2], Fv)

    limb("l", LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST,
         LEFT_HIP, LEFT_KNEE, LEFT_ANKLE, LEFT_FOOT_INDEX,
         "lCollar", "lShldr", "lForearm", "lHand",
         "lThigh", "lShin", "lFoot")
    limb("r", RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST,
         RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE, RIGHT_FOOT_INDEX,
         "rCollar", "rShldr", "rForearm", "rHand",
         "rThigh", "rShin", "rFoot")

    # parent of each bone in the G8 hierarchy
    PARENT = {
        "hip": None,
        "abdomenLower": "hip", "abdomenUpper": "abdomenLower",
        "chestLower": "abdomenUpper", "chestUpper": "chestLower",
        "neckLower": "chestUpper", "neckUpper": "neckLower",
        "head": "neckUpper",
        "lCollar": "chestUpper", "rCollar": "chestUpper",
        "lShldr": "lCollar", "rShldr": "rCollar",
        "lForearm": "lShldr", "rForearm": "rShldr",
        "lHand": "lForearm", "rHand": "rForearm",
        "lThigh": "hip", "rThigh": "hip",
        "lShin": "lThigh", "rShin": "rThigh",
        "lFoot": "lShin", "rFoot": "rShin",
    }

    # local rotation of each bone (relative to its rest pose)
    for bone in BONE_ORDER:
        parent = PARENT[bone]
        Gr_b = rest_frame(bone)
        if parent is None:
            Gr_p = np.eye(3)
            Go_p = np.eye(3)
        else:
            Gr_p = rest_frame(parent)
            Go_p = G_obs[parent]
        Rot = Gr_b.T @ Gr_p @ Go_p.T @ G_obs[bone]
        res.angles[bone] = mat_to_euler(Rot, BONE_ORDER[bone])
    res.G_obs = dict(G_obs)
    res.G_rest = {b: rest_frame(b) for b in BONE_ORDER}
    res.parent = dict(PARENT)

    # low-visibility joints -> zero that limb's bones, warn. Joints with
    # visibility in [0.2, 0.5) were depth-repaired above and are used.
    def check_chain(name, indices, bones):
        bad = [i for i in indices if visibility[i] < 0.2]
        if bad:
            for b in bones:
                res.angles[b] = np.zeros(3)
            res.warnings.append(
                "%s: landmarks %s missing (visibility < 0.2) — %s zeroed, "
                "pose by hand in Daz." % (name, bad, ", ".join(bones)))

    check_chain("left arm", [LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST],
                ["lShldr", "lForearm", "lHand"])
    check_chain("right arm", [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST],
                ["rShldr", "rForearm", "rHand"])
    check_chain("left leg", [LEFT_HIP, LEFT_KNEE, LEFT_ANKLE],
                ["lThigh", "lShin", "lFoot"])
    check_chain("right leg", [RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE],
                ["rThigh", "rShin", "rFoot"])
    return res


# --------------------------------------------------------------------------
# .duf writer (pose preset)
# --------------------------------------------------------------------------
def write_duf(angles, out_path, author="Pepe (photo_to_pose.py)"):
    anims = []
    for bone, (x, y, z) in angles.items():
        for axis, val in (("x", x), ("y", y), ("z", z)):
            if abs(val) < 0.05:      # skip ~zero channels (smaller file)
                continue
            anims.append({
                "url": "name://@selection/%s:?rotation/%s/value" % (bone, axis),
                "keys": [[0, round(float(val), 3)]],
            })
    struct = {
        "file_version": "0.6.0.0",
        "asset_info": {
            "id": os.path.abspath(out_path).replace(os.sep, "/"),
            "type": "preset_pose",
            "contributor": {"author": author, "email": "", "website": ""},
            "modified": str(datetime.now()),
        },
        "scene": {"animations": anims},
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(struct, f, indent=4)
    return len(anims)


# --------------------------------------------------------------------------
# Self-test for the Euler converters (run with --self-test)
# --------------------------------------------------------------------------
def self_test():
    rng = np.random.default_rng(0)
    for order in ("XYZ", "YXZ", "YZX"):
        for _ in range(200):
            ang = rng.uniform(-170, 170, size=3)
            R = euler_to_mat(ang, order)
            back = mat_to_euler(R, order)
            R2 = euler_to_mat(back, order)
            err = float(np.max(np.abs(R - R2)))
            assert err < 1e-9, (order, ang, back, err)
    print("self-test OK: euler <-> matrix round-trips for XYZ/YXZ/YZX")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image", nargs="?", help="input photo (jpg/png)")
    ap.add_argument("-o", "--output", default=None,
                    help="output .duf pose file")
    ap.add_argument("--model", default=None,
                    help="pose_landmarker .task file "
                         "(default: next to this script)")
    ap.add_argument("--mirror", action="store_true",
                    help="mirror left/right (use for mirrored selfies)")
    ap.add_argument("--self-test", action="store_true",
                    help="verify the Euler converters and exit")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0
    if not args.image:
        ap.error("an input photo is required")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    model = args.model or os.path.join(script_dir,
                                       "pose_landmarker_full.task")
    if not os.path.exists(model):
        print("Model file not found: %s\nDownload it once from:\n"
              "  https://storage.googleapis.com/mediapipe-models/"
              "pose_landmarker/pose_landmarker_full/float16/1/"
              "pose_landmarker_full.task" % model, file=sys.stderr)
        return 2
    out = args.output or (os.path.splitext(args.image)[0] + ".duf")

    pts, visibility = detect_world_landmarks(args.image, model)
    if args.mirror:  # swap left/right landmark indices
        swap = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12),
                (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
                (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
        pts = pts.copy()
        for a, b in swap:
            pts[[a, b]] = pts[[b, a]]
        visibility = list(visibility)
        for a, b in swap:
            visibility[a], visibility[b] = visibility[b], visibility[a]
    res = compute_pose(pts, visibility)

    n = write_duf(res.angles, out)
    print("Pose detected. Wrote %s (%d rotation channels)" % (out, n))
    print("Frame check: up_axis_world=%s  nose_forward_of_ears=%.3f m"
          % (res.frame_check["up_axis_world"],
             res.frame_check["nose_forward_of_ears_m"]))
    for w in res.warnings:
        print(w)
    print("\nBone rotations (degrees, in each bone's Daz rotation order):")
    for bone in BONE_ORDER:
        x, y, z = res.angles[bone]
        print("  %-13s [%s]  x=%7.2f  y=%7.2f  z=%7.2f"
              % (bone, BONE_ORDER[bone], x, y, z))
    print("\nLoad in Daz Studio: select the Genesis 8 Female figure, then "
          "open/double-click %s" % os.path.basename(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
