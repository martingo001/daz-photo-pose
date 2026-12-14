# daz-photo-pose

Free, local, open-source tool that converts a reference photo into a
Daz Studio pose file (`.duf`) for Genesis 8 Female — no cloud, no
subscription, no paid pose generators.

Built for independent 3D comic artists who pose characters from photo
references and cannot afford commercial AI pose tools.

## How it works

1. MediaPipe Pose Landmarker (Apache 2.0) detects 33 3D body landmarks
   from a single photo, fully offline.
2. `photo_to_pose.py` converts landmark geometry into per-bone rotations
   in Daz's axis conventions.
3. The result is written as a native `.duf` pose preset (51 rotation
   channels) that applies directly to Genesis 8 Female in Daz Studio.
4. `sam3d_to_duf.py` bridges SAM 3D Body BVH output into the same
   `.duf` writer for higher-fidelity extraction.

## Usage

```powershell
pip install mediapipe numpy
# Download the model once (~9 MB) into this folder:
# https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task
python photo_to_pose.py photo.jpg -o my_pose.duf
```

In Daz Studio, select Genesis 8 Female and open `my_pose.duf`
(File > Open with Merge). The pose applies in place.

## Tests

- `test_rest_pose.py` — a synthetic exact A-pose must return 0 degrees.
- `test_fk.py` — forward kinematics of the generated pose must
  reproduce the reference photo landmarks.

## Roadmap

- Genesis 8 Male / Genesis 9 targets
- Finger pose mapping
- Batch conversion for comic panel workflows

## License

MIT. MediaPipe is Apache 2.0; NumPy is BSD.
