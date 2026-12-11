"""Overlay a MediaPipe pose skeleton on a send video.

Usage: python scripts/pose_overlay.py data/sends/clip.mp4 [out.mp4]
Writes the overlaid video and a <clip>.pose.json with per-frame 2D + world 3D landmarks.

Uses the MediaPipe Tasks API (mediapipe>=0.10.x / 1.x; the old `mp.solutions.pose` is gone).
Model: models/pose_landmarker_heavy.task — downloaded on first run if missing.
"""
import json
import sys
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
)
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_heavy.task"

# 33-landmark skeleton (same indices as the legacy solution)
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]
# landmark ids that matter for hold contact
HANDS = (15, 16, 17, 18, 19, 20, 21, 22)
FEET = (27, 28, 29, 30, 31, 32)


def ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {MODEL_URL} -> {MODEL_PATH}")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def draw(frame, lms, w, h):
    pts = [(int(p.x * w), int(p.y * h)) for p in lms]
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
    for i, pt in enumerate(pts):
        color = (0, 0, 255) if i in HANDS else (255, 0, 0) if i in FEET else (255, 255, 255)
        cv2.circle(frame, pt, 4, color, -1)


def main(src: str, dst: str | None = None) -> None:
    src_path = Path(src)
    dst = dst or str(src_path.with_suffix(".pose.mp4"))
    cap = cv2.VideoCapture(str(src_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model())),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    frames = []
    with vision.PoseLandmarker.create_from_options(options) as lm:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(i * 1000 / fps))
            if res.pose_landmarks:
                img = res.pose_landmarks[0]
                world = res.pose_world_landmarks[0]
                draw(frame, img, w, h)
                frames.append({
                    "t": i / fps,
                    "img": [[p.x, p.y, p.visibility] for p in img],          # normalised image coords
                    "world": [[p.x, p.y, p.z, p.visibility] for p in world],  # metres, hip-centred
                })
            else:
                frames.append({"t": i / fps, "img": None, "world": None})
            out.write(frame)
            i += 1
    cap.release()
    out.release()
    json_path = src_path.with_suffix(".pose.json")
    json_path.write_text(json.dumps({"fps": fps, "size": [w, h], "frames": frames}))
    tracked = sum(1 for f in frames if f["img"])
    print(f"{tracked}/{len(frames)} frames tracked -> {dst}, {json_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
