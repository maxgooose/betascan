"""Overlay a MediaPipe pose skeleton on a send video.

Usage: python scripts/pose_overlay.py data/sends/clip.mp4 [out.mp4]
Writes the overlaid video and a <clip>.pose.json with per-frame 3D landmarks.
"""
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils


def main(src: str, dst: str | None = None) -> None:
    src_path = Path(src)
    dst = dst or str(src_path.with_suffix(".pose.mp4"))
    cap = cv2.VideoCapture(str(src_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    frames = []
    with mp_pose.Pose(model_complexity=2, smooth_landmarks=True) as pose:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks:
                mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                lm = res.pose_world_landmarks.landmark
                frames.append({"t": i / fps, "joints": [[p.x, p.y, p.z, p.visibility] for p in lm]})
            else:
                frames.append({"t": i / fps, "joints": None})
            out.write(frame)
            i += 1
    cap.release()
    out.release()
    json_path = src_path.with_suffix(".pose.json")
    json_path.write_text(json.dumps({"fps": fps, "frames": frames}))
    tracked = sum(1 for f in frames if f["joints"])
    print(f"{tracked}/{len(frames)} frames tracked → {dst}, {json_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
