# BetaScan

Scan a boulder problem, get the beta: which hold gets which limb, in what order, and how the body moves between them. End goal is an animated 3D climber doing the send before you pull on.

Focus gym: Vital Climbing, Lower East Side.

## Plan

1. **Dataset** — 20 problems at Vital. Per problem: a Polycam LiDAR scan of the wall, a tripod video of one send, and a hand-labeled move list (`data/labels/`). Same tripod spot every time.
2. **Hold detection** — segment holds out of the scan (position, size, orientation). Run pose tracking on the send videos and snap hands/feet to the nearest hold → a "limb on hold" sequence plus a full-body pose per move, no manual labeling after the first set.
3. **Beta prediction** — treat the climber as a kinematic chain, enumerate reachable next holds, score candidates with a model trained on real sends. Search first, learn the scoring function second.
4. **Animated send** — retarget the per-move poses onto a rigged character (Blender / Unity), interpolate between keyframes. Hip position and body tension come from the recorded poses.

## This week

- Scan 3 problems with Polycam, film one send of each. Does the mesh show hold geometry cleanly?
- `python scripts/pose_overlay.py data/sends/<video>.mp4` — overlay a MediaPipe skeleton. Do the joints survive a dyno?

## Layout

```
data/scans/    Polycam exports (.glb / .obj / .ply)   — one folder per problem
data/sends/    send videos (.mp4)                      — same name as the scan folder
data/labels/   move lists (.json)                      — see docs/label-format.md
scripts/       pose_overlay.py and friends
notebooks/     exploration
docs/          formats and notes
```

Large files are git-ignored. Keep raw scans/videos in `data/` locally; share through Drive for now.

## Setup

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
