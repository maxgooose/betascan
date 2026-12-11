# BetaScan

Scan a boulder problem, get the beta: which hold gets which limb, in what order, and how the body moves between them. End goal is an animated 3D climber doing the send before you pull on.

Focus gym: Vital Climbing, Lower East Side.

## Plan

1. **Dataset** — 20 problems at Vital. Per problem: a Polycam LiDAR scan of the wall, a tripod video of one send, and a hand-labeled move list (`data/labels/`). Same tripod spot every time.
2. **Hold detection** — segment holds out of the scan (position, size, orientation). Run pose tracking on the send videos and snap hands/feet to the nearest hold → a "limb on hold" sequence plus a full-body pose per move, no manual labeling after the first set.
3. **Beta prediction** — treat the climber as a kinematic chain, enumerate reachable next holds, score candidates with a model trained on real sends. Search first, learn the scoring function second.
4. **Animated send** — retarget the per-move poses onto a rigged character (Blender / Unity), interpolate between keyframes. Hip position and body tension come from the recorded poses.

## Research direction

**Question:** given a wall's holds and a climber's height and reach, can we predict the move sequence — and does the prediction change correctly between a short and a tall climber?

1. **Extraction** — video → holds → limb-on-hold sequence. Swap MediaPipe for Sapiens and score hold-usage F1 on The Way Up (published reference ≈ 90%).
2. **Multi-climber dataset** — several climbers sending the same problems at Vital, each with height and wingspan recorded. Target: 20 problems × 3–5 climbers.
3. **Model** — kinematic reachability search as the baseline, then a small learned scorer over the search candidates, trained on the recorded sends. Metric: how often the predicted sequence matches the real one, baseline vs learned.
4. **Demo** — the Three.js viewer with ghost climbers overlaid on one problem, tall vs short beta side by side.

Deliverables: short write-up, released dataset, live demo. Out of scope: real-time multiplayer (accounts, sync).

First pilot on The Way Up labels (no video): [docs/pilot-wayup.md](docs/pilot-wayup.md). Hold choice is ~95 % the
same across climbers. The differences are hand assignment, feet, and a few reach moves.

## This week

- Scan 3 problems with Polycam, film one send of each. Does the mesh show hold geometry cleanly?
- `python scripts/pose_overlay.py data/sends/<video>.mp4` — overlay a MediaPipe skeleton. Do the joints survive a dyno?

## Video-only demo (no scan) — works today

From a single handheld send video, no LiDAR:

```
python scripts/pose_overlay.py     data/sends/clip.mp4                     # MediaPipe 3D pose per frame
python scripts/register_wall.py    data/sends/clip.mp4                     # SIFT-register frames -> one wall panorama (climber removed)
python scripts/holds_color.py      data/sends/clip.wall.jpg                # colour-blob holds  -> rename to clip.colour.json
python scripts/merge_holds.py      data/sends/clip.wall.jpg yolo.json data/sends/clip.colour.json   # + YOLO holds (see docs/models.md)
python scripts/climber_to_wall.py  data/sends/clip.mp4 data/sends/clip.holds.json   # climber in wall metres, tilt, limb-hold contacts = beta
python scripts/build_viewer.py     data/sends/clip.mp4                     # -> clip.betascan.html (Three.js replay + move list)
```

Open the html over http (`python -m http.server --directory data/sends`) — module imports need a real origin.
First result: `data/sends/test-clip.betascan.html` (a YouTube dyno, 33 holds, 23 moves, ~8° overhang estimate).

## Outdoor send → move map

Reads where each hand and foot goes on real rock, with no coloured holds to detect, from a fixed-camera send video:

```
python -I scripts/send_movemap.py data/sends/<clip>/<clip>.mp4 --start 8 --end 97 --height-cm 186 --out data/sends/<clip>/out
```

It follows the climber with a moving crop (YOLO + MediaPipe), treats a limb that holds still as a touch, merges touches at
the same spot into one hold, and scales to centimetres from body proportions. Writes `movemap.jpg` (rock with numbered
holds), `overlay.mp4` (the tracked send) and `movemap.json` (holds in cm plus every touch in order).
First result: Midnight Lightning from Adam Ondra's flash. It found 14 hand holds and 17 foot holds, and the crux rail
lands at ~4.4 m (published: 4.6 m). Positions are approximate: one camera, a wide lens, curved rock.

## Layout

```
data/scans/    Polycam exports (.glb / .obj / .ply)   — one folder per problem
data/sends/    send videos (.mp4)                      — same name as the scan folder
data/labels/   move lists (.json)                      — see docs/label-format.md
scripts/       pose_overlay.py and friends
notebooks/     exploration
docs/          formats, notes, model choices (docs/models.md)
```

Large files are git-ignored. Keep raw scans/videos in `data/` locally; share through Drive for now.

## Setup

```
# macOS / Linux
python3.12 -m venv .venv && source .venv/bin/activate
# Windows
py -3.12 -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.12 (MediaPipe ships no wheels for 3.13+). The pose model (`models/pose_landmarker_heavy.task`,
30 MB) downloads itself on first run. Model choices and why: `docs/models.md`.
