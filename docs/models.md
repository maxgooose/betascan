# Model choices (researched 2026-11-03)

Decisions per pipeline stage, with the evidence. Revisit after the first 3 real scans.

## 1. Pose from the send video

**Now (smoke test): MediaPipe PoseLandmarker heavy** via the Tasks API. 33 landmarks, runs on CPU,
900/937 frames tracked on a 31 s dyno clip. Problems that matter for us:
- wrist visibility is poor (median 0.24 on the test clip) — hands are occluded by the body/wall in roughly half of climbing frames;
- it gives wrists and ankles, not fingertips and toes, which are what actually touch holds.

**Target: Sapiens (Meta) pose**, 308 keypoints incl. fingertips and toes. The Sept-2026 paper
"Training-Free Hold-Usage Detection in Sport Climbing with Foundation Pose Models" (arXiv 2609.30026)
does exactly our step 2 — snap limbs to annotated holds — with Sapiens fingertip/toe keypoints, a proximity
test, per-limb mutual exclusion and a short temporal-persistence rule, no training. Event F1 ≈ 90% on the
Way Up dataset, beating YOLOv8-pose and ViTPose pipelines, footholds strongest (≈97% held-out).
Use the 0.3B or 0.6B checkpoint through the `lite` install on the RTX 5060 Ti (8 GB).

Fallback if Sapiens is too heavy: RTMW (whole-body RTMPose via rtmlib) — hands+feet keypoints, fast,
and the strongest 2D model in the 2026 TPAMI monocular comparison. MeTRAbs was the best 3D framework there.

## 2. Hold detection

**From video frames / scan photos: YOLO first, SAM for masks.**
- Trained climbing-hold YOLO checkpoints already exist (Roboflow "climbing-holds-and-volumes", HF
  `samolego/yolo-holds`, `jwlarocque/yolov8n-freeclimbs-detect-2` mAP50 0.99 on spray walls).
- `DiasKzStrong/hold_detection` is a YOLO11s + SAM 2.1 / SAM 3 pipeline with a `prepare-polycam` step
  that takes Polycam photo exports — closest existing code to our scan→holds step. Hold types: crimp, jug,
  pinch, pocket, sloper, volume.

**From the LiDAR mesh:** no published method. Plan: fit the wall plane, cluster the residual points that
protrude from it, then colour-match clusters to a route (holds of one route share a colour at Vital).
Validate on scan #1 before building anything.

## 3. Beta prediction

Nobody has solved this. EPFL (arXiv 2503.00458, 2025) tried three Transformers on move-sequence
prediction from hold positions and called the results inconclusive. "Beta Caller" (WSCG 2024) predicts the
next move from pose for visually impaired climbers. Keep the README plan: kinematic-chain search with
reachability constraints first, learn the scoring function from recorded sends second.

## 4. Animated climber

**Video → SMPL-X motion: GVHMR** (world-grounded, temporally smooth, SMPL-X out). `Motion2MixamoRig`
wraps GVHMR → Mixamo FBX → animated .glb that imports straight into Blender (8–15 min per 30 s clip,
single person, non-commercial SMPL-X licence).

**Per-frame accuracy / licence-clean: SAM 3D Body** (CVPR 2026, Meta) — best single-image mesh recovery
incl. hands and feet, but image-only (no temporal smoothing), MHR rig not SMPL-X, gated HF weights.
"Fast SAM 3D Body" (arXiv 2603.15603) addresses speed. Use GVHMR until the SAM 3D Body → Blender path matures.

## Free labelled data

**The Way Up** (CVPRW 2025): 22 sport-climbing videos, 10 athletes, 2 routes, holds + usage order + times.
Zenodo: https://doi.org/10.5281/zenodo.15196866 — use it to validate the limb-to-hold snapping before we
have our own labels. One 21 GB zip; `scripts/wayup_fetch.py` reads it by byte range (labels 13 MB, the 22
annotated 720p videos 508 MB). Do not use its `homography_mat`: 20 of 21 are wrong. `scripts/wayup_dataset.py`
rebuilds them (details in docs/pilot-wayup.md).

## Environment (this PC)

Python 3.12 venv (`py -3.12 -m venv .venv`; MediaPipe has no 3.13/3.14 wheels), RTX 5060 Ti 8 GB,
ffmpeg 9, yt-dlp in the venv. `mediapipe` is 1.2.0: the legacy `mp.solutions` module is gone, use
`mediapipe.tasks.python.vision.PoseLandmarker` (done in `scripts/pose_overlay.py`).

## Sources

- https://arxiv.org/abs/2609.30026 — training-free hold usage with Sapiens
- https://arxiv.org/abs/2505.12854 — The Way Up dataset
- https://doi.org/10.1109/tpami.2026.3672463 — 2026 monocular pose framework comparison
- https://github.com/facebookresearch/sapiens
- https://github.com/facebookresearch/sam-3d-body
- https://github.com/DiasKzStrong/hold_detection
- https://github.com/MaxLiu22/Motion2MixamoRig
- https://arxiv.org/html/2503.00458v1 — EPFL move-sequence prediction
- https://github.com/open-mmlab/mmpose/discussions/3135 — RTMPose / RTMW
