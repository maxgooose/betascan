"""Read the moves of an outdoor send from a video: where each hand and foot goes, in order.

Usage:
  python -I scripts/send_movemap.py VIDEO --start S --end S [--height-cm 186] [--step 2] [--out DIR]

For a fixed camera. The climber is small in a wide shot, so instead of running the pose model on the
whole frame we crop a square around the climber, follow it from frame to frame, and map the
landmarks back to full-frame pixels. YOLO finds the climber at the start and whenever pose is lost.

A hand or foot that stays still for a moment is touching the rock. Still spots that are close together
are the same hold, even when a different limb uses it later (feet often go where the hands were).
Scale comes from the climber's height and normal body proportions.

Writes to DIR (default: next to the video):
  movemap.json  holds in cm (x right, y up from the lowest start foot) + every touch in order
  movemap.jpg   the rock with the climber removed, holds numbered in order of first touch
  overlay.mp4   the send with the tracked body and each touch marked
  pose.json     raw per-frame landmarks (full-frame pixels)
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
POSE_MODEL = ROOT / "models" / "pose_landmarker_heavy.task"

# MediaPipe landmark ids
NOSE, LSHO, RSHO, LELB, RELB, LWRI, RWRI = 0, 11, 12, 13, 14, 15, 16
LIDX, RIDX, LHIP, RHIP, LKNE, RKNE, LANK, RANK = 19, 20, 23, 24, 25, 26, 27, 28
LHEEL, RHEEL, LTOE, RTOE = 29, 30, 31, 32
CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (15, 19), (12, 14), (14, 16), (16, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]
# the point of each limb that touches the rock: hand = between wrist and index knuckle, foot = toe
LIMBS = {"LH": (LWRI, LIDX), "RH": (RWRI, RIDX), "LF": (LTOE,), "RF": (RTOE,)}
LIMB_NAME = {"LH": "left hand", "RH": "right hand", "LF": "left foot", "RF": "right foot"}
# segment lengths as a share of standing height (Winter, Biomechanics of Human Movement)
SEGMENTS = [((LSHO, LELB), 0.186), ((RSHO, RELB), 0.186), ((LELB, LWRI), 0.146), ((RELB, RWRI), 0.146),
            ((LHIP, LKNE), 0.245), ((RHIP, RKNE), 0.245), ((LKNE, LANK), 0.246), ((RKNE, RANK), 0.246),
            ((LSHO, LHIP), 0.288), ((RSHO, RHIP), 0.288)]


def person_finder():
    from ultralytics import YOLO
    model = YOLO(str(ROOT / "models" / "yolo11n.pt") if (ROOT / "models" / "yolo11n.pt").exists() else "yolo11n.pt")

    def find(frame, near=None):
        res = model.predict(frame, classes=[0], conf=0.25, verbose=False, imgsz=1280)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        if not len(boxes):
            return None
        centers = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2]
        if near is not None:
            k = int(np.argmin(np.linalg.norm(centers - near, axis=1)))
        else:   # the climber is the person highest up the rock
            k = int(np.argmin(boxes[:, 1]))
        b = boxes[k]
        return centers[k], max(b[2] - b[0], b[3] - b[1])
    return find


def track_pose(video, start, end, step):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f0, f1 = int(start * fps), int(end * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=vision.RunningMode.IMAGE, num_poses=1,
        min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3)
    find = person_finder()
    center, size, lost = None, None, 0
    frames = []
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        for fi in range(f0, f1):
            ok, frame = cap.read()
            if not ok:
                break
            if (fi - f0) % step:
                continue
            if center is None or lost >= 3:
                hit = find(frame, center)
                if hit is not None:
                    center, size = hit[0], hit[1]
                    lost = 0
            rec = {"t": fi / fps, "img": None, "world": None}
            if center is not None:
                side = int(np.clip(size * 2.2, 160, min(W, H)))
                x0 = int(np.clip(center[0] - side / 2, 0, W - side))
                y0 = int(np.clip(center[1] - side / 2, 0, H - side))
                crop = cv2.resize(frame[y0:y0 + side, x0:x0 + side], (512, 512), interpolation=cv2.INTER_CUBIC)
                res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
                if res.pose_landmarks:
                    pts = np.array([[x0 + p.x * side, y0 + p.y * side, p.visibility] for p in res.pose_landmarks[0]])
                    rec["img"] = pts.round(2).tolist()
                    rec["world"] = [[round(p.x, 4), round(p.y, 4), round(p.z, 4)] for p in res.pose_world_landmarks[0]]
                    body = pts[[LSHO, RSHO, LHIP, RHIP, LWRI, RWRI, LANK, RANK], :2]
                    center = body.mean(0)
                    size = max(np.ptp(body[:, 0]), np.ptp(body[:, 1]), 40)
                    lost = 0
                else:
                    lost += 1
            frames.append(rec)
    cap.release()
    tracked = sum(r["img"] is not None for r in frames)
    print(f"pose: {tracked}/{len(frames)} sampled frames tracked")
    return {"fps": fps / step, "src_fps": fps, "size": [W, H], "start": start, "frames": frames}


def nanmedfilt(a, k):
    out = np.full_like(a, np.nan)
    for i in range(len(a)):
        win = a[max(0, i - k):i + k + 1]
        if np.isfinite(win).any():
            out[i] = np.nanmedian(win, axis=0)
    return out


def body_scale(P):
    """pixels per cm from the 90th-percentile length of each body segment."""
    ests = []
    for (a, b), share in SEGMENTS:
        d = np.linalg.norm(P[:, a, :2] - P[:, b, :2], axis=1)
        d = d[np.isfinite(d)]
        if len(d) > 20:
            ests.append(np.percentile(d, 90) / share)
    return float(np.median(ests)) if ests else None   # pixels per unit height


def find_touches(pose, height_cm, still_cms=14.0, min_s=0.35):
    fps = pose["fps"]
    n = len(pose["frames"])
    P = np.full((n, 33, 3), np.nan)
    for i, f in enumerate(pose["frames"]):
        if f["img"]:
            P[i] = f["img"]
    # drop frames where the tracker jumped (hips move more than a body length in one sample)
    hip = np.nanmean(P[:, [LHIP, RHIP], :2], axis=1)
    ref = nanmedfilt(hip, int(fps))
    bad = np.linalg.norm(hip - ref, axis=1) > 120
    P[bad] = np.nan
    px_per_height = body_scale(P)
    pxcm = px_per_height / height_cm
    print(f"scale: {pxcm:.2f} px/cm (climber {height_cm} cm)")

    pts = {}
    for limb, ids in LIMBS.items():
        p = np.nanmean(P[:, list(ids), :2], axis=1)
        pts[limb] = nanmedfilt(p, max(1, int(fps * 0.1)))
    hipm = nanmedfilt(np.nanmean(P[:, [LHIP, RHIP], :2], axis=1), max(1, int(fps * 0.1)))
    torso = np.nanmedian(np.linalg.norm(np.nanmean(P[:, [LSHO, RSHO], :2], axis=1) - np.nanmean(P[:, [LHIP, RHIP], :2], axis=1), axis=1))
    # the ground: lowest feet in the first second, when the climber is still standing
    first = slice(0, max(2, int(fps)))
    ground_y = np.nanmax(np.r_[pts["LF"][first, 1], pts["RF"][first, 1]])

    half = max(1, int(round(fps * 0.1)))
    touches = []
    for limb, p in pts.items():
        v = np.full(n, np.nan)
        v[half:-half] = np.linalg.norm(p[2 * half:] - p[:-2 * half], axis=1) / (2 * half / fps) / pxcm
        still = (v < still_cms) & np.isfinite(v)
        if limb in ("LH", "RH"):   # a hand at the hip is chalking up, not holding
            still &= np.linalg.norm(p - hipm, axis=1) > 0.55 * torso
        else:                      # a foot on the ground is not on a hold
            still &= p[:, 1] < ground_y - 6 * pxcm
        i = 0
        while i < n:
            if still[i]:
                j = i
                while j + 1 < n and still[j + 1]:
                    j += 1
                if (j - i + 1) / fps >= min_s:
                    touches.append({"limb": limb, "t0": pose["start"] + i / fps, "t1": pose["start"] + (j + 1) / fps,
                                    "px": np.nanmedian(p[i:j + 1], axis=0)})
                i = j + 1
            else:
                i += 1
    touches.sort(key=lambda r: r["t0"])
    # merge a limb's back-to-back touches at the same spot
    merged = []
    for t in touches:
        prev = next((m for m in reversed(merged) if m["limb"] == t["limb"]), None)
        if prev and t["t0"] - prev["t1"] < 0.5 and np.linalg.norm(t["px"] - prev["px"]) < 6 * pxcm:
            prev["t1"] = t["t1"]
        else:
            merged.append(t)
    # same spot = same hold, whichever limb
    holds = []
    for t in merged:
        d = [np.linalg.norm(t["px"] - h["px"]) for h in holds]
        k = int(np.argmin(d)) if d else -1
        if k >= 0 and d[k] < 10 * pxcm:
            h = holds[k]
            h["n"] += 1
            h["px"] = h["px"] + (t["px"] - h["px"]) / h["n"]
        else:
            holds.append({"px": t["px"].copy(), "n": 1, "first": t["t0"], "by": t["limb"]})
            k = len(holds) - 1
        t["hold"] = k
    # second pass: holds whose final centres ended up within 10 cm of each other are one hold
    changed = True
    while changed:
        changed = False
        for a in range(len(holds)):
            for b in range(a + 1, len(holds)):
                if np.linalg.norm(holds[a]["px"] - holds[b]["px"]) < 10 * pxcm:
                    na, nb = holds[a]["n"], holds[b]["n"]
                    holds[a]["px"] = (holds[a]["px"] * na + holds[b]["px"] * nb) / (na + nb)
                    holds[a]["n"] = na + nb
                    for t in merged:
                        if t["hold"] == b:
                            t["hold"] = a
                        elif t["hold"] > b:
                            t["hold"] -= 1
                    del holds[b]
                    changed = True
                    break
            if changed:
                break
    for k, h in enumerate(holds):
        h["limbs"] = sorted({t["limb"] for t in merged if t["hold"] == k})
    # origin: lowest starting foot hold (or ground under the first hand hold)
    base_y = ground_y
    base_x = float(np.nanmedian(hipm[first, 0]))
    for h in holds:
        h["x_cm"] = round(float((h["px"][0] - base_x) / pxcm), 1)
        h["y_cm"] = round(float((base_y - h["px"][1]) / pxcm), 1)
    return merged, holds, pxcm, P, (base_x, base_y)


def clean_rock(video, t0, t1, n=45):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    stack = []
    for t in np.linspace(t0, t1, n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        if ok:
            stack.append(f)
    cap.release()
    return np.median(np.stack(stack), axis=0).astype(np.uint8)


COL = {"LH": (60, 60, 255), "RH": (0, 170, 255), "LF": (255, 140, 40), "RF": (230, 80, 200)}


def draw_holds(img, holds, pxcm, upto=None):
    r = max(6, int(5 * pxcm))
    for k, h in enumerate(holds):
        if upto is not None and h["first"] > upto:
            continue
        c = (int(h["px"][0]), int(h["px"][1]))
        hand = any(l in ("LH", "RH") for l in h["limbs"])
        col = (40, 40, 255) if hand else (255, 160, 40)
        cv2.circle(img, c, r, (0, 0, 0), 4)
        cv2.circle(img, c, r, col, 2)
        cv2.putText(img, str(k + 1), (c[0] + r + 2, c[1] - r // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(img, str(k + 1), (c[0] + r + 2, c[1] - r // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def writer(path, fps, size):
    for api, cc in ((cv2.CAP_MSMF, "H264"), (cv2.CAP_MSMF, "avc1"), (cv2.CAP_ANY, "mp4v")):
        w = cv2.VideoWriter(str(path), api, cv2.VideoWriter_fourcc(*cc), fps, size)
        if w.isOpened():
            return w
    raise RuntimeError("no video writer")


def render_overlay(video, pose, touches, holds, pxcm, out_path):
    cap = cv2.VideoCapture(str(video))
    src_fps = pose["src_fps"]
    step = int(round(src_fps / pose["fps"]))
    W, H = pose["size"]
    out = writer(out_path, pose["fps"], (W, H))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(pose["start"] * src_fps))
    for rec in pose["frames"]:
        for _ in range(step):
            ok, frame = cap.read()
        if not ok:
            break
        t = rec["t"]
        draw_holds(frame, holds, pxcm, upto=t)
        if rec["img"]:
            p = np.array(rec["img"])
            for a, b in CONNECTIONS:
                cv2.line(frame, tuple(p[a, :2].astype(int)), tuple(p[b, :2].astype(int)), (80, 255, 80), 1, cv2.LINE_AA)
        for tch in touches:
            if tch["t0"] <= t <= tch["t1"]:
                c = tuple(np.asarray(tch["px"]).astype(int))
                cv2.circle(frame, c, 5, COL[tch["limb"]], -1)
        cv2.putText(frame, f"{t:5.1f}s", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        out.write(frame)
    out.release()
    cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--end", type=float, required=True)
    ap.add_argument("--height-cm", type=float, default=175.0)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--out")
    ap.add_argument("--reuse-pose", action="store_true")
    a = ap.parse_args()
    video = Path(a.video)
    out = Path(a.out) if a.out else video.parent
    out.mkdir(parents=True, exist_ok=True)
    pose_path = out / "pose.json"
    if a.reuse_pose and pose_path.exists():
        pose = json.loads(pose_path.read_text())
    else:
        pose = track_pose(video, a.start, a.end, a.step)
        pose_path.write_text(json.dumps(pose))
    touches, holds, pxcm, _, base = find_touches(pose, a.height_cm)

    hand = [h for h in holds if any(l in ("LH", "RH") for l in h["limbs"])]
    print(f"{len(holds)} holds ({len(hand)} touched by hands), {len(touches)} touches")
    for k, h in enumerate(holds):
        print(f"  hold {k + 1:2d}: x {h['x_cm']:6.1f} cm, y {h['y_cm']:6.1f} cm, first {h['by']} at {h['first']:.1f}s, used by {','.join(h['limbs'])}")

    rock = clean_rock(video, a.start, a.end)
    img = rock.copy()
    # the hand line: hand holds joined in the order the hands first reached them
    order = sorted((t["t0"], t["hold"]) for t in touches if t["limb"] in ("LH", "RH"))
    seq = []
    for _, k in order:
        if k not in seq:
            seq.append(k)
    for a_, b_ in zip(seq, seq[1:]):
        pa, pb = holds[a_]["px"], holds[b_]["px"]
        cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (40, 40, 255), 1, cv2.LINE_AA)
    draw_holds(img, holds, pxcm)
    for k, (txt, col) in enumerate((("hand hold", (40, 40, 255)), ("foot hold", (255, 160, 40)))):
        y = img.shape[0] - 40 + 22 * k
        cv2.circle(img, (20, y - 5), 7, col, 2)
        cv2.putText(img, txt, (34, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(img, txt, (34, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.imwrite(str(out / "movemap.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    render_overlay(video, pose, touches, holds, pxcm, out / "overlay.mp4")
    (out / "movemap.json").write_text(json.dumps({
        "video": str(video), "start": a.start, "end": a.end, "climber_height_cm": a.height_cm,
        "px_per_cm": round(pxcm, 3), "origin_px": [round(float(base[0]), 1), round(float(base[1]), 1)],
        "holds": [{"n": k + 1, "x_cm": h["x_cm"], "y_cm": h["y_cm"], "first_by": h["by"],
                   "first_t": round(h["first"], 2), "limbs": h["limbs"], "px": [round(float(v), 1) for v in h["px"]]}
                  for k, h in enumerate(holds)],
        "touches": [{"limb": t["limb"], "hold": t["hold"] + 1, "t0": round(t["t0"], 2), "t1": round(t["t1"], 2)}
                    for t in touches],
    }, indent=1))
    print("wrote", out / "movemap.json", out / "movemap.jpg", out / "overlay.mp4")


if __name__ == "__main__":
    main()
