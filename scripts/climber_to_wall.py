"""Lift the tracked climber into wall coordinates and detect limb-hold contacts.

Usage: python scripts/climber_to_wall.py data/sends/clip.mp4 [holds.json]
Reads <clip>.pose.json + <clip>.wall.json (+ holds json: [{"x","y","r","color"}] in panorama px).
Writes <clip>.scene.json for the 3D viewer.
"""
import json, sys
from pathlib import Path
import numpy as np, cv2

# MediaPipe indices
L = dict(nose=0, lsho=11, rsho=12, lelb=13, relb=14, lwri=15, rwri=16, lpnk=17, rpnk=18, lidx=19, ridx=20,
         lhip=23, rhip=24, lkne=25, rkne=26, lank=27, rank=28, lheel=29, rheel=30, ltoe=31, rtoe=32)
LIMB_END = {"LH": 19, "RH": 20, "LF": 31, "RF": 32}   # index finger / foot index = closest to contact

def smooth(a, k=5):
    a = np.asarray(a, float); out = a.copy()
    for i in range(len(a)):
        lo, hi = max(0, i - k), min(len(a), i + k + 1)
        out[i] = np.nanmedian(a[lo:hi], 0)
    return out

def main(src, holds_path=None):
    src = Path(src)
    pose = json.loads(src.with_suffix(".pose.json").read_text())
    wall = json.loads(src.with_suffix(".wall.json").read_text())
    W, Hh = pose["size"]; fps = pose["fps"]
    Hs = [np.array(h) for h in wall["H"]]
    n = len(pose["frames"])

    # 1. 2D landmarks -> panorama pixels
    pan = np.full((n, 33, 2), np.nan)
    world = np.full((n, 33, 3), np.nan)
    vis = np.zeros((n, 33))
    for i, f in enumerate(pose["frames"]):
        if not f["img"]: continue
        pts = np.float32([[p[0] * W, p[1] * Hh] for p in f["img"]]).reshape(-1, 1, 2)
        pan[i] = cv2.perspectiveTransform(pts, Hs[i]).reshape(-1, 2)
        world[i] = [p[:3] for p in f["world"]]
        vis[i] = [p[2] for p in f["img"]]

    # 2. scale px/m: similarity fit between world xy and panorama xy on the torso+legs each frame
    scales = []
    core = [11, 12, 23, 24, 25, 26, 13, 14]
    for i in range(n):
        if np.isnan(pan[i, 0, 0]): continue
        a = world[i, core, :2]; b = pan[i, core]
        a = a - a.mean(0); b = b - b.mean(0)
        s = np.sqrt((b ** 2).sum() / (a ** 2).sum())
        scales.append(s)
    pxm = float(np.median(scales))
    print(f"scale {pxm:.1f} px/m over {len(scales)} frames")

    # 3. wall tilt from contact-plane fit (camera frame) — informative only
    # 4. per-frame climber joints in wall metres: root from panorama hips, offsets from world landmarks
    # wall frame: u right (m), v up (m), w out of wall (m). panorama y is down.
    # 3. wall tilt: plane through contact-limb points (camera frame), normal vs camera axis
    pts = []
    for i in range(n):
        if np.isnan(pan[i, 0, 0]): continue
        for j in (19, 20, 31, 32):
            if vis[i, j] > 0.6: pts.append(world[i, j])
    pts = np.array(pts); c = pts.mean(0); _, _, vt = np.linalg.svd(pts - c); nrm = vt[2]
    if nrm[2] > 0: nrm = -nrm
    tilt = float(np.degrees(np.arctan2(abs(nrm[1]), abs(nrm[2]))))
    tilt = max(0.0, min(tilt, 35.0))
    print(f"wall tilt estimate {tilt:.1f} deg (from {len(pts)} contact points)")

    # hide low-visibility landmarks (feet leave the frame when the camera pans up)
    for i in range(n):
        for j in range(33):
            if vis[i, j] < 0.45: pan[i, j] = np.nan; world[i, j] = np.nan

    joints = np.full((n, 33, 3), np.nan)
    for i in range(n):
        if np.isnan(pan[i, 0, 0]): continue
        hip_pan = np.nanmean(pan[i, [23, 24]], 0)
        hip_w = np.nanmean(world[i, [23, 24]], 0)
        if np.isnan(hip_pan[0]) or np.isnan(hip_w[0]): continue
        for j in range(33):
            d = world[i, j] - hip_w
            joints[i, j] = [hip_pan[0] / pxm + d[0], -hip_pan[1] / pxm - d[1], -d[2]]
    # depth: put the contact limbs on the wall surface (w=0) -> shift whole body per frame by min limb depth
    for i in range(n):
        if np.isnan(joints[i, 0, 0]): continue
        ends = joints[i, [19, 20, 31, 32], 2]
        if np.all(np.isnan(ends)): continue
        joints[i, :, 2] -= np.nanmin(ends) - 0.02
    # drop glitch frames: hips jump > 0.6 m from the running median (tracker hopped to a bystander)
    hip = np.nanmean(joints[:, [23, 24], :2], axis=1)
    ref = smooth(hip, 15)
    bad = np.linalg.norm(hip - ref, axis=1) > 0.6
    joints[bad] = np.nan
    print(f"dropped {int(bad.sum())} glitch frames")
    # fill gaps by linear interpolation, then smooth
    idx = np.arange(n)
    for j in range(33):
        ok = ~np.isnan(joints[:, j, 0])
        if ok.sum() < 3: continue
        # forward-fill gaps longer than 0.5 s, interpolate shorter ones
        last = None; gap_start = None
        filled = joints[:, j].copy()
        for i in range(n):
            if ok[i]:
                if gap_start is not None and i - gap_start > fps * 0.5 and last is not None:
                    filled[gap_start:i] = last
                gap_start = None; last = joints[i, j]
            elif gap_start is None: gap_start = i
        if gap_start is not None and last is not None: filled[gap_start:] = last
        for c in range(3):
            col = filled[:, c]; k = ~np.isnan(col)
            filled[:, c] = np.interp(idx, idx[k], col[k])
        joints[:, j] = filled
    for j in range(33):
        joints[:, j] = smooth(joints[:, j], 3)

    # 5. holds
    holds = json.loads(Path(holds_path).read_text()) if holds_path else []
    for h in holds:
        h["u"] = h["x"] / pxm; h["v"] = -h["y"] / pxm; h["rm"] = max(h["r"] / pxm, 0.05)

    # 6. contacts: limb end within hold radius*1.6 (+0.12 m slack) and slow for >= 6 frames
    moves = []
    if holds:
        hc = np.array([[h["u"], h["v"]] for h in holds]); hr = np.array([h["rm"] for h in holds])
        for limb, j in LIMB_END.items():
            p = joints[:, j, :2]
            vel = np.vstack([[0, 0], np.diff(p, axis=0)]) * fps
            speed = np.linalg.norm(vel, axis=1)
            cur = None; start = 0
            for i in range(n):
                if np.isnan(p[i, 0]): k = None
                else:
                    d = np.linalg.norm(hc - p[i], axis=1)
                    k = int(np.argmin(d)); 
                    if d[k] > hr[k] * 1.6 + 0.12 or speed[i] > 1.2: k = None
                if k != cur:
                    if cur is not None and i - start >= 6:
                        moves.append({"limb": limb, "hold": cur, "t0": start / fps, "t1": i / fps})
                    cur, start = k, i
            if cur is not None and n - start >= 6:
                moves.append({"limb": limb, "hold": cur, "t0": start / fps, "t1": n / fps})
        moves.sort(key=lambda m: m["t0"])
        # merge flickers: same limb, same hold, gap < 0.4 s
        merged = []
        for m in moves:
            if merged and merged[-1]["limb"] == m["limb"] and merged[-1]["hold"] == m["hold"] and m["t0"] - merged[-1]["t1"] < 0.4:
                merged[-1]["t1"] = m["t1"]
            else: merged.append(m)
        moves = merged
        # anything after the high point (+1 s) is the drop-off, not beta
        hipv = np.nanmean(joints[:, [23, 24], 1], axis=1)
        top_t = float(np.nanargmax(hipv) / fps)
        moves = [m for m in moves if m["t0"] <= top_t + 1.0]
        for h in holds: h["used"] = False
        for k, m in enumerate(moves):
            m["n"] = k + 1; holds[m["hold"]]["used"] = True
    print(f"{len(holds)} holds, {sum(h.get('used', False) for h in holds)} used, {len(moves)} moves")

    scene = {
        "fps": fps, "px_per_m": pxm, "tilt_deg": tilt, "top_t": top_t if holds else None, "pano_size": wall["size"],
        "frames": [None if np.isnan(joints[i, 0, 0]) else np.round(joints[i], 3).tolist() for i in range(n)],
        "holds": holds, "moves": moves,
        "bounds": {"u": [float(np.nanmin(joints[:, :, 0])), float(np.nanmax(joints[:, :, 0]))],
                   "v": [float(np.nanmin(joints[:, :, 1])), float(np.nanmax(joints[:, :, 1]))]},
    }
    out = src.with_suffix(".scene.json")
    out.write_text(json.dumps(scene))
    print("wrote", out)

if __name__ == "__main__":
    main(*sys.argv[1:3])
