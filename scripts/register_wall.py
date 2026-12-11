"""Register every frame of a handheld send video onto one wall panorama.

Usage: python scripts/register_wall.py data/sends/clip.mp4
Writes <clip>.wall.json  (per-frame 3x3 homography frame->panorama, panorama size/offset)
and    <clip>.wall.jpg   (the stitched wall, climber mostly removed by median blending).
The climber is masked out of feature matching using <clip>.pose.json.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np

def content_box(gray):
    cols = np.where(gray.mean(0) > 8)[0]; rows = np.where(gray.mean(1) > 8)[0]
    return cols.min(), rows.min(), cols.max() + 1, rows.max() + 1

def main(src):
    src = Path(src)
    pose = json.loads(src.with_suffix(".pose.json").read_text())
    cap = cv2.VideoCapture(str(src))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    H, W = frames[0].shape[:2]
    x0, y0, x1, y1 = content_box(cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY))
    sift = cv2.SIFT_create(4000)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def feats(i):
        g = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        mask = np.zeros((H, W), np.uint8); mask[y0:y1, x0:x1] = 255
        lm = pose["frames"][i]["img"]
        if lm:
            xs = [p[0] * W for p in lm]; ys = [p[1] * H for p in lm]
            pad = 0.25 * (max(ys) - min(ys))
            cv2.rectangle(mask, (int(min(xs) - pad), int(min(ys) - pad)), (int(max(xs) + pad), int(max(ys) + pad)), 0, -1)
        return sift.detectAndCompute(g, mask)

    Hs = [np.eye(3)]
    kp_prev, des_prev = feats(0)
    bad = 0
    for i in range(1, len(frames)):
        kp, des = feats(i)
        M = None
        if des is not None and des_prev is not None and len(kp) > 20 and len(kp_prev) > 20:
            m = bf.knnMatch(des, des_prev, k=2)
            good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.75 * b.distance]
            if len(good) >= 12:
                p = np.float32([kp[a.queryIdx].pt for a in good]); q = np.float32([kp_prev[a.trainIdx].pt for a in good])
                M, inl = cv2.findHomography(p, q, cv2.RANSAC, 3.0)
                if M is None or inl.sum() < 10: M = None
        if M is None:
            bad += 1; M = np.eye(3)
        Hs.append(Hs[-1] @ M)          # frame i -> frame 0
        kp_prev, des_prev = kp, des
    print(f"registered {len(frames)} frames, {bad} fallbacks")

    # panorama bounds in frame-0 coordinates
    corners = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
    allc = np.concatenate([cv2.perspectiveTransform(corners, Hm) for Hm in Hs])
    mn = allc.min(0).ravel(); mx = allc.max(0).ravel()
    off = np.array([[1, 0, -mn[0]], [0, 1, -mn[1]], [0, 0, 1]], np.float64)
    PW, PH = int(mx[0] - mn[0]) + 1, int(mx[1] - mn[1]) + 1
    print("panorama", PW, PH)

    # median-blend a subset of frames with the climber masked -> clean wall
    acc = []
    for i in range(0, len(frames), 12):
        f = frames[i].copy()
        lm = pose["frames"][i]["img"]
        if lm:
            xs = [p[0] * W for p in lm]; ys = [p[1] * H for p in lm]
            pad = 0.25 * (max(ys) - min(ys))
            cv2.rectangle(f, (int(min(xs) - pad), int(min(ys) - pad)), (int(max(xs) + pad), int(max(ys) + pad)), (0, 0, 0), -1)
        warped = cv2.warpPerspective(f, off @ Hs[i], (PW, PH))
        acc.append(warped)
    acc = np.stack(acc).astype(np.float32)
    acc[acc.sum(-1) < 15] = np.nan          # black = unknown
    pano = np.nanmedian(acc, 0)
    pano = np.nan_to_num(pano).astype(np.uint8)
    cv2.imwrite(str(src.with_suffix(".wall.jpg")), pano, [cv2.IMWRITE_JPEG_QUALITY, 92])
    out = {"size": [PW, PH], "content_box": [int(x0), int(y0), int(x1), int(y1)],
           "H": [(off @ Hm).tolist() for Hm in Hs]}
    src.with_suffix(".wall.json").write_text(json.dumps(out))
    print("wrote", src.with_suffix(".wall.jpg"), src.with_suffix(".wall.json"))

if __name__ == "__main__":
    main(sys.argv[1])
