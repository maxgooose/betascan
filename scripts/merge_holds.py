"""Merge YOLO hold boxes with colour blobs, keep only what lies on the wall polygon.
Usage: python scripts/merge_holds.py <clip>.wall.jpg yolo.json colour.json -> <clip>.holds.json (+ preview)
"""
import json, sys
from pathlib import Path
import cv2, numpy as np

def main(wall, yolo_json, colour_json):
    wall = Path(wall); img = cv2.imread(str(wall)); Hh, W = img.shape[:2]
    # wall polygon in panorama px (excludes floor, spectators, far wall)
    poly = np.array([(0, 140), (90, 95), (570, 70), (505, 490), (420, 700), (330, Hh - 1), (0, Hh - 1)], np.int32)
    holds = []
    for d in json.load(open(yolo_json)):
        x0, y0, x1, y1 = d["box"]
        holds.append({"x": (x0 + x1) / 2, "y": (y0 + y1) / 2, "r": max(x1 - x0, y1 - y0) / 2, "src": "yolo"})
    for d in json.load(open(colour_json)):
        if all(np.hypot(d["x"] - h["x"], d["y"] - h["y"]) > max(h["r"], 14) for h in holds):
            holds.append({"x": d["x"], "y": d["y"], "r": d["r"], "src": "colour"})
    out = []
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    for h in holds:
        if cv2.pointPolygonTest(poly, (float(h["x"]), float(h["y"])), False) < 0: continue
        r = int(max(h["r"] * 0.6, 3)); x, y = int(h["x"]), int(h["y"])
        patch = img[max(0, y - r):y + r, max(0, x - r):x + r].reshape(-1, 3)
        hp = hsv[max(0, y - r):y + r, max(0, x - r):x + r].reshape(-1, 3)
        sat = hp[:, 1] > 60
        px = patch[sat] if sat.sum() > 10 else patch
        b, g, rr = np.median(px, 0).astype(int)
        h["color"] = "#%02x%02x%02x" % (rr, g, b)
        h["x"], h["y"], h["r"] = float(h["x"]), float(h["y"]), float(h["r"])
        out.append(h)
    out.sort(key=lambda h: h["y"], reverse=True)
    prev = img.copy()
    for i, h in enumerate(out):
        cv2.circle(prev, (int(h["x"]), int(h["y"])), int(h["r"]) + 3, (0, 255, 255) if h["src"] == "yolo" else (255, 0, 255), 2)
        cv2.putText(prev, str(i), (int(h["x"]) + 6, int(h["y"]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.polylines(prev, [poly], True, (0, 0, 255), 1)
    dst = wall.with_name(wall.name.replace(".wall.jpg", ".holds.json"))
    dst.write_text(json.dumps(out)); cv2.imwrite(str(dst.with_suffix(".jpg")), prev)
    print(len(out), "holds ->", dst)

if __name__ == "__main__":
    main(*sys.argv[1:4])
