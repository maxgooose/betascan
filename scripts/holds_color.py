"""Fallback hold finder: saturated colour blobs on the wall panorama.
Usage: python scripts/holds_color.py data/sends/clip.wall.jpg -> <clip>.holds.json + .holds.jpg preview
"""
import json, sys
from pathlib import Path
import cv2, numpy as np

def main(path):
    p = Path(path); img = cv2.imread(str(p)); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    valid = (img.sum(-1) > 30).astype(np.uint8)
    # saturated + reasonably bright = plastic hold (walls are grey / pale green)
    m = ((hsv[..., 1] > 110) & (hsv[..., 2] > 70)).astype(np.uint8) * 255 * valid
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    nlab, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    holds = []; prev = img.copy()
    for k in range(1, nlab):
        x, y, w, h, area = stats[k]
        if area < 60 or area > 6000 or max(w, h) > 90: continue
        hue = int(np.median(hsv[..., 0][lab == k])); sat = int(np.median(hsv[..., 1][lab == k]))
        b, g, r = [int(np.median(img[..., c][lab == k])) for c in range(3)]
        holds.append({"x": float(cent[k][0]), "y": float(cent[k][1]), "r": float(np.sqrt(area / np.pi)),
                      "color": "#%02x%02x%02x" % (r, g, b), "hue": hue})
        cv2.circle(prev, (int(cent[k][0]), int(cent[k][1])), int(np.sqrt(area / np.pi)) + 4, (0, 255, 255), 2)
    out = p.with_name(p.name.replace(".wall.jpg", ".holds.json"))
    out.write_text(json.dumps(holds)); cv2.imwrite(str(out.with_suffix(".jpg")), prev)
    print(len(holds), "holds ->", out)

if __name__ == "__main__":
    main(sys.argv[1])
