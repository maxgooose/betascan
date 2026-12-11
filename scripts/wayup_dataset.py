"""Load The Way Up labels (fetched into data/wayup by wayup_fetch.py) as plain Python objects.

One Climb per recording x route: hold boxes in the 720x1280 video, hold centres on the wall in cm
(through the recording's bolt-hole homography), per-limb contact intervals at 25 fps, and the
climber's height / experience from the participant form.

    from wayup_dataset import load_climbs
    climbs = load_climbs()            # 22 climbs: p1..p10 + p2a/p2b, routes green/orange
"""
import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "data" / "wayup"
FPS = 25
HANDS, FEET = ("lh", "rh"), ("lf", "rf")
EXPERIENCE = {"less than 1 year": 0, "1-2 years": 1, "2-5 years": 2, "5-10 years": 3, "more than 10 years": 4}
TOP_HOLD = {"green": 21, "orange": 30}


@dataclass
class Contact:
    limb: str       # lh rh lf rf
    hold: object    # int hold id (topo_<route>.png); "w" = smearing the wall; "x" = a hold off the route
    start: int      # frame, 25 fps video
    end: int
    occluded: list  # [(a, b), ...] frame ranges where the limb is hidden behind the body


@dataclass
class Climb:
    climber: str    # recording id: p1..p10; p2a / p2b = participant 2 recorded twice
    person: int
    route: str      # green | orange
    height: float   # cm
    experience: int  # 0..4, see EXPERIENCE
    notes: str
    boxes: np.ndarray    # (n_holds, 4) x1 y1 x2 y2 in video px; row index = hold id
    is_foot: np.ndarray  # (n_holds,) dedicated foothold
    H: np.ndarray        # 3x3 video px -> wall cm (x right, y up from the bottom bolt holes)
    contacts: list = field(default_factory=list)

    def to_wall(self, xy):
        p = np.c_[np.asarray(xy, float), np.ones(len(xy))] @ self.H.T
        return p[:, :2] / p[:, 2:]

    @property
    def holds_cm(self):
        b = self.boxes
        return self.to_wall(np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2])

    def limb_contacts(self, limbs, on_holds=True):
        out = [c for c in self.contacts if c.limb in limbs and (isinstance(c.hold, int) or not on_holds)]
        return sorted(out, key=lambda c: (c.start, c.end))


def _ranges(s):
    out = []
    for part in (s or "").split(","):
        part = part.strip()
        if part:
            a, _, b = part.partition("-")
            out.append((int(a), int(b or a)))
    return out


def _contacts(path):
    rows = list(csv.reader(open(path, newline="", encoding="utf-8-sig")))
    out = []
    for r in rows[1:]:
        if not r or not r[0].strip():
            continue
        tok = r[0].strip().lower()
        m = re.fullmatch(r"([lr][hf])\s*(\d+|w)", tok)
        if m:
            limb, hold = m.group(1), (m.group(2) if m.group(2) == "w" else int(m.group(2)))
        elif "wrong hold" in tok:  # p4 green: a foot on a hold that is not part of the route
            limb, hold = tok[:2], "x"
        else:
            raise ValueError(f"{path}: cannot parse {r}")
        out.append(Contact(limb, hold, int(r[1]), int(r[2]), _ranges(r[3] if len(r) > 3 else "")))
    return out


def _homography(j):
    """Video px -> wall units, rebuilt from the bolt-hole points.

    Do not trust the shipped `homography_mat`: in 20 of the 21 four-point files the two TOP image points
    are listed right-then-left while world_coords list them left-then-right, so the published matrix maps
    a bow-tie (its horizon line crosses the middle of the frame and hold positions explode). Only p1 green
    is ordered correctly. Re-pair the four points by geometry instead: bottom/top by image y, left/right by x.
    p2a green ships 350 correspondences and no matrix: fit those (median reprojection ~1 unit).
    """
    import cv2
    img = np.array(j["img_coords"], float)
    world = np.array(j["world_coords"], float)[:, :2]
    if len(img) > 4:
        H, _ = cv2.findHomography(img, world, cv2.RANSAC, 3.0)
        return H
    xs, ys = sorted(set(world[:, 0])), sorted(set(world[:, 1]))
    assert len(xs) == 2 and len(ys) == 2, f"expected a bolt rectangle, got {world.tolist()}"
    by_y = img[np.argsort(img[:, 1])]
    top, bottom = by_y[:2][np.argsort(by_y[:2, 0])], by_y[2:][np.argsort(by_y[2:, 0])]
    src = np.float32([bottom[0], bottom[1], top[0], top[1]])
    dst = np.float32([[xs[0], ys[0]], [xs[1], ys[0]], [xs[0], ys[1]], [xs[1], ys[1]]])
    return cv2.getPerspectiveTransform(src, dst).astype(float)


def _participants(root):
    people = {}
    with open(root / "participant_form_data.csv", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            people[int(row["Participant ID"])] = {
                "height": float(row["height (in cm)"]),
                "experience": EXPERIENCE[row["For how long have you been climbing?"].strip()],
                "notes": " ".join(row["notes"].split()),
            }
    return people


def load_climbs(root=ROOT):
    root = Path(root)
    people = _participants(root)
    climbs = []
    dirs = [d for d in root.iterdir() if d.is_dir() and re.fullmatch(r"p\d+[a-z]?", d.name)]
    for d in sorted(dirs, key=lambda p: (int(re.match(r"p(\d+)", p.name).group(1)), p.name)):
        person = int(re.match(r"p(\d+)", d.name).group(1))
        for route in ("green", "orange"):
            usage = d / f"{route}_holdUsage.csv"
            if not usage.exists():
                continue
            holds = json.load(open(d / f"{route}_routeAnnotation.json"))["holds"]
            boxes = np.array([[h["topLeftCorner"]["x"], h["topLeftCorner"]["y"],
                               h["bottomRightCorner"]["x"], h["bottomRightCorner"]["y"]] for h in holds], float)
            H = _homography(json.load(open(d / f"{route}_bolt_holes.json")))
            p = people[person]
            climbs.append(Climb(d.name, person, route, p["height"], p["experience"], p["notes"], boxes,
                                np.array([h["isFoothold"] for h in holds]), H, _contacts(usage)))
    return climbs


if __name__ == "__main__":
    for c in load_climbs():
        hands = c.limb_contacts(HANDS)
        print(f"{c.climber:<4} {c.route:<6} {c.height:>5.0f} cm  exp {c.experience}  holds {len(c.boxes):>2}  "
              f"contacts {len(c.contacts):>3}  frames {min(x.start for x in c.contacts)}-{max(x.end for x in c.contacts)}  "
              f"first hand holds {[x.hold for x in hands[:2]]}  last {hands[-1].hold}")
