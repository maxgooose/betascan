"""Pilot: does a climber's body size change their beta? Labels only, no video.

Data: The Way Up (data/wayup, see wayup_fetch.py): 2 routes, 11 recordings each, 10 people 156-183 cm.
Writes docs/pilot-wayup-tables.md and prints the same tables; the read-out is docs/pilot-wayup.md.

    python scripts/wayup_pilot.py
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from wayup_dataset import FEET, FPS, HANDS, TOP_HOLD, load_climbs  # noqa: E402

RNG = np.random.default_rng(0)
N_PERM = 5000
K = 3
OUT = Path(__file__).resolve().parents[1] / "docs" / "pilot-wayup-tables.md"


# ---------- features -------------------------------------------------------------------------------

def route_positions(climbs):
    """Median hold centre (wall cm) per route over all recordings."""
    return {r: np.median(np.stack([c.holds_cm for c in climbs if c.route == r]), 0) for r in TOP_HOLD}


def hand_events(c):
    """Hand contacts in time order, a re-grab of the same hold by the same hand folded into one event."""
    out, last = [], {}
    for x in c.limb_contacts(HANDS):
        if last.get(x.limb) == x.hold:
            continue
        last[x.limb] = x.hold
        out.append(x)
    return out


def first_touch(events, with_limb):
    seen, seq = set(), []
    for x in events:
        key = (x.limb[0].upper() + str(x.hold)) if with_limb else x.hold
        if key not in seen:
            seen.add(key)
            seq.append(key)
    return seq


def spans(c, y):
    """Per-frame vertical distance from the lowest foot hold to the highest hand hold (established contacts)."""
    T = max(x.end for x in c.contacts) + 1
    hand, foot = np.full(T, -np.inf), np.full(T, np.inf)
    for x in c.contacts:
        if not isinstance(x.hold, int) or x.end - x.start < 6:
            continue
        a, b = x.start + 3, x.end - 3
        if x.limb in HANDS:
            hand[a:b + 1] = np.maximum(hand[a:b + 1], y[x.hold])
        else:
            foot[a:b + 1] = np.minimum(foot[a:b + 1], y[x.hold])
    ok = np.isfinite(hand) & np.isfinite(foot)
    return hand[ok] - foot[ok]


def features(c, pos):
    xy = pos[c.route]
    ev = hand_events(c)
    top = TOP_HOLD[c.route]
    hand_holds = {x.hold for x in ev} - {0}
    foot_holds = {x.hold for x in c.limb_contacts(FEET)} - {0}
    prev, lengths, gains = {}, [], []
    for x in ev:
        if x.limb in prev:
            d = xy[x.hold] - xy[prev[x.limb]]
            lengths.append(float(np.hypot(*d)))
            gains.append(float(d[1]))
        prev[x.limb] = x.hold
    matches = sum(1 for i, x in enumerate(ev) if any(o.hold == x.hold and o.limb != x.limb for o in ev[:i]))
    t_top = [x.start for x in ev if x.hold == top]
    s = spans(c, xy[:, 1])
    return {
        "completed": bool(t_top),
        "truncated_start": min(x.start for x in c.contacts) == 0 and ev[0].hold not in (2, 4, 6),
        "hand_moves": len(ev),
        "hand_holds": len(hand_holds),
        "foot_moves": len([x for x in c.limb_contacts(FEET, on_holds=False)]),
        "smears": sum(1 for x in c.contacts if x.hold == "w"),
        "matches": matches,
        "move_cm": float(np.mean(lengths)),
        "move_max_cm": float(np.max(lengths)),
        "gain_cm": float(np.mean([g for g in gains if g > 0])),
        "span_p95_cm": float(np.percentile(s, 95)),
        "span_max_cm": float(s.max()),
        "time_s": (min(t_top) - ev[0].start) / FPS if t_top else float("nan"),
        "_hand_set": hand_holds,
        "_foot_set": foot_holds,
        "_seq": first_touch(ev, with_limb=False),
        "_lseq": first_touch(ev, with_limb=True),
    }


# ---------- stats ----------------------------------------------------------------------------------

def rankdata(a):
    a = np.asarray(a, float)
    order = a.argsort(kind="mergesort")
    ranks = np.empty(len(a))
    sa, i = a[order], 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    rx, ry = rankdata(x[keep]), rankdata(y[keep])
    if rx.std() == 0 or ry.std() == 0:
        return float("nan"), float("nan"), int(keep.sum())
    r = float(np.corrcoef(rx, ry)[0, 1])
    perm = np.array([np.corrcoef(rx, RNG.permutation(ry))[0, 1] for _ in range(N_PERM)])
    p = (np.sum(np.abs(perm) >= abs(r) - 1e-12) + 1) / (N_PERM + 1)
    return r, float(p), int(keep.sum())


def edit_sim(a, b):
    """1 - Levenshtein(a, b) / max(len)."""
    d = np.arange(len(b) + 1)
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return 1 - d[len(b)] / max(len(a), len(b), 1)


def jaccard(a, b):
    return len(a & b) / max(len(a | b), 1)


# ---------- leave-one-person-out prediction ---------------------------------------------------------

def vote(sets):
    n = Counter(h for s in sets for h in s)
    return {h for h, k in n.items() if k / len(sets) >= 0.5}


def medoid(seqs):
    return max(seqs, key=lambda s: sum(edit_sim(s, o) for o in seqs))


def predict_scores(rows, neighbours):
    """rows: per-recording dicts with person/height/exp/feat. neighbours(row, pool) -> training rows."""
    js, fs, ss, ls = [], [], [], []
    for r in rows:
        pool = [o for o in rows if o["person"] != r["person"]]
        nb = neighbours(r, pool)
        js.append(jaccard(vote([o["f"]["_hand_set"] for o in nb]), r["f"]["_hand_set"]))
        fs.append(jaccard(vote([o["f"]["_foot_set"] for o in nb]), r["f"]["_foot_set"]))
        ss.append(edit_sim(medoid([o["f"]["_seq"] for o in nb]), r["f"]["_seq"]))
        ls.append(edit_sim(medoid([o["f"]["_lseq"] for o in nb]), r["f"]["_lseq"]))
    return np.array([np.mean(js), np.mean(fs), np.mean(ss), np.mean(ls)])


def knn_by(key, k=K):
    def pick(r, pool):
        return sorted(pool, key=lambda o: (abs(o[key] - r[key]), o["climber"]))[:k]
    return pick


def everyone(r, pool):
    return pool


# ---------- report ---------------------------------------------------------------------------------

def main():
    climbs = load_climbs()
    pos = route_positions(climbs)
    rows = []
    for c in climbs:
        rows.append({"climber": c.climber, "person": c.person, "route": c.route, "height": c.height,
                     "exp": c.experience, "f": features(c, pos)})
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say("# Pilot: does body size change the beta? (The Way Up, labels only)")
    say()
    say("Generated by `scripts/wayup_pilot.py`. 2 routes (green 22 holds, orange 31), 11 recordings each, "
        "10 people 156-183 cm (p2 climbed twice: p2a/p2b). Hold positions are wall cm from the bolt-hole "
        "homographies (re-paired, see `wayup_dataset._homography`); a hold sits within 0.7 cm (median) of the "
        "same spot across recordings. Spearman p-values are permutation tests, two-sided, "
        f"{N_PERM} shuffles; with n = 10 treat everything here as a pilot.")
    say()

    # per-climb table
    say("## Per climb")
    say()
    cols = ["hand_moves", "hand_holds", "matches", "smears", "move_cm", "gain_cm", "span_p95_cm", "time_s"]
    say("| rec | route | cm | exp | done | " + " | ".join(cols) + " |")
    say("|" + "---|" * (5 + len(cols)))
    for r in rows:
        f = r["f"]
        flag = "yes" if f["completed"] else "**fell**"
        if f["truncated_start"]:
            flag += " (video starts late)"
        say(f"| {r['climber']} | {r['route']} | {r['height']:.0f} | {r['exp']} | {flag} | " +
            " | ".join(f"{f[k]:.0f}" if isinstance(f[k], float) else str(f[k]) for k in cols) + " |")
    say()

    # correlations, one value per person (p2 = mean of p2a/p2b), complete untruncated climbs only
    say("## Height vs beta features (one row per person, complete climbs only)")
    say()
    say("| route | feature | n | rho(height) | p | rho without p9 (156 cm) | p | rho(experience) | p |")
    say("|---|---|---|---|---|---|---|---|---|")
    feats = ["hand_moves", "hand_holds", "move_cm", "gain_cm", "span_p95_cm", "matches", "time_s"]
    for route in TOP_HOLD:
        people = {}
        for r in rows:
            if r["route"] == route and r["f"]["completed"] and not r["f"]["truncated_start"]:
                people.setdefault(r["person"], []).append(r)
        H = np.array([v[0]["height"] for v in people.values()])
        E = np.array([v[0]["exp"] for v in people.values()])
        not9 = np.array([p != 9 for p in people])
        for k in feats:
            V = np.array([np.mean([r["f"][k] for r in v]) for v in people.values()])
            rh, ph, n = spearman(H, V)
            r9, p9, _ = spearman(H[not9], V[not9])
            re_, pe, _ = spearman(E, V)
            star = " **" if ph < 0.05 else ""
            say(f"| {route} | {k} | {n} | {rh:+.2f}{star} | {ph:.3f} | {r9:+.2f} | {p9:.3f} | {re_:+.2f} | {pe:.3f} |")
    say()

    # holds whose use depends on height
    say("## Holds whose hand use splits by height")
    say()
    say("Holds used by hand by 20-80 % of people; mean height of users vs non-users, permutation p on the difference.")
    say()
    say("| route | hold | y cm | used by | users' mean cm | non-users' mean cm | diff | p |")
    say("|---|---|---|---|---|---|---|---|")
    for route in TOP_HOLD:
        people = {}
        for r in rows:
            if r["route"] == route and r["f"]["completed"] and not r["f"]["truncated_start"]:
                people.setdefault(r["person"], set()).update(r["f"]["_hand_set"])
        hts = {r["person"]: r["height"] for r in rows}
        pids = list(people)
        H = np.array([hts[p] for p in pids])
        found = []
        for hold in range(1, len(pos[route])):
            u = np.array([hold in people[p] for p in pids])
            if not (0.2 <= u.mean() <= 0.8):
                continue
            diff = H[u].mean() - H[~u].mean()
            perm = [H[m].mean() - H[~m].mean() for m in (RNG.permutation(u) for _ in range(N_PERM))]
            p = (np.sum(np.abs(perm) >= abs(diff) - 1e-12) + 1) / (N_PERM + 1)
            found.append((p, hold, u.sum(), len(u), H[u].mean(), H[~u].mean(), diff))
        for p, hold, nu, n, mu, mn, diff in sorted(found)[:6]:
            say(f"| {route} | {hold} | {pos[route][hold, 1]:.0f} | {nu}/{n} | {mu:.1f} | {mn:.1f} | {diff:+.1f} | {p:.3f} |")
    say()

    # leave-one-person-out prediction
    say("## Predicting a climber's beta from the other climbers (leave one person out)")
    say()
    say("Target: the held-out climber's hand-hold set, foot-hold set, hold order (first touch), and hold order "
        "with the hand (L/R). Predictors pick training climbers, then majority-vote the sets and take the medoid "
        f"sequence. kNN uses k = {K}. 'random' = {K} random other climbers, averaged over 500 draws. "
        "Height-kNN's p is a permutation test that shuffles heights between people "
        f"({N_PERM // 5} shuffles): does matching on the real height beat matching on a fake one?")
    say()
    say("| route | predictor | hand-hold Jaccard | foot-hold Jaccard | hold-order sim | hand+order sim |")
    say("|---|---|---|---|---|---|")
    for route in TOP_HOLD:
        R = [dict(r) for r in rows if r["route"] == route and r["f"]["completed"] and not r["f"]["truncated_start"]]
        res = {"everyone (consensus)": predict_scores(R, everyone),
               f"height kNN": predict_scores(R, knn_by("height")),
               f"experience kNN": predict_scores(R, knn_by("exp"))}
        rand = np.mean([predict_scores(R, lambda r, pool: list(RNG.choice(pool, K, replace=False)))
                        for _ in range(500)], 0)
        res["random 3"] = rand
        # permutation null for height-kNN: shuffle heights at the person level
        persons = sorted({r["person"] for r in R})
        real_h = {r["person"]: r["height"] for r in R}
        null = []
        for _ in range(N_PERM // 5):
            fake = dict(zip(persons, RNG.permutation([real_h[p] for p in persons])))
            Rf = [dict(r, height=fake[r["person"]]) for r in R]
            null.append(predict_scores(Rf, knn_by("height")))
        null = np.array(null)
        p_h = ((null >= res["height kNN"] - 1e-12).sum(0) + 1) / (len(null) + 1)
        for name, v in res.items():
            extra = f" (p = {', '.join(f'{x:.2f}' for x in p_h)})" if name == "height kNN" else ""
            say(f"| {route} | {name} | " + " | ".join(f"{x:.3f}" for x in v) + f" |{extra}")
    say()
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
