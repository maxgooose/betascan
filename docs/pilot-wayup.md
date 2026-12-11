# Pilot: does body size change the beta? (The Way Up, 2026-12-10)

Labels only, no video. The Way Up (CVPRW 2025, CC-BY 4.0): 2 sport routes on a vertical wall, 11 recordings
each, 10 climbers 156–183 cm. Full tables: [pilot-wayup-tables.md](pilot-wayup-tables.md).

```
python scripts/wayup_fetch.py get "*.csv" "*.json" "*.md" "*.png"   # 13 MB out of the 21 GB zip
python scripts/wayup_pilot.py
```

## What it says

1. **Which holds barely depends on the climber.** A majority vote of the other climbers predicts a held-out
   climber's hand holds at Jaccard 0.93–0.95 and their order at 0.90–0.96. On a marked route the setter has
   already made that choice.
2. **How they use them differs.** Once you also ask which hand takes each hold, agreement drops to ~0.78.
   Foot holds agree only 0.65 on orange. That is where body-aware beta has room.
3. **One height-linked choice (a lead, not a result yet).** Green hold 15 sits 73 cm right of hold 14, at 3.6 m. The three
   tallest climbers (176, 180, 183 cm) all reached right to it. Of the six at 156–173 cm, only one touched it,
   briefly. The rest matched on 14 and went straight up the left. Matching a climber to the 3 nearest in height
   predicts green hand holds better than shuffled heights do (p = 0.02). Orange shows nothing (p = 0.63).
   About 50 tests ran, so this needs replication.
4. **Lessons for our own dataset.** Record hand assignment and feet, not just holds. Recruit for height spread
   (The Way Up has one climber under 171 cm). Pick problems with optional holds or big moves.

## Dataset notes

- **The shipped wall transforms are broken in 20 of 21 recordings.** The two top bolt points are listed
  right-then-left while the world points go left-then-right, so `homography_mat` folds the wall into a bow-tie
  and some holds land kilometres away. Only p1 green is ordered correctly. p2a green ships 350 points and no
  matrix. `wayup_dataset._homography` re-pairs the points by geometry. After that fix, each hold lands within
  0.7 cm (median) of the same spot in every recording. Worth reporting to the authors.
- **Units are cm.** The bolt grid is 15 units. The 95th-percentile body span (lowest foot hold to highest hand
  hold) is 0.77–0.88 × height. Reading the grid as 25 cm, which would match the "8.5 m wall" in the
  description, gives 1.28–1.46 × height, which nobody holds. With cm, the holds top out at 5.2 m.
- p5 green fell around holds 15–16. The p8 orange video starts late, at hold 9. Both are left out of the height
  statistics and the prediction test. One row, `lf (wrong hold)` in p4 green, is parsed as an off-route foot.
