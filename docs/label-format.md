# Move list format

One JSON file per problem, `data/labels/<problem>.json`:

```json
{
  "problem": "vital-les-2026-10-18-blue-v4",
  "scan": "data/scans/vital-les-2026-10-18-blue-v4/",
  "video": "data/sends/vital-les-2026-10-18-blue-v4.mp4",
  "climber": { "height_cm": 178, "ape_index_cm": 3 },
  "holds": [
    { "id": "h1", "type": "jug", "note": "start left" },
    { "id": "h2", "type": "crimp" }
  ],
  "moves": [
    { "t": 0.0, "limb": "LH", "hold": "h1" },
    { "t": 0.0, "limb": "RH", "hold": "h1" },
    { "t": 1.4, "limb": "RF", "hold": "h3" },
    { "t": 2.1, "limb": "LH", "hold": "h2", "note": "hip in, drop knee" }
  ]
}
```

- `t` is seconds into the video.
- limbs: `LH` `RH` `LF` `RF`.
- hold ids are assigned per problem; they get mapped to scan geometry in step 2.
