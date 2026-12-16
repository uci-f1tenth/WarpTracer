# Train on a map image

Use an occupancy image: **white is drivable; black, gray and transparent areas
are obstacles**. PNG, PGM (what a car's mapping saves), JPEG and BMP work. An
image has no physical scale, so give meters per pixel: a ROS `map_server` `.yaml`
beside the image already does, and otherwise you set it once. For example, 200
pixels across a known 10 m distance means `0.05` m/pixel. This importer creates a
**flat** track with 1 m walls. It does not infer elevation from pixel brightness.

## Local workflow

```bash
uv run warptracer train gpu --map maps/skirk.yaml     # or maps/skirk.png, with skirk.yaml beside it
uv run warptracer map maps/skirk.yaml                 # check and preview without training
uv run warptracer map maps/my-track.png --resolution 0.05   # no .yaml: write maps/my-track.json
uv run warptracer evaluate --view
```

`map` checks the lap line and the car's clearance and writes
`outputs/maps/<name>.png`: green is the route, orange shows its initial
direction. `train --map` saves the same picture as `<output>/map.png`, and `demo`
saves it as `outputs/<name>_map.png` when the import changed or ignored something.
Look at it before a long run.

Here `gpu` selects the 1,024-car **training settings**; `--map` replaces the default
bridge figure eight. `large` selects 4,096 cars; `smoke` checks the path on CPU.
`--map` takes the image, its `.yaml` or its `.json`. An image uses the scale and
origin of the `.json` or `.yaml` of the same name; if that file names another image,
yours is loaded and a note says so. The output directory is still `outputs/ppo`; use
a different `--output` directory if you want to keep another experiment's checkpoints.
To train on the same map every time, set `map` (and `output`) under `[train]` in
`warptracer.toml` instead ([settings file](config.md)); `--map` typed still wins.

The checkpoint embeds the occupancy bitmap, route, scale and origin. Evaluation
and resume restore that geometry even if the original files are moved.
Resume cannot switch to a new map.

## Maps that need repair

A map that imports as drawn is used as it is. One that does not is repaired: each
change is printed, and the preview shows the original image on the left.

| Problem | Repair |
| --- | --- |
| Road touches the image edge (a map used as drawn has at least one non-white pixel all round) | Adds a wall border |
| Over four million pixels | Crops to the road, leaving world coordinates unchanged (images up to 25 million pixels) |
| JPEG | Always cleaned, since compression blurs pixels |
| Separate white areas | Keeps only the road; on outlines drawn on white paper, the road between them |
| Specks on the road under 0.02 m² and 20 cm long | Removed as noise. A real object that small goes too |
| No closed lap found, or one too close to a wall | A lap midway between the walls round the biggest obstacle, giving way round clutter |

Dead ends, side rooms and open floor are fine. Some things cannot be guessed, and
are reported instead:

- **Several laps are possible:** the road splits round a free-standing wall 2 m or
  longer with room for the car on both sides, such as a pit lane. Objects in a side
  room off the lap do not count.
- **Several areas could be the road:** a second white area, at least a quarter as
  big, also goes round something, or a ring fills 20-50% of the infield of a road
  that runs along the image's edge. (A ring that fills more is taken for a track drawn
  on white paper, and one that fills less for something in the infield.)
- Nothing to drive round (an obstacle of at least 0.25 m², or a divider at least 2 m
  long), or no lap wide enough for the car.

For the first two, give the lap you mean as a `centerline` (below).

A map can import well and still be hard to learn. A dead-end pocket at the end of
a fast straight, beside a hairpin, trapped every training run on
`maps/roboracer_map`: cars drive into it at speed. If such a pocket is not part of
the real track, paint it black in the repaired copy and train on that.

When it repaired the map, `map` also writes the result to
`outputs/maps/repaired/<name>.png`, `.json` and `.csv`. If a repair is not what you
meant, edit it (paint walls, change the CSV) and pass its `.json` to `--map`. Running
`map` on the original again keeps a copy that differs from the repair; delete or
rename it to get a new one.

## Record a disparity drive

```bash
uv run warptracer demo --map maps/wavy_ring.png
```

This drives the disparity controller on the map for 120 s and writes
`outputs/<map name>.npz` and `.json`, including `lap_progress` along the route.
`maps/wavy_ring.png` is a 20 x 20 m ring at 0.05 m/pixel whose centerline radius
(6 m ± about 1.1 m) and lane width (1.6 to 2.4 m) vary with angle, so no two places
look alike to a scan matcher; the controller laps it just under 4 times in 120 s
without wall contact. Maps with tight corners stop the controller; see
[navigation](navigation.md).

## Colab

Open [the PPO notebook](https://colab.research.google.com/github/yuywe/WarpTracer/blob/performance-prototype/notebooks/ppo_colab.ipynb).
After setup, set `use_png = True`, set `meters_per_pixel`, and run the map cell.
Upload one PNG when prompted. The cell creates the sidecar, validates it and
displays the route preview. Continue with the normal training/evaluation cells.
Leave `use_png = False` for the bridge figure eight. Resuming restores the
checkpoint map without requiring another upload; leave `use_png = False` in
that case.

## Map settings

From a `.yaml`, `image`, `resolution`, `origin` (x and y; yaw is not applied) and
`negate` are used. Its free and occupied thresholds are not: only clearly white
pixels are road, so unknown gray is always a wall. ROS ignores keys it does not know,
so the optional settings below can go in the `.yaml` too.

With both a `.yaml` and a `.json`, the image uses the `.json` alone, unless that gives
no `resolution`; then, and whenever you pass the `.yaml`, the `.yaml` decides and the
`.json` only adds settings it lacks. So a `.json` of just
`{"centerline": "my-track-centerline.csv"}` adds a lap line to a ROS map. The sidecar
`map --resolution` writes is deliberately small:

```json
{
  "image": "my-track.png",
  "resolution": 0.05
}
```

Paths are relative to that file. Optional settings:

| Setting | Default | Meaning |
| --- | --- | --- |
| `origin` | `[0.0, 0.0]` | World XY of the image's bottom-left pixel corner, in meters; no yaw rotation |
| `free_threshold` | `0.95` | Minimum grayscale brightness in [0,1] to count as free; e.g. ROS-style unknown gray 205 stays blocked |
| `negate` | `false` | Invert brightness for black-free/white-occupied images; transparent pixels remain blocked |
| `wall_height` | `1.0` | Uniform obstacle height in meters |
| `reverse` | `false` | Reverse the route direction; inferred routes otherwise run counterclockwise |
| `centerline` | automatic | CSV with ordered world-space `x,y` coordinates, no header; closes from last point to first |

For ambiguous images, draw/supply an ordered route and set, for example,
`"centerline": "my-track-centerline.csv"`. Include enough points to follow every
corner. The importer resamples it at approximately 0.1 m and checks the whole
loop's clearance. Where two laps are comparably likely it asks for one rather than
choosing. Colors are converted to grayscale; decorative racing photos or colored track
diagrams should first be converted into an occupancy mask. A 16-bit image may hold
10 to 16-bit data: the top of the range its brightest pixel falls in counts as white.

## Runtime behavior and limits

- Pixels become one shared geometry used by all cars; preprocessing runs once on
  CPU. Walls are lines traced between free and occupied pixels, then smoothed so
  that slanted and curved walls are not staircases; no wall moves by more than
  half a pixel. LiDAR casts against them (replay draws the same mesh) and
  collision measures distance to them, so the two agree.
- Collision tests the outline of the 0.52 x 0.26 m chassis, sampled every 5 cm as
  on layered tracks, at every 240 Hz substep. Contact is reported within 2.5 cm
  of a real touch at rest and 3.7 cm at 6 m/s, and a move away from a wall is
  allowed. The car must fit at every spawn point with 4.5 cm to spare.
- Cars spawn along the validated route with the existing small heading variation.
  Reward is signed continuous route-distance progress, with the existing failure,
  lap and timeout rules. Local segment projection preserves route order through
  nearby hairpins. Each full forward route length completes a lap and pays its
  bonus; the episode continues.
- On lanes narrower than about 0.8 m, training's wall penalty (see [PPO](ppo.md))
  outweighs the progress earned at 2 m/s even down the middle, so such a map may load
  and still not be learnable.
- Resolution controls physical scale, not resampling: resizing the image
  requires updating meters per pixel. Coarse pixels give coarser walls.
- Checkpoints trained on an image map before December 2026 learned with a 0.29 m
  collision circle, on a track about 19 cm narrower on each side. They still load
  and evaluate; retrain for the best result.
- Warp playback draws a flat road and the LiDAR's wall mesh.
- This adds occupancy maps, not height-map import, SLAM, bridges, map randomization
  or interacting cars. GPU throughput and learning on a new map still need testing
  on your CUDA machine/Colab.
