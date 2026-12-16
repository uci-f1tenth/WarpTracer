# Layered tracks (bridges)

A layered track stacks 2.5D height maps so a road can pass over itself. Run
from the repository root:

```bash
uv run warptracer demo                   # 120 s figure eight -> outputs/bridge.npz
uv run warptracer demo --view            # then open the native Warp viewer
```

The car starts on the ground straight, drives **under** the bridge, around the
left loop, up the ramp, **over** the crossing, down into the right loop and
back. The JSON reports lap progress and wall-contact substeps.

## Model

Each layer is one height field plus a drivable mask on a shared node grid
(`heights`, `free`: `[layers, nx, ny]`). Layer 0 is the floor; higher layers are
decks. Every car carries an integer layer index.

- **Height and tilt.** Physics reads the car's own layer: bilinear height and a
  central-difference gradient give z, pitch and roll. Other layers are ignored,
  so a car under the bridge never sees the deck as ground.
- **Seams.** A car leaves its layer only where it drives off that layer's road
  onto another layer that is drivable *at the same height* (within 3 cm,
  `SEAM_TOLERANCE`). On the figure eight the seams are the far points of the two
  loops, where the ramps meet the floor. Everywhere else, leaving the road is a
  wall: the deck edge over the lower road is a wall for the car on the deck, and
  the embankment beside the lower road is a wall for the car below.
- **Collision.** Per-layer clearance fields tested against samples of the chassis
  outline (5 cm apart), as on image maps, matching the disparity controller's
  margins. The fields are conservative distances to occupied grid cells; only
  image maps smooth their walls.
  Moves that reduce clearance at contact are rejected; moves that increase it
  are allowed, so a car touching a wall can steer away.
- **Sensing and replay.** The grids are turned into one triangle mesh: road
  surfaces, 0.3 m walls along road edges (open at seams), solid embankment under
  the ramps, and a deck slab with an underside over the lower road. LiDAR casts
  against that mesh, which can represent the overhang a single height field
  cannot. Rays that clear the walls, such as those climbing off the deck, return
  no hit.

## Figure-eight geometry

`layers.figure_eight_bridge()` builds the example from parameters:

| Setting | Default |
| --- | --- |
| Loop radius (centerline) / loop centers | 3.0 m / x = ±6 m |
| Road width | 2.0 m |
| Bridge height | 0.7 m (about 2.3 ft), held for 3 m over the crossing |
| Ramp | Cosine profile, ~10 m each side, max grade about 13.6% |
| Crossing angle | 60° |
| Deck thickness / wall height | 0.08 m / 0.3 m |
| Seam overlap | Each layer's road runs 1 m past its seam |
| Grid | 0.05 m, about 23 × 10 m |

Recordings and the JSON sidecar store the generator parameters, not the grids.
Layered tracks built from arrays (such as imported Cartographer maps, below)
embed compressed grids instead.

## Maps from the car (Cartographer)

race_stack's `warptracer_bridge` maps a layered track with one Cartographer per
layer (see its README; it runs on the car or on a replayed WarpTracer
recording). Its `export_maps` saves `<prefix>_layer_N.pgm/.yaml`, one nav2 grid
per layer on one canvas, and `<prefix>_layers.json`, the path the car drove while
mapping (map pose, IMU pitch and layer at every scan). Pass the JSON wherever a
map goes:

```bash
uv run warptracer demo --map maps/track_layers.json         # disparity drive -> outputs/track.npz
uv run warptracer train gpu --map maps/track_layers.json    # PPO
```

A 2D map has no heights, so `scan_layers.py` rebuilds the track from that path:

- **Lap.** The first lap, from the start until the path comes back within 0.5 m
  of it on the same layer and heading. Mapping must start and end on the floor.
  The car rarely returns on its starting line, so the last 3 m are eased onto
  the start.
- **Heights.** Layer 0 is a flat floor. Each trip off it integrates pitch over
  distance, from where the car was last level until it is level again, and its
  drift is removed linearly so it ends at floor height. Every grid node takes
  the height of the nearest lap sample on its layer, so each upper layer must be
  reached from the floor by ramps.
- **Roads.** On each side of the lap, a layer's road reaches the first mapped wall
  (cells no scan reached count as road), at most 2 m. Where no wall was seen,
  as at a ramp foot that only the other layer's scans covered, the width is the
  running median along the lap. A 0.45 m corridor around the lap the car drove is
  always road, and each layer's road runs 1 m past its seams so both layers meet
  there at one height.
- Walls are 0.3 m, as on the figure eight. Checkpoints and recordings embed the
  grids, so evaluation needs no map files.

Measured on the figure eight replayed through Cartographer with 2% odometry scale
error and a 0.001 rad/s gyro bias (race_stack's layered replay): the imported lap
is 42.9 m against 46.0 m true, the bridge 0.79 m high against 0.70 m. The
disparity controller drives two laps in 120 s with zero wall contacts, and PPO
(`train gpu`, 300 updates) laps it in about 10.1 s once moving: five laps in a
60 s evaluation.

## Limits

- The lean model has slope gravity (see [reference](reference.md)), so cars slow
  on the way up the ramp and speed up on the way down, but it never leaves the
  ground.
- The disparity controller is unchanged. Measured on
  the default geometry with the car's measured acceleration and grip: about 137 m
  (three laps) in 120 s with zero wall contacts, averaging about 1.0 m/s climbing
  and 1.2 m/s descending; its 1.5 m/s speed cap is the limit. Other geometry needs
  its own navigation check.
- PPO trains on the figure eight by default (`uv run warptracer train gpu`), and
  on a mapped layered track with `--map <prefix>_layers.json` (see [PPO](ppo.md)).
  Other generated layered geometry has no CLI option yet.
- Imported heights are only as good as the IMU pitch, and a gap in a mapped wall
  lets the road leak out up to 2 m. Layer 0 must be flat.
- Warp 1.17's flat-shading path scrambles meshes (it uploads 64-bit indices that
  OpenGL reads as 32-bit), so replay draws layered tracks and image maps with smooth
  shading (faces still look flat; quads share no vertices).
