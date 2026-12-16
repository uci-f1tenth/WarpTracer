# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

WarpTracer is a minimal GPU-accelerated racing simulator built on NVIDIA Warp:
a box car with vehicle-mounted LiDAR, driving a two-layer figure eight, a PNG
occupancy map or a layered map built by the real car's Cartographer (race_stack),
navigated by a reactive disparity-extender controller or a PPO policy. A flat walled
room remains as the physics/LiDAR test arena. Replays use Warp's native OpenGL
viewer or an offscreen MP4. Active work is on the `performance-prototype` branch
(not `main`).

## Commands

Run everything from the repository root; `uv` manages the single root environment
(no nested project, no second venv).

```bash
uv run warptracer demo                      # 120 s disparity drive on the bridge -> outputs/bridge.npz (+ .json)
uv run warptracer demo --view               # ...then open the native Warp viewer (--video: offscreen MP4)
uv run warptracer demo --follow             # camera tracking the car (optional altitude, default 20 m)
uv run warptracer demo --map maps/wavy_ring.png   # map image (or <prefix>_layers.json) -> outputs/wavy_ring.npz
uv run warptracer demo --seconds 60         # override one setting; see --help for the rest

uv run warptracer view outputs/bridge.npz   # reopen a recording (add --video to render an MP4 instead)

uv run warptracer config                    # write warptracer.toml (every setting commented out), or list what it sets
uv run warptracer demo --config other.toml  # any command but map: read another settings file

uv run warptracer map maps/skirk.yaml                       # check a map (repairing it if needed) + preview
uv run warptracer map maps/my-track.png --resolution 0.05   # no .yaml: create a JSON sidecar too
uv run warptracer train smoke               # PPO path check on CPU; presets: smoke, gpu, large
uv run warptracer train gpu                 # PPO on the bridge figure eight (gpu/large need CUDA)
uv run warptracer train gpu --map maps/my-track.png         # train on a map image
uv run warptracer train gpu --map maps/track_layers.json    # train on a layered Cartographer map from the car
uv run warptracer evaluate --view           # evaluate outputs/ppo/checkpoint.pt (or --video)

uv run warptracer benchmark                 # quick preset (CPU-friendly) -> outputs/quick.json
uv run warptracer benchmark navigation      # LiDAR vs. disparity control on the bridge; requires CUDA
uv run warptracer benchmark batches         # independent-car scaling; requires CUDA
uv run warptracer benchmark fusion          # fused vs. unfused physics; requires CUDA
uv run warptracer benchmark --help

uv run --extra dev pytest -q                # run the full test suite
uv run --extra dev pytest tests/test_disparity.py -q         # single test file
uv run --extra dev pytest tests/test_disparity.py::test_name -q  # single test
```

The `navigation`, `batches`, and `fusion` presets fail immediately without a CUDA
GPU; only `quick` (default) runs on CPU. First run compiles Warp kernels.
Without `--view`/`--video`, demos and evaluation only save the recording; no
graphics context is created. The viewer needs an NVIDIA CUDA driver and an
OpenGL context (Warp 1.17 allocates CUDA pinned memory even in its fallback), so
it can't run on a CPU-only host, though simulating and recording still work there.

## Architecture

**Physics.** `Simulation` (`simulation.py`) runs a custom planar bicycle model
(`lean.py`) as hand-written Warp kernels, supporting batched, independent cars
(`num_envs=N`), terrain-following height/tilt and slope gravity. `bicycle_step` is the
one integrator; `integrate_bicycle` (the flat room), `integrate_map` (`map_kernels.py`)
and `integrate_layers` (`layer_kernels.py`) wrap it with track-specific collision.
All read their constants from the `BicycleParams` struct and advance state in place.
Without a `track`, `Simulation` uses the flat walled room (`scene.Track`).

**Execution model.** `TransitionRunner` (`execution.py`) owns stepping once created
— don't interleave `sim.step()`/`sim.reset()` with an active runner. A "transition"
is a fixed bundle of physics substeps plus one LiDAR scan at the end. Two independent axes combine:
- `backend`: `"eager"` (Python submits each op) vs. `"graph"` (Warp CUDA/CPU-API
  graph captured once, replayed via `wp.capture_launch`).
- `integrator`: `"unfused"` (one kernel launch per substep) vs. `"fused"` (all
  substeps of a transition in one kernel).
Every fused/graph variant is validated bit-for-bit (within tolerance) against
unfused eager execution before being trusted for timing — see
`benchmark.py:validate_pair`. The runner's controller is `manual`, `disparity`, or
`circle` (a scripted circle used by the physics/LiDAR benchmarks).

**Driving stack.** `scene.py` holds static geometry (`Track` room, `Vehicle`
dataclasses); `driving.py` holds `DriveConfig` (tire/steering force parameters); acceleration,
braking, speed gain and `Vehicle.friction` (grip) are the real car's, measured by warporacer.
`Simulation.run()` takes an optional per-step Python controller callback for
scripted driving. Coordinates are Z-up, X-forward, Y-left; poses are `x,y,z,qx,qy,qz,qw`.

**Sensing.** `lidar.py` (`MountedLidar`, `LidarConfig`) adapts the vendored ray
caster in `src/racesense3d/` (copied unchanged from an earlier `sensor-prototype`
commit — treat as a stable third-party-style dependency, not code to casually
refactor) to the moving vehicle and the track's triangle mesh (`track.mesh()`;
the room builds its own from its walls). Scans run on the simulation device;
sensing adds no physics forces. The host vehicle is excluded from its own
ray-casting mesh.

**Navigation.** `disparity.py` (`DisparityController`) implements a range-disparity
extender (Otterness-style) reading the latest LiDAR scan and writing throttle/brake/
steering directly into the device command buffer each transition. It converts the
selected ray to a bounded-lookahead bicycle steering angle and drives closed tracks
only (map or layered; the room is rejected). This is a prototype heuristic
controller, not a collision guarantee or a trained policy — no map, localization,
RL, or reversing/recovery behavior.

**Batches.** `num_envs=N` runs N fully independent cars
(shared static track geometry, separate everything else — state, scans, controller
state). Cars cannot see or collide with each other. Single-car code (`num_envs=1`)
is the N=1 special case of the same APIs.

**Recording/replay.** `simulation.py:Simulation.run()` drives either a Python
callback controller or a `TransitionRunner`, from a fresh `reset()`, and returns a
`Trajectory` (poses, velocities, actions, optional `LidarRecording`).
`playback.py:save_recording` writes a self-contained `.npz` (numeric arrays plus
embedded versioned JSON scene/metadata strings, no pickle) and `demo.py` also
writes a `.json` metadata sidecar. `playback.py:play` replays it with
`warp.render.OpenGLRenderer` (pyglet window; or offscreen frames encoded to MP4
via ImageIO/FFmpeg). Playback only replays recorded motion at 30 display FPS and
never reruns physics. Rendering happens after simulation and is excluded from
reported throughput.

**Maps and PPO.** `maps.py` (`MapTrack`, `load_map`) imports occupancy images
(white = drivable; PNG/PGM/JPEG/BMP) as flat tracks with 1 m walls, taking the
scale from a same-stem `.json` sidecar or ROS `.yaml` (`_find_settings` has the precedence rules). `walls.py` traces the wall
lines and smooths them by at most half a pixel; LiDAR, replay and collision
(`map_kernels.py`, chassis outline against the distance to those lines) share
them. A map that fails to import as drawn is repaired by `map_repair.py` (wall
border, crop, specks, a lap line midway between the walls); a map that imports as
drawn keeps its pixels and lap line, which `test_map_import.py` pins.

`train.py` runs batched PPO from LiDAR plus vehicle features
(presets `smoke`/`gpu`/`large`) on the bridge figure eight by default, or `--map`. Its two
actions are rates that move a steering and a speed setpoint (`rl_env._commands`), integrated like
race_stack's `warporacer_node`; the speed loop in `bicycle_step` follows the speed setpoint.
Checkpoints carry `ppo.CHECKPOINT_VERSION` (2); older ones are rejected with a retrain message.
`rl_env.py` scores progress along the track's route, and on image maps still measures the
reward's wall margin from the circle enclosing the chassis, not from the outline that
collides. At a terminal `train` first asks whether to log to Weights & Biases (`--wandb`/`--no-wandb` skip the question; non-TTY stdin, as in tests and
notebooks, never asks). Checkpoints embed the map
geometry, so evaluation and resume restore it without the original files. See
`docs/ppo.md` and `docs/png-maps.md`.

**Layered tracks.** `layers.py` (`LayeredTrack`, `figure_eight_bridge`) stacks 2.5D
height layers (floor + decks) so a road can cross over itself; `layer_kernels.py`
integrates them. Each car carries a layer index and switches only at seams, where
another layer is drivable at the same height. Physics reads grids; LiDAR/replay use
a mesh built from them. `rl_env.py` respawns each car on its route sample's layer.
`scan_layers.py` builds a layered track from race_stack's per-layer Cartographer
maps (`load_map("<prefix>_layers.json")`, so `--map` takes it): heights from the
mapping lap's IMU pitch, roads out to the mapped walls. See `docs/layers.md`.

**CLI.** `cli.py` is a thin dispatcher (`demo`, `benchmark`, `train`, `evaluate`,
`map`, `view`, `config`) to the `main` of `demo.py`, `benchmark.py`, `train.py`, `maps.py`,
`playback.py` and `settings.py`. `benchmark.py:PRESETS` centralizes workload/device/env-count/
duration combinations so adding a new benchmark preset is a dict entry plus
`make_runner` wiring, not new argument-parsing code.

**Settings file.** `settings.py` layers the git-ignored `warptracer.toml` (one table
per command, plus `[demo.disparity]`, `[train.episode]` and `[train.ppo]` for dataclasses
with no flags) under typed flags: code defaults < the file's preset < the file's values
< a typed preset < typed flags. Each command declares a `settings.Command` and calls
`settings.parse` in place of `parse_args`; `warptracer config` writes the template from
those declarations, so a new flag reaches the file with no extra code (under "More
settings" until it is added to its command's `groups`, which order the template). Tests run as if
the file were absent (`tests/conftest.py`). See `docs/config.md`.

## Working in this codebase

- Units throughout are meters, kilograms, seconds, radians.
- When changing physics, tire forces, or terrain, re-run the relevant
  parity/validation tests (`test_lean.py`, `test_slope_gravity.py`, `test_layers.py`,
  `test_map_collision.py`, `test_walls.py`,
  `test_benchmark.py`'s `validate_pair` path) — fused/graph paths are only trusted
  because they're checked against unfused eager execution.
- `docs/` has the authoritative behavioral detail for vehicle/sensor parameters
  (`docs/reference.md`), the settings file (`docs/config.md`), the disparity
  controller (`docs/navigation.md`), benchmark presets/units (`docs/benchmarking.md`), playback/video (`docs/playback.md`),
  layered tracks and Cartographer maps (`docs/layers.md`), image maps
  (`docs/png-maps.md`) and PPO (`docs/ppo.md`).
  Prefer updating these alongside behavior changes rather than duplicating detail
  in code comments.
- `VALIDATION.md` records point-in-time test/behavior validation runs (including
  GPU results that can't be reproduced in a CPU-only environment) — treat it as a
  changelog of verification evidence, not living documentation. Entries about the
  removed oval track and grid LiDAR are kept and marked as removed.
- There is an untracked top-level `racesense3d/` directory (a separate nested
  checkout with its own `.venv`) alongside the tracked `src/racesense3d/` package —
  these are different things; don't confuse them, and don't assume the top-level
  one needs to stay in sync with anything.
