# WarpTracer

A minimal GPU racing simulator built on NVIDIA Warp: box cars with vehicle-mounted
LiDAR, driven by a reactive disparity controller or a PPO policy. Cars run on a
two-layer figure eight that crosses over itself, an occupancy image, or a layered
map built by the real car's Cartographer. Physics, sensing and PPO rollouts run on CUDA, with thousands of
independent cars in a batch; everything also works on CPU for small checks. Cars
cannot see or collide with each other.

Work is on the `performance-prototype` branch.

## Get started

Install Git and [uv](https://docs.astral.sh/uv/), then:

```bash
git clone --branch performance-prototype https://github.com/yuywe/WarpTracer.git
cd WarpTracer
uv run warptracer demo --view
```

Run commands from the repository root; uv installs dependencies and uses one
environment there. The first simulation run compiles kernels.

The demo drives the bridge figure eight for **120 simulated seconds of LiDAR
navigation** with 108 beams at 60 Hz.
With `--view`, the recorded run opens in Warp's native window. Use Space to pause,
Left/Right to seek, R to restart, mouse drag to look and WASD to move the camera.
The `.npz` embeds the scene, poses, controls and scans; `.json` saves the settings.
To reopen it, run `uv run warptracer view outputs/bridge.npz`.
Viewing uses NVIDIA CUDA/OpenGL; simulation and recording also work on CPU.
For Colab, use `--video` to export an MP4. [Viewing and video details](docs/playback.md).

## Common commands

| What you want | Command | Output |
| --- | --- | --- |
| Under and over a bridge, with native playback | `uv run warptracer demo --view` | `outputs/bridge.npz` |
| Drive an image or layered map | `uv run warptracer demo --map maps/wavy_ring.png` | `outputs/wavy_ring.npz` |
| Quick performance check | `uv run warptracer benchmark` | `outputs/quick.json` |
| Other benchmarks (CUDA): `navigation`, `batches`, `fusion` | `uv run warptracer benchmark navigation` | `outputs/navigation.json` |
| PPO on the bridge figure eight (1,024 cars, CUDA); asks whether to stream it to Weights & Biases | `uv run warptracer train gpu` | `outputs/ppo/checkpoint.pt` |
| Check a map and preview its lap line | `uv run warptracer map maps/skirk.yaml` | `outputs/maps/skirk.png` |
| Set the scale of a map with no `.yaml`, once | `uv run warptracer map maps/my-track.png --resolution 0.05` | `outputs/maps/my-track.png` |
| PPO on your own map (PNG, PGM, JPEG, BMP) | `uv run warptracer train gpu --map maps/my-track.png` | `outputs/ppo/checkpoint.pt` |
| PPO on a layered Cartographer map | `uv run warptracer train gpu --map maps/track_layers.json` | `outputs/ppo/checkpoint.pt` |
| Evaluate and view a trained policy | `uv run warptracer evaluate --view` | `outputs/ppo/evaluation.npz` |
| Render an MP4 for Colab | `uv run warptracer demo --video` | `outputs/bridge.mp4` |

Use `--help` on any command for advanced settings; add an option only when you need
to change something, such as `uv run warptracer demo --seconds 60`. To keep settings
between runs, `uv run warptracer config` writes `warptracer.toml` with every setting
commented out at its default (reward and PPO settings included); uncomment what you
want to change, and typed options still win. [Settings file](docs/config.md).

## Colab

Select **Runtime → Change runtime type → GPU**, then open a notebook:

- [Driving replay](https://colab.research.google.com/github/yuywe/WarpTracer/blob/performance-prototype/notebooks/rigidbody_colab.ipynb): run setup, simulate and render with Warp, then play the MP4. It drives the bridge unless you set `track_map`.
- [PPO training](https://colab.research.google.com/github/yuywe/WarpTracer/blob/performance-prototype/notebooks/ppo_colab.ipynb): run setup, train with `preset = "gpu"`, inspect learning, then evaluate, display the Warp-rendered MP4, and download the checkpoint/recording.

## Details and development

- [Navigation behavior and limits](docs/navigation.md)
- [Layered tracks and maps from Cartographer](docs/layers.md)
- [Benchmark presets, timing, and batch API](docs/benchmarking.md)
- [PPO presets, episodes, checkpoints and reference review](docs/ppo.md)
- [Image maps: import, repair, preview and Colab upload](docs/png-maps.md)
- [Warp native playback and Colab videos](docs/playback.md)
- [Vehicle, LiDAR, controls, and saved arrays](docs/reference.md)
- [Validation results and model limits](VALIDATION.md)

Run tests, including PPO, with `uv run --extra dev pytest -q`.
