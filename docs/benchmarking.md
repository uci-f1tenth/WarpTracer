# Benchmarks

[Quick start](../README.md) · [Validation results](../VALIDATION.md)

## Choose a preset

```bash
uv run warptracer benchmark navigation
```

Presets set the workload, car counts, execution mode, duration and output path.
All use 108 LiDAR beams, 240 Hz physics, 60 Hz transitions and three trials. Every
trial warms up for at least two real and two simulated seconds.

| Preset | Comparison | Cars | Simulated seconds per trial | Output |
| --- | --- | --- | ---: | --- |
| `quick` (default) | Eager vs. graph; physics, LiDAR, recording | 1 | 10 | `outputs/quick.json` |
| `navigation` | LiDAR baseline vs. live disparity control, on the bridge | 1, 64, 256 | 100 | `outputs/navigation.json` |
| `batches` | Physics and LiDAR as car count increases | 1, 64, 256, 1024 | 100 | `outputs/batches.json` |
| `fusion` | Fused vs. unfused physics; physics and LiDAR | 1 | 1000 | `outputs/fusion.json` |

`quick` chooses CUDA when available, otherwise CPU, and uses fused physics. The
other presets require CUDA and use graph replay. Select a GPU runtime in Colab. For
a small CPU check use `uv run warptracer benchmark`; CPU timings do not measure GPU
performance.

Duration is **per car**. Batched cars have independent states and scans on copies
of the same static track. They do not interact. `quick`, `batches` and `fusion`
drive scripted circle commands in an 8 m room. `navigation` runs on the bridge
figure eight, where the disparity controller laps; its LiDAR baseline drives the
scripted circle there. Navigation consumes scans to choose controls, so its
comparison includes both controller work and the changed trajectory.
These benchmarks contain no learning, policy inference, rewards or auto-resets.
For the complete training workflow, see [PPO](ppo.md).

## Read the results

Each run prints progress and writes its JSON report. Repeating a preset overwrites
its previous report; copy it or choose `--output` to keep multiple runs.

| Metric | Meaning |
| --- | --- |
| Batch transitions/s | Advances of the entire batch per wall-clock second; also the rate per car |
| Aggregate transitions/s | Batch transitions/s × number of cars |
| Aggregate physics substeps/s | Aggregate transitions/s × substeps per transition |
| Simulated seconds/s per car | Simulation speed relative to real time |
| `timing_variable` | Slowest/fastest trial time exceeds 1.2; does not identify a cause |

One transition normally contains **four 1/240-second physics substeps and one
LiDAR scan**. Thus control and sensing run at 60 Hz. Count transitions separately
from physics substeps when comparing simulators.

Elapsed time includes Python submission, GPU waiting, physics, sensing and any
recording copies. It excludes setup, compilation, validation, warmup, reset and
disk writes. It is end-to-end throughput, not pure kernel throughput.

## Change a setting only when needed

Options override preset settings. For example, keep the navigation workload but
run one car:

```bash
uv run warptracer benchmark navigation --envs 1
```

To keep an option between runs, put it under `[benchmark]` in `warptracer.toml`
([settings file](config.md)). The file's values override its preset; a preset or
option you type overrides the file.

| Option | Use |
| --- | --- |
| `--seconds 1000` | Change simulated duration per trial |
| `--envs 1 64 4096` | Choose independent car counts |
| `--trials 5` | Change repeats per configuration |
| `--device cpu` | Explicit CPU execution; use small batches and short durations |
| `--lidar-beams 1080` | Dense scan comparison |
| `--substeps 6` | 40 Hz control and sensing; recording also needs `--record-hz 20` or `40` |
| `--output outputs/my-run.json` | Save to a different path |
| `--track bridge` | Run a custom workload on the bridge; `--cases navigation` requires it |

Use `uv run warptracer benchmark --help` for all options.

## Graphs, fusion and validation

Eager execution submits operations from Python each transition. Graph execution
captures the operation sequence once and replays it. Unfused physics launches a
kernel per substep; fused physics advances those same substeps inside one kernel.
Graph replay and fusion work together. Both preserve the physics timestep,
steering rate limits, tire grip and collision checks at every substep.

Every fused or graph variant is compared against unfused eager execution before
timing. Validation checks all cars' poses, velocities, controls, motion states,
contact counts, scans and clocks; navigation also checks filtered scans and goals.
Separate tests compare batch entries against independent single-car runs,
including selected entries of a 4,096-car navigation batch on the bridge.

Warmup submits full-trial chunks and checks both duration minima between chunks,
so it can overshoot by one chunk. The report records the actual warmup.

## Python batch API

```python
import numpy as np
from warptracer.execution import TransitionRunner
from warptracer.lidar import LidarConfig
from warptracer.simulation import Simulation

sim = Simulation(device="cuda:0", num_envs=64, lidar=LidarConfig(frequency=40))  # the flat test room
runner = TransitionRunner(sim, backend="graph", integrator="fused", substeps=6)
commands = np.zeros((64, 4), dtype=np.float32)
commands[:, 2] = np.linspace(-.2, .2, 64)
commands[:, 3] = 1.0
sim.set_commands(commands)
for _ in range(40):
    runner.advance()
poses, velocities = sim.snapshot()  # Host copy: (64, 7), (64, 6)
sensor_poses, ranges, valid = sim.lidar.snapshot()  # (64, 7), (64, 108), (64, 108)
runner.reset()
```

Command columns are throttle, brake, steering radians and target speed m/s.
Target speed `-1` selects direct throttle/brake; `>= 0` selects speed control.
Scalar setters broadcast to all cars. Device controllers can write the stable
command buffer on the simulation stream; invalidate the command cache before
returning to scalar setters. LiDAR device buffers are reused each transition.

The runner owns stepping/reset; do not interleave `sim.step()` or `sim.reset()`.
Reset affects the whole batch. Collision flags describe the final substep;
contact counters accumulate all contacting substeps. Recorded demos support one
car. Use the runner for batches.
