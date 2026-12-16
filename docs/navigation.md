# LiDAR navigation

Run from the repository root:

```bash
uv run warptracer demo
```

This drives the bridge figure eight ([layered tracks](layers.md)) for 120 simulated
seconds with 108 beams at 60 Hz, using CUDA when available and otherwise CPU. Add
`--map` to drive an image map or a layered Cartographer map instead. Run
`uv run warptracer view outputs/bridge.npz` for native Warp playback on your GPU
machine, or add `--video` to the demo for Colab. The NPZ retains poses, applied controls and scans; the JSON records
controller settings and `wall_contact_substeps`. This counter counts every
physics substep touching a wall, including contacts inside a fused transition.
It is not a count of distinct crashes.

## Controller

The implementation follows the range-disparity extension described by
[Nathan Otterness](https://nathanotterness.com/2019/04/the-disparity-extender-algorithm-and.html).
It finds adjacent range jumps and extends the nearer distance into the farther
side by half the chassis width plus a margin. Overlaps keep the nearest distance.
Original scans are preserved. The controller selects a long clear direction
within 80 degrees of forward, with a small preference for straighter targets.

Speed decreases with steering and forward clearance. Braking uses the existing
speed controller and tire grip limits; steering keeps its existing rate limit.
The braking allowance also checks the selected target's filtered distance,
accounting for the sensor position and half the chassis length.
Rays with no return count as open out to the range cap, since a ray can clear a
low wall and hit nothing. The sensor's validity mask does not distinguish a miss
from a near-clipped obstacle, so an obstacle nearer than the sensor minimum also
reads as open. A scan with no returns at all stops the car.

The selected clear ray is converted to a bicycle steering angle with a 2 m bounded
lookahead (`steering_lookahead` in the Python config), instead of using ray bearing
directly as steering. Targets come entirely from LiDAR: there is no
centerline-following controller or map input. The scanner stays aligned with the
tilted chassis. A side-clearance stop is the fallback.

The controller drives closed tracks only (the bridge, image maps and layered maps);
the flat test room is rejected. These are prototype heuristics, not a collision
guarantee or a racing policy. There is no reversing/recovery planner: a blocked or
narrow situation can leave the car stopped. No map, localization, reward or PPO is used.

Image maps (`uv run warptracer demo --map maps/wavy_ring.png`) collide with the
chassis outline, as layered tracks do, so disparities are extended by half the car
width plus `safety_margin` on both. The controller laps smooth tracks such as
`maps/wavy_ring.png`, but tight corners still stop it, because it cannot reverse:
in 120 s it came to a stop on nine of the other ten maps in `maps/`, `IV_26` and
`berlin` among them, without touching a wall.

We also reviewed the controller in
[uci-f1tenth/race_stack](https://github.com/uci-f1tenth/race_stack/blob/main/disparity_extender/disparity_extender/disparity_extender.py).
Despite its name, that version selects the center of a sliding window with the
greatest minimum clearance; it does not extend adjacent disparities. It uses
clearance at the selected target to limit speed. Our controller retains actual
disparity extension, physical steering angles and braking limits. Its 300-beam
window and normalized steering settings are not directly usable with our
108-beam scan. ROS scan-dropout handling is unnecessary for this synchronous
simulation, where each transition produces the next scan.

## Execution and configuration

Control consumes the current scan, advances physics, then produces the next scan.
Reset produces a fresh initial scan and clears the controller's filtered scan. Control
runs once per scan, with no scan copies to the CPU. Each batched car has separate
commands and controller state and cannot see the other cars.

The demo's controller settings are `[demo.disparity]` in the
[settings file](config.md). The demo and benchmark presets use 60 Hz sensing/control. At 40 Hz, use
`--lidar-hz 40 --record-fps 20` for the demo. Duration and recording intervals
must contain whole transitions.

```python
from warptracer.disparity import DisparityConfig
from warptracer.execution import TransitionRunner
from warptracer.layers import figure_eight_bridge
from warptracer.lidar import LidarConfig
from warptracer.simulation import Simulation

sim = Simulation(track=figure_eight_bridge(), device="cuda:0", num_envs=256,
                 lidar=LidarConfig(beams=108, frequency=60))
runner = TransitionRunner(sim, backend="graph", integrator="fused", substeps=4,
                          controller="disparity",
                          disparity_config=DisparityConfig(max_speed=1.5))
runner.advance()
# runner.navigator.filtered and .goals are borrowed device arrays.
# .goals contains [target angle radians, best filtered distance meters];
# both values refer to the selected beam.
runner.reset()
```

The controller requires an unrotated, horizontal LiDAR mount, at least three
beams, forward coverage, at least one beam inside the configured search sector,
and a field of view from 180 up to (excluding) 360
degrees. Defaults are tested with 108 beams. The extension pass currently checks
all disparities per output beam (quadratic in beam count); dense scans increase
controller work as well as raycasting work.

Calling `DisparityController.update()` directly also invalidates the scalar
command cache, allowing subsequent manual setters to replace device commands.

On a Colab GPU runtime, compare navigation against the LiDAR baseline:

```bash
uv run warptracer benchmark navigation
```

This comparison measures both the added controller work and its changed vehicle
trajectory. It is not an isolated timing of the disparity kernels.
The preset writes `outputs/navigation.json`; see [benchmark presets](benchmarking.md)
for its settings and result units.
