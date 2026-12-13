# Vehicle and sensor reference

[Back to the quick start](../README.md) · [Benchmark guide](benchmarking.md)

## Vehicle-mounted LiDAR

The four Python library files in `src/racesense3d/` are copied **unchanged** from
[`sensor-prototype` commit 51b2d1c](https://github.com/yuywe/WarpTracer/tree/51b2d1c8a4c4460d1b1828e5b0240ee287ba577d/racesense3d/src/racesense3d).
`warptracer/lidar.py` adapts that reusable ray caster to the vehicle and track.
Both packages use the existing root uv project; there is no nested project or
second environment. Only LiDAR is instantiated; camera code is not used.

| Setting | Default |
| --- | --- |
| Beam layout | 108 beams in one horizontal ring, -135° to +135°, ordered right to left |
| Range | 0.021 m minimum, 30 m maximum |
| Rate | CLI demos/presets: 60 Hz; Python `LidarConfig()`: 30 Hz; independent of pose recording rate |
| Mount translation | The real car's 0.2733 m forward, 0.096 m up from the rear-axle center (`base_link`); with the 0.32 m wheelbase, 0.1133 m forward of and 0.096 m above the chassis center |
| Mount orientation | Aligned with the chassis; follows its yaw, pitch, and roll |
| Scanned surfaces | Room: walls/floor; maps and layered tracks: their road and wall mesh |
| Host vehicle | Excluded from the ray-casting mesh |
| Replay | Up to 180 returns and 30 ray lines; all beams are saved |

The room's static sensor mesh is built once from `Track.barriers()`, so wall dimensions
and positions match physics and playback. A floor patch extends beyond the walls
by the maximum sensing range. This covers floor hits while the car is inside the
enclosure. The added ray-casting mesh has 50 triangles and is never rendered.
Image maps scan vertical walls traced between free and occupied pixels and smoothed
by at most half a pixel, the same mesh replay draws and the same lines collision
measures to (see [image maps](png-maps.md)). Layered tracks scan their road, wall
and deck mesh (see [layered tracks](layers.md)).

Each scan uses the composed **world-from-body × body-from-sensor** transform.
The pose and ray-casting kernels run on the simulation device; sensing adds no
forces or bodies. Scans are instantaneous snapshots, with no rotating-scan timing,
noise, or dropout. A miss or filtered hit returns `far` with `valid=False`;
too-near surfaces still occlude anything behind them.

```python
from warptracer.lidar import LidarConfig
from warptracer.simulation import Simulation

sim = Simulation(lidar=LidarConfig(), device="cpu")
circle = lambda sim, time: sim.set_target_speed(1.0, steering=0.25)
trajectory = sim.run(duration=10, controller=circle)
scans = trajectory.lidar
print(scans.ranges.shape)   # (301, 108): initial scan plus 30 scans/s
points = scans.points(30)  # scan at 1 second, world XYZ; invalid returns are NaN
```

For manual stepping, `sim.lidar.result` exposes the existing `Scan` object and
its device-resident `values`/`valid` buffers. `sim.lidar.timestamp` gives the latest
scan time. Buffers are reused by the next scan; copy explicitly if retaining them.
The controller sees the latest completed scan before the next physics step.
`reset()` restores the car and immediately refreshes the time-zero scan.
Python callers can omit `lidar` to run the original sensor-free simulation.

NPZ data includes:

| Array | Shape / meaning |
| --- | --- |
| `lidar_times` | `(scans,)`, seconds from reset |
| `lidar_poses` | `(scans, 7)`, sensor world position + XYZW quaternion |
| `lidar_ranges` | `(scans, beams)`, meters |
| `lidar_valid` | `(scans, beams)`, boolean |
| `lidar_directions` | `(beams, 3)`, unit rays in sensor coordinates |

Use the LiDAR timestamps when pairing scans with vehicle poses: the rates can
differ. A run ending between scan ticks keeps the last scheduled scan rather
than inventing an extra sample. Replay holds each scan in world coordinates
until the next scan, while pose frames follow their own timeline.

## Driving model

Cars are a single 0.52 × 0.26 × 0.12 m, 3.2 kg box. Without a track, `Simulation`
uses a flat 12 × 6 m walled room, the test arena. There are no wheel meshes or joints.

| Part | Lean physics |
| --- | --- |
| Motion | Planar bicycle; surface-following height/tilt on layered tracks |
| Tire forces | Two axles with slip-velocity damping and shared longitudinal/lateral grip budgets |
| Steering | Front axle, ±0.418 rad limit, 1.5 rad/s rate limit |
| Acceleration/braking | 8 m/s² propulsion and 9 m/s² braking, within a 12.5 m/s² grip limit (friction 1.27); speed commands followed with a 0.1 s lag (`speed_gain` 10) |
| Support | Height/normal constrained to road; flat in the room |
| Walls | Chassis footprint kept inside the room, map free space or layer road; stop on contact |
| Integration | One Warp kernel per substep, or fused substeps via TransitionRunner |
| Sensors/viewer | 3D LiDAR and Warp OpenGL playback |

The model uses an implicit lateral/yaw force prediction to handle stiffness at low
speeds, then clips forces to the available grip. Acceleration, braking, the speed
lag and the grip limit are the real car's, measured by warporacer (Nov 22, four
AUTO runs: 8 and 9 m/s², 80 ms plus 20 ms dead time, 12–13 m/s² lateral); the
footprint, mass, tire stiffness and 1.5 rad/s steering rate are illustrative, and
steering responds without the car's measured delay. Below the grip limit, equal
front and rear axles make steady cornering match the kinematic bicycle, as
warporacer's model does. It has no suspension, free fall, wheel
spin, Ackermann linkage, or reverse throttle. Layered tracks constrain
height/tilt to the road, and gravity acts along the slope: `g` times the chassis
forward/left axes' Z components adds to `u`/`v`, so cars slow uphill, speed up
downhill and can roll backward. Unused brake force holds against the slope, so a
braked car stops on a grade its `max_braking` can hold. Lateral tires have no static
grip, so a stopped car creeps slowly down a cross slope. The tire grip budget still
uses the flat-ground load, and `u` still advances XY directly, so energy is
conserved to about 1% at 14% grade. Flat tracks have exactly zero slope force.
The collision flag describes the latest substep.
`wall_contact_substeps` accumulates every contacting substep, including inside
fused transitions, and clears on reset. It counts contact duration in substeps,
not distinct collisions. See [LiDAR navigation](navigation.md) for the controller.

## Control the car

```python
from warptracer.simulation import Simulation

sim = Simulation(device="cpu")
sim.set_action(throttle=0.4, brake=0.0, steering=0.15)
for _ in range(240):
    sim.step()  # advances one physics timestep; inputs persist

sim.set_action(brake=1.0)  # brake without commanding reverse
for _ in range(240):
    sim.step()
```

Throttle and brake are clamped to [0, 1]; steering is in radians, positive left.
A convenience controller accepts `sim.set_target_speed(1.0, steering=0.15)`.
It calculates throttle/brake from forward-speed error on the simulation device.
It is a proportional controller, so drag can leave a small steady speed error.
A zero target applies the brake. The disparity controller writes equivalent
speed and steering targets directly into the device command buffer.

For a recorded run, provide a callback that sets controls each step:

```python
def driver(sim, time):
    sim.set_action(throttle=0.5 if time < 1 else 0,
                   brake=1.0 if time >= 1 else 0)

trajectory = sim.run(duration=4, controller=driver)
```

`run()` starts from reset; it does not continue an earlier manual run. `reset()`
clears controls and steering state, so without a callback the car stays neutral.
Headless physics makes no per-step state copies to the CPU. A callback run
launches each physics step; the disparity demo uses captured transitions by
default. Use the
[transition runner](benchmarking.md#python-batch-api) for graph execution and batches.

`DriveConfig` in `driving.py` holds the force parameters, `Track` and `Vehicle`
in `scene.py` hold dimensions/mass, `simulation.py` advances physics, and
`playback.py` exports the viewer. Units are meters, kilograms, seconds, and radians.
Coordinates are Z up, X forward, Y left. Saved poses are `x,y,z,qx,qy,qz,qw`,
velocities are `vx,vy,vz,wx,wy,wz`, and applied controls are
`throttle,brake,steering_rad`. The initial sample has zero applied controls;
later samples store the controls used in the preceding physics step.


## Batches

Pass `num_envs=N` for independent cars sharing static track geometry. The single-car API and array shapes are unchanged when N=1.
For batch controls, captured stepping, array shapes, and resets, see the
[benchmark API example](benchmarking.md#python-batch-api).
