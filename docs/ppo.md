# PPO

PPO moves a steering-angle setpoint and a speed setpoint, as race_stack's
`warporacer_node` does on the real car, from 108 LiDAR beams and eight
vehicle, terrain and setpoint features. Cars are independent copies of the chosen track: by
default the two-layer bridge figure eight, or an image or layered map. Training uses
lean physics, mesh LiDAR and 60 Hz control (four 240 Hz substeps).

## Run it

```bash
uv run warptracer train smoke
uv run warptracer train gpu
uv run warptracer evaluate
```

The smoke preset uses CPU and checks the complete training/checkpoint path. It
is too short to learn to race. `gpu` requires CUDA and uses 1,024 cars; `large`
uses 4,096. Start with `gpu`: higher simulator throughput does not establish
which batch size trains best. PyTorch 2.8 is a base dependency, so every
environment installs it (several GB, mostly bundled CUDA libraries) even if you
only use the demos or benchmarks. Linux's default PyPI wheel is already
CUDA-enabled; Windows resolves a CUDA build from a separate PyTorch wheel index
configured in `pyproject.toml`'s `[tool.uv.sources]`; macOS installs the CPU/MPS
build.

To train on a map image, add `--map maps/skirk.yaml` (or the image beside it) to
the training command; an image without a `.yaml` needs its scale set once. The
preset still controls the training budget and car count. See
[image maps](png-maps.md) for the short local workflow and Colab upload cell.
Map geometry is embedded in checkpoints and automatically restored for evaluation/resume.

Without `--map`, cars train on the two-layer figure eight from
[layered tracks](layers.md), which drives under and then over its own bridge.
Respawned cars start on the layer of their route sample, tilted to its surface;
progress follows the route, so the bridge and the road under it count separately.
A layered track mapped by the car's Cartographer trains the same way with
`--map <prefix>_layers.json` (see [layered tracks](layers.md#maps-from-the-car-cartographer)).

| Preset | Device | Cars | Steps per car per rollout | PPO updates | Aggregate transitions |
| --- | --- | ---: | ---: | ---: | ---: |
| `smoke` | CPU | 8 | 32 | 3 | 768 |
| `gpu` | CUDA | 1,024 | 64 | 300 | 19,660,800 |
| `large` | CUDA | 4,096 | 32 | 300 | 39,321,600 |

One PPO update collects a rollout, computes GAE, then performs four shuffled
passes over eight minibatches, stopping early if the epoch's approximate KL
exceeds 0.02. Hidden layers have 128 units (64 in smoke); learning rate is
0.0003, gamma 0.99 and lambda 0.95. Training starts in float32 with ordinary
PyTorch autograd/Adam. Torch compilation and mixed precision are future measured
optimizations, rather than prerequisites to establish a correct baseline.

Training writes `outputs/ppo/training.jsonl`, `config.json` and `checkpoint.pt`,
and with an image `--map` a preview of what will be driven, `map.png`.
The checkpoint includes actor, critic, optimizer, RNG state, episode buffers,
vehicle state and update counters. It is saved atomically before training, after
the first update of each run, every 25 updates, and at completion. An interrupted
update preserves the last saved checkpoint, including the initial state if no
update has finished. Resuming in the same output directory removes incomplete
log records and records newer than that checkpoint. Resume adds updates to its
saved configuration:

```bash
uv run warptracer train gpu --resume outputs/ppo/checkpoint.pt
```

`--updates`, `--envs`, `--seed` and `--output` are optional overrides, not required
for ordinary runs. The reward, episode and PPO settings have no flags; set them in
`warptracer.toml`'s `[train.episode]` and `[train.ppo]` ([settings file](config.md)). A resume restores the saved car count and architecture;
changing the count while resuming is rejected. CPU/GPU migration is supported,
but exact stochastic continuation is only expected on the same device/runtime.

### Watching training in Weights & Biases

At a terminal, `train` first asks `Watch training in Weights & Biases? [y/N]`.
On yes it logs in (the first time, wandb asks for an API key and stores it) and
streams every update's `training.jsonl` record to a run in the `warptracer`
project, stepped by transitions, with `config.json` as the run's config. When
training completes, it evaluates the final checkpoint once
(`evaluate --video`) and adds the lap count, return, best lap time, closest wall and the Warp
MP4 to the run. `--wandb` or `--no-wandb` answers without asking. Without a
terminal (scripts, notebooks, tests) it doesn't ask and doesn't log; there, pass
`--wandb` with `WANDB_API_KEY` set. If wandb can't log in or start a run, training
continues without it. Run files go under the output directory's `wandb/`.

## Colab

Open [the PPO notebook](https://colab.research.google.com/github/yuywe/WarpTracer/blob/performance-prototype/notebooks/ppo_colab.ipynb)
and select a GPU runtime. Run setup, then training with `preset = "gpu"`.
The notebook streams progress, evaluates the checkpoint, plots training history,
and downloads a zip containing the checkpoint, logs, portable NPZ recording and Warp-rendered MP4.
The `large` preset is optional after `gpu` succeeds. No account or external
logging service is required.

Evaluation creates a separate one-car environment and uses deterministic actions
(the tanh of the actor mean). It runs until a collision, stall or the time limit,
through as many laps as the car completes. Use
`uv run warptracer view outputs/ppo/evaluation.npz` for native playback;
`evaluation.json` reports return, lap progress, completed laps, the simulated time
at each lap line (`lap_times`), the closest the car came to a wall (`closest_wall_m`,
measured as the wall margin below, so on image maps it can be negative without
contact) and the end reason. A single replay is a behavior check, not a
multi-seed policy-quality result. Evaluation retains the terminal state instead
of auto-resetting. The replay includes the initial pose, 30 Hz samples and the
final pose/scan, including episodes that end on their first transition. You can
move the camera, pause and seek the recording in the native viewer. Add `--video`
to evaluation to export an MP4 for Colab. For live training charts, see
[Weights & Biases](#watching-training-in-weights--biases) above.
Rendering is optional and happens after evaluation; [viewing details](playback.md).

## Environment contract

`RacingEnv.step(actions)` returns borrowed Torch tensors:
`(observation, reward, terminated, truncated)`. These buffers are overwritten
by the next step; rollouts copy them. `final_observation` is the freshly sensed
state before auto-reset. Finished cars receive new random centerline phases and
small heading perturbations; survivors keep their state and scan. RNG sequences
are owned by individual cars and depend on their episode counts. The second scan
after respawning covers every car, which leaves survivors' ranges unchanged.

CUDA arrays alias Torch buffers without host transfers. Warp kernels and captured
environment graphs run on the current Torch CUDA stream. Policy inference and
losses run on that same device. Graph construction uses a retained nondefault
Warp stream because Torch's default CUDA stream cannot be captured. Setup waits
order the two streams; graph replay follows the caller's current Torch stream.
Nested scopes reuse an existing wrapper for the same external stream handle.
The rollout never calls `done.any()` or copies
per-car observations to CPU. Aggregate episode statistics and timing are
inspected between updates.

| Input/output | Meaning |
| --- | --- |
| Action 0 | Steering setpoint rate in [-1, 1]: ±3.2 rad/s, setpoint held within ±0.418 rad; the steering's own 1.5 rad/s rate limit still applies |
| Action 1 | Speed setpoint rate in [-1, 1]: ±9.51 m/s², setpoint held between 1 m/s and the lower of 6 m/s and the actual speed + 2 m/s; the car's speed loop (8 m/s², 9 m/s² braking, ~0.1 s lag) follows it. Zero holds both setpoints |
| Observation 0–107 | Ranges clipped/normalized to 10 m; misses are 1 |
| Observation 108–111 | Forward/lateral velocity, yaw rate, applied steering; fixed physical scaling |
| Observation 112–113 | Surface grade along/across the chassis, from its tilt, normalized to 20%; zero on flat maps |
| Observation 114–115 | Steering setpoint / 0.418 rad and speed setpoint / 6 m/s |
| Reward | 2 × signed route arc progress in meters (about 92 per lap of the bridge), minus 0.01 per simulated second |
| Wall margin | Within 0.2 m of a wall, minus 0.2 × ((0.2 − distance) / 0.2)² per transition: about a quarter of a transition's progress at 10 cm, a full one's at zero. Distance is measured from the chassis outline on layered tracks, and on image maps from the 0.29 m circle enclosing the chassis, although collisions there test the outline: the penalty starts with the car's side about 0.36 m from a wall and is at its full value from about 0.16 m until contact |
| Collision/nonfinite/stall | Terminal, reward -50 (with the future reward it ends, about 5.7 s of driving on the bridge); stall means speed ≤0.05 m/s for 600 transitions |
| Completed forward lap | Additional reward +5, once per lap; the episode continues |
| Episode time limit | Truncated after 3,600 transitions; retains the pre-reset critic bootstrap |

Spawns start at 0.5 m/s with the steering setpoint centered and the speed
setpoint at 0.5 m/s, which the first step lifts to the 1 m/s floor: cars can't
stop or reverse, as on the car. The rates, floor, cap and lead mirror
`warporacer_node`, so a policy's actions mean the same there. Observations do not expose global coordinates or the
reward's route phase. Lap progress is route arc length as an angle (2π per lap) and
wraps signed increments, so crossing the start line neither awards a full lap nor loses progress;
driving backward produces negative progress. Laps count from each car's spawn
point; rolling back over a lap line and re-crossing it pays nothing new. In the
training log, `successful_laps` counts laps completed during the update and
`completed_episodes` counts only episodes that crashed, stalled or timed out, so
compare `mean_episode_laps` rather than a lap-per-episode rate. Contact counts include every
physics substep, so a contact earlier in a fused transition still ends an episode.

The actor samples a Gaussian latent action and applies tanh. Rollouts store the
latent sample and the transformed log probability with a stable tanh Jacobian.
Updates use the same likelihood; no inverse-tanh is required at saturated actions.
Advantages are normalized across the entire rollout. Value loss is clipped,
gradients are limited to norm 0.5, and an optional entropy term is explicitly the
base Gaussian entropy surrogate (default coefficient zero).

GAE uses **two masks**: real terminal states have no value bootstrap, while time
limits bootstrap from their final observation. Both stop the recursive advantage
trace, preventing rewards in a newly spawned episode from leaking backward.

`rollout_transitions_per_second` includes policy inference, Warp physics, both
observation stages, reset handling and per-step critic bootstrapping. Training
throughput also includes GAE, shuffled minibatch optimization and correctness
checks. Both aggregate all cars. Setup/compilation, checkpoint and log writes are
outside these timings. Compare GPU measurements only after the first update and
inspect several updates; the simulator-only scale benchmark is a different workload.

## Reference review

These are useful compact implementations; neither was run or independently
validated for learning quality here. We reviewed source at pinned revisions and
wrote our implementation independently. No source license was present in either
reviewed tree; no project code was copied.

| Reference | Useful patterns | Differences to account for |
| --- | --- | --- |
| [UCI warporacer, e16e447](https://github.com/uci-f1tenth/warporacer/tree/e16e4473cb86e6ae2e1fa1b078e5a1e04b20d7f2) | Warp/Torch aliases, device rollouts, separate actor/critic, shuffled PPO minibatches, gradient/value clipping, KL checks, aggregate episode logging | Combines crash and time-limit `done`; discards both bootstraps. Includes running observation/reward normalization, adaptive learning rate, compilation and autocast. Its final checkpoint saves policy/observation-normalizer state, not optimizer/full episodes. |
| [warporacer3d, 0d8e059](https://github.com/AlistairKeiller/warporacer3d/tree/0d8e059353d17218a69f949a558b14d84d1b305c) | Compact batched GAE, signed continuous route progress, device buffers, controlled log std and global gradient norm | Now Mojo/MAX, with manual backprop/Adam, a shared 64-unit network, Huber value gradients and fixed strided minibatches. GAE also cuts timeout bootstraps. Resume restores weights/iteration while Adam restarts. |

The UCI code is the closer engineering reference for this Warp/PyTorch stack.
The Mojo version is a useful algorithm/layout reference, not a drop-in backend.
Float16, manually written gradients, normalization and batching choices deserve
separate validation before adopting their performance optimizations.

Algorithm references: [PPO (Schulman et al., 2017)](https://arxiv.org/abs/1707.06347)
and [GAE (Schulman et al.)](https://arxiv.org/abs/1506.02438).
Warp interoperability: [v1.17 stream_from_torch](https://nvidia.github.io/warp/v1.17/api_reference/_generated/warp.stream_from_torch.html).

## Limits

Supported tasks are flat image maps and layered tracks (the generated
bridge figure eight or one mapped by the car), with mesh LiDAR on lean physics.
Checkpoints from the removed oval track no longer load. Domain randomization,
reverse driving, multi-car interactions and calibrated tire dynamics remain future
work. Checkpoints trained before the car's measured acceleration, braking and grip
(December 2026; 2 m/s², 4 m/s² and friction 0.6 before) learned different dynamics
and should be retrained. Slope gravity applies during training, so checkpoints from before it was
added were trained on different dynamics and should be retrained. Image maps moved from a
collision circle to the chassis outline in December 2026; policies trained on one
before that still load and lap, but retrain for the best result. The environment is a
Torch vector interface, not a Gymnasium adapter.
CPU correctness/learning checks do not establish native GPU performance or
convergence across seeds. Inspect the learned replay and lap rate before increasing
the training budget or interpreting throughput as racing quality.
