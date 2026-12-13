"""Device-resident closed-track episodes with terminal observations and masked respawns.

Public tensors borrow stable Warp buffers. Copy observations/rewards/flags if
retaining them across step(). CUDA work follows the current PyTorch stream.
"""
from contextlib import contextmanager
from dataclasses import dataclass, asdict, replace

import numpy as np
import torch
import warp as wp

from .lidar import LidarConfig
from .simulation import Simulation
from .maps import track_state
from .layers import LayeredTrack, figure_eight_bridge
from .map_kernels import OUTLINE_SPACING, body_clearance, route_projection
from .layer_kernels import box_clearance

wp.set_module_options({"enable_backward": False})

WALL_MARGIN = .2  # m from the car's outline
# Image maps warn from where they did while they collided as a circle of 0.29 m radius.
# Warning only from 0.2 m, 4 of 5 training seeds never got round IV_26's hairpin.
IMAGE_MAP_WALL_MARGIN = .36


@dataclass(frozen=True)
class EpisodeConfig:
    num_envs: int = 1024
    seed: int = 0
    max_steps: int = 3600  # 60 seconds at 60 Hz
    stall_steps: int = 600
    start_speed: float = .5
    max_speed: float = 6.0  # speed setpoint cap; observations scale speeds by it
    # Actions move a steering-angle and a speed setpoint, integrated as race_stack's
    # warporacer_node does on the car: at most these rates, a speed floor, and a
    # speed setpoint at most speed_lead ahead of the actual speed.
    steering_setpoint_rate: float = 3.2  # rad/s at action 0 = ±1
    speed_setpoint_rate: float = 9.51  # m/s² at action 1 = ±1
    min_speed: float = 1.0
    speed_lead: float = 2.0
    lidar_scale: float = 10.0
    progress_scale: float = 2.0  # per meter of route, about 92 per lap of the bridge
    # A crash (or stall) costs this plus the future reward it ends: about 5.7 s of
    # driving at the bridge's pace (5 cost about 1.8 s, which made risky lines pay).
    collision_penalty: float = 50.0
    lap_bonus: float = 5.0
    time_penalty: float = .01  # per simulated second
    # Each step closer than wall_margin m to a wall costs wall_penalty * (overlap / margin)^2,
    # as in warporacer. None is the track's default: WALL_MARGIN, or IMAGE_MAP_WALL_MARGIN.
    wall_margin: float | None = None
    wall_penalty: float = .2

    def __post_init__(self):
        for name in ("num_envs", "max_steps", "stall_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**31:
            raise ValueError("seed must be an integer in [0, 2**31)")
        values = [self.start_speed, self.max_speed, self.lidar_scale, self.progress_scale,
                  self.collision_penalty, self.lap_bonus, self.time_penalty]
        if not np.isfinite(values).all() or min(values) < 0 or min(values[1:6]) <= 0:
            raise ValueError("Episode scales must be finite and positive; speed/time penalty may be zero")
        if self.start_speed > self.max_speed:
            raise ValueError("start_speed must not exceed max_speed")
        margin = WALL_MARGIN if self.wall_margin is None else self.wall_margin
        if not np.isfinite([margin, self.wall_penalty]).all() or margin <= 0 or self.wall_penalty < 0:
            raise ValueError("wall_margin must be positive and wall_penalty nonnegative")
        setpoints = [self.steering_setpoint_rate, self.speed_setpoint_rate, self.min_speed, self.speed_lead]
        if not np.isfinite(setpoints).all() or min(setpoints) <= 0 or self.min_speed > self.max_speed:
            raise ValueError("Setpoint rates, min_speed and speed_lead must be positive; min_speed <= max_speed")


@wp.kernel
def _commands(actions: wp.array2d(dtype=float), commands: wp.array(dtype=wp.vec4),
              contacts: wp.array(dtype=int), motion: wp.array(dtype=wp.vec4),
              steering_max: float, steering_step: float, speed_step: float,
              min_speed: float, max_speed: float, speed_lead: float):
    """Move each car's steering and speed setpoints by its actions (rates)."""
    i = wp.tid()
    steer = float(actions[i, 0])
    accelerate = float(actions[i, 1])
    if not wp.isfinite(steer) or not wp.isfinite(accelerate):
        steer = 0.0
        accelerate = 0.0
    command = commands[i]
    steering = wp.clamp(command[2] + wp.clamp(steer, -1.0, 1.0) * steering_step, -steering_max, steering_max)
    ceiling = wp.max(wp.min(max_speed, motion[i][0] + speed_lead), min_speed)
    speed = wp.clamp(command[3] + wp.clamp(accelerate, -1.0, 1.0) * speed_step, min_speed, ceiling)
    # A nonnegative speed puts the car's speed loop in charge of throttle and brake.
    commands[i] = wp.vec4(0.0, 0.0, steering, speed)
    contacts[i] = 0


@wp.kernel
def _score(poses: wp.array(dtype=wp.transform), motion: wp.array(dtype=wp.vec4),
           path: wp.array(dtype=wp.transform), contacts: wp.array(dtype=int), previous: wp.array(dtype=float),
           progress: wp.array(dtype=float), lengths: wp.array(dtype=int), stalls: wp.array(dtype=int),
           episode_return: wp.array(dtype=float), rewards: wp.array(dtype=float),
           terminated: wp.array(dtype=int), truncated: wp.array(dtype=int), done: wp.array(dtype=int),
           reason: wp.array(dtype=int), finished_return: wp.array(dtype=float),
           finished_length: wp.array(dtype=int), finished_laps: wp.array(dtype=float),
           laps: wp.array(dtype=int), lap_completed: wp.array(dtype=int),
           route_arc: wp.array(dtype=wp.vec2), route_index: wp.array(dtype=int), route_length: float,
           max_steps: int, stall_steps: int, progress_scale: float,
           collision_penalty: float, lap_bonus: float, time_penalty: float,
           walls: wp.array3d(dtype=float), layers: wp.array(dtype=int), layered: int, origin: wp.vec2,
           cell: float, length: float, width: float, flat_walls: wp.array2d(dtype=float),
           wall_margin: float, wall_penalty: float, wall_distance: wp.array(dtype=float)):
    i = wp.tid()
    p = wp.transform_get_translation(poses[i])
    m = motion[i]
    finite = wp.isfinite(p[0]) and wp.isfinite(p[1]) and wp.isfinite(p[2])
    for k in range(4):
        finite = finite and wp.isfinite(m[k])
    if not finite:
        # Do not send NaN origins into the ray marcher. This episode is already
        # terminal; its ignored bootstrap observation may use a safe placeholder.
        poses[i] = path[i % path.shape[0]]
        motion[i] = wp.vec4()
        p = wp.transform_get_translation(poses[i])
    # Progress is an angle: arc length along the route, 2 pi per lap.
    route_s, nearest = route_projection(p, path, route_arc, route_index[i])
    angle = 2.0 * wp.pi * route_s / route_length
    route_index[i] = nearest
    delta = wp.atan2(wp.sin(angle - previous[i]), wp.cos(angle - previous[i]))
    if not finite:
        delta = 0.0
    previous[i] = angle
    progress[i] += delta
    # Continuous signed arc progress in meters; no waypoint-quantization reward.
    distance = delta * route_length / (2.0 * wp.pi)
    lengths[i] += 1
    stalls[i] = 0 if wp.abs(m[0]) > .05 else stalls[i] + 1
    failure = not finite or contacts[i] > 0 or stalls[i] >= stall_steps
    # Laps pay once each: re-crossing a line after rolling back earns nothing new.
    lap = progress[i] >= 2.0 * wp.pi * float(laps[i] + 1) and not failure
    timeout = lengths[i] >= max_steps and not failure
    r = progress_scale * distance - time_penalty / 60.0
    # Distance from the car's outline to the nearest wall, as its collision check measures it.
    gap = float(0.0)
    if finite:
        forward = wp.quat_rotate(wp.transform_get_rotation(poses[i]), wp.vec3(1.0, 0.0, 0.0))
        heading = wp.atan2(forward[1], forward[0])
        if layered != 0:
            gap = box_clearance(walls, layers[i], origin, cell, p, heading, length, width, OUTLINE_SPACING)
        else:
            gap = body_clearance(flat_walls, origin, cell, p, heading, length, width)
        gap -= .5 * OUTLINE_SPACING
    wall_distance[i] = gap
    near = wp.max((wall_margin - gap) / wall_margin, 0.0)
    r -= wall_penalty * wp.min(near, 1.0) * wp.min(near, 1.0)
    if failure:
        r = -collision_penalty
    elif lap:
        r += lap_bonus
        laps[i] += 1
    lap_completed[i] = int(lap)
    rewards[i] = r
    episode_return[i] += r
    terminated[i] = int(failure)
    truncated[i] = int(timeout)
    done[i] = int(failure or timeout)
    # 1 collision, 3 time limit, 4 stall, 5 nonfinite state. Laps do
    # not end episodes, so 2 is unused and any nonzero code means the episode ended.
    code = int(0)
    if failure:
        code = 1
        if stalls[i] >= stall_steps:
            code = 4
        if not finite:
            code = 5
    elif timeout:
        code = 3
    reason[i] = code
    finished_return[i] = 0.0
    finished_length[i] = 0
    finished_laps[i] = 0.0
    if failure or timeout:
        finished_return[i] = episode_return[i]
        finished_length[i] = lengths[i]
        finished_laps[i] = progress[i] / (2.0 * wp.pi)
        if not finite:
            finished_laps[i] = 0.0


@wp.kernel
def _respawn(active: wp.array(dtype=int), path: wp.array(dtype=wp.transform),
             poses: wp.array(dtype=wp.transform), velocities: wp.array(dtype=wp.spatial_vector),
             motion: wp.array(dtype=wp.vec4), controls: wp.array(dtype=wp.vec3),
             commands: wp.array(dtype=wp.vec4), contacts: wp.array(dtype=int), collision: wp.array(dtype=int),
             previous: wp.array(dtype=float), progress: wp.array(dtype=float),
             lengths: wp.array(dtype=int), stalls: wp.array(dtype=int), episode_return: wp.array(dtype=float),
             episodes: wp.array(dtype=int), laps: wp.array(dtype=int),
             route_arc: wp.array(dtype=wp.vec2), route_index: wp.array(dtype=int),
             route_length: float, seed: int, start_speed: float,
             layered: int, route_layers: wp.array(dtype=int), layers: wp.array(dtype=int)):
    i = wp.tid()
    if active[i] != 0:
        # Each car owns its RNG sequence. Another car's reset cannot perturb it.
        rng = wp.rand_init(seed ^ episodes[i], i)
        index = wp.min(int(wp.randf(rng) * float(path.shape[0])), path.shape[0] - 1)
        p = wp.transform_get_translation(path[index])
        noise = .1 * (2.0 * wp.randf(rng) - 1.0)
        # Path poses are already tilted to their surface (ramps included): yaw
        # about the surface normal, and start on the sample's layer.
        rotation = wp.transform_get_rotation(path[index]) * wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), noise)
        forward = wp.quat_rotate(rotation, wp.vec3(1.0, 0.0, 0.0))
        heading = wp.atan2(forward[1], forward[0])
        slope = forward[2] / wp.length(wp.vec2(forward[0], forward[1]))
        pose = wp.transform(p, rotation)
        velocity = wp.spatial_vector(wp.vec3(start_speed * wp.cos(heading), start_speed * wp.sin(heading),
                                             start_speed * slope), wp.vec3())
        if layered != 0:
            layers[i] = route_layers[index]
        poses[i] = pose
        velocities[i] = velocity
        motion[i] = wp.vec4(start_speed, 0.0, 0.0, heading)
        controls[i] = wp.vec3()
        # Setpoints start straight at the spawn speed (the first step lifts it to min_speed).
        commands[i] = wp.vec4(0.0, 0.0, 0.0, start_speed)
        contacts[i] = 0
        collision[i] = 0
        previous[i] = 2.0 * wp.pi * route_arc[index][0] / route_length
        route_index[i] = index
        progress[i] = 0.0
        laps[i] = 0
        lengths[i] = 0
        stalls[i] = 0
        episode_return[i] = 0.0
        episodes[i] += 1


@wp.kernel
def _observations(ranges: wp.array2d(dtype=float), valid: wp.array2d(dtype=int),
                  poses: wp.array(dtype=wp.transform), motion: wp.array(dtype=wp.vec4),
                  controls: wp.array(dtype=wp.vec3), commands: wp.array(dtype=wp.vec4),
                  observations: wp.array2d(dtype=float),
                  beams: int, lidar_scale: float, speed_scale: float, steering_max: float):
    i, j = wp.tid()
    value = float(1.0)
    if j < beams:
        if valid[i, j] != 0:
            value = wp.clamp(ranges[i, j] / lidar_scale, 0.0, 1.0)
    else:
        k = j - beams
        m = motion[i]
        value = m[0] / speed_scale
        if k == 1:
            value = m[1] / speed_scale
        elif k == 2:
            value = m[2] / 3.0
        elif k == 3:
            value = controls[i][2] / steering_max
        elif k == 6:
            value = commands[i][2] / steering_max  # the setpoints the actions move
        elif k == 7:
            value = commands[i][3] / speed_scale
        elif k >= 4:
            # Surface slope along the chassis' forward (k=4) and left (k=5) axes.
            axis = wp.vec3(1.0, 0.0, 0.0)
            if k == 5:
                axis = wp.vec3(0.0, 1.0, 0.0)
            d = wp.quat_rotate(wp.transform_get_rotation(poses[i]), axis)
            value = d[2] / wp.max(wp.length(wp.vec2(d[0], d[1])), 1.0e-6) / .2
        value = wp.clamp(value, -5.0, 5.0)
    if not wp.isfinite(value):
        value = 0.0
    observations[i, j] = value


class RacingEnv:
    """A Torch-native vector environment. step() auto-resets only finished cars.

    final_observation is acquired BEFORE reset, including fresh terminal LiDAR.
    observation contains post-reset scans for finished cars, and next-state
    scans for survivors. terminated and truncated remain separate.
    With auto_reset=False, terminal states are retained for recording; the caller
    must stop stepping at the episode end or explicitly reset().
    """
    def __init__(self, config=None, *, device=None, track=None, backend="graph", auto_reset=True):
        self.config = config or EpisodeConfig()
        # A PNG map or a layered track; progress is scored along its route.
        self.track = track or figure_eight_bridge()
        self.layered = isinstance(self.track, LayeredTrack)
        if self.config.wall_margin is None:  # resolved here, so checkpoints record the number
            self.config = replace(self.config, wall_margin=WALL_MARGIN if self.layered else IMAGE_MAP_WALL_MARGIN)
        self.route_length = self.track.route_length
        if backend not in ("graph", "eager"):
            raise ValueError("backend must be graph or eager")
        if type(auto_reset) is not bool:
            raise ValueError("auto_reset must be a boolean")
        wp.init()
        self.device = wp.get_device(device or ("cuda:0" if wp.is_cuda_available() else "cpu"))
        self.torch_device = torch.device(str(self.device))
        self.num_envs = self.config.num_envs
        self.backend = backend
        self.auto_reset = auto_reset
        self.obs_dim, self.action_dim = 116, 2
        self.graph = None
        self._capture_stream = None
        with self._scope():
            self.sim = Simulation(track=self.track, device=self.device, num_envs=self.num_envs,
                                  lidar=LidarConfig(frequency=60))
            path = self.track.path(self.sim.drive.ride_height(self.sim.vehicle))
            self.path = wp.array(path, dtype=wp.transform, device=self.device)
            arc = np.column_stack((self.track.arc, self.track.segment_lengths))
            self.route_arc = wp.array(arc, dtype=wp.vec2, device=self.device)
            self.route_index = wp.zeros(self.num_envs, dtype=int, device=self.device)
            # Placeholders keep one respawn kernel signature for unlayered tracks.
            self.route_layers = wp.array(self.track.route_layers if self.layered else np.zeros(1, np.int32),
                                         dtype=int, device=self.device)
            self.layers = self.sim.layers if self.layered else wp.zeros(1, dtype=int, device=self.device)
            # Wall clearance for the reward: the layers' grids, or a PNG map's one grid.
            self.walls = (self.sim.layer_clearance if self.layered else
                          wp.zeros((1, 1, 1), dtype=float, device=self.device))
            self.flat_walls = (wp.zeros((1, 1), dtype=float, device=self.device) if self.layered else
                               self.sim.map_clearance)
            self.wall_distance = wp.zeros(self.num_envs, dtype=float, device=self.device)
            self.actions_w = wp.zeros((self.num_envs, 2), dtype=float, device=self.device)
            self.obs_w = wp.zeros((self.num_envs, self.obs_dim), dtype=float, device=self.device)
            self.final_obs_w = wp.zeros_like(self.obs_w)
            self.buffers = {}
            for name in ("previous", "progress", "episode_return", "reward", "finished_return", "finished_laps"):
                self.buffers[name] = wp.zeros(self.num_envs, dtype=float, device=self.device)
            for name in ("lengths", "stalls", "episodes", "terminated", "truncated", "done", "reason", "finished_length",
                         "laps", "lap_completed"):
                self.buffers[name] = wp.zeros(self.num_envs, dtype=int, device=self.device)
            self.all_active = wp.ones(self.num_envs, dtype=int, device=self.device)
            self.actions = wp.to_torch(self.actions_w)
            self.observation = wp.to_torch(self.obs_w)
            self.final_observation = wp.to_torch(self.final_obs_w)
            self.tensors = {name: wp.to_torch(value) for name, value in self.buffers.items()}
            # Recomputed every step, so not part of saved state.
            self.tensors["wall_distance"] = wp.to_torch(self.wall_distance)
            self.reset()
            if backend == "graph":
                self._operations()  # load kernels before capture
                wp.synchronize_device(self.device)
                self.reset()
                self._capture_graph()
                self.reset()

    def _capture_graph(self):
        # Torch's default (null) CUDA stream supports launches but not capture.
        # Use a retained Warp-owned stream for capture only; graph replay still
        # follows the current Torch stream, including the default stream.
        caller_stream = None
        if self.device.is_cuda:
            caller_stream = wp.get_stream(self.device)
            self._capture_stream = wp.Stream(self.device)
            self._capture_stream.wait_stream(caller_stream)
        with wp.ScopedStream(self._capture_stream, sync_enter=False):
            with wp.ScopedCapture(device=self.device, stream=self._capture_stream,
                                  force_module_load=False) as capture:
                self._operations()
            self.graph = capture.graph
        if caller_stream is not None:
            caller_stream.wait_stream(self._capture_stream)

    @contextmanager
    def _scope(self):
        if self.device.is_cuda:
            torch_stream = torch.cuda.current_stream(self.torch_device)
            stream = wp.get_stream(self.device)
            # Nested scopes must reuse the existing external-stream wrapper:
            # destroying a duplicate wrapper unregisters that handle in Warp.
            if int(stream.cuda_stream or 0) != torch_stream.cuda_stream:
                stream = wp.stream_from_torch(torch_stream)
            with wp.ScopedStream(stream):
                yield stream
        else:
            with wp.ScopedDevice(self.device):
                yield None

    def _spawn(self, active):
        s, c, b = self.sim, self.config, self.buffers
        wp.launch(_respawn, dim=self.num_envs, inputs=[active, self.path,
            s.state.body_q, s.state.body_qd,
            s.lean_motion, s.applied_controls, s.device_commands, s.wall_contact_substeps, s.collision,
            b["previous"], b["progress"], b["lengths"], b["stalls"], b["episode_return"], b["episodes"], b["laps"],
            self.route_arc, self.route_index, self.route_length, c.seed, c.start_speed,
            int(self.layered), self.route_layers, self.layers], device=self.device)

    def _observe(self, output):
        s, c = self.sim, self.config
        scan = s.lidar.result
        wp.launch(_observations, dim=output.shape, inputs=[scan.values, scan.valid,
            s.state.body_q, s.lean_motion, s.applied_controls, s.device_commands, output, 108, c.lidar_scale,
            c.max_speed, s.drive.max_steering], device=self.device)

    def _operations(self):
        s, c, b = self.sim, self.config, self.buffers
        step = 4 * s.dt  # one transition
        wp.launch(_commands, dim=self.num_envs, inputs=[self.actions_w, s.device_commands,
                  s.wall_contact_substeps, s.lean_motion, s.drive.max_steering,
                  c.steering_setpoint_rate * step, c.speed_setpoint_rate * step,
                  c.min_speed, c.max_speed, c.speed_lead], device=self.device)
        s._integrate(4)
        wp.launch(_score, dim=self.num_envs, inputs=[s.state.body_q, s.lean_motion, self.path, s.wall_contact_substeps,
            b["previous"], b["progress"], b["lengths"], b["stalls"], b["episode_return"], b["reward"],
            b["terminated"], b["truncated"], b["done"], b["reason"], b["finished_return"],
            b["finished_length"], b["finished_laps"], b["laps"], b["lap_completed"], self.route_arc, self.route_index,
            self.route_length, c.max_steps, c.stall_steps,
            c.progress_scale, c.collision_penalty, c.lap_bonus, c.time_penalty,
            self.walls, self.layers, int(self.layered), wp.vec2(*self.track.origin), self.track.resolution,
            s.vehicle.length, s.vehicle.width, self.flat_walls, c.wall_margin, c.wall_penalty,
            self.wall_distance], device=self.device)
        s.lidar.update(s.state, 0.0)
        self._observe(self.final_obs_w)
        if self.auto_reset:
            self._spawn(b["done"])
            # Rescan every car; survivors have not moved, so their ranges come out identical.
            s.lidar.update(s.state, 0.0)
        self._observe(self.obs_w)

    def reset(self):
        with self._scope():
            for array in self.buffers.values():
                array.zero_()
            self.actions_w.zero_()
            self.route_index.zero_()
            self._spawn(self.all_active)
            self.sim.lidar.update(self.sim.state, 0.0)
            self._observe(self.obs_w)
            wp.copy(self.final_obs_w, self.obs_w)
            self.sim.steps = 0
        return self.observation

    def step(self, actions):
        if actions.shape != self.actions.shape or actions.device != self.torch_device or actions.dtype != torch.float32:
            raise ValueError("Actions must be float32 (num_envs, 2) on the environment device")
        with self._scope() as stream:
            self.actions.copy_(actions.detach())
            if self.graph is None:
                self._operations()
            else:
                wp.capture_launch(self.graph, stream=stream)
        self.sim.steps += 4
        self.sim.invalidate_command_cache()
        return self.observation, self.tensors["reward"], self.tensors["terminated"], self.tensors["truncated"]

    def state_dict(self):
        arrays = {**self.buffers, "poses": self.sim.state.body_q, "velocities": self.sim.state.body_qd,
                  "motion": self.sim.lean_motion, "controls": self.sim.applied_controls,
                  "commands": self.sim.device_commands, "contacts": self.sim.wall_contact_substeps,
                  "collision": self.sim.collision, "obs": self.obs_w, "final_obs": self.final_obs_w,
                  "route_index": self.route_index}
        if self.layered:
            arrays["layers"] = self.layers
        return {"config": asdict(self.config), "track": track_state(self.track), "steps": self.sim.steps,
                "auto_reset": self.auto_reset,
                "arrays": {k: wp.to_torch(v).detach().cpu().clone() for k, v in arrays.items()}}

    def load_state_dict(self, state):
        if state["config"] != asdict(self.config) or state["track"] != track_state(self.track):
            raise ValueError("Checkpoint episode/track settings do not match this environment")
        if state.get("auto_reset", True) != self.auto_reset:
            raise ValueError("Checkpoint auto-reset setting does not match this environment")
        current = self.state_dict()["arrays"]
        if set(current) != set(state["arrays"]):
            raise ValueError("Checkpoint environment buffers are incomplete")
        with self._scope():
            for name, tensor in state["arrays"].items():
                if name not in current or tensor.shape != current[name].shape:
                    raise ValueError("Checkpoint environment buffers do not match")
                if name in self.buffers:
                    target = self.buffers[name]
                elif name == "route_index":
                    target = self.route_index
                elif name == "layers":
                    target = self.layers
                else:
                    target = {"poses": self.sim.state.body_q, "velocities": self.sim.state.body_qd,
                        "motion": self.sim.lean_motion, "controls": self.sim.applied_controls,
                        "commands": self.sim.device_commands, "contacts": self.sim.wall_contact_substeps,
                        "collision": self.sim.collision, "obs": self.obs_w, "final_obs": self.final_obs_w}[name]
                wp.to_torch(target).copy_(tensor.to(self.torch_device))
            self.sim.lidar.update(self.sim.state, 0.0)
        self.sim.steps = state["steps"]
