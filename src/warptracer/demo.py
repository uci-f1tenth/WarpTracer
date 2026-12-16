"""Run from the repository root: uv run warptracer demo."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .simulation import Simulation
from .lidar import LidarConfig
from .disparity import DisparityConfig
from .execution import TransitionRunner
from .layers import LayeredTrack, figure_eight_bridge
from .maps import load_map, save_preview
from .playback import play, save_recording
from .settings import Command, Section, parse


def _parser():
    parser = argparse.ArgumentParser(prog="warptracer demo",
                                     description="Disparity-controller drive on the bridge figure eight or a map, "
                                                 "recorded for replay")
    parser.add_argument("--map", type=Path, default=None,
                        help="A map image with a .yaml or .json beside it (or either of those), or a layered "
                             "Cartographer map (<prefix>_layers.json), instead of the bridge; "
                             "saves outputs/<map name>.npz")
    parser.add_argument("--backend", choices=("eager", "graph"), default="graph", help="Execution backend")
    parser.add_argument("--max-speed", type=float, default=1.5, help="Disparity target speed limit in m/s")
    parser.add_argument("--device", default=None, help="cpu or cuda:0; default selects available CUDA")
    parser.add_argument("--seconds", type=float, default=120.0, help="Simulated seconds to drive")
    parser.add_argument("--physics-hz", type=int, default=240, help="Physics steps per simulated second")
    parser.add_argument("--record-fps", type=int, default=30, help="Recorded frames per simulated second")
    parser.add_argument("--lidar-beams", type=int, default=LidarConfig.beams, help="Rays per scan (default: 108)")
    parser.add_argument("--lidar-hz", type=int, default=60, help="Scan rate (default: 60), must divide physics Hz")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--view", action="store_true", help="Open the recorded run in Warp's native viewer")
    display.add_argument("--video", action="store_true", help="Render an MP4 with Warp (Colab/offscreen)")
    parser.add_argument("--follow", nargs="?", const=20.0, type=float, default=None,
                        help="Top-down camera tracking the car instead of a fixed wide shot; "
                             "optional meters of altitude (default 20); useful on large tracks")
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="Folder for the recording")
    return parser


# [demo.disparity] tunes the controller; its speed limit is the --max-speed flag.
COMMAND = Command(
    "demo", _parser, exclusive=(("view", "video"),),
    groups=(("Track and driving", ("map", "seconds", "max_speed")),
            ("Simulation and LiDAR", ("physics_hz", "lidar_beams", "lidar_hz", "backend", "device")),
            ("Recording and viewing", ("record_fps", "output", "view", "video", "follow"))),
    sections=(Section("disparity", DisparityConfig, exclude=("max_speed",),
                      help="The disparity controller (docs/navigation.md); its speed limit is [demo] max_speed",
                      groups=(("Finding gaps", ("disparity_threshold", "safety_margin", "search_degrees", "range_cap")),
                              ("Steering and stopping", ("steering_lookahead", "stop_margin")))),))


def main(argv=None):
    resolved = parse(COMMAND, argv)
    args, parser = resolved.args, resolved.parser
    try:
        disparity = DisparityConfig(max_speed=args.max_speed, **resolved.sections["disparity"])
    except ValueError as error:
        parser.error(str(error))
    try:
        track = load_map(args.map) if args.map else figure_eight_bridge()
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    layered = isinstance(track, LayeredTrack)
    if not layered and track.notes:
        save_preview(track, args.output / f"{track.name}_map.png")
    sim = Simulation(track=track, device=args.device, physics_hz=args.physics_hz,
                     lidar=LidarConfig(beams=args.lidar_beams, frequency=args.lidar_hz))
    runner = TransitionRunner(sim, controller="disparity", backend=args.backend, integrator="fused",
                              substeps=sim.lidar_stride, disparity_config=disparity)
    trajectory = sim.run(args.seconds, args.record_fps, runner=runner)
    trajectory.metadata["disparity"] = asdict(runner.navigator.config)
    trajectory.metadata["settings"] = resolved.record()
    progress = max(0.0, track.route_progress(trajectory.poses))
    trajectory.metadata["lap_progress"] = progress
    trajectory.metadata["completed_laps"] = int(progress)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / ("bridge" if args.map is None else track.name)
    recording = save_recording(trajectory, track, sim.vehicle, stem)
    stem.with_suffix(".json").write_text(json.dumps(trajectory.metadata, indent=2) + "\n")
    print(f"Recording: {recording}; view with: uv run warptracer view {recording}")
    print(f"{trajectory.metadata['simulated_seconds']:.2f} simulated seconds; "
          f"{trajectory.metadata['elapsed_seconds']:.3f} s elapsed; "
          f"{trajectory.metadata['steps_per_second']:.0f} physics steps/s on {sim.device}.")
    speed = np.linalg.norm(trajectory.velocities[:, :2], axis=1)
    print(f"Recorded speed: peak {speed.max():.2f} m/s; final {speed[-1]:.3f} m/s.")
    scans = trajectory.lidar
    print(f"LiDAR: {scans.ranges.shape[1]} beams at {args.lidar_hz} Hz; "
          f"{len(scans.times)} saved scans; {100 * scans.valid.mean():.1f}% valid returns.")
    print(f"Map {track.name}: route {track.route_length:.1f} m; lap progress {progress:.2f}.")
    if layered:
        elevated = trajectory.poses[:, 2] > sim.drive.ride_height(sim.vehicle) + track.route[:, 2].max() / 2
        print(f"{100 * elevated.mean():.0f}% of samples on the upper half of the {track.route[:, 2].max():.2f} m deck.")
    print(f"Wall-contact substeps: {trajectory.metadata['wall_contact_substeps']}")
    if args.view or args.video:
        try:
            path = play(trajectory, track, sim.vehicle, video=stem.with_suffix(".mp4") if args.video else None,
                        device=sim.device, follow_height=args.follow)
        except (RuntimeError, OSError) as error:
            parser.error(f"Recording saved to {recording}. {error}")
        if path:
            print(f"Warp video: {path}")
