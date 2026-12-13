"""Occupancy-image maps, closed routes and portable checkpoint geometry.

Images are top-left row/column; runtime arrays are XY with Y pointing up.
Only preprocessing uses Pillow/scikit-image. Physics and scans share one map.
A map that imports as drawn is used unchanged; one that cannot is repaired
(see map_repair.py), and the track's notes say what was changed.
"""
from collections import deque
from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import convolve, gaussian_filter1d, label, map_coordinates
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import yaml

from .map_repair import BORDER, lap_route, repair
from .scene import Vehicle
from .walls import trace_walls, wall_distance


_ROUTE_ERROR = ("Cannot infer one closed route from this PNG. Use a single closed track, "
                "or set centerline to an ordered x,y CSV in the map JSON")
# A found loop rarely covers every skeleton pixel (a little noise is normal
# even on a clean track); below this fraction, treat it as a genuinely
# ambiguous/branching layout rather than route noise.
_MIN_LOOP_COVERAGE = 0.9
# The collision check's pad (half its 5 cm outline spacing) plus 2 cm to spawn in.
MIN_BODY_GAP = .045
IMAGE_SUFFIXES = (".png", ".pgm", ".jpg", ".jpeg", ".bmp")
SETTINGS = ("image", "resolution", "origin", "free_threshold", "negate", "wall_height", "centerline", "reverse")
MAX_CELLS = 25_000_000
# Larger images are cropped to their road before anything else.
_AS_DRAWN_CELLS = 4_000_000


def _prune_skeleton_spurs(skeleton):
    """Erode dead-end skeleton pixels until none remain.

    Real-world track PNGs rarely skeletonize to a perfect single-pixel ring:
    a slightly uneven edge (often right at the start/finish line) leaves a
    short dangling branch. Shaving pixels with at most one neighbor, repeated
    until stable, removes those branches without touching the ring itself,
    since every ring pixel always keeps two neighbors.
    """
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    skeleton = skeleton.copy()
    while True:
        counts = convolve(skeleton.astype(np.uint8), kernel, mode="constant", cval=0)
        endpoints = skeleton & (counts <= 1)
        if not endpoints.any():
            return skeleton
        skeleton &= ~endpoints


def _skeleton_neighbors(pixels, x, y):
    adjacent = set()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            q = x + dx, y + dy
            # Do not add a diagonal shortcut around a connected right angle.
            if (dx or dy) and q in pixels and not (dx and dy and
                    ((x + dx, y) in pixels or (x, y + dy) in pixels)):
                adjacent.add(q)
    return adjacent


def _longest_loop_through(pixels, start):
    """Longest simple path from start, through two of its neighbors, and back.

    Unlike a single fixed-direction walk, this tolerates leftover junctions
    elsewhere in the skeleton (e.g. a short spur too tangled for pruning to
    remove outright): it searches every pair of the start's own neighbors and
    keeps the longest connecting path, rather than failing the moment any
    pixel in the whole skeleton has more than two neighbors.
    """
    neighbors = sorted(_skeleton_neighbors(pixels, *start))
    best = None
    for i in range(len(neighbors)):
        for j in range(i + 1, len(neighbors)):
            source, target = neighbors[i], neighbors[j]
            parent = {source: source}
            queue = deque([source])
            while queue:
                current = queue.popleft()
                if current == target:
                    break
                for neighbor in _skeleton_neighbors(pixels, *current):
                    if neighbor in parent or neighbor == start:
                        continue
                    parent[neighbor] = current
                    queue.append(neighbor)
            if target not in parent:
                continue
            path, node = [start], target
            while node != source:
                path.append(node)
                node = parent[node]
            path.append(source)
            if best is None or len(path) > len(best):
                best = path
    return best


def _automatic_route(free):
    skeleton = _prune_skeleton_spurs(skeletonize(free))
    labels, components = label(skeleton, structure=np.ones((3, 3), dtype=int))
    if components == 0:
        raise ValueError(_ROUTE_ERROR)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    pixels = {tuple(p) for p in np.argwhere(labels == int(np.argmax(sizes)))}
    if len(pixels) < 8:
        raise ValueError(_ROUTE_ERROR)
    # Only junctions (more than two neighbors) can make a walk choose wrong;
    # try those first, padded with other pixels for extra search diversity.
    junctions = sorted(p for p in pixels if len(_skeleton_neighbors(pixels, *p)) > 2)
    candidates = (junctions + [p for p in sorted(pixels) if p not in junctions])[:32]
    best = None
    for start in candidates:
        loop = _longest_loop_through(pixels, start)
        if loop is not None and (best is None or len(loop) > len(best)):
            best = loop
    if best is None or len(best) < _MIN_LOOP_COVERAGE * len(pixels):
        raise ValueError(_ROUTE_ERROR + (" (multiple disconnected loops found)" if best else ""))
    return gaussian_filter1d(np.array(best, dtype=float), 1.5, axis=0, mode="wrap")


def _resample(points, spacing=.1):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4 or not np.isfinite(points).all():
        raise ValueError("Centerline must contain at least four finite x,y points in route order")
    if np.linalg.norm(points[0] - points[-1]) < 1e-6:
        points = points[:-1]
    delta = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(delta, axis=1)
    if np.any(lengths < 1e-6) or lengths.sum() < 2:
        raise ValueError("Centerline must be a loop at least two meters long without duplicate neighbors")
    arc = np.r_[0, np.cumsum(lengths)]
    count = max(32, int(np.ceil(arc[-1] / spacing)))
    if count > 100_000:
        raise ValueError("Route exceeds 100,000 samples; check meters per pixel")
    samples = np.linspace(0, arc[-1], count, endpoint=False)
    closed = np.vstack((points, points[0]))
    return np.column_stack([np.interp(samples, arc, closed[:, k]) for k in range(2)]).astype(np.float32)


class MapTrack:
    """Flat occupancy track; occupied/unknown cells become finite-height walls.

    One image pixel is one grid sample. Walls are smooth lines between free and
    occupied pixels (see walls.py): LiDAR and replay draw them as a mesh, and
    collision tests the chassis outline against the distance to them.
    """
    elevation = 0.0
    frequency = 0.0
    notes = ()      # what load_map changed to import the image
    image = None    # the file load_map read
    repaired = False

    def __init__(self, free, resolution, origin, route, *, wall_height=1., name="map"):
        self.free = np.array(free, dtype=bool, copy=True)
        self.resolution = float(resolution)
        self.origin = tuple(float(x) for x in origin)
        self.barrier_height = float(wall_height)
        self.name = str(name)
        # An image at the limit may have had a wall border added.
        inner = np.maximum(np.array(self.free.shape) - 2 * BORDER, 1)
        if (self.free.ndim != 2 or min(self.free.shape) < 8 or inner.prod() > MAX_CELLS
                or not self.free.any() or not np.isfinite(self.resolution) or self.resolution <= 0
                or len(self.origin) != 2 or not np.isfinite(self.origin).all()
                or not np.isfinite(self.barrier_height) or self.barrier_height <= 0):
            raise ValueError("Map requires free space, 8x8 to 25 million samples, positive resolution/wall height and finite XY origin")
        if any((self.free[0].any(), self.free[-1].any(), self.free[:, 0].any(), self.free[:, -1].any())):
            raise ValueError("Map must have an occupied/unknown border; free space cannot touch the PNG edge")
        self.length, self.width = np.array(self.free.shape) * self.resolution
        self.route = np.array(route, dtype=np.float32, copy=True)
        if (self.route.ndim != 2 or self.route.shape[1] != 2 or len(self.route) < 4
                or not np.isfinite(self.route).all()):
            raise ValueError("Map route must contain finite XY points")
        self.segment_lengths = np.linalg.norm(np.roll(self.route, -1, axis=0) - self.route, axis=1)
        if self.segment_lengths.min() < 1e-5 or self.segment_lengths.max() > .151:
            raise ValueError("Map route must be densely sampled (segments <= 0.15 m)")
        self.arc = np.r_[0, np.cumsum(self.segment_lengths[:-1])].astype(np.float32)
        self.route_length = float(self.segment_lengths.sum())
        self.walls = trace_walls(self.free, self.resolution, self.origin)
        # Signed distance to the walls at every pixel centre: positive on the road.
        self.clearance = wall_distance(self.free, self.walls, self.resolution, self.origin)
        for array in (self.free, self.route, self.arc, self.segment_lengths, self.clearance):
            array.flags.writeable = False

    def clearance_at(self, points):
        """Distance to the nearest wall at XY points, bilinear like the kernel; -1 off the map."""
        grid = (np.asarray(points) - self.origin) / self.resolution - .5
        upper = np.array(self.free.shape) - 1
        inside = ((grid >= 0) & (grid <= upper)).all(axis=-1)
        at = np.clip(grid, 0, upper).reshape(-1, 2).T
        values = map_coordinates(self.clearance, at, order=1).reshape(grid.shape[:-1])
        return np.where(inside, values, -1.)

    def validate_vehicle(self, vehicle):
        """The car's body must fit at every spawn (a route sample, heading +-0.1 rad) and between them.

        Returns the smallest wall distance along the route.
        """
        ahead = np.roll(self.route, -1, axis=0) - self.route
        centred = ahead + np.roll(ahead, 1, axis=0)
        points = np.concatenate((self.route, self.route + .5 * ahead))
        heading = np.concatenate((np.arctan2(centred[:, 1], centred[:, 0]), np.arctan2(ahead[:, 1], ahead[:, 0])))
        # Samples over the whole body: a post inside the outline must count too.
        u, v = np.meshgrid(np.linspace(-.5, .5, int(np.ceil(vehicle.length / .05)) + 1) * vehicle.length,
                           np.linspace(-.5, .5, int(np.ceil(vehicle.width / .05)) + 1) * vehicle.width)
        u, v = u.ravel(), v.ravel()
        worst = np.inf
        for turn in (-.1, 0., .1):
            c, s = np.cos(heading + turn)[:, None], np.sin(heading + turn)[:, None]
            body = points[:, None, :] + np.stack((c * u - s * v, s * u + c * v), axis=-1)
            worst = min(worst, float(self.clearance_at(body).min()))
        if worst <= MIN_BODY_GAP:
            raise ValueError(f"Route clearance is too small: the {vehicle.length:.2f} x {vehicle.width:.2f} m car "
                             f"comes within {100 * worst:.1f} cm of a wall (it needs {100 * MIN_BODY_GAP:.1f} cm). "
                             "Check meters per pixel, clean the PNG, or supply a safer centerline")
        return float(self.clearance_at(self.route).min())

    def route_progress(self, poses):
        """Net laps along the route, from the nearest route sample to each recorded XY."""
        index = cKDTree(self.route).query(np.asarray(poses)[:, :2])[1]
        n = len(self.route)
        steps = (np.diff(index) + n // 2) % n - n // 2
        return float(steps.sum() / n)

    def path(self, ride_height):
        delta = np.roll(self.route, -1, axis=0) - np.roll(self.route, 1, axis=0)
        heading = np.arctan2(delta[:, 1], delta[:, 0])
        poses = np.zeros((len(self.route), 7), np.float32)
        poses[:, :2], poses[:, 2] = self.route, ride_height
        poses[:, 5], poses[:, 6] = np.sin(heading / 2), np.cos(heading / 2)
        return poses

    def mesh_parts(self):
        """Road plane and vertical walls along the smoothed wall lines (see walls.py)."""
        a = np.concatenate([wall[:-1] for wall in self.walls])
        b = np.concatenate([wall[1:] for wall in self.walls])
        keep = np.linalg.norm(b - a, axis=1) > 1e-6
        a, b = a[keep], b[keep]
        low, high = np.zeros((len(a), 1)), np.full((len(a), 1), self.barrier_height)
        vertices = np.stack((np.hstack((a, low)), np.hstack((b, low)),
                             np.hstack((b, high)), np.hstack((a, high))), axis=1).reshape(-1, 3)
        faces = 4 * np.arange(len(a))[:, None, None] + np.array([[0, 1, 2], [0, 2, 3]])
        x, y = self.origin
        road = np.array([[x, y, 0], [x+self.length, y, 0],
                         [x+self.length, y+self.width, 0], [x, y+self.width, 0]], np.float32)
        return {"road": (road, np.array([[0, 1, 2], [0, 2, 3]], np.int32)),
                "walls": (vertices.astype(np.float32), faces.reshape(-1, 3).astype(np.int32))}

    def mesh(self):
        """LiDAR geometry: the replay parts as one mesh."""
        (road, road_faces), (walls, wall_faces) = self.mesh_parts().values()
        return np.concatenate((road, walls)), np.concatenate((road_faces, wall_faces + len(road)))

    def state_dict(self):
        return {"kind": "png", "name": self.name, "shape": list(self.free.shape),
                "free_bits": np.packbits(self.free).tobytes().hex(), "resolution": self.resolution,
                "origin": list(self.origin), "wall_height": self.barrier_height,
                "route": self.route.tolist()}

    @classmethod
    def from_state_dict(cls, state):
        shape = tuple(state["shape"])
        free = np.unpackbits(np.frombuffer(bytes.fromhex(state["free_bits"]), dtype=np.uint8))
        return cls(free[:int(np.prod(shape))].reshape(shape), state["resolution"], state["origin"],
                   state["route"], wall_height=state["wall_height"], name=state["name"])


def _read_ros_yaml(path):
    """A ROS map_server description as map settings, and notes on anything in it left unused.

    Its free/occupied thresholds are not used: only clearly white pixels are road, so that
    unknown grey is always a wall. ROS ignores keys it does not know, so the settings only a
    JSON usually holds (centerline, reverse, ...) may be given here too.
    """
    try:
        given = yaml.safe_load(path.read_bytes())
    except yaml.YAMLError as error:
        raise ValueError(f"{path.name} is not valid YAML: {error}") from error
    if not isinstance(given, dict) or "image" not in given or "resolution" not in given:
        raise ValueError(f"{path.name} is not a ROS map description: it needs image and resolution")
    config = {key: given[key] for key in SETTINGS if key in given}
    origin = given.get("origin", [0., 0., 0.])
    try:
        config["resolution"] = float(given["resolution"])
        x, y, *yaw = (float(v) for v in origin)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path.name}: resolution must be a number and origin [x, y, yaw]") from error
    if "origin" in given:
        config["origin"] = [x, y]
    if "negate" in given:
        config["negate"] = str(given["negate"]).lower() in ("1", "true")
    return config, ["the origin's yaw is not applied (it affects world coordinates only)"] if any(yaw) else []


def _find_settings(path):
    """(settings, their folder, map name, notes) for a JSON, ROS YAML or image path.

    An image takes its settings from the JSON or YAML of the same name. A JSON that gives no
    resolution only adds to the YAML beside it, as does any JSON beside a YAML that was passed.
    """
    suffix = path.suffix.lower()
    is_image, is_yaml = suffix in IMAGE_SUFFIXES, suffix in (".yaml", ".yml")
    sidecar = path.with_suffix(".json") if is_image or is_yaml else path
    described = [path] if is_yaml else [p for p in map(path.with_suffix, (".yaml", ".yml")) if p.exists()]
    config, notes, source = {}, [], sidecar
    if sidecar == path or sidecar.exists():
        config = json.loads(sidecar.read_text())
        if not isinstance(config, dict):
            raise ValueError("Map JSON must be an object with image and resolution")
    elif not described:
        if not path.exists():
            raise FileNotFoundError(f"No such map: {path}")
        raise ValueError(f"No scale for {path.name}: put {path.stem}.yaml beside it, or run "
                         f"`warptracer map {path} --resolution <meters per pixel>`")
    if is_yaml or (described and "resolution" not in config):
        source = described[0]
        ros, notes = _read_ros_yaml(source)
        added = sorted(set(config) - set(ros))
        if added:
            notes.append(f"{', '.join(added)} taken from {sidecar.name}")
        config = {**config, **ros}
    if is_image and path.exists():
        named = config.get("image", path.name)
        if isinstance(named, str):
            other = path.parent / named
            if not (other.exists() and other.samefile(path)):
                notes.append(f"{source.name} names {named}; used {path.name}, as asked, with that file's scale and origin")
                config = {**config, "image": path.name}
            config.setdefault("image", path.name)
    return config, path.parent, path.stem, notes


def _read_free(path, negate, threshold):
    """The image's road as an [x, y] grid, whether its format blurs pixels, and notes."""
    with Image.open(path) as image:
        if image.format not in ("PNG", "PPM", "JPEG", "BMP") or min(image.size) < 8:
            raise ValueError("Map image must be a PNG, PGM, JPEG or BMP of at least 8x8 pixels")
        if image.width * image.height > MAX_CELLS:  # from the header, before any pixel is decoded
            raise ValueError(f"Map image is {image.width}x{image.height}; the limit is "
                             f"{MAX_CELLS // 1_000_000} million pixels")
        lossy, notes = image.format == "JPEG", []
        if image.mode.startswith("I") and np.asarray(image).max() > 255:
            values = np.asarray(image).astype(np.int64)
            white = 2 ** int(values.max()).bit_length() - 1  # 10, 12 and 14-bit data come in 16-bit files too
            image = Image.fromarray((values * 255 // white).astype(np.uint8))
            notes.append(f"16-bit image read with {white} as white (WarpTracer once clipped these, "
                         "reading grey as road)")
        rgba = np.array(image.convert("RGBA"))
    intensity = np.asarray(Image.fromarray(rgba).convert("L"), dtype=float) / 255
    if negate:
        intensity = 1 - intensity
    return np.flipud((intensity >= threshold) & (rgba[:, :, 3] == 255)).T.copy(), lossy, notes


def _build(free, config, origin, folder, name, find_route, vehicle):
    """A MapTrack from a road grid, with the settings' centerline or one from find_route."""
    resolution = config["resolution"]
    if config.get("centerline"):
        route = np.loadtxt(folder / config["centerline"], delimiter=",")
    else:
        route = origin + (find_route(free) + .5) * resolution
        area = np.sum(route[:, 0] * np.roll(route[:, 1], -1) - route[:, 1] * np.roll(route[:, 0], -1))
        if area < 0:  # default counterclockwise; supplied CSV keeps its order
            route = route[::-1]
    route = _resample(route)
    if config.get("reverse", False):
        route = route[::-1].copy()
    track = MapTrack(free, resolution, origin, route, wall_height=config.get("wall_height", 1.), name=name)
    if not config.get("centerline"):
        track.validate_vehicle(vehicle)
    return track


def load_map(path, vehicle=None):
    """Load an occupancy image map, or a layered Cartographer map's <prefix>_layers.json.

    Takes a JSON map description, a ROS map_server YAML, or a PNG/PGM/JPEG/BMP with
    either beside it under the same name. A map that cannot be imported as drawn is
    repaired; the returned track's notes say how. An inferred lap must fit the vehicle, by
    default the standard car; repairs always leave room for the standard car.
    """
    path, vehicle = Path(path), vehicle or Vehicle()
    if path.name.endswith("_layers.json"):
        from .scan_layers import load_layered_map
        return load_layered_map(path)
    config, folder, name, notes = _find_settings(path)
    if set(config) - set(SETTINGS):
        raise ValueError(f"Unknown map settings: {sorted(set(config) - set(SETTINGS))}")
    resolution = config.get("resolution")
    if type(resolution) not in (float, int) or not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("Map JSON requires resolution: meters per pixel, e.g. 0.05")
    threshold = config.get("free_threshold", .95)
    if not isinstance(threshold, (int, float)) or not 0 < threshold < 1:
        raise ValueError("free_threshold must be between zero and one")
    for key in ("negate", "reverse"):
        if type(config.get(key, False)) is not bool:
            raise ValueError(f"{key} must be true or false")
    for key in ("image", "centerline"):
        if key in config and not isinstance(config[key], str):
            raise ValueError(f"{key} must be a relative file path string")
    origin = np.asarray(config.get("origin", [0., 0.]), dtype=float)
    if origin.shape != (2,) or not np.isfinite(origin).all():
        raise ValueError("origin must be finite [x, y] for the bottom-left pixel corner")
    image = folder / config["image"]
    free, lossy, read_notes = _read_free(image, config.get("negate", False), threshold)
    notes = [*notes, *read_notes]

    problem = None
    if not lossy and free.size <= _AS_DRAWN_CELLS:
        try:
            track = _build(free, config, origin, folder, name, _automatic_route, vehicle)
            track.notes, track.image = notes, image
            return track
        except ValueError as error:
            problem = error
    try:
        through = None
        if config.get("centerline"):
            line = np.loadtxt(folder / config["centerline"], delimiter=",", ndmin=2)
            through = np.floor((line - origin) / resolution).astype(int)
            through = through[((through >= 0) & (through < free.shape)).all(axis=1)]
        cleaned, offset, changes = repair(free, resolution, through)
        track = _build(cleaned, config, origin + offset * resolution, folder, name,
                       lambda grid: lap_route(grid, resolution), vehicle)
    except ValueError as error:
        if problem is None:
            raise
        raise ValueError(f"{problem}. Repairing the map did not help: {error}") from error
    why = (f"could not be used as drawn: {str(problem).split('. ')[0]}" if problem else
           "a JPEG blurs pixels, so it was cleaned" if lossy else "over four million pixels, so it was cropped")
    track.notes = [*notes, why, *changes]
    if not config.get("centerline"):
        track.notes.append("found a lap line midway between the walls")
    track.image, track.repaired = image, True
    return track


def track_state(track):
    return track.state_dict() if hasattr(track, "state_dict") else asdict(track)


def restore_track(state):
    if state.get("kind") == "layered":
        from .layers import LayeredTrack
        return LayeredTrack.from_state_dict(state)
    if state.get("kind") == "png":
        return MapTrack.from_state_dict(state)
    raise ValueError("Unsupported track; the oval track was removed (retrain on the bridge or a map)")


def preview_image(track):
    """What will be driven: the road, the lap line (green) and its starting direction (orange).

    For a repaired map the original image is shown to its left.
    """
    preview = Image.fromarray(np.flipud(track.free.T).astype(np.uint8) * 190).convert("RGB")
    draw = ImageDraw.Draw(preview)
    points = (track.route - track.origin) / track.resolution - .5
    points[:, 1] = preview.height - 1 - points[:, 1]
    thick = max(2, max(preview.size) // 500)
    draw.line([tuple(p) for p in np.vstack((points, points[0]))], fill=(40, 220, 110), width=thick)
    p, q = points[0], points[min(8, len(points)-1)]
    draw.line([tuple(p), tuple(q)], fill=(255, 110, 50), width=2 * thick)
    direction = q - p
    direction /= np.linalg.norm(direction)
    left = np.array([-direction[1], direction[0]])
    head = 3.5 * thick
    draw.polygon([tuple(q), tuple(q - head*direction + .6*head*left), tuple(q - head*direction - .6*head*left)],
                 fill=(255, 110, 50))
    if not track.repaired:
        return preview
    with Image.open(track.image) as image:
        before = image.convert("RGB")
    before.thumbnail((preview.width * 2, preview.height), Image.LANCZOS)
    gap = 4 * thick
    both = Image.new("RGB", (before.width + gap + preview.width, preview.height), (70, 70, 80))
    ImageDraw.Draw(both).rectangle((before.width, 0, before.width + gap - 1, preview.height), fill=(255, 140, 0))
    both.paste(before, (0, (preview.height - before.height) // 2))
    both.paste(preview, (before.width + gap, 0))
    return both


def save_preview(track, path):
    """Say what was changed to import the map, and save a picture of what will be driven."""
    for note in track.notes:
        print(f"Map {track.name}: {note}", flush=True)
    path = Path(path)
    if track.image is not None and path.resolve() == track.image.resolve():
        print(f"No preview saved: {path} is the map image itself", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    preview_image(track).save(path)
    print(f"Map preview: {path}", flush=True)


def export_map(track, stem):
    """Write a track as a plain map (PNG, JSON, centerline CSV) that can be edited and reused.

    Returns the JSON's path and whether it was written: files already there that say
    something else, such as a copy edited by hand, are never replaced.
    """
    stem = Path(stem)
    image, line, config = (stem.parent / f"{stem.name}{suffix}" for suffix in (".png", ".csv", ".json"))
    pixels, lap = BytesIO(), BytesIO()
    Image.fromarray(np.flipud(track.free.T).astype(np.uint8) * 255).save(pixels, format="PNG")
    np.savetxt(lap, track.route, delimiter=",")
    settings = json.dumps({"image": image.name, "resolution": track.resolution, "origin": list(track.origin),
                           "wall_height": track.barrier_height, "centerline": line.name}, indent=2) + "\n"
    files = {image: pixels.getvalue(), line: lap.getvalue(), config: settings.encode()}
    plain = lambda data: data.replace(b"\r\n", b"\n")
    if any(path.exists() and plain(path.read_bytes()) != plain(data) for path, data in files.items()):
        return config, False
    stem.parent.mkdir(parents=True, exist_ok=True)
    for path, data in files.items():
        path.write_bytes(data)
    return config, True


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Check a map, repairing it if needed, and preview its route")
    parser.add_argument("map", type=Path, help="Map image (PNG, PGM, JPEG, BMP), its JSON or its ROS YAML")
    parser.add_argument("--resolution", type=float, help="Create a new JSON sidecar with this meters-per-pixel scale")
    parser.add_argument("--output", type=Path, help="Preview PNG; defaults to outputs/maps/<name>.png")
    args = parser.parse_args(argv)
    if args.resolution is not None:
        if (args.map.suffix.lower() not in IMAGE_SUFFIXES or not np.isfinite(args.resolution)
                or args.resolution <= 0):
            parser.error("--resolution requires a map image and a positive meters-per-pixel value")
        described = [p for p in map(args.map.with_suffix, (".yaml", ".yml")) if p.exists()]
        if described:
            parser.error(f"{described[0]} already gives the scale; edit it instead")
        sidecar = args.map.with_suffix(".json")
        if sidecar.exists():
            parser.error(f"{sidecar} already exists; edit its resolution instead")
        try:
            sidecar.write_text(json.dumps({"image": args.map.name, "resolution": args.resolution}, indent=2) + "\n")
        except OSError as error:
            parser.error(str(error))
    try:
        track = load_map(args.map)
        minimum = track.validate_vehicle(Vehicle())
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    output = args.output or Path("outputs/maps") / f"{track.name}.png"
    print(f"Map {track.name}: {track.length:.2f} x {track.width:.2f} m; "
          f"route {track.route_length:.2f} m; minimum clearance {minimum:.3f} m")
    save_preview(track, output)
    if track.repaired:
        stem = output.parent / "repaired" / track.name
        if stem.with_name(f"{stem.name}.png").resolve() != track.image.resolve():
            copy, written = export_map(track, stem)
            if written:
                print(f"Repaired copy (edit it if needed, then pass it to --map): {copy}")
            else:
                print(f"Kept the repaired copy already there, which differs from this repair: {copy}. "
                      "Delete or rename its files to get a new one")
