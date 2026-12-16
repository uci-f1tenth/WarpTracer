"""Walls of an occupancy grid: smooth polylines between free and occupied pixels.

Tracing pixel boundaries gives staircases, every face at 0, 45, 90 or 135 degrees. Each
boundary here is smoothed into a straight or curved line, but no point may leave a small
tube around where it was traced, so no wall moves by more than half a pixel. LiDAR,
collision and replay all read these same lines.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial import cKDTree
from skimage.measure import approximate_polygon, find_contours

TUBE = .45          # pixels a traced point may move while smoothing
SIMPLIFY = .05      # pixels a smoothed point may sit from the simplified polyline
SIGMA = 8           # traced points; the smoothing window
SMALL_LOOP = 24     # traced points; smaller outlines (posts, specks) keep their exact size
EXACT_BAND = 1.5    # m from a wall within which distances are measured to the polylines


def smooth(loop, radius):
    """Smooth a closed loop, keeping every point within `radius` of where it started."""
    sigma = min(SIGMA, len(loop) / 12)
    average = lambda values: gaussian_filter1d(values, sigma, axis=0, mode="wrap")
    moved = average(loop)
    moved += average(loop - moved)  # give back the curvature that plain averaging cuts off
    offset = moved - loop
    length = np.linalg.norm(offset, axis=1)
    return loop + offset * np.minimum(1, np.broadcast_to(radius, len(loop)) / np.maximum(length, 1e-12))[:, None]


def _simplify(loop, tolerance):
    """Douglas-Peucker on a loop without a repeated end point; returns it with one."""
    # Split at the point farthest from the first, so neither half starts where it ends.
    far = int(np.argmax(((loop - loop[0]) ** 2).sum(axis=1)))
    first = approximate_polygon(loop[:far + 1], tolerance)
    second = approximate_polygon(np.vstack((loop[far:], loop[:1])), tolerance)
    return np.vstack((first, second[1:]))


def trace_walls(free, resolution, origin):
    """Closed wall polylines (world XY, [n, 2], last point repeating the first) of an [x, y] grid."""
    walls = []
    # Padding with wall leaves no outline around the image itself.
    for contour in find_contours(np.pad(free, 1).astype(float), .5):
        loop = contour[:-1]
        if len(loop) >= SMALL_LOOP:
            loop = _simplify(smooth(loop, TUBE), SIMPLIFY)
        else:
            loop = contour
        # Index 0 of the padded grid lies one sample before the grid's first centre.
        walls.append(np.asarray(origin) + (loop - .5) * resolution)
    return walls


def _densify(walls, spacing):
    points = []
    for wall in walls:
        a, b = wall[:-1], wall[1:]
        counts = np.maximum(1, np.ceil(np.linalg.norm(b - a, axis=1) / spacing).astype(int))
        steps = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        fraction = steps / np.repeat(counts, counts)
        points.append(np.repeat(a, counts, axis=0) + fraction[:, None] * np.repeat(b - a, counts, axis=0))
    return np.concatenate(points)


def wall_distance(free, walls, resolution, origin):
    """Signed distance (m) from every pixel centre to the nearest wall: positive in free space."""
    # Pixel counting is plenty far from any wall; near one, measure to the polylines.
    distance = np.where(free, distance_transform_edt(free), distance_transform_edt(~free))
    distance = np.maximum(distance - .5, 0) * resolution
    near = np.nonzero(distance < EXACT_BAND)
    centres = np.asarray(origin) + (np.stack(near, axis=1) + .5) * resolution
    distance[near] = cKDTree(_densify(walls, resolution / 8)).query(centres, workers=-1)[0]
    return np.where(free, distance, -distance).astype(np.float32)
