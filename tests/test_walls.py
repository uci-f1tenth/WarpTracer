"""Walls traced from map pixels: how well LiDAR and collision see the drawn shape."""
import numpy as np
import pytest
from scipy.spatial import cKDTree
from skimage.measure import find_contours

from racesense3d import lidar
from racesense3d.core import Scene
from warptracer.maps import MapTrack

RES = .05


def pixel_centers(shape, resolution=RES):
    """World XY of every [x, y] sample of a grid centred on the origin."""
    axes = [(np.arange(n) + .5) * resolution - n * resolution / 2 for n in shape]
    return np.meshgrid(*axes, indexing="ij")


def track_from(free, resolution=RES):
    """A MapTrack of an [x, y] grid centred on the origin; its route is a placeholder."""
    angle = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    route = np.column_stack((4 * np.cos(angle), 4 * np.sin(angle)))
    origin = -np.array(free.shape) * resolution / 2
    return MapTrack(free, resolution, origin, route)


def wall_segments(track):
    """[n, 2] start and end of every wall quad."""
    vertices = track.mesh_parts()["walls"][0]
    return vertices[0::4, :2], vertices[1::4, :2]


def densify(a, b, spacing=.002):
    counts = np.maximum(2, np.ceil(np.linalg.norm(b - a, axis=1) / spacing).astype(int))
    return np.concatenate([p + np.linspace(0, 1, n)[:, None] * (q - p) for p, q, n in zip(a, b, counts)])


def ring(inner=3., outer=5.):
    x, y = pixel_centers((220, 220))
    radius = np.hypot(x, y)
    return (radius > inner) & (radius < outer)


def test_lidar_sees_a_curved_wall_where_it_was_drawn():
    inner, outer = 3., 5.
    track = track_from(ring(inner, outer))
    rng = np.random.default_rng(0)
    count, rays = 64, lidar(np.linspace(-2.35, 2.35, 108))
    at = rng.uniform(0, 2 * np.pi, count)
    radius = rng.uniform(3.4, 4.6, count)
    positions = np.column_stack((radius * np.cos(at), radius * np.sin(at), np.full(count, .2)))
    yaw = rng.uniform(0, 2 * np.pi, count)
    rotations = np.array([[[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]] for t in yaw])
    scan = Scene(*track.mesh(), device="cpu").sensor(rays, batch_size=count).scan(positions, rotations)
    measured, valid = scan.numpy()
    measured, valid = measured.reshape(count, -1), valid.reshape(count, -1)
    assert valid.all()

    # The same rays against the true circles.
    directions = np.einsum("bij,rj->bri", rotations, rays.directions)[..., :2]
    origins = positions[:, None, :2]
    along = (origins * directions).sum(-1)
    exact = np.full(measured.shape, np.inf)
    for r in (inner, outer):
        disc = along ** 2 - (origins ** 2).sum(-1) + r ** 2
        root = np.sqrt(np.where(disc >= 0, disc, np.nan))
        for t in (-along - root, -along + root):
            exact = np.where((t > 0) & (t < exact), t, exact)
    error = np.abs(measured - exact)
    assert np.median(error) < .004, f"median LiDAR range error {100 * np.median(error):.2f} cm"
    assert np.percentile(error, 95) < .015, f"95th percentile {100 * np.percentile(error, 95):.2f} cm"


@pytest.mark.parametrize("degrees", [7., 17., 33.])
def test_a_slanted_wall_is_straight_not_a_staircase(degrees):
    slope = np.tan(np.radians(degrees))
    x, y = pixel_centers((200, 200))
    offset = (y - slope * x) * np.cos(np.radians(degrees))  # distance from the drawn line
    free = (np.abs(offset) < 1.) & (np.abs(x) < 3.5)
    a, b = wall_segments(track_from(free))
    length = np.linalg.norm(b - a, axis=1)
    middle = (a + b) / 2
    long_walls = np.abs(middle[:, 0]) < 2.5  # a metre clear of the two end caps
    angle = np.degrees(np.arctan2(*(b - a).T[::-1]))
    error = (angle - degrees + 90) % 180 - 90
    rms = np.sqrt(np.average(error[long_walls] ** 2, weights=length[long_walls]))
    assert rms < 4., f"wall direction is off by {rms:.1f} degrees rms"


def test_no_wall_moves_more_than_half_a_pixel():
    rng = np.random.default_rng(1)
    free = np.zeros((200, 160), bool)
    x, y = np.indices(free.shape)
    for _ in range(60):  # overlapping discs and boxes: curves, corners, thin necks
        cx, cy, r = rng.integers(20, 180), rng.integers(20, 140), rng.integers(3, 18)
        free |= (x - cx) ** 2 + (y - cy) ** 2 < r * r
    free[60:140, 80] = False  # a wall one pixel thick
    track = track_from(free)
    drawn = []
    for contour in find_contours(np.pad(free, 1).astype(float), .5):
        points = np.asarray(track.origin) + (contour - .5) * RES
        drawn.append(densify(points[:-1], points[1:]))
    drawn = np.concatenate(drawn)
    built = densify(*wall_segments(track))
    limit = .5 * RES + .002
    assert cKDTree(drawn).query(built)[0].max() <= limit
    assert cKDTree(built).query(drawn)[0].max() <= limit


def test_a_small_post_keeps_its_size():
    free = np.ones((120, 120), bool)
    free[[0, -1], :] = free[:, [0, -1]] = False
    free[60:63, 60:63] = False  # a 15 cm post
    a, b = wall_segments(track_from(free))
    centre = np.asarray(track_from(free).origin) + 61.5 * RES
    post = a[np.linalg.norm(a - centre, axis=1) < .4]
    assert np.ptp(post, axis=0).min() >= .12


def test_nothing_is_built_outside_the_walls():
    track = track_from(ring())
    a, _ = wall_segments(track)
    # Only the two faces of the ring: no frame around the image.
    assert np.linalg.norm(a, axis=1).max() < 5.1
