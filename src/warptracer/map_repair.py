"""Make an occupancy grid that the importer rejected usable: clean it up and find a lap.

Only maps that cannot be imported as drawn come here (see maps.load_map). Grids are
[x, y] with True on free space; routes are returned in cell coordinates.
"""
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, find_objects, label
from skimage.graph import MCP_Geometric

from .walls import smooth

EIGHT = np.ones((3, 3), dtype=int)
BORDER = 10            # cells of wall put round the cropped map
SPECK_M2 = .02         # an obstacle on the road smaller than this is scan or drawing noise
ISLAND_M2 = .25        # the smallest thing a lap can go round
RIVAL_SHARE = .25      # another area this big, relative to the largest, could be the road instead
PAPER_SHARE = .5       # an area covering this much of the image's edge is the paper round a drawing
DIVIDER_M = 2.         # a free-standing wall this long, passable either side, splits the lap in two
NEEDS = (.30, .21)     # m from a wall a lap keeps: with room to spare, else the least the car takes
COMFORT = .6           # m: a lap is nudged away from walls nearer than this


def _road(free, resolution, through):
    """The white area that is the road, and how many other white areas there are."""
    labels, count = label(free)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    if through is not None:  # a given centerline says which area is meant
        visits = np.bincount(labels[through[:, 0], through[:, 1]], minlength=len(sizes))
        visits[0] = 0
        if visits.any():
            return labels == np.argmax(visits), count - 1
    edge = np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]]
    largest = int(np.argmax(sizes))
    # Enclosed areas that go round something, with the area each one encircles.
    rings = {}
    for index in np.argsort(sizes)[::-1][:12]:
        if sizes[index] * resolution ** 2 < ISLAND_M2 or index in edge:
            continue
        filled = binary_fill_holes(labels == index).sum()
        if (filled - sizes[index]) * resolution ** 2 >= ISLAND_M2:
            rings[int(index)] = filled
    if np.bincount(edge[edge > 0], minlength=1).max(initial=0) >= PAPER_SHARE * len(edge) and rings:
        # The track is drawn on white paper: the road is the ring that surrounds the most.
        return labels == max(rings, key=rings.get), count - 1
    if any(index != largest and sizes[index] >= RIVAL_SHARE * sizes[largest] for index in rings):
        raise ValueError("Several white areas could be the road. Paint out the others, or give the lap you "
                         "mean as a centerline CSV in the map's JSON")
    return labels == largest, count - 1


def repair(free, resolution, through=None):
    """(cleaned grid, cell offset of its [0, 0] in the old grid, notes on what changed).

    through: cells [n, 2] of a centerline the caller already has, if any.
    """
    if not free.any():
        raise ValueError("The image has no drivable (white) area; for white walls on black set negate")
    notes = []
    road, others = _road(free, resolution, through)
    touched = road[0].any() or road[-1].any() or road[:, 0].any() or road[:, -1].any()
    if others:
        notes.append(f"ignored {others} separate white area(s) besides the road "
                     f"({(free.sum() - road.sum()) * resolution ** 2:.1f} m2)")
    rows, cols = np.nonzero(road)
    road = np.pad(road[rows.min():rows.max() + 1, cols.min():cols.max() + 1], BORDER)
    offset = np.array((rows.min() - BORDER, cols.min() - BORDER))
    if touched:
        notes.append("added a wall border: the road touched the image edge")
    blobs, _ = label(~road, structure=EIGHT)
    areas = np.bincount(blobs.ravel()) * resolution ** 2
    specks = (areas < SPECK_M2) & (np.arange(len(areas)) > 0)
    specks[np.unique(np.r_[blobs[0], blobs[-1], blobs[:, 0], blobs[:, -1]])] = False
    if specks.any():
        road |= specks[blobs]
        notes.append(f"removed {specks.sum()} speck(s) on the road, each under {SPECK_M2} m2")
    if road.size < free.size:
        notes.append(f"cropped {free.shape[0]} x {free.shape[1]} pixels to {road.shape[0]} x {road.shape[1]}")
    return road, offset, notes


def _obstacles(free, clearance, resolution):
    """Masks of the obstacle the lap goes round and of the outside walls."""
    blobs, _ = label(~free, structure=EIGHT)
    areas = np.bincount(blobs.ravel()) * resolution ** 2
    outer = np.unique(np.r_[blobs[0], blobs[-1], blobs[:, 0], blobs[:, -1]])
    areas[0] = 0
    areas[outer] = 0
    if areas.max() < ISLAND_M2:
        raise ValueError("Cannot infer a closed route: the road does not go round anything")
    island, outside = blobs == np.argmax(areas), np.isin(blobs, outer[outer > 0])
    # Anything else with room for the car on both sides offers a second way to go. Past a box
    # that hardly matters; along a long wall, such as a pit lane's, it is a different lap.
    zones, _ = label(clearance < NEEDS[-1], structure=EIGHT)
    standing = np.where(free | np.isin(zones, np.unique(zones[island | outside])), 0, zones)
    for box in find_objects(standing):
        if box is None:
            continue
        length = max(side.stop - side.start for side in box) * resolution
        if length >= DIVIDER_M:
            raise ValueError(f"Several laps are possible: the road splits round a wall {length:.0f} m long. "
                             "Give the one you mean as a centerline CSV in the map's JSON")
    return island, outside


def _loop_round(cost, island, outside, centrality):
    """Cheapest closed path that goes once round the island, or None."""
    # Cut the road along the shortest line from the island to the outside walls; a path
    # from one side of the cut to the other then has to go all the way round.
    distance, nearest = distance_transform_edt(~outside, return_indices=True)
    cells = np.argwhere(island)
    start = cells[np.argmin(distance[island])]
    end = nearest[:, start[0], start[1]]
    along = end - start
    length = np.linalg.norm(along)
    along = along / length
    reach = int(length) + 6
    low = np.maximum(np.minimum(start, end) - 6, 0)
    high = np.minimum(np.maximum(start, end) + 7, cost.shape)
    x, y = np.mgrid[low[0]:high[0], low[1]:high[1]]
    t = (x - start[0]) * along[0] + (y - start[1]) * along[1]
    side = (x - start[0]) * -along[1] + (y - start[1]) * along[0]
    within = (t >= -2) & (t <= min(length + 2, reach))
    cut = within & (np.abs(side) <= 1.)
    open_cut = cut & np.isfinite(cost[x, y])
    if not open_cut.any():
        return None
    # Cross the cut where the road is best centred, so the lap closes without a kink.
    best = np.argmin(np.where(open_cut, centrality[x, y], np.inf))
    crossing = np.array((x.ravel()[best], y.ravel()[best]))
    near = (np.hypot(x - crossing[0], y - crossing[1]) <= 3.) & within & np.isfinite(cost[x, y])
    sides = [np.column_stack((x[near & keep], y[near & keep])) for keep in (side > 1., side < -1.)]
    if not all(len(cells) for cells in sides):
        return None
    cost = cost.copy()
    cost[x[cut], y[cut]] = np.inf
    search = MCP_Geometric(cost, fully_connected=True)
    total, _ = search.find_costs([tuple(c) for c in sides[0]], [tuple(c) for c in sides[1]], find_all_ends=False)
    reached = total[sides[1][:, 0], sides[1][:, 1]]
    if not np.isfinite(reached).any():
        return None
    return np.array([crossing] + search.traceback(tuple(sides[1][np.argmin(reached)])))


def lap_route(free, resolution):
    """A closed lap round the biggest obstacle, midway to the outside walls, in cell coordinates.

    It keeps to the middle of the road, gives way round clutter, and never comes nearer
    a wall than the car can.
    """
    clearance = distance_transform_edt(free) * resolution - resolution / 2
    island, outside = _obstacles(free, clearance, resolution)
    inner = distance_transform_edt(~island)
    outer = distance_transform_edt(~outside)
    # 0 midway between the island and the outside walls, 1 against either.
    centrality = np.abs(inner - outer) / np.maximum(inner + outer, 1.)
    near = np.clip((COMFORT - clearance) / COMFORT, 0, 1)
    cost = 1. + 20. * centrality ** 2 + 10. * near
    for need in NEEDS:
        loop = _loop_round(np.where(clearance >= need, cost, np.inf), island, outside, centrality)
        if loop is not None and len(loop) >= 32:
            # Take out the pixel steps without ever giving up the clearance just secured.
            spare = np.clip((clearance[loop[:, 0], loop[:, 1]] - need) / resolution, 0, 3)
            return smooth(loop.astype(float), spare)
    raise ValueError("No lap is wide enough for the car round the biggest obstacle")
