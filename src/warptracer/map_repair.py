"""Make an occupancy grid that the importer rejected usable: clean it up and find a lap.

Only maps that cannot be imported as drawn come here (see maps.load_map). Grids are
[x, y] with True on free space; routes are returned in cell coordinates.
"""
import networkx as nx
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, find_objects, label
from skimage.graph import MCP_Geometric
from skimage.morphology import skeletonize

from .walls import smooth

EIGHT = np.ones((3, 3), dtype=int)
BORDER = 10            # cells of wall put round the cropped map
SPECK_M2 = .02         # an obstacle on the road smaller than this is scan or drawing noise,
SPECK_M = .2           # unless it is this long: thin walls cover little area
ISLAND_M2 = .25        # the smallest thing a lap can go round, unless it is as long as DIVIDER_M
RIVAL_SHARE = .25      # another area this big, relative to the largest, could be the road instead
PAPER_SHARE = .5       # an area covering this much of the image's edge may be the paper round a drawing
DRAWN_SHARE = .5       # it is if a ring covers this much of the hole in it,
INFIELD_SHARE = .2     # and is itself the road if the ring covers less than this
DIVIDER_M = 2.         # a free-standing wall this long, passable either side, splits the lap in two
NEEDS = (.30, .21)     # m from a wall a lap keeps: with room to spare, else the least the car takes
COMFORT = .6           # m: a lap is nudged away from walls nearer than this
GIVE_LAP = 'save the lap you mean as a CSV of x,y points and name it as "centerline" in a .json beside the map'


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
    rival = any(index != largest and sizes[index] >= RIVAL_SHARE * sizes[largest] for index in rings)
    along_edge = np.bincount(edge[edge > 0], minlength=1)
    if along_edge.max() >= PAPER_SHARE * len(edge) and rings:
        # Either the track is drawn on white paper, and the road is the ring that surrounds the
        # most, or the image is cropped to the road, and that ring is something in its infield.
        # A drawn track fills the hole it leaves in the paper.
        ring, paper = max(rings, key=rings.get), labels == np.argmax(along_edge)
        holes, _ = label(binary_fill_holes(paper) & ~paper, structure=EIGHT)
        hole = holes[tuple(np.argwhere(labels == ring)[0])]
        share = rings[ring] / (holes == hole).sum() if hole else 1.
        if share >= DRAWN_SHARE or sizes[ring] > paper.sum():
            return labels == ring, count - 1
        rival |= share >= INFIELD_SHARE
    if rival:
        raise ValueError(f"Several white areas could be the road. Paint out the others, or {GIVE_LAP}")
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
    specks = (areas < SPECK_M2) & (_lengths(blobs) * resolution < SPECK_M) & (np.arange(len(areas)) > 0)
    specks[np.unique(np.r_[blobs[0], blobs[-1], blobs[:, 0], blobs[:, -1]])] = False
    if specks.any():
        road |= specks[blobs]
        notes.append(f"removed {specks.sum()} speck(s) on the road, each under {SPECK_M2} m2 and {SPECK_M} m long")
    if road.size < free.size:
        notes.append(f"cropped {free.shape[0]} x {free.shape[1]} pixels to {road.shape[0]} x {road.shape[1]}")
    return road, offset, notes


def _lengths(blobs):
    """Longest side of each label's bounding box, in cells, by label (0 for the background)."""
    boxes = find_objects(blobs)
    return np.array([0] + [0 if box is None else max(side.stop - side.start for side in box) for box in boxes])


def _splits_the_lap(passable, island, outside, obstacles):
    """Which of the obstacles (a cell of each) a lap round the island could pass on either side.

    One in a side room cannot: a lap would have to leave by the door it came in by. Two ways
    are on a common lap when the middle lines of the road put them in one biconnected part.
    """
    pixels = {tuple(p) for p in np.argwhere(skeletonize(passable)).tolist()}
    lines = nx.Graph((p, q) for p in pixels for q in ((p[0] + 1, p[1] - 1), (p[0] + 1, p[1]),
                                                      (p[0] + 1, p[1] + 1), (p[0], p[1] + 1)) if q in pixels)
    inside, beyond = tuple(np.argwhere(island)[0]), tuple(np.argwhere(outside)[0])
    off_island, off_outside = np.zeros(len(obstacles), bool), np.zeros(len(obstacles), bool)
    for part in nx.biconnected_components(lines):
        if len(part) < 4:
            continue
        loop = np.zeros(passable.shape, bool)
        loop[tuple(np.array(list(part)).T)] = True
        regions, _ = label(~loop)
        if regions[inside] == regions[beyond]:
            continue  # it does not go round the island
        at = np.array([regions[cell] for cell in obstacles])
        off_island |= at != regions[inside]
        off_outside |= at != regions[beyond]
    return off_island & off_outside


def _obstacles(free, clearance, resolution):
    """Masks of the obstacle the lap goes round and of the outside walls."""
    blobs, _ = label(~free, structure=EIGHT)
    areas = np.bincount(blobs.ravel()) * resolution ** 2
    outer = np.unique(np.r_[blobs[0], blobs[-1], blobs[:, 0], blobs[:, -1]])
    areas[0] = 0
    areas[outer] = 0
    size = areas
    if areas.max() < ISLAND_M2:  # a thin divider covers little, however long it is
        size = np.where(areas > 0, _lengths(blobs) * resolution, 0)
        if size.max() < DIVIDER_M:
            raise ValueError("Cannot infer a closed route: the road does not go round anything")
    island, outside = blobs == np.argmax(size), np.isin(blobs, outer[outer > 0])
    # Anything else with room for the car on both sides offers a second way to go. Past a box
    # that hardly matters; along a long wall, such as a pit lane's, it is a different lap.
    zones, _ = label(clearance < NEEDS[-1], structure=EIGHT)
    standing = np.where(free | np.isin(zones, np.unique(zones[island | outside])), 0, zones)
    lengths = _lengths(standing) * resolution
    long = np.nonzero(lengths >= DIVIDER_M)[0]
    if len(long):
        cells = [tuple(np.argwhere(standing == index)[0]) for index in long]
        long = long[_splits_the_lap(clearance >= NEEDS[-1], island, outside, cells)]
    if len(long):
        raise ValueError(f"Several laps are possible: the road splits round a wall {lengths[long].max():.0f} m "
                         f"long. To choose, {GIVE_LAP}")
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
