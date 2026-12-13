"""Flat map collision and continuous route projection on the device."""
import warp as wp
from .lean import BicycleParams, bicycle_step, outline_point

wp.set_module_options({"enable_backward": False})

OUTLINE_SPACING = .05  # m between chassis outline samples, as integrate_layers checks collisions
AWAY_TOLERANCE = 1.0e-5  # m


@wp.func
def map_clearance(grid: wp.array2d(dtype=float), origin: wp.vec2, cell: float, p: wp.vec3):
    """Distance to the nearest wall, bilinear between pixel centres; -1 off the map."""
    fx = (p[0] - origin[0]) / cell - .5
    fy = (p[1] - origin[1]) / cell - .5
    value = float(-1.0)
    if fx >= 0.0 and fy >= 0.0 and fx <= float(grid.shape[0] - 1) and fy <= float(grid.shape[1] - 1):
        i = wp.min(int(wp.floor(fx)), grid.shape[0] - 2)
        j = wp.min(int(wp.floor(fy)), grid.shape[1] - 2)
        tx, ty = fx - float(i), fy - float(j)
        value = ((1.0 - tx) * (1.0 - ty) * grid[i, j] + tx * (1.0 - ty) * grid[i + 1, j]
                 + (1.0 - tx) * ty * grid[i, j + 1] + tx * ty * grid[i + 1, j + 1])
    return value


@wp.func
def body_clearance(grid: wp.array2d(dtype=float), origin: wp.vec2, cell: float, p: wp.vec3, heading: float,
                   length: float, width: float):
    """Smallest wall distance over samples of the chassis outline.

    Samples are at most OUTLINE_SPACING apart, so the outline between them is clear
    when every sample clears half of it.
    """
    c, s = wp.cos(heading), wp.sin(heading)
    nx = int(wp.ceil(length / OUTLINE_SPACING))
    ny = int(wp.ceil(width / OUTLINE_SPACING))
    best = float(1.0e10)
    for k in range(2 * (nx + ny)):
        o = outline_point(k, nx, ny, length, width)
        q = wp.vec3(p[0] + c * o[0] - s * o[1], p[1] + s * o[0] + c * o[1], p[2])
        best = wp.min(best, map_clearance(grid, origin, cell, q))
    return best


@wp.func
def swept_contact(grid: wp.array2d(dtype=float), origin: wp.vec2, cell: float, a: wp.vec3, heading_a: float,
                  b: wp.vec3, heading_b: float, length: float, width: float):
    """Does moving from a to b bring the body onto a wall? Moving away from one is allowed."""
    travel = wp.length(wp.vec2(b[0] - a[0], b[1] - a[1]))
    # One step at any racing speed; more only so that a huge jump cannot pass through a thin wall.
    steps = wp.clamp(int(wp.ceil(travel / OUTLINE_SPACING)), 1, 256)
    turn = wp.atan2(wp.sin(heading_b - heading_a), wp.cos(heading_b - heading_a))
    pad = .5 * OUTLINE_SPACING + .5 * travel / float(steps)
    before = body_clearance(grid, origin, cell, a, heading_a, length, width)
    hit = int(0)
    for k in range(1, steps + 1):
        t = float(k) / float(steps)
        after = body_clearance(grid, origin, cell, a + (b - a) * t, heading_a + turn * t, length, width)
        # The tolerance keeps rounding noise from passing for a move away from the wall.
        if after <= pad and after <= before + AWAY_TOLERANCE:
            hit = 1
        before = after
    return hit


@wp.kernel
def integrate_map(poses: wp.array(dtype=wp.transform), motion: wp.array(dtype=wp.vec4),
                  commands: wp.array(dtype=wp.vec4), controls: wp.array(dtype=wp.vec3),
                  collision: wp.array(dtype=int), velocities: wp.array(dtype=wp.spatial_vector),
                  contacts: wp.array(dtype=int), grid: wp.array2d(dtype=float), origin: wp.vec2, cell: float,
                  params: BicycleParams, substeps: int):
    i = wp.tid()
    pose = poses[i]
    state = motion[i]
    control = controls[i]
    command = commands[i]
    velocity = wp.spatial_vector()
    hit = int(0)
    count = int(0)
    radius = .5 * wp.sqrt(params.length * params.length + params.width * params.width)
    for _ in range(substeps):
        heading = state[3]
        next_pose, state, control, velocity = bicycle_step(pose, state, command, control, params)
        a, b = wp.transform_get_translation(pose), wp.transform_get_translation(next_pose)
        hit = 0
        if wp.isfinite(b[0]) and wp.isfinite(b[1]):
            # Far from every wall nothing can touch, so only walk the outline near one.
            reach = radius + wp.length(wp.vec2(b[0] - a[0], b[1] - a[1])) + OUTLINE_SPACING + cell
            if map_clearance(grid, origin, cell, a) <= reach:
                hit = swept_contact(grid, origin, cell, a, heading, b, state[3], params.length, params.width)
            if hit == 1:
                next_pose = pose
                state = wp.vec4(0.0, 0.0, 0.0, heading)
                velocity = wp.spatial_vector()
        pose = next_pose
        count += hit
    poses[i] = pose
    motion[i] = state
    controls[i] = control
    velocities[i] = velocity
    collision[i] = hit
    contacts[i] += count


@wp.func
def route_projection(p: wp.vec3, path: wp.array(dtype=wp.transform), arc: wp.array(dtype=wp.vec2), index: int):
    best = float(1.0e30)
    route_s = float(0.0)
    nearest = index
    n = path.shape[0]
    # 0.1 m route samples and <=0.1 m travel/control step. Keeping the search
    # local preserves route identity at nearby hairpins and bounds GPU work.
    for offset in range(-8, 9):
        j = (index + offset + n) % n
        a = wp.transform_get_translation(path[j])
        b = wp.transform_get_translation(path[(j + 1) % n])
        d = wp.vec2(b[0] - a[0], b[1] - a[1])
        v = wp.vec2(p[0] - a[0], p[1] - a[1])
        t = wp.clamp(wp.dot(v, d) / wp.dot(d, d), 0.0, 1.0)
        error = wp.length_sq(v - t * d)
        if error < best:
            best = error
            nearest = j
            route_s = arc[j][0] + t * arc[j][1]
    return route_s, nearest
