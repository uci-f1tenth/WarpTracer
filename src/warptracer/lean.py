"""Bicycle dynamics shared by every track kernel, and the flat room's integrator."""
import warp as wp

# Model-free rollouts do not use environment adjoints.
wp.set_module_options({"enable_backward": False})


class LeanState:
    def __init__(self, device, count=1):
        self.body_q = wp.empty(count, dtype=wp.transform, device=device)
        self.body_qd = wp.empty(count, dtype=wp.spatial_vector, device=device)


@wp.struct
class BicycleParams:
    """Constants of one car's dynamics, shared by every road-following kernel."""
    dt: float
    mass: float
    length: float
    width: float
    wheelbase: float
    friction: float
    stiffness: float
    drag: float
    max_acceleration: float
    max_braking: float
    steering_rate: float
    speed_gain: float


def bicycle_params(vehicle, drive, dt):
    params = BicycleParams()
    params.dt, params.mass, params.length, params.width = dt, vehicle.mass, vehicle.length, vehicle.width
    params.wheelbase, params.friction = drive.wheelbase, vehicle.friction
    params.stiffness, params.drag = drive.lateral_stiffness, drive.rolling_drag
    params.max_acceleration, params.max_braking = drive.max_acceleration, drive.max_braking
    params.steering_rate, params.speed_gain = drive.steering_rate, drive.speed_gain
    return params


@wp.func
def outline_point(k: int, nx: int, ny: int, length: float, width: float):
    """Sample k of the 2 (nx + ny) round the car's outline, in its own frame."""
    u, v = float(0.0), float(0.0)
    if k < nx:
        u, v = -.5 * length + length * float(k) / float(nx), -.5 * width
    elif k < nx + ny:
        u, v = .5 * length, -.5 * width + width * float(k - nx) / float(ny)
    elif k < 2 * nx + ny:
        u, v = .5 * length - length * float(k - nx - ny) / float(nx), .5 * width
    else:
        u, v = -.5 * length, .5 * width - width * float(k - 2 * nx - ny) / float(ny)
    return wp.vec2(u, v)


@wp.func
def bicycle_step(pose: wp.transform, state: wp.vec4, command: wp.vec4, control: wp.vec3, params: BicycleParams):
    """One step of motion on the pose's surface; each track kernel adds its own walls."""
    dt, mass, length, width = params.dt, params.mass, params.length, params.width
    wheelbase, friction, stiffness, drag = params.wheelbase, params.friction, params.stiffness, params.drag
    max_acceleration, max_braking = params.max_acceleration, params.max_braking
    steering_rate, speed_gain = params.steering_rate, params.speed_gain
    u, v, yaw_rate, heading = state[0], state[1], state[2], state[3]
    throttle, brake = command[0], command[1]
    if command[3] >= 0.0:
        acceleration = speed_gain * (command[3] - u)
        throttle = wp.clamp(acceleration / max_acceleration, 0.0, 1.0)
        brake = wp.clamp(-acceleration / max_braking, 0.0, 1.0)
        if command[3] == 0.0:
            throttle, brake = 0.0, 1.0
    if brake > 0.0:
        throttle = 0.0
    steering = control[2] + wp.clamp(command[2] - control[2],
                                         -steering_rate * dt, steering_rate * dt)
    control = wp.vec3(throttle, brake, steering)
    # Gravity along the chassis axes. The pose carries the surface tilt, so every
    # road-following path shares this, and it is exactly zero on flat ground.
    tilt = wp.transform_get_rotation(pose)
    slope_u = -9.81 * wp.quat_rotate(tilt, wp.vec3(1.0, 0.0, 0.0))[2]
    slope_v = -9.81 * wp.quat_rotate(tilt, wp.vec3(0.0, 1.0, 0.0))[2]
    c, s = wp.cos(steering), wp.sin(steering)
    axle = 0.5 * wheelbase
    inertia = mass * (length * length + width * width) / 12.0
    load = friction * mass * 9.81 * 0.5
    brake_limit = mass * max_braking * brake
    braking = brake_limit * wp.clamp(u / 0.2, -1.0, 1.0)
    stopping = mass * wp.abs(u) / dt
    braking = wp.clamp(braking, -stopping, stopping)
    # Unused brake force holds against the slope, so a braked car stops, not creeps.
    reserve = brake_limit - wp.abs(braking)
    braking += wp.clamp(mass * slope_u, -reserve, reserve)
    longitudinal = wp.clamp(mass * max_acceleration * throttle - braking, -2.0 * load, 2.0 * load)
    # Each axle uses half the longitudinal force; its remaining budget is lateral.
    lateral_limit = wp.sqrt(wp.max(0.0, load * load - 0.25 * longitudinal * longitudinal))
    # Implicit lateral/yaw solve prevents low-speed stiffness from destabilizing dt.
    k = 2.0 * stiffness
    h = dt * k
    a11 = 1.0 + h * (c * c + 1.0) / mass
    a12 = dt * u + h * axle * (c * c - 1.0) / mass
    a21 = h * axle * (c * c - 1.0) / inertia
    a22 = 1.0 + h * axle * axle * (c * c + 1.0) / inertia
    b1 = v + dt * slope_v + h * u * s * c / mass
    b2 = yaw_rate + h * axle * u * s * c / inertia
    det = a11 * a22 - a12 * a21
    predicted_v = (b1 * a22 - b2 * a12) / det
    predicted_yaw = (b2 * a11 - b1 * a21) / det
    front = wp.clamp(k * (u * s - (predicted_v + axle * predicted_yaw) * c), -lateral_limit, lateral_limit)
    rear = wp.clamp(-k * (predicted_v - axle * predicted_yaw), -lateral_limit, lateral_limit)
    next_yaw = yaw_rate + dt * axle * (front * c - rear) / inertia
    next_v = v + dt * ((front * c + rear) / mass - next_yaw * u + slope_v)
    next_u = u + dt * ((longitudinal - front * s - 4.0 * drag * u) / mass + next_yaw * next_v + slope_u)
    position = wp.transform_get_translation(pose)
    x = position[0] + dt * (wp.cos(heading) * next_u - wp.sin(heading) * next_v)
    y = position[1] + dt * (wp.sin(heading) * next_u + wp.cos(heading) * next_v)
    heading += dt * next_yaw
    heading = wp.atan2(wp.sin(heading), wp.cos(heading))
    state = wp.vec4(next_u, next_v, next_yaw, heading)
    out_pose = wp.transform(wp.vec3(x, y, position[2]), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), heading))
    velocity = wp.spatial_vector(
        wp.vec3(wp.cos(heading) * next_u - wp.sin(heading) * next_v,
                wp.sin(heading) * next_u + wp.cos(heading) * next_v, 0.0),
        wp.vec3(0.0, 0.0, next_yaw))
    return out_pose, state, control, velocity


@wp.kernel
def integrate_bicycle(
    poses: wp.array(dtype=wp.transform),
    motion: wp.array(dtype=wp.vec4), commands: wp.array(dtype=wp.vec4),
    controls: wp.array(dtype=wp.vec3), collision: wp.array(dtype=int),
    velocities: wp.array(dtype=wp.spatial_vector), contact_counts: wp.array(dtype=int),
    params: BicycleParams, track_length: float, track_width: float, substeps: int,
):
    """The flat room: a rectangle whose walls stop the car dead."""
    i = wp.tid()
    pose = poses[i]
    state = motion[i]
    control = controls[i]
    command = commands[i]
    velocity = wp.spatial_vector()
    hit_wall = int(0)
    contacts = int(0)
    # Sequential integration stays local to this car; the physics dt is unchanged.
    for _ in range(substeps):
        pose, state, control, velocity = bicycle_step(pose, state, command, control, params)
        # Exact axis extents of the oriented box inside a rectangular enclosure.
        heading = state[3]
        position = wp.transform_get_translation(pose)
        hx = 0.5 * (wp.abs(wp.cos(heading)) * params.length + wp.abs(wp.sin(heading)) * params.width)
        hy = 0.5 * (wp.abs(wp.sin(heading)) * params.length + wp.abs(wp.cos(heading)) * params.width)
        limit_x, limit_y = 0.5 * track_length - hx, 0.5 * track_width - hy
        hit_wall = 0
        if wp.abs(position[0]) >= limit_x or wp.abs(position[1]) >= limit_y:
            x = wp.clamp(position[0], -limit_x, limit_x)
            y = wp.clamp(position[1], -limit_y, limit_y)
            pose = wp.transform(wp.vec3(x, y, position[2]), wp.transform_get_rotation(pose))
            state = wp.vec4(0.0, 0.0, 0.0, heading)
            velocity = wp.spatial_vector()
            hit_wall = 1
        contacts += hit_wall
    poses[i] = pose
    motion[i] = state
    controls[i] = control
    velocities[i] = velocity
    collision[i] = hit_wall
    contact_counts[i] += contacts
