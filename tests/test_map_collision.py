"""PNG-map walls stop the car where its body reaches them, not a circle around it."""
import numpy as np
import pytest
import warp as wp

from warptracer.maps import MapTrack
from warptracer.scene import Vehicle
from warptracer.simulation import Simulation

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not wp.is_cuda_available(), reason="CUDA unavailable"))]
RES = .05
LENGTH, WIDTH = Vehicle().length, Vehicle().width


def corridor(posts=(), route_y=0.):
    """A 10 x 3 m room: walls at y = +-1.5 and x = +-5, with square posts [(x, y)] one pixel wide."""
    free = np.zeros((240, 100), bool)
    free[20:220, 20:80] = True
    origin = np.array((-6., -2.5))
    for x, y in posts:
        i, j = ((np.array((x, y)) - origin) / RES).astype(int)
        free[i, j] = False
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    route = np.column_stack((3 * np.cos(t), .4 * np.sin(t) + route_y))
    return MapTrack(free, RES, origin, route)


def blobs():
    """Curved walls, sharp corners and posts, for testing poses everywhere."""
    free = np.zeros((200, 200), bool)
    x, y = np.indices(free.shape)
    free[10:190, 10:190] = True
    for cx, cy, r in [(60, 60, 22), (140, 70, 14), (90, 140, 30)]:
        free &= (x - cx) ** 2 + (y - cy) ** 2 > r * r
    free[130:165, 130:160] = False
    free[40:43, 120:123] = False
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    return MapTrack(free, RES, (-5., -5.), .2 * np.column_stack((np.cos(t), np.sin(t))))  # a lap in open floor


def wall_points(track, spacing=.004):
    points = []
    for wall in track.walls:
        for a, b in zip(wall[:-1], wall[1:]):
            n = max(2, int(np.ceil(np.linalg.norm(b - a) / spacing)))
            points.append(a + np.linspace(0, 1, n)[:, None] * (b - a))
    return np.concatenate(points)


def place(sim, xy, heading, speed=0.):
    n = sim.num_envs
    xy, heading = np.broadcast_to(xy, (n, 2)), np.broadcast_to(heading, n)
    pose = np.zeros((n, 7), np.float32)
    pose[:, :2], pose[:, 2] = xy, .1
    pose[:, 5], pose[:, 6] = np.sin(heading / 2), np.cos(heading / 2)
    sim.state.body_q.assign(pose)
    motion = np.zeros((n, 4), np.float32)
    motion[:, 0], motion[:, 3] = speed, heading
    sim.lean_motion.assign(motion)


@pytest.mark.parametrize("device", DEVICES)
def test_car_runs_alongside_a_wall_as_close_as_its_body(device):
    sim = Simulation(track=corridor(), device=device)
    for gap, touches in [(.05, False), (.01, True)]:
        sim.reset()
        sim.set_target_speed(1.)
        place(sim, (0., 1.5 - WIDTH / 2 - gap), 0., speed=1.)
        sim._integrate(16)
        assert (sim.wall_contact_substeps.numpy()[0] > 0) == touches, f"side {100 * gap:.0f} cm from the wall"


@pytest.mark.parametrize("device", DEVICES)
def test_car_drives_up_to_a_wall_with_its_nose(device):
    sim = Simulation(track=corridor(), device=device)
    sim.set_target_speed(2.)
    place(sim, (3., 0.), 0., speed=2.)
    for _ in range(100):
        sim._integrate(4)
    gap = 5. - (sim.state.body_q.numpy()[0, 0] + LENGTH / 2)
    assert 0 <= gap <= .05, f"stopped with the nose {100 * gap:.1f} cm from the wall"


def test_body_never_overlaps_a_wall_and_contact_means_nearly_touching():
    track = blobs()
    walls = wall_points(track)
    rng = np.random.default_rng(0)
    n = 6000
    cells = np.argwhere(track.free)
    xy = (cells[rng.integers(len(cells), size=n)] + rng.random((n, 2))) * RES + track.origin
    heading = rng.uniform(-np.pi, np.pi, n)
    sim = Simulation(track=track, device="cpu", num_envs=n)
    place(sim, xy, heading)
    sim._integrate(1)
    hit = sim.collision.numpy().astype(bool)
    gap = np.empty(n)  # true distance from the body's rectangle to the nearest wall
    inside = np.empty(n, bool)
    for i in range(n):
        near = walls[np.abs(walls - xy[i]).max(axis=1) < .7] - xy[i]
        c, s = np.cos(heading[i]), np.sin(heading[i])
        u, v = near @ (c, s), near @ (-s, c)
        du, dv = np.abs(u) - LENGTH / 2, np.abs(v) - WIDTH / 2
        inside[i] = np.any((du < 0) & (dv < 0))
        gap[i] = np.hypot(np.maximum(du, 0), np.maximum(dv, 0)).min() if len(near) else 1.
    assert 500 < hit.sum() < n - 500
    assert not inside[~hit].any(), f"{inside[~hit].sum()} cars overlap a wall without contact"
    stopped_clear = gap[hit & ~inside]
    assert stopped_clear.max() <= .045, f"contact reported {100 * stopped_clear.max():.1f} cm from any wall"


def test_reward_measures_the_gap_from_the_side_of_the_car():
    torch = pytest.importorskip("torch")
    from warptracer.rl_env import EpisodeConfig, RacingEnv
    env = RacingEnv(EpisodeConfig(num_envs=1, start_speed=0), track=corridor(), device="cpu")
    place(env.sim, (0., 1.5 - WIDTH / 2 - .1), 0.)
    env.step(torch.zeros(1, 2))
    # Same convention as layered tracks: outline distance less half the 5 cm sample spacing.
    assert env.tensors["wall_distance"][0].item() == pytest.approx(.1 - .025, abs=.01)


def test_route_check_uses_the_body_not_a_circle():
    close = corridor(route_y=1.5 - WIDTH / 2 - .09 - .4)  # 9 cm side room at the closest
    assert close.validate_vehicle(Vehicle()) < .25
    for offset, fits in [(.16, False), (.28, True)]:
        track = corridor(posts=[(0., .4 + offset)])
        if fits:
            track.validate_vehicle(Vehicle())
        else:
            with pytest.raises(ValueError, match="clearance"):
                track.validate_vehicle(Vehicle())


def test_clearance_at_takes_one_point_or_many():
    track = corridor()
    assert float(track.clearance_at((0., 0.))) == pytest.approx(1.5, abs=.03)
    np.testing.assert_allclose(track.clearance_at(np.zeros((2, 3, 2))), track.clearance_at((0., 0.)))


def test_image_maps_warn_of_walls_from_where_the_old_circle_did():
    pytest.importorskip("torch")
    from warptracer.rl_env import EpisodeConfig, RacingEnv

    def margin(**settings):
        track = settings.pop("track", corridor())
        return RacingEnv(EpisodeConfig(num_envs=1, **settings), track=track, device="cpu").state_dict()["config"]["wall_margin"]

    assert margin() == .36                      # an image map
    assert margin(track=None) == .2             # the bridge, as before
    assert margin(wall_margin=.1) == .1         # a chosen value is kept
