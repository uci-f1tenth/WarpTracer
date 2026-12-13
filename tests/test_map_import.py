"""Any occupancy image a car or a drawing tool produces imports, and working maps stay as they were."""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest
from scipy.spatial import cKDTree

from warptracer.maps import load_map, restore_track, track_state
from warptracer.scene import Vehicle

MAPS = Path(__file__).parents[1] / "maps"
RES = .05


def disc(shape, centre, radius):
    """[x, y] mask of a circle, in pixels."""
    x, y = np.indices(shape)
    return np.hypot(x - centre[0], y - centre[1]) < radius


def ring(shape=(240, 240), centre=(120, 120), inner=60, outer=100):
    return disc(shape, centre, outer) & ~disc(shape, centre, inner)


def picture(free):
    """The image of an [x, y] mask: white road, black wall, y pointing up."""
    return np.flipud(free.T).astype(np.uint8) * 255


def save(folder, free, name="m", suffix=".png", yaml=True, **extra):
    image = folder / f"{name}{suffix}"
    Image.fromarray(picture(free)).save(image)
    if yaml:
        lines = [f"image: {image.name}", f"resolution: {extra.get('resolution', RES)}",
                 f"origin: {extra.get('origin', [0., 0., 0.])}", f"negate: {extra.get('negate', 0)}",
                 "occupied_thresh: 0.65", "free_thresh: 0.25"]
        (folder / f"{name}.yaml").write_text("\n".join(lines) + "\n")
    return image


def winds_round(route, point):
    """How many times a closed route goes round a point."""
    angle = np.unwrap(np.arctan2(*(route - point).T[::-1]))
    closing = np.angle(np.exp(1j * (angle[0] - angle[-1])))
    return abs(round((angle[-1] - angle[0] + closing) / (2 * np.pi)))


def check_drivable(track):
    track.validate_vehicle(Vehicle())
    assert track.segment_lengths.max() < .151


def test_ros_yaml_gives_the_scale_and_origin(tmp_path):
    image = save(tmp_path, ring(), origin=[-3., 2., 0.], resolution=.04)
    track = load_map(image)
    assert track.resolution == .04 and track.origin == (-3., 2.)
    assert track_state(load_map(image.with_suffix(".yaml"))) == track_state(track)


def test_a_json_sidecar_wins_over_the_yaml(tmp_path):
    image = save(tmp_path, ring(), resolution=.04)
    image.with_suffix(".json").write_text(json.dumps({"image": image.name, "resolution": .05}))
    assert load_map(image).resolution == .05


def test_an_image_without_a_scale_says_how_to_give_one(tmp_path):
    image = save(tmp_path, ring(), yaml=False)
    with pytest.raises(ValueError, match="--resolution"):
        load_map(image)


@pytest.mark.parametrize("suffix", [".pgm", ".jpg", ".bmp"])
def test_other_image_formats_import(tmp_path, suffix):
    track = load_map(save(tmp_path, ring(), suffix=suffix))
    check_drivable(track)
    assert winds_round(track.route, (6., 6.)) == 1
    assert track.free.sum() == pytest.approx(ring().sum(), rel=.02)


def test_road_touching_the_edge_gets_a_wall_border_without_moving(tmp_path):
    free = ring((200, 200), (100, 100), 60, 101)  # the road runs off all four sides
    track = load_map(save(tmp_path, free, origin=[1., 2., 0.]))
    check_drivable(track)
    assert any("edge" in note for note in track.notes)
    # World coordinates are unchanged: every road pixel is where the image put it.
    x, y = np.nonzero(free)
    centres = np.array((1., 2.)) + (np.column_stack((x, y)) + .5) * RES
    cells = np.round((centres - track.origin) / RES - .5).astype(int)
    assert track.free[cells[:, 0], cells[:, 1]].all() and track.free.sum() == free.sum()
    assert restore_track(track_state(track)).route.shape == track.route.shape


def test_a_huge_canvas_is_cropped_to_the_road(tmp_path):
    free = np.zeros((2600, 2600), bool)
    free[1000:1240, 1400:1640] = ring()
    track = load_map(save(tmp_path, free))
    check_drivable(track)
    assert track.free.size < 100_000 and track.resolution == RES
    centre = (np.array((1000, 1400)) + 120.5) * RES
    assert winds_round(track.route, centre) == 1
    np.testing.assert_allclose(np.linalg.norm(track.route - centre, axis=1), 80 * RES, atol=3 * RES)


def test_specks_and_stray_patches_are_removed_when_a_map_needs_repair(tmp_path):
    free = ring((260, 200), (100, 100), 60, 101)  # touches the edge, so it needs repair
    free[100, 20] = free[180, 100] = False          # one-pixel specks on the road
    free[230:250, 20:40] = True                     # a white patch that is not the road
    track = load_map(save(tmp_path, free))
    check_drivable(track)
    assert any("speck" in note for note in track.notes) and any("separate" in note for note in track.notes)
    assert track.free.sum() == ring((260, 200), (100, 100), 60, 101).sum()


def test_a_real_post_on_the_road_is_kept(tmp_path):
    free = ring((200, 200), (100, 100), 50, 101)  # touches the edge, so it needs repair
    free[99:103, 22:26] = False                   # 20 cm across: too big to be noise
    track = load_map(save(tmp_path, free))
    check_drivable(track)
    assert track.clearance_at(np.array((101, 24)) * RES) < 0  # the middle of the post is still wall


def test_the_lap_goes_round_the_obstacle_past_clutter_and_alcoves(tmp_path):
    free = np.zeros((300, 220), bool)
    free[20:280, 20:200] = True
    free[90:210, 70:150] = False                  # the block the lap goes round
    free[130:170, 200:215] = True                 # an alcove
    for x, y in [(60, 110), (150, 45), (240, 110), (150, 175)]:
        free[x - 3:x + 3, y - 3:y + 3] = False    # clutter in each straight
    track = load_map(save(tmp_path, free))
    check_drivable(track)
    assert winds_round(track.route, np.array((150, 110)) * RES) == 1
    # Smooth enough to follow: no kink sharper than a tight corner.
    ahead = np.roll(track.route, -1, axis=0) - track.route
    heading = np.arctan2(ahead[:, 1], ahead[:, 0])
    assert np.degrees(np.abs(np.angle(np.exp(1j * (np.roll(heading, -1) - heading))))).max() < 35


def test_a_drawing_with_outlines_on_white_uses_the_road_between_them(tmp_path):
    road = ring((300, 300), (150, 150), 70, 110)
    lines = ring((300, 300), (150, 150), 110, 114) | ring((300, 300), (150, 150), 66, 70)
    track = load_map(save(tmp_path, ~lines))  # white paper, two black circles
    check_drivable(track)
    np.testing.assert_allclose(np.linalg.norm(track.route - 150.5 * RES, axis=1), 90 * RES, atol=4 * RES)
    assert track.free.sum() == pytest.approx(road.sum(), rel=.05)


def test_two_laps_to_choose_from_asks_for_a_centerline(tmp_path):
    free = np.zeros((300, 160), bool)
    free[10:290, 10:150] = True
    free[50:120, 50:110] = free[180:250, 50:110] = False
    with pytest.raises(ValueError, match="centerline"):
        load_map(save(tmp_path, free))


def test_a_road_narrower_than_the_car_says_so(tmp_path):
    with pytest.raises(ValueError, match="wide enough|clearance"):
        load_map(save(tmp_path, ring(inner=60, outer=66)))  # 30 cm lane


def test_an_oversized_image_is_refused_before_its_pixels_are_read(tmp_path):
    image = save(tmp_path, ring())
    Image.new("1", (5001, 5000)).save(image)
    image.write_bytes(image.read_bytes()[:60])  # the header survives, the pixels do not
    with pytest.raises(ValueError, match="25 million pixels"):
        load_map(image)


# Pixels and lap line of every map that imported before this importer learned to repair:
# (name, resolution of the sidecar `warptracer map` wrote, sha of the pixels, sha of the lap line).
UNCHANGED = [
    ("berlin", .05, "6c1fccd6133b9599", "c2c3d31e71cf4960"),
    ("drawn", .05, "728b910b9bb436d8", "86278f88d345dea0"),
    ("IV_26", .05, "c23efab18d15ed7f", "92ae55bd06354aae"),
    ("Shanghai_map", None, "aff4f158eba18544", "c12f924965a1860e"),
    ("wavy_ring", None, "f8ec273d7331782a", "a3d8ef1f67249ed9"),
]


@pytest.mark.parametrize("name,resolution,pixels,lap", UNCHANGED, ids=[row[0] for row in UNCHANGED])
def test_maps_that_already_imported_keep_their_pixels_and_lap_line(tmp_path, name, resolution, pixels, lap):
    shutil.copy(MAPS / f"{name}.png", tmp_path)
    if resolution is None:
        shutil.copy(MAPS / f"{name}.json", tmp_path)
    else:
        (tmp_path / f"{name}.json").write_text(json.dumps({"image": f"{name}.png", "resolution": resolution}))
    track = load_map(tmp_path / f"{name}.json")
    assert track.notes == []
    assert hashlib.sha256(np.packbits(track.free).tobytes()).hexdigest()[:16] == pixels
    route = np.round(track.route.astype(np.float64), 3)
    assert hashlib.sha256(route.tobytes()).hexdigest()[:16] == lap


@pytest.mark.parametrize("name", sorted(p.stem for p in MAPS.glob("*.yaml")))
def test_every_map_in_the_repository_imports(name):
    track = load_map(MAPS / f"{name}.yaml")
    check_drivable(track)
    assert track.route_length > 20


def needs_repair(folder):
    return save(folder, ring((200, 200), (100, 100), 60, 101), origin=[1., 2., 0.])


def test_map_command_saves_a_repaired_copy_that_loads_the_same(tmp_path):
    from warptracer.maps import main
    image = needs_repair(tmp_path)
    main([str(image), "--output", str(tmp_path / "out/preview.png")])
    original, copy = load_map(image), load_map(tmp_path / "out/repaired/m.json")
    assert copy.notes == [] and (tmp_path / "out/preview.png").exists()
    np.testing.assert_array_equal(copy.free, original.free)
    assert copy.origin == pytest.approx(original.origin)
    assert cKDTree(original.route).query(copy.route)[0].max() < .01


def test_train_takes_the_image_and_shows_what_it_will_drive(tmp_path, capsys):
    pytest.importorskip("torch")
    from warptracer.train import main
    main(["smoke", "--updates", "1", "--map", str(needs_repair(tmp_path)), "--output", str(tmp_path / "ppo")])
    assert "wall border" in capsys.readouterr().out
    assert (tmp_path / "ppo/map.png").exists()


def test_demo_says_what_it_repaired(tmp_path, capsys):
    from warptracer.cli import main
    main(["demo", "--map", str(needs_repair(tmp_path)), "--seconds", ".2", "--output", str(tmp_path / "out")])
    assert "wall border" in capsys.readouterr().out
    assert (tmp_path / "out/m_map.png").exists()


def test_a_preview_never_overwrites_a_map_image(tmp_path):
    from warptracer.maps import main
    image = save(tmp_path, ring())
    drawn = image.read_bytes()
    main([str(image), "--output", str(image)])
    assert image.read_bytes() == drawn
    # Checking the repaired copy again, as one would after editing it, leaves it alone too.
    preview = tmp_path / "out/m.png"
    main([str(needs_repair(tmp_path)), "--output", str(preview)])
    copy = preview.parent / "repaired/m.json"
    saved = copy.with_suffix(".png").read_bytes()
    main([str(copy), "--output", str(preview)])
    assert copy.with_suffix(".png").read_bytes() == saved


def test_the_road_wins_over_a_small_loop_elsewhere_on_the_image(tmp_path):
    road = ring((240, 240), (120, 120), 85, 121)                 # runs off the image
    pocket = ring((240, 240), (120, 120), 12, 30)                # a small ring in the infield
    track = load_map(save(tmp_path, road | pocket))
    check_drivable(track)
    centre = np.array((120.5 + 10, 120.5 + 10)) * RES            # plus the added border
    np.testing.assert_allclose(np.linalg.norm(track.route - 120.5 * RES, axis=1), 103 * RES, atol=8 * RES)


def test_a_label_in_the_infield_of_an_outline_drawing_is_not_the_track(tmp_path):
    lines = ring((400, 400), (200, 200), 170, 174) | ring((400, 400), (200, 200), 146, 150)
    lines |= disc((400, 400), (200, 200), 8)                     # a mark inside the big infield
    track = load_map(save(tmp_path, ~lines))
    check_drivable(track)
    np.testing.assert_allclose(np.linalg.norm(track.route - 200.5 * RES, axis=1), 160 * RES, atol=5 * RES)


def test_two_areas_that_could_be_the_road_ask_for_a_centerline(tmp_path):
    lines = ring((300, 300), (150, 150), 110, 114) | ring((300, 300), (150, 150), 66, 70)
    drawing = ~lines
    drawing[:4] = drawing[-4:] = drawing[:, :4] = drawing[:, -4:] = False  # a frame round the paper
    drawing[0, 0] = True  # a stray pixel on the edge, so that it needs repair
    image = save(tmp_path, drawing)
    with pytest.raises(ValueError, match="centerline"):
        load_map(image)
    angle = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    lap = 150.5 * RES + 90 * RES * np.column_stack((np.cos(angle), np.sin(angle)))
    np.savetxt(tmp_path / "lap.csv", lap, delimiter=",")
    image.with_suffix(".json").write_text(json.dumps({"image": image.name, "resolution": RES,
                                                      "centerline": "lap.csv"}))
    check_drivable(load_map(image))  # the lap says which area is the road


def pit_lane(folder, **extra):
    free = np.zeros((300, 180), bool)
    free[10:290, 10:170] = True
    free[50:250, 60:120] = False   # infield
    free[80:220, 34:37] = False    # a thin wall splitting the bottom straight into two lanes
    return save(folder, free, **extra)


def test_a_split_straight_asks_for_a_centerline(tmp_path):
    image = pit_lane(tmp_path)
    with pytest.raises(ValueError, match="centerline"):
        load_map(image)
    x, y = 30 * RES, 23 * RES
    corners = [(x, y), (270 * RES, y), (270 * RES, 145 * RES), (x, 145 * RES)]
    np.savetxt(tmp_path / "lap.csv", corners, delimiter=",")
    image.with_suffix(".json").write_text(json.dumps({"image": image.name, "resolution": RES,
                                                      "centerline": "lap.csv"}))
    check_drivable(load_map(image))


def test_the_note_gives_the_whole_reason_a_map_was_repaired(tmp_path):
    free = ring((240, 240), (120, 120), 80, 94)  # a 70 cm lane
    free[206:208, 119:121] = False               # a speck in its middle leaves too little either side
    track = load_map(save(tmp_path, free))
    assert any("0.52 x 0.26 m car" in note and "needs" in note for note in track.notes), track.notes


def test_a_sixteen_bit_image_is_scaled_and_says_so(tmp_path):
    values = picture(ring()).astype(np.uint16) * 257
    values[values == 0] = 20_000  # mid grey: unknown space, not road
    Image.fromarray(values).save(tmp_path / "m.png")
    (tmp_path / "m.yaml").write_text("image: m.png\nresolution: 0.05\n")
    track = load_map(tmp_path / "m.png")
    np.testing.assert_array_equal(track.free, ring())
    assert any("16-bit" in note for note in track.notes)


def test_resolution_does_not_override_a_yaml(tmp_path, capsys):
    from warptracer.maps import main
    image = save(tmp_path, ring(), origin=[3., 4., 0.])
    with pytest.raises(SystemExit):
        main([str(image), "--resolution", ".1"])
    assert "m.yaml" in capsys.readouterr().err and not image.with_suffix(".json").exists()
