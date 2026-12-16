"""The settings file: loading, checking and layering it under typed flags."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import pytest

from warptracer import settings
from warptracer.settings import Command, Section, parse


@dataclass(frozen=True)
class Tune:
    gain: float = 1.0  # how hard to push
    count: int = 2


PRESETS = {"small": {"steps": 3, "tune": {"count": 1}}, "big": {"steps": 300, "tune": {"count": 9}}}


def _parser():
    parser = argparse.ArgumentParser(prog="toy")
    parser.add_argument("preset", nargs="?", choices=PRESETS, default="small")
    parser.add_argument("--steps", type=int, help="How many steps")
    parser.add_argument("--rate", type=float, default=.5)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--map", type=Path, default=None)
    parser.add_argument("--envs", nargs="+", type=int, default=[1])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--view", action="store_true")
    group.add_argument("--video", action="store_true")
    return parser


TOY = Command("toy", _parser, sections=(Section("tune", Tune),), presets=PRESETS, exclusive=(("view", "video"),))


def run(tmp_path, text, *argv):
    path = tmp_path / "x.toml"
    path.write_text(text)
    return path, parse(TOY, ["--config", str(path), *argv])


def rejected(tmp_path, capsys, text, *argv):
    with pytest.raises(SystemExit) as error:
        run(tmp_path, text, *argv)
    assert error.value.code == 2
    return capsys.readouterr().err


def test_no_file_gives_code_defaults():
    resolved = parse(TOY, [])
    assert resolved.source is None and resolved.describe() is None and resolved.from_file == {}
    assert resolved.args.preset == "small" and resolved.args.steps == 3
    assert resolved.args.rate == .5 and resolved.args.out == Path("outputs") and resolved.args.map is None
    assert resolved.sections == {"tune": {"count": 1}}


def test_file_values_apply_and_are_described(tmp_path, capsys):
    path, resolved = run(tmp_path, "[toy]\nsteps = 60\n[toy.tune]\ngain = 2\n")
    assert resolved.args.steps == 60
    assert resolved.sections == {"tune": {"count": 1, "gain": 2.0}}
    assert resolved.from_file == {"steps": 60, "tune.gain": 2.0}
    assert resolved.describe() == f"Settings from {path}: steps=60, tune.gain=2.0"
    assert resolved.describe() in capsys.readouterr().out


def test_typed_flags_beat_file(tmp_path):
    _, resolved = run(tmp_path, "[toy]\nsteps = 60\n", "--steps", "5")
    assert resolved.args.steps == 5
    assert resolved.from_file == {} and resolved.describe() is None


def test_file_preset_below_file_values(tmp_path):
    _, resolved = run(tmp_path, '[toy]\npreset = "big"\nsteps = 7\n')
    assert resolved.args.preset == "big" and resolved.args.steps == 7
    assert resolved.sections["tune"] == {"count": 9}


def test_typed_preset_beats_file_values(tmp_path):
    _, resolved = run(tmp_path, '[toy]\npreset = "big"\nsteps = 7\n[toy.tune]\ngain = 3\n', "small")
    assert resolved.args.preset == "small" and resolved.args.steps == 3
    assert resolved.sections["tune"] == {"count": 1, "gain": 3.0}  # the preset doesn't set gain


def test_empty_string_unsets_none_default(tmp_path, capsys):
    _, resolved = run(tmp_path, '[toy]\nmap = ""\nsteps = ""\n')
    assert resolved.args.map is None and resolved.args.steps == 3 and resolved.from_file == {}
    assert "out" in rejected(tmp_path, capsys, '[toy]\nout = ""\n')


@pytest.mark.parametrize("text,suggestion", [
    ("[toy]\nstepz = 1\n", "steps"),
    ("[toy.tuen]\ngain = 1\n", "tune"),
    ("[toyy]\nsteps = 1\n", "[toy]"),
    ("[toy.tune]\ngian = 1\n", "gain"),
])
def test_unknown_keys_suggest_names(tmp_path, capsys, text, suggestion):
    assert suggestion in rejected(tmp_path, capsys, text)


def test_key_in_wrong_table_points_to_its_table(tmp_path, capsys):
    assert "[toy.tune]" in rejected(tmp_path, capsys, "[toy]\ngain = 2\n")


@pytest.mark.parametrize("line,key", [
    ("steps = 1.5", "steps"), ("steps = true", "steps"), ('rate = "fast"', "rate"), ("envs = []", "envs"),
    ("envs = [1.5]", "envs"), ('preset = "huge"', "preset"), ("view = 1", "view"), ("out = 3", "out"),
])
def test_wrong_types_are_rejected(tmp_path, capsys, line, key):
    assert key in rejected(tmp_path, capsys, f"[toy]\n{line}\n")


def test_section_types_are_checked(tmp_path, capsys):
    assert "count" in rejected(tmp_path, capsys, "[toy.tune]\ncount = 1.5\n")
    _, resolved = run(tmp_path, "[toy]\nrate = 2\n[toy.tune]\ngain = 4\n")
    assert resolved.args.rate == 2.0 and type(resolved.args.rate) is float
    assert type(resolved.sections["tune"]["gain"]) is float


def test_typed_member_replaces_exclusive_file_choice(tmp_path, capsys):
    _, resolved = run(tmp_path, "[toy]\nview = true\n", "--video")
    assert resolved.args.video and not resolved.args.view
    assert "view" in rejected(tmp_path, capsys, "[toy]\nview = true\nvideo = true\n")


def test_bad_toml_and_missing_config_are_clean_errors(tmp_path, capsys):
    assert "x.toml" in rejected(tmp_path, capsys, "[toy]\nsteps = = 1\n")
    with pytest.raises(SystemExit) as error:
        parse(TOY, ["--config", str(tmp_path / "missing.toml")])
    assert error.value.code == 2 and "missing.toml" in capsys.readouterr().err


def test_default_file_is_read_from_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("warptracer.toml").write_text("[toy]\nsteps = 60\n")
    monkeypatch.setattr(settings, "DEFAULT_FILE", Path("warptracer.toml"))
    resolved = parse(TOY, [])
    assert resolved.args.steps == 60 and resolved.source == Path("warptracer.toml")
    assert resolved.describe() == "Settings from warptracer.toml: steps=60"


def test_record_is_json_safe(tmp_path):
    path, resolved = run(tmp_path, '[toy]\nout = "elsewhere"\nmap = "maps/a.png"\n')
    record = json.loads(json.dumps(resolved.record()))
    assert record["file"] == str(path)
    assert record["from_file"] == {"out": "elsewhere", "map": "maps/a.png"}
    assert record["values"]["out"] == "elsewhere" and record["values"]["envs"] == [1]
    assert record["values"]["tune"] == {"count": 1}
    assert "config" not in record["values"]


def test_misspelled_key_in_wrong_table_gets_both_hints(tmp_path, capsys):
    assert "did you mean 'gain' in [toy.tune]?" in rejected(tmp_path, capsys, "[toy]\ngian = 2\n")


def test_utf8_bom_is_accepted(tmp_path):
    path = tmp_path / "x.toml"
    path.write_bytes("﻿[toy]\nsteps = 60\n".encode("utf-8"))
    assert parse(TOY, ["--config", str(path)]).args.steps == 60


def test_backslash_paths_get_a_hint(tmp_path, capsys):
    assert "single quotes" in rejected(tmp_path, capsys, '[toy]\nmap = "maps\\berlin.png"\n')  # \b: a backspace
    assert "single quotes" in rejected(tmp_path, capsys, '[toy]\nmap = "maps\\my_map.png"\n')  # not an escape
    _, resolved = run(tmp_path, "[toy]\nmap = 'maps\\berlin.png'\n")
    assert resolved.args.map == Path("maps\\berlin.png")
