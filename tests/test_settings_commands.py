"""Each command reads its own table of the settings file; typed flags still win."""
import json
import re

import pytest

from warptracer.cli import main


def settings_file(tmp_path, text):
    path = tmp_path / "settings.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_demo_reads_its_section(tmp_path, capsys):
    config = settings_file(tmp_path, "[demo]\nseconds = 0.1\n[demo.disparity]\nrange_cap = 4\n")
    main(["demo", "--config", str(config), "--output", str(tmp_path)])
    metadata = json.loads((tmp_path / "bridge.json").read_text())
    assert metadata["simulated_seconds"] == pytest.approx(.1, abs=.05)
    assert metadata["disparity"]["range_cap"] == 4
    assert metadata["settings"]["file"] == str(config)
    assert metadata["settings"]["from_file"] == {"seconds": .1, "disparity.range_cap": 4.0}
    assert "seconds=0.1, disparity.range_cap=4.0" in capsys.readouterr().out


def test_demo_typed_seconds_beat_file(tmp_path):
    config = settings_file(tmp_path, "[demo]\nseconds = 5\nmax_speed = 1.2\n")
    main(["demo", "--config", str(config), "--seconds", ".1", "--output", str(tmp_path)])
    metadata = json.loads((tmp_path / "bridge.json").read_text())
    assert metadata["simulated_seconds"] < 1
    assert metadata["disparity"]["max_speed"] == 1.2
    assert metadata["settings"]["from_file"] == {"max_speed": 1.2}


def test_demo_rejects_bad_disparity_value(tmp_path, capsys):
    config = settings_file(tmp_path, "[demo.disparity]\nsearch_degrees = 120\n")
    with pytest.raises(SystemExit) as error:
        main(["demo", "--config", str(config), "--seconds", ".1", "--output", str(tmp_path)])
    assert error.value.code == 2 and "search angle" in capsys.readouterr().err


def test_train_reads_episode_and_ppo(tmp_path):
    config = settings_file(tmp_path, '[train]\npreset = "smoke"\nupdates = 1\n'
                                     '[train.episode]\ncollision_penalty = 30\n[train.ppo]\nlearning_rate = 1e-4\n')
    main(["train", "--config", str(config), "--output", str(tmp_path / "ppo")])
    saved = json.loads((tmp_path / "ppo" / "config.json").read_text())
    assert saved["preset"] == "smoke" and saved["additional_updates"] == 1 and saved["device"] == "cpu"
    assert saved["episode"]["collision_penalty"] == 30 and saved["episode"]["num_envs"] == 8
    assert saved["ppo"]["learning_rate"] == 1e-4 and saved["ppo"]["hidden"] == 64
    assert saved["settings"]["from_file"] == {"preset": "smoke", "updates": 1, "episode.collision_penalty": 30.0,
                                              "ppo.learning_rate": 1e-4}


def test_typed_smoke_beats_file_updates(tmp_path):
    from warptracer import settings, train
    config = settings_file(tmp_path, "[train]\nupdates = 300\nenvs = 4\n[train.ppo]\nhidden = 32\n")
    smoke = settings.parse(train.COMMAND, ["smoke", "--config", str(config)]).args
    assert (smoke.updates, smoke.envs, smoke.device) == (3, 8, "cpu")
    resolved = settings.parse(train.COMMAND, ["--config", str(config)])  # the default gpu preset, then the file
    assert (resolved.args.preset, resolved.args.updates, resolved.args.envs) == ("gpu", 300, 4)
    assert resolved.sections["ppo"] == {"rollout_steps": 64, "hidden": 32}


def test_resume_ignores_file_episode_settings(tmp_path, capsys):
    output = tmp_path / "ppo"
    main(["train", "smoke", "--updates", "1", "--output", str(output)])
    config = settings_file(tmp_path, "[train.episode]\ncollision_penalty = 30\n[train.ppo]\nlearning_rate = 3e-4\n")
    capsys.readouterr()
    main(["train", "smoke", "--updates", "1", "--config", str(config), "--resume", str(output / "checkpoint.pt"),
          "--output", str(output)])
    saved = json.loads((output / "config.json").read_text())
    assert saved["episode"]["collision_penalty"] == 50
    assert saved["settings"]["values"]["episode"]["collision_penalty"] == 50  # what the run used
    assert saved["settings"]["ignored_on_resume"] == ["episode.collision_penalty=30.0 (checkpoint 50.0)"]
    line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("Resuming"))
    assert line == (f"Resuming with the checkpoint's settings; ignoring {config}'s "
                    "episode.collision_penalty=30.0 (checkpoint 50.0)")  # learning_rate matches, so unlisted


def test_evaluate_reads_its_section(tmp_path):
    torch = pytest.importorskip("torch")
    from warptracer.ppo import PPO, PPOConfig
    from warptracer.rl_env import RacingEnv, EpisodeConfig
    from warptracer.train import save_checkpoint
    torch.set_num_threads(2)
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(PPO(RacingEnv(EpisodeConfig(num_envs=1, max_steps=1), device="cpu"),
                        PPOConfig(rollout_steps=8, hidden=16)), checkpoint)
    output = (tmp_path / "eval").as_posix()
    config = settings_file(tmp_path, f'[evaluate]\ncheckpoint = "{checkpoint.as_posix()}"\noutput = "{output}"\n'
                                     'device = "cpu"\n')
    main(["evaluate", "--config", str(config)])
    summary = json.loads((tmp_path / "eval.json").read_text())
    assert summary["transitions"] == 1
    assert summary["settings"]["from_file"] == {"checkpoint": checkpoint.as_posix(), "output": output,
                                                "device": "cpu"}


def test_final_evaluation_uses_the_training_settings_file(tmp_path, monkeypatch):
    from warptracer import train

    class Run:
        log = finish = lambda *a, **k: None

    class FakeWandb:
        init = staticmethod(lambda **k: Run())

    calls = []
    monkeypatch.setattr(train, "_wandb_login", lambda: FakeWandb)
    monkeypatch.setattr(train, "evaluate", calls.append)
    config = settings_file(tmp_path, "[train]\nupdates = 1\n")
    main(["train", "smoke", "--wandb", "--config", str(config), "--output", str(tmp_path)])
    argv, = calls
    assert argv[argv.index("--config") + 1] == str(config)


def test_benchmark_reads_its_section(tmp_path):
    output = tmp_path / "quick.json"
    config = settings_file(tmp_path, '[benchmark]\ncases = ["physics"]\ntrials = 1\ndevice = "cpu"\nseconds = 0.1\n'
                                     'warmup_seconds = 0.1\nwarmup_wall_seconds = 0\n'
                                     f'output = "{output.as_posix()}"\n')
    main(["benchmark", "--config", str(config)])
    report = json.loads(output.read_text())
    assert report["preset"] == "quick" and {r["case"] for r in report["results"]} == {"physics"}
    assert report["settings"]["from_file"]["cases"] == ["physics"]
    assert report["settings"]["values"]["backend"] == "both"  # still the quick preset's


def test_config_writes_template_once(tmp_path, capsys):
    path = tmp_path / "warptracer.toml"
    main(["config", str(path)])
    text = path.read_text()
    assert "[demo]\n" in text and "[train.episode]\n" in text and "\n# collision_penalty = 50.0\n" in text
    assert "\n## Disparity target speed limit in m/s.\n# max_speed = 1.5\n" in text
    assert "\n# updates = 300\n" in text  # the default gpu preset's
    assert capsys.readouterr().out.startswith(f"Wrote {path}")
    main(["config", str(path)])
    assert path.read_text() == text
    assert f"{path} sets nothing" in capsys.readouterr().out


def test_template_matches_code_defaults(tmp_path):
    from warptracer import settings
    uncommented = re.sub(r"^# (\w+ = )", r"\1", settings.template(), flags=re.M)
    path = settings_file(tmp_path, uncommented)
    for name in settings.COMMANDS:
        command = settings.command(name)
        argv = ["outputs/run.npz"] if name == "view" else []
        plain = settings.parse(command, argv)
        filled = settings.parse(command, [*argv, "--config", str(path)])
        flags = settings.schema(command)[""]
        assert {key for key, setting in flags.items() if not setting.optional} <= set(filled.from_file)
        assert {**vars(filled.args), "config": None} == vars(plain.args)
        for section in command.sections:
            assert section.config(**filled.sections[section.name]) == section.config(**plain.sections[section.name])
            assert set(filled.sections[section.name]) == set(settings.schema(command)[section.name])


def test_config_summarizes_and_checks_file(tmp_path, capsys):
    path = settings_file(tmp_path, "[demo]\nseconds = 60\n[train.episode]\ncollision_penalty = 30\n")
    main(["config", str(path)])
    assert capsys.readouterr().out == (f"{path} sets:\n  demo: seconds=60.0\n"
                                       "  train: episode.collision_penalty=30.0\n")
    path.write_text("[demo]\nsecond = 60\n")
    with pytest.raises(SystemExit):
        main(["config", str(path)])
    assert "did you mean 'seconds'" in capsys.readouterr().err


def test_resume_ignores_file_map_and_envs(tmp_path, capsys):
    output = tmp_path / "ppo"
    main(["train", "smoke", "--updates", "1", "--output", str(output)])
    track = json.loads((output / "config.json").read_text())["map"]
    config = settings_file(tmp_path, '[train]\npreset = "smoke"\nupdates = 1\nenvs = 4\nmap = "maps/wavy_ring.png"\n')
    capsys.readouterr()
    main(["train", "--config", str(config), "--resume", str(output / "checkpoint.pt"), "--output", str(output)])
    saved = json.loads((output / "config.json").read_text())
    assert saved["map"] == track and saved["episode"]["num_envs"] == 8
    line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("Resuming"))
    assert "envs=4 (checkpoint 8)" in line and f"map=maps/wavy_ring.png (checkpoint {track})" in line


def test_typed_map_still_must_match_on_resume(tmp_path, capsys):
    output = tmp_path / "ppo"
    main(["train", "smoke", "--updates", "1", "--output", str(output)])
    with pytest.raises(SystemExit):
        main(["train", "smoke", "--updates", "1", "--map", "maps/wavy_ring.png", "--resume",
              str(output / "checkpoint.pt"), "--output", str(output)])
    assert "--map must match" in capsys.readouterr().err


def test_wandb_training_checks_the_evaluate_table_first(tmp_path, monkeypatch, capsys):
    from warptracer import train
    monkeypatch.setattr(train, "_wandb_login", lambda: pytest.fail("checked too late"))
    config = settings_file(tmp_path, "[evaluate]\nfolow = 3\n")
    with pytest.raises(SystemExit) as error:
        main(["train", "smoke", "--wandb", "--config", str(config), "--output", str(tmp_path)])
    assert error.value.code == 2 and "did you mean 'follow'" in capsys.readouterr().err


def test_template_separates_descriptions_from_settings():
    from warptracer import settings
    text = settings.template()
    for line in text.splitlines():
        if line and not line.startswith(("##", "[")):
            assert re.fullmatch(r"# \w+ = [^#]+", line), line  # a single # only ever switches a setting off
    assert "\n## Simulated seconds to drive.\n# seconds = 120.0\n" in text


def test_template_groups_settings_under_headings():
    from warptracer import settings
    text = settings.template()
    demo = text[text.index("[demo]\n"):text.index("[demo.disparity]")]
    assert re.findall(r"^## --- (.+?) -+$", demo, re.M) == ["Track and driving", "Simulation and LiDAR",
                                                             "Recording and viewing"]
    assert demo.index("# seconds = ") < demo.index("## --- Simulation and LiDAR") < demo.index("# physics_hz = ")
    episode = text[text.index("[train.episode]\n"):text.index("[train.ppo]")]
    assert "## --- Reward " in episode and episode.index("## --- Reward ") < episode.index("# collision_penalty")
    assert "## --- More settings" not in text  # every setting has a group
