# Settings file

`warptracer.toml`, in the folder you run from (the repository root), holds the
settings of every command, so a run needs no flags. Without the file, every
command uses its defaults.

```bash
uv run warptracer config   # writes warptracer.toml: every setting commented out at its default
```

Lines starting with `##` explain; a line starting with a single `#` is a setting,
switched off at its current default. Delete that `#` and change the value to set
it. Run `uv run warptracer config` again to list what the file sets and to catch
unknown keys and wrong types; a value out of range shows up when the command runs.
Git ignores the file. For a fresh copy with current defaults, delete it and run
`config` again.

```toml
[demo]
seconds = 60
map = "maps/berlin.png"
view = true

[train]
map = "maps/berlin.png"
seed = 3

[train.episode]
collision_penalty = 30

[train.ppo]
learning_rate = 1e-4
```

With this file, `uv run warptracer demo` drives Berlin for 60 s and opens the
viewer, and `uv run warptracer train` trains there with seed 3, a crash penalty of
30 and a learning rate of 1e-4. Each command reads only its own table.

## Tables

| Table | Holds |
| --- | --- |
| `[demo]` | the `demo` flags |
| `[demo.disparity]` | the disparity controller ([navigation](navigation.md)); its speed limit is `[demo] max_speed` |
| `[train]` | the `train` flags, including `preset` |
| `[train.episode]` | episode and reward ([PPO](ppo.md)); car count and seed are `[train] envs` and `seed` |
| `[train.ppo]` | the PPO learner ([PPO](ppo.md)) |
| `[evaluate]` | the `evaluate` flags; `checkpoint` is the checkpoint to evaluate |
| `[benchmark]` | the `benchmark` flags, including `preset` |
| `[view]` | `device` and `follow`; the recording and `--video` stay on the command line |

Keys are flag names with underscores: `--max-speed` is `max_speed`.
`[demo.disparity]`, `[train.episode]` and `[train.ppo]` have no flags at all.
`warptracer map` doesn't read the file. Neither the real car's measured vehicle
and drive parameters nor the LiDAR mount are in the file.

## Which value wins

Later wins:

1. the code's defaults
2. the preset the file names (`[train] preset`, `[benchmark] preset`)
3. the file's values
4. a preset typed on the command line, such as `train smoke`
5. typed flags

So `uv run warptracer train smoke` is still a 3-update CPU check even if the
file sets `updates = 300`, while the file's `[train.episode]` values still apply
(smoke sets only the device, updates, car count, `rollout_steps` and `hidden`). A
typed `--view` or `--video` replaces the file's choice of either.

Any command takes `--config other.toml` to read another file instead, for
example to keep a few named setups.

## Values

- `""` leaves a setting whose default is "not set" at that default: `map = ""` is
  the bridge, `wandb = ""` asks, and `device = ""` keeps the preset's device (for
  `train` and `benchmark`) or picks CUDA when there is one. Commenting the line out
  does the same.
- `follow` is the tracking camera's altitude in meters; leave it out for the
  fixed wide shot.
- Paths are relative to the folder you run from, as on the command line. Write
  them with `/` (`"maps/berlin.png"`) or in single quotes (`'maps\berlin.png'`): in
  double quotes a backslash starts an escape, and `"maps\berlin.png"` is refused.
- A whole-number setting needs a whole number; a whole number is fine for a
  decimal one. `[benchmark] cases` and `envs` are lists: `envs = [1, 64]`.
- An unknown key or a wrong type stops the command with the file, the table and,
  for a typo, the closest valid name:
  `unknown setting 'colision_penalty' in [train]; did you mean 'collision_penalty' in [train.episode]?`
  A value out of range stops it too, with the same message as the flag or setting
  gets in code (`Require nonnegative safety margin and search angle in (0, 90)`).

## What a run shows and saves

Before running, a command prints what it took from the file (values a typed flag
replaced are left out):

```text
Settings from warptracer.toml: seconds=60.0, map=maps/berlin.png, view=true
```

The JSON each command already writes gains `settings`: the file used, what it
set (`from_file`) and every resolved value (for a resumed training run, the
checkpoint's). That's the demo's `.json` sidecar,
training's `config.json`, the evaluation summary and the benchmark report.

## Resuming training

`--resume` keeps the checkpoint's track and its episode, PPO and car-count
settings. File values that differ are named, ignored and listed under
`ignored_on_resume` in `config.json`:

```text
Resuming with the checkpoint's settings; ignoring warptracer.toml's episode.collision_penalty=30.0 (checkpoint 50.0)
```

A typed `--envs` or `--map` that differs from the checkpoint is still an error.
When training logs to Weights & Biases, its final evaluation reads the same
file's `[evaluate]` table (its `follow`, for example); training checks that table
before it starts.
