"""warptracer.toml: one table of settings per command, below anything typed (docs/config.md).

Precedence, later wins: code defaults < the file's preset < the file's values <
a preset typed on the command line < typed flags.
"""
import argparse
from dataclasses import dataclass, fields
import difflib
import importlib
import inspect
from pathlib import Path
import re
import sys
import textwrap
from typing import Callable

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    import tomli as tomllib

DEFAULT_FILE = Path("warptracer.toml")
# Each command's declaration, imported only when needed (train pulls in torch).
COMMANDS = {"demo": "warptracer.demo:COMMAND", "train": "warptracer.train:COMMAND",
            "evaluate": "warptracer.train:EVALUATE", "benchmark": "warptracer.benchmark:COMMAND",
            "view": "warptracer.playback:COMMAND"}
_UNSET = object()


@dataclass(frozen=True)
class Section:
    """A dataclass the file reaches as [command.name]; its fields have no flags."""
    name: str
    config: type
    exclude: tuple = ()
    help: str = ""
    groups: tuple = ()  # (heading, field names) pairs that order the template's table


@dataclass(frozen=True)
class Command:
    """What the file may set for one command.

    presets maps a preset name to values: flag destinations at the top, section
    fields under their section's name. exclusive lists flags that can't both be on.
    groups lists (heading, flag destinations) pairs that order the template's table.
    """
    name: str
    parser: Callable[[], argparse.ArgumentParser]
    sections: tuple = ()
    presets: dict | None = None
    exclude: tuple = ()
    exclusive: tuple = ()
    groups: tuple = ()


@dataclass(frozen=True)
class Setting:
    key: str
    kind: type  # bool, int, float, str or a converter such as Path
    default: object
    help: str = ""
    many: bool = False  # a non-empty list of kind
    choices: tuple | None = None

    @property
    def optional(self):
        """A None default: "" in the file leaves the setting to the defaults."""
        return self.default is None


@dataclass
class Resolved:
    args: argparse.Namespace  # flags with the file's values merged in
    sections: dict  # file and preset values per section; dataclass defaults fill the rest
    source: Path | None
    from_file: dict  # dotted keys whose final value came from the file
    typed: set
    parser: argparse.ArgumentParser

    def describe(self):
        if not self.from_file:
            return None
        return f"Settings from {self.source}: " + ", ".join(f"{k}={show(v)}" for k, v in self.from_file.items())

    def record(self):
        """JSON-safe: the file used, what it set and every resolved value."""
        values = {k: v for k, v in vars(self.args).items() if k != "config"}
        return _plain({"file": str(self.source) if self.source else None, "from_file": self.from_file,
                       "values": {**values, **self.sections}})


def command(name):
    """A command's declaration, by its name in COMMANDS."""
    module, attribute = COMMANDS[name].split(":")
    return getattr(importlib.import_module(module), attribute)


def schema(command, parser=None):
    """Every key the file may set for a command: {"": flags, section name: fields}."""
    parser = parser or command.parser()
    tables = {"": _flag_settings(command, parser)}
    for section in command.sections:
        tables[section.name] = _section_settings(section)
    return tables


def parse(command, argv=None):
    """Parse argv like parser.parse_args, with the settings file under anything typed."""
    parser = command.parser()
    parser.add_argument("--config", type=Path, metavar="FILE",
                        help=f"Settings file (default: {DEFAULT_FILE} in this folder, if it exists)")
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    typed = _typed(parser, argv, vars(args))
    source = args.config if args.config is not None else (DEFAULT_FILE if DEFAULT_FILE.is_file() else None)
    try:
        file_flags, file_sections = check(command, source, parser) if source else ({}, {s.name: {} for s in command.sections})
    except ValueError as error:
        parser.error(str(error))
    for group in command.exclusive:
        if typed & set(group):  # a typed choice replaces the file's
            for key in group:
                file_flags.pop(key, None)
    preset_typed = "preset" in typed
    preset = args.preset if preset_typed else file_flags.get("preset", getattr(args, "preset", None))
    bundle = (command.presets or {}).get(preset, {})
    bundle_flags = {k: v for k, v in bundle.items() if not isinstance(v, dict)}
    bundle_sections = {k: v for k, v in bundle.items() if isinstance(v, dict)}
    values = dict(vars(args))
    for layer in ([file_flags, bundle_flags] if preset_typed else [bundle_flags, file_flags]):
        values.update(layer)
    values.update({key: getattr(args, key) for key in typed})
    sections = {section.name: {} for section in command.sections}
    for layer in ([file_sections, bundle_sections] if preset_typed else [bundle_sections, file_sections]):
        for name, part in layer.items():
            sections[name].update(part)
    overridden = typed | (set(bundle_flags) if preset_typed else set())
    from_file = {k: v for k, v in file_flags.items() if k not in overridden}
    for name, part in file_sections.items():
        later = set(bundle_sections.get(name, {})) if preset_typed else set()
        from_file.update({f"{name}.{k}": v for k, v in part.items() if k not in later})
    resolved = Resolved(argparse.Namespace(**values), sections, source, from_file, typed, parser)
    if resolved.describe():
        print(resolved.describe(), flush=True)
    return resolved


def check(command, path, parser=None):
    """The file's values for one command, checked: (flags, {section: values}); raises ValueError."""
    try:
        return _check(command, schema(command, parser), _table(read(path), command, path), path)
    except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ValueError(_message(error, path)) from error


def read(path):
    # utf-8-sig: some Windows editors start a UTF-8 file with a byte-order mark.
    return tomllib.loads(Path(path).read_bytes().decode("utf-8-sig"))


_HEADER = """\
## WarpTracer settings: each command reads its own [table] below.
##
## Lines starting with ## explain. A line starting with a single # is a setting,
## switched off and showing its current default: delete that # and edit the value
## to change it.
##
## Anything typed on the command line wins over this file, including a preset
## (`train smoke` beats `updates` here). "" leaves a setting at its default. Paths
## are relative to where you run from; write them with / or in 'single quotes'.
## `uv run warptracer config` lists what this file sets. See docs/config.md.
"""


def template():
    """A settings file with every setting switched off at its current default."""
    blocks = [_HEADER]
    for name in COMMANDS:
        declared = command(name)
        parser = declared.parser()
        tables = schema(declared, parser)
        presets = declared.presets or {}
        bundle = presets.get(parser.get_default("preset"), {})
        blocks.append(_block(f"[{name}]", parser.description, tables[""], bundle, presets, None, declared.groups))
        for section in declared.sections:
            blocks.append(_block(f"[{name}.{section.name}]", section.help, tables[section.name],
                                 bundle.get(section.name, {}), presets, section.name, section.groups))
    return "\n".join(blocks)


def _block(title, about, settings, bundle, presets, section, groups=()):
    """A table: its description, then its settings, under group headings when it has groups."""
    named = [key for _, keys in groups for key in keys]
    if set(named) - set(settings) or len(named) != len(set(named)):
        raise ValueError(f"{title}: groups name unknown or repeated settings {sorted(set(named) - set(settings))}")
    rest = [key for key in settings if key not in named]  # a new flag lands here until it is grouped
    parts = [*groups, *([("More settings", rest)] if rest else [])] if groups else [(None, rest)]
    lines = _paragraph(about) + [title]
    for heading, keys in parts:
        if heading:
            lines += ["", f"## --- {heading} " + "-" * max(3, 80 - len(heading)), ""]
        for key in keys:
            line, note = _entry(key, settings[key], bundle, presets, section)
            if note:  # a documented setting stands apart; undocumented ones sit together
                lines += ["", *_paragraph(note), line, ""]
            else:
                lines.append(line)
    lines = [line for i, line in enumerate(lines) if line or (i and lines[i - 1])]  # no double blank lines
    while lines[-1] == "":
        lines.pop()
    below = len(_paragraph(about)) + 1
    if lines[below] == "":
        del lines[below]  # nothing blank straight under the [table] header
    return "\n".join(lines) + "\n"


def _entry(key, setting, bundle, presets, section):
    """A setting's line, switched off at its effective default, and its description."""
    note = setting.help.strip().rstrip(".") + "." if setting.help else ""
    if setting.choices is not None:
        note += f" One of: {', '.join(map(str, setting.choices))}."
    listed = []
    for name, values in presets.items():
        value = (values.get(section, {}) if section else values).get(key)
        if value is not None:
            listed.append(f"{name} {show(value)}")
    if listed:
        note += " Preset: " + ", ".join(listed) + "."
    default = bundle.get(key, setting.default)
    return f"# {key} = {_toml('' if default is None else default)}", note.strip()


def _paragraph(text):
    """Prose for the file: ## lines, so a single # always means a setting."""
    return [f"## {line}" for line in textwrap.wrap(text.strip().rstrip(".") + ".", 85)] if text else []


def main(argv=None):
    """warptracer config: write a settings file, or list what an existing one sets."""
    parser = argparse.ArgumentParser(prog="warptracer config",
                                     description="Write a settings file with every setting commented out at its "
                                                 "default, or list what an existing one sets")
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_FILE, help=f"default: {DEFAULT_FILE}")
    path = parser.parse_args(argv).path
    if not path.exists():
        path.write_text(template(), encoding="utf-8")
        print(f"Wrote {path}: every setting is switched off (#) at its default; delete a setting's # to change it.")
        return
    lines = []
    try:
        for name in COMMANDS:
            flags, sections = check(command(name), path)
            values = {**flags, **{f"{section}.{k}": v for section, part in sections.items() for k, v in part.items()}}
            if values:
                lines.append(f"  {name}: " + ", ".join(f"{k}={show(v)}" for k, v in values.items()))
    except ValueError as error:
        parser.error(str(error))
    print(f"{path} sets:\n" + "\n".join(lines) if lines else f"{path} sets nothing; every command uses its defaults.")


# --- Checking -------------------------------------------------------------

def _table(data, command, source):
    """The command's own table, after checking the file's top level."""
    for name, value in data.items():
        if not isinstance(value, dict):
            raise ValueError(f"{source}: {name} = {_toml(value)} must sit inside a command's table, such as "
                             f"[{command.name}]")
        if name not in COMMANDS and name != command.name:
            raise ValueError(f"{source}: unknown section [{name}]" + _guess(name, [*COMMANDS, command.name], "[{}]"))
    return data.get(command.name, {})


def _check(command, tables, table, source):
    """Convert the command's table to flag values and per-section values."""
    flags, sections = {}, {section.name: {} for section in command.sections}
    where = f"[{command.name}]"
    for key, value in table.items():
        if key in sections:
            if not isinstance(value, dict):
                raise ValueError(f"{source}: {key} in {where} must be the table [{command.name}.{key}]")
            for field, item in value.items():
                setting = tables[key].get(field)
                if setting is None:
                    raise ValueError(f"{source}: unknown setting {field!r} in [{command.name}.{key}]"
                                     + _owner(command, tables, field, key) )
                sections[key][field] = _convert(setting, item, f"{source}: [{command.name}.{key}] {field}")
        elif key in tables[""] and not isinstance(value, dict):
            setting = tables[""][key]
            if not (setting.optional and value == ""):
                flags[key] = _convert(setting, value, f"{source}: {where} {key}")
        elif isinstance(value, dict):
            raise ValueError(f"{source}: unknown table [{command.name}.{key}]"
                             + _guess(key, list(sections), f"[{command.name}.{{}}]"))
        else:
            raise ValueError(f"{source}: unknown setting {key!r} in {where}" + _owner(command, tables, key, ""))
    for group in command.exclusive:
        on = [key for key in group if flags.get(key)]
        if len(on) > 1:
            raise ValueError(f"{source}: {where} {' and '.join(on)} can't both be on")
    return flags, sections


def _owner(command, tables, key, table):
    """Point a key at the table that owns it, or guess the name meant, here or in another table."""
    others = {f"[{command.name}{'.' + name if name else ''}]": settings
              for name, settings in tables.items() if name != table}
    for title, settings in others.items():
        if key in settings:
            return f"; it belongs in {title}"
    guess = _guess(key, list(tables[table]), "{!r}")
    for title, settings in others.items():
        match = difflib.get_close_matches(key, list(settings), n=1, cutoff=.6)
        if match and not guess:
            return f"; did you mean {match[0]!r} in {title}?"
    return guess


def _guess(name, options, form):
    match = difflib.get_close_matches(name, options, n=1, cutoff=.6)
    return f"; did you mean {form.format(match[0])}?" if match else ""


_BACKSLASH = "; write paths with / or in single quotes, such as 'maps\\berlin.png'"
_KINDS = {bool: "true or false", int: "a whole number", float: "a number", str: "a string"}


def _convert(setting, value, where):
    if setting.many:
        if not isinstance(value, list) or not value:
            raise ValueError(f"{where} must be a non-empty list, not {_toml(value)}")
        return [_one(setting, item, where) for item in value]
    return _one(setting, value, where)


def _one(setting, value, where):
    kind = setting.kind
    if kind is bool:
        ok = isinstance(value, bool)
    elif kind is int:
        ok = type(value) is int
    elif kind is float:
        ok = type(value) in (int, float)
    else:
        ok = isinstance(value, str)
    if not ok:
        raise ValueError(f"{where} must be {_KINDS.get(kind, 'a string')}, not {_toml(value)}")
    if kind is float:
        value = float(value)
    elif kind not in (bool, int, str):
        if value == "":  # Path("") would quietly mean this folder
            raise ValueError(f"{where} must not be empty")
        if any(ord(character) < 32 for character in value):  # "maps\berlin.png": \b is a backspace
            raise ValueError(f"{where} holds a control character from a backslash{_BACKSLASH}")
        value = kind(value)
    if setting.choices is not None and value not in setting.choices:
        raise ValueError(f"{where} must be one of {', '.join(map(str, setting.choices))}, not {_toml(value)}")
    return value


def _message(error, source):
    if isinstance(error, OSError):
        return f"Settings file {source}: {error.strerror or error}"
    if isinstance(error, UnicodeDecodeError):
        return f"Settings file {source} is not UTF-8 text: {error}"
    if isinstance(error, tomllib.TOMLDecodeError):
        return f"Settings file {source} is not valid TOML: {error}" + (_BACKSLASH if "\\" in str(error) else "")
    return str(error)


# --- What a command offers --------------------------------------------------

def _typed(parser, argv, dests):
    """The destinations given on the command line: parse again with every default a marker."""
    saved = {dest: parser.get_default(dest) for dest in dests}
    parser.set_defaults(**{dest: _UNSET for dest in saved})
    try:
        probe = parser.parse_args(argv)
    finally:
        parser.set_defaults(**saved)
    return {dest for dest, value in vars(probe).items() if value is not _UNSET}


def _flag_settings(command, parser):
    settings = {}
    for action in parser._actions:
        if action.dest in ("help", "config") or action.dest in command.exclude or action.required:
            continue
        if not action.option_strings and action.nargs is None:
            continue  # a required positional
        kind = bool if action.nargs == 0 else action.type or str
        settings[action.dest] = Setting(action.dest, kind, action.default, action.help or "",
                                        action.nargs in ("+", "*"),
                                        tuple(action.choices) if action.choices is not None else None)
    return settings


def _section_settings(section):
    notes = _field_comments(section.config)
    return {field.name: Setting(field.name, type(field.default), field.default, notes.get(field.name, ""))
            for field in fields(section.config)
            if field.name not in section.exclude and type(field.default) in _KINDS}


def _field_comments(cls):
    """A dataclass field's trailing source comment, as its help."""
    try:
        source = inspect.getsource(cls)
    except (OSError, TypeError):
        return {}
    return dict(re.findall(r"^\s+(\w+)\s*:[^#\n]*#\s*(.+?)\s*$", source, re.M))


# --- Formatting -----------------------------------------------------------

def _plain(value):
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def show(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, list):
        return "[" + ", ".join(show(item) for item in value) + "]"
    return str(value)


def _toml(value):
    """A value as it would be written in the file."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, Path)):
        text = value.as_posix() if isinstance(value, Path) else value
        return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{...}"
    return repr(value)
