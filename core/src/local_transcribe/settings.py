"""The choices that shape the subtitles, the text, the speakers' names, their voiceprints and naming them by voice:
their defaults, in the settings.toml that comes with the package and explains each of them, and the users'
settings.toml files that change them, the data folder's for every video and a project folder's for its video."""
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field, fields
from importlib import resources
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

FILE = "settings.toml"  # the name of each of the three files
LETTER = "{letter}"  # where a speaker's letter goes in speakers.name
_SHIPPED = resources.files("local_transcribe").joinpath(FILE)


class SettingsError(ValueError):
    """A settings file that cannot be used; the message starts with its path."""


def _within(low, high):
    """A setting's allowed values, from `low` to `high` included."""
    return field(metadata={"range": (low, high)})


@dataclass(frozen=True)
class Speakers:
    name: str
    nearest_ms: int = _within(0, 5000)
    join_gap_ms: int = _within(0, 60000)
    unlabelled_warn_share: float = _within(0, 1)
    unlabelled_warn_min_words: int = _within(0, 1_000_000)


@dataclass(frozen=True)
class Subtitles:
    """A subtitle's layout: srt.cues() and speakers.units() take its width."""
    max_line: int = _within(33, 80)
    min_cue_ms: int = _within(0, 30000)  # and at most max_cue_ms, checked once the files are merged
    max_cue_ms: int = _within(1000, 30000)


@dataclass(frozen=True)
class Text:
    paragraph_pause_ms: int = _within(0, 3_600_000)
    paragraph_max_ms: int = _within(1000, 3_600_000)


@dataclass(frozen=True)
class Voices:
    """The voiceprints' least speech, and the scores and speech with which naming.decide() names speakers by voice,
    asks about them, and library.add() takes a sample of a person."""
    min_speech_ms: int = _within(1000, 60000)
    name_min_score: float = _within(0.3, 0.95)
    name_min_lead: float = _within(0, 0.5)
    ask_min_score: float = _within(0.3, 0.95)  # and at most name_min_score, checked once the files are merged
    name_min_speech_ms: int = _within(2000, 120000)
    same_person_min_score: float = _within(0.3, 0.95)
    twin_min_score: float = _within(0.3, 0.95)
    twin_max_overlap_share: float = _within(0, 1)


@dataclass(frozen=True)
class Settings:
    speakers: Speakers
    subtitles: Subtitles
    text: Text
    voices: Voices


SECTIONS = {f.name: {g.name: g for g in fields(f.type)} for f in fields(Settings)}  # {section: {key: its field}}


@dataclass(frozen=True)
class Chosen:
    """The settings in effect, and the file each value set by a file comes from."""
    settings: Settings
    origins: dict[str, Path]  # {"section.key": the last file that sets it}

    def changed(self) -> list[tuple[str, object, Path]]:
        """(section.key, value, file) of each value that differs from the default, in the order of the sections and
        keys."""
        defaults = flat(DEFAULTS)
        return [(name, value, self.origins[name]) for name, value in flat(self.settings).items()
                if value != defaults[name]]


def flat(settings: Settings) -> dict[str, object]:
    """{"section.key": value} in the order of the sections and keys."""
    return {f"{section}.{key}": value for section, values in asdict(settings).items() for key, value in values.items()}


@dataclass(frozen=True)
class Row:
    """A setting in effect, as `local-transcribe settings` shows it."""
    name: str  # "section.key"
    value: object
    origin: Path | None  # the last file that sets it; None: the default
    range: tuple | None  # the values allowed, from the first to the second included; None for text


def view(chosen: Chosen) -> list[Row]:
    """Every setting of `chosen`, in the order of the sections and keys: its value, the file it comes from and the
    values allowed."""
    rows = []
    for name, value in flat(chosen.settings).items():
        section, key = name.split(".")
        rows.append(Row(name, value, chosen.origins.get(name), SECTIONS[section][key].metadata.get("range")))
    return rows


def shown(value) -> str:
    """`value` as a settings file writes it."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        # TOML's basic string has JSON's escapes; a line break JSON leaves as it is gets one too
        written = json.dumps(value, ensure_ascii=False)
        return re.sub(r"[\x7f-\x9f\u2028\u2029]", lambda m: f"\\u{ord(m[0]):04x}", written)
    if isinstance(value, dict):
        return "a table"
    if isinstance(value, list):
        return "an array"
    return str(value)


def _wanted(section: str, key: str) -> str:
    """What `section.key` takes, for the messages."""
    kind = SECTIONS[section][key].type
    if kind is str:
        return f'text in double quotes is wanted, with {LETTER} in it once, such as "Speaker {LETTER}"'
    low, high = SECTIONS[section][key].metadata["range"]
    if kind is float:
        return f"a number from {low} to {high} is wanted"
    unit = " of milliseconds" if key.endswith("_ms") else ""
    return f"a whole number{unit} from {low} to {high} is wanted"


def _name_error(name: str) -> str | None:
    """What is wrong with the speakers' name, or None. It is filled with str.replace(): it is the user's text, which
    str.format() would read as fields."""
    if name.count(LETTER) != 1 or "{" in name.replace(LETTER, "") or "}" in name.replace(LETTER, ""):
        # Without the letter, every speaker would get one name, and their runs would merge: names() compares names
        return f"{LETTER} must be in it once, where the speaker's letter goes, and no other {{ or }}"
    if any(unicodedata.category(ch) in ("Cc", "Zl", "Zp") for ch in name):
        return "no line break or control character may be in it"
    if name[:1].isspace():
        return "it may not start with a space: a subtitle line would start with it"
    return None


def _value(path, section: str, key: str, value):
    """`value` checked for `section.key`, as Settings holds it."""
    kind = SECTIONS[section][key].type
    error = None
    if kind is str:
        error = _wanted(section, key) if type(value) is not str else _name_error(value)
    else:
        low, high = SECTIONS[section][key].metadata["range"]
        # bool is an int in Python: true and false are refused, as a float is where whole numbers are wanted
        accepted = (int,) if kind is int else (int, float)
        if type(value) not in accepted or not low <= value <= high:  # nan is in no range
            error = _wanted(section, key)
        else:
            value = kind(value)
    if error is not None:
        raise SettingsError(f"{path}: {section}.{key} = {shown(value)}: {error}")
    return value


def _home(key: str) -> str | None:
    return next((section for section, keys in SECTIONS.items() if key in keys), None)


def _listed(names: list[str]) -> str:
    return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]


def _checked(path, tables: dict) -> dict[str, dict]:
    """The values of a parsed settings file, by section, each checked alone."""
    sections = _listed([f"[{s}]" for s in SECTIONS])
    out = {}
    for section, table in tables.items():
        if not isinstance(table, dict):  # tomllib takes a key before the first [section] as one outside any
            home = _home(section)
            where = f"under [{home}]" if home else f"under one of {sections}"
            raise SettingsError(f"{path}: {section} = {shown(table)} is outside a section: it goes {where}")
        if section not in SECTIONS:
            raise SettingsError(f"{path}: unknown section [{section}]: the sections are {sections}")
        for key, value in table.items():
            if key not in SECTIONS[section]:
                home = _home(key)
                hint = f" ({key} goes under [{home}])" if home else ""
                raise SettingsError(f"{path}: unknown setting {key} in [{section}]{hint}: the settings of [{section}] "
                                    f"are {_listed(list(SECTIONS[section]))}")
            out.setdefault(section, {})[key] = _value(path, section, key, value)
    return out


def _read(path) -> dict[str, dict] | None:
    """The checked values of the settings file `path` (a Path, or the package's file); None when there is none."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        text = data.decode("utf-8-sig")  # Notepad may write a BOM, which tomllib refuses
    except UnicodeDecodeError as e:
        line = data[:e.start].count(b"\n") + 1
        raise SettingsError(f"{path}: line {line} is not UTF-8 text: save the file as UTF-8") from None
    try:
        tables = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        # A word without quotes gives "Invalid value"
        raise SettingsError(f"{path}: {e}; text goes in double quotes, numbers without them") from None
    return _checked(path, tables)


def _made(values: dict[str, dict], origins: dict[str, object]) -> Settings:
    """The settings from all their values, checked together; `origins` names the files of those a file set."""
    made = Settings(**{f.name: f.type(**values[f.name]) for f in fields(Settings)})
    s, t = made.speakers, made.subtitles

    def files(*names: str) -> str:
        found = list(dict.fromkeys(str(origins[n]) for n in names if n in origins))
        return _listed(found) if found else str(_SHIPPED)

    longest = t.max_line // 2 - 2  # the name, its letter and ": " take half a line at most
    if len(s.name.replace(LETTER, "A")) > longest:
        raise SettingsError(f"{files('speakers.name', 'subtitles.max_line')}: speakers.name = {shown(s.name)} with "
                            f"subtitles.max_line = {t.max_line}: with its letter the name may have {longest} "
                            f"characters at most (with \": \" after it, half a line), it has "
                            f"{len(s.name.replace(LETTER, 'A'))}")
    if t.min_cue_ms > t.max_cue_ms:
        raise SettingsError(f"{files('subtitles.min_cue_ms', 'subtitles.max_cue_ms')}: subtitles.min_cue_ms = "
                            f"{t.min_cue_ms} is more than subtitles.max_cue_ms = {t.max_cue_ms}: it may be "
                            f"{t.max_cue_ms} at most")
    v = made.voices
    if v.ask_min_score > v.name_min_score:
        raise SettingsError(f"{files('voices.ask_min_score', 'voices.name_min_score')}: voices.ask_min_score = "
                            f"{shown(v.ask_min_score)} is more than voices.name_min_score = {shown(v.name_min_score)}: "
                            f"it may be {shown(v.name_min_score)} at most")
    return made


def _defaults() -> Settings:
    values = _read(_SHIPPED)
    missing = [f"{section}.{key}" for section, keys in SECTIONS.items() for key in keys
               if key not in (values or {}).get(section, {})]
    if missing:
        raise SettingsError(f"{_SHIPPED}: {_listed(missing)} missing")
    return _made(values, {})


DEFAULTS = _defaults()


def load(user: Path, project: Path | None = None) -> Chosen:
    """The settings in effect: the defaults, then those of the file `user` (the data folder's, for every video), then
    those of `project` (a project folder's, for its video). A missing file is none; a file that cannot be used raises
    SettingsError."""
    values = asdict(DEFAULTS)
    origins = {}
    for path in (user, project):
        for section, table in ((_read(path) if path is not None else None) or {}).items():
            for key, value in table.items():
                values[section][key] = value
                origins[f"{section}.{key}"] = path
    return Chosen(_made(values, origins), origins)


_KEY = re.compile(r"[a-z_]+ = ")
_HEADER = """\
# local-transcribe settings for {which}.
# {scope}
#
# Each setting below is commented out, at this version's default, under what it does and why. To
# change one, remove the "# " before its line and edit its value; the other lines can stay as they
# are. The program reads its defaults, then the data folder's settings.toml (every video), then the
# project folder's (that video): a value set in a later file wins. The next run of a video writes
# its subtitles and text again with the new values, without transcribing again; a subtitles or text
# file you edited is kept as it is. `local-transcribe settings VIDEO` shows the values in effect
# for a video, and `local-transcribe settings` for every video.
#
# Text goes in double quotes, numbers without them. Times are in milliseconds: 1000 is one second.

"""
_SCOPES = {
    False: ("every video: the data folder's settings.toml",
            "A value set here applies to every video, unless a video's project folder sets it too."),
    True: ("one video: the settings.toml of its project folder",
           "A value set here applies to this video only, over the data folder's settings.toml."),
}


def template(video: bool) -> str:
    """The package's settings.toml for a user to edit, with every `key = value` line commented out, so that it changes
    nothing until a line is uncommented; under a header that says which file it is: the data folder's, for every video,
    or with `video` a project folder's."""
    shipped = _SHIPPED.read_text(encoding="utf-8")
    body = shipped[shipped.index("\n[") + 1:]  # from the first section: the package's header speaks of itself
    which, scope = _SCOPES[video]
    return _HEADER.format(which=which, scope=scope) + "".join(
        "# " + line if _KEY.match(line) else line for line in body.splitlines(keepends=True))


def create(path: Path, video: bool) -> bool:
    """Writes template(video) to `path`, and the folders above it, unless a file is there already; whether it was
    written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        f = open(path, "x", encoding="utf-8", newline="\n")  # never over a file, even one made meanwhile
    except FileExistsError:
        return False
    try:
        with f:
            f.write(template(video))
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return True
