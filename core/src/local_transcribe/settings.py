"""What a run asks of the engines, and the choices that shape the subtitles, the text, the speakers' names, their
voiceprints and naming them by voice: their defaults, in the settings.toml that comes with the package and explains each
of them, and what changes them, a later one winning: the data folder's settings.toml, for every video; a profile, for a
kind of video (profiles.py finds it); a project folder's settings.toml, for its video; a run's options."""
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field, fields, replace
from importlib import resources
from os.path import commonprefix
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from local_transcribe import models, spelling, whisper, whisper_prompt

FILE = "settings.toml"  # the name of the package's file, the data folder's and a project folder's
SPELLINGS = "spellings"  # the section whose keys are the user's: a form heard, and how to write it (spelling.py)
EVERY, PROFILE, VIDEO = "every", "profile", "video"  # what a file of the user's is for: every video, a kind, or one
THIS_RUN = "this run's options"  # where a value given by an option of `transcribe` comes from
KEPT = "the kept profile"  # where a value of the profile a project keeps comes from, with the profile's name
LETTER = "{letter}"  # where a speaker's letter goes in speakers.name
_SHIPPED = resources.files("local_transcribe").joinpath(FILE)


class SettingsError(ValueError):
    """A settings file, a run's option or a kept profile that cannot be used; the message starts with the file's path,
    THIS_RUN or KEPT."""


def _within(low, high):
    """A setting's allowed values, from `low` to `high` included."""
    return field(metadata={"range": (low, high)})


def _one_of(*choices: str):
    """A setting's allowed values, when they are few."""
    return field(metadata={"choices": choices})


def _text(wanted: str, error, form=None):
    """A setting that is a text: `wanted` says what it takes, `error(text)` what is wrong with one, or None, and
    `form(text)` gives the form it is checked and kept in (None: as it is written)."""
    return field(metadata={"wanted": wanted, "error": error, "form": form or str})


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


@dataclass(frozen=True)
class Transcribe:
    """What a run asks of the engines, each under the name of the option of `transcribe` that gives it too. Only
    `transcribe` applies a change of one: it can start an engine again."""
    language: str = _one_of("auto", *whisper.LANGUAGES)
    model: str = _one_of("auto", *models.whisper_models())
    prompt: str = _text('text in double quotes is wanted, such as "Zorblat, Quibbix, Trellum"', whisper_prompt.error,
                        whisper_prompt.normalised)
    speakers: bool


@dataclass(frozen=True)
class Speakers:
    name: str = _text(f'text in double quotes is wanted, with {LETTER} in it once, such as "Speaker {LETTER}"',
                      _name_error)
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
    transcribe: Transcribe
    speakers: Speakers
    subtitles: Subtitles
    text: Text
    voices: Voices
    spellings: dict[str, str] = field(default_factory=dict)  # {a form heard: how to write it}; never changed in place


# {section: {key: its field}} of the sections whose keys are the program's: all but SPELLINGS
SECTIONS = {f.name: {g.name: g for g in fields(f.type)} for f in fields(Settings) if f.name != SPELLINGS}


@dataclass(frozen=True)
class Profile:
    """Settings for a kind of video, under a name: a file among the profiles, or the copy a project keeps of one."""
    name: str
    values: dict[str, dict]  # {section: {key: value}} of those it sets alone
    path: Path | None = None  # its file; None: a project's copy
    error: str | None = None  # why the file cannot be used, in profiles.listing() alone; it sets nothing then

    @property
    def origin(self) -> Path | str:
        return self.path if self.path is not None else f"{KEPT} {self.name}"

    def kept(self) -> dict:
        """project.json's `profile`, which kept_profile() reads."""
        return {"name": self.name, "settings": self.values}


@dataclass(frozen=True)
class Chosen:
    """The settings in effect, and where each value that is set comes from."""
    settings: Settings
    origins: dict[str, Path | str]  # {"section.key": the last file that sets it, the kept profile, or THIS_RUN}
    profile: Profile | None = None

    def changed(self) -> list[tuple[str, object, Path | str]]:
        """(section.key, value, origin) of each value that differs from the default, in the order of the sections and
        keys."""
        defaults = flat(DEFAULTS)
        return [(name, value, self.origins[name]) for name, value in flat(self.settings).items()
                if value != defaults[name]]


def flat(settings: Settings) -> dict[str, object]:
    """{"section.key": value} in the order of the sections and keys, without the spelling list, whose keys are the
    user's."""
    return {f"{section}.{key}": value for section, values in asdict(settings).items() if section in SECTIONS
            for key, value in values.items()}


def recorded(settings: Settings) -> dict:
    """The settings as project.json holds them: without [transcribe]. `name` writes them too, and the words were not
    made with the prompt it reads; the transcription's step record has the one they were made with. A spelling list
    is there only when it has an entry: a project made without one keeps its project.json as it was."""
    return {section: values for section, values in asdict(settings).items()
            if section != "transcribe" and (section != SPELLINGS or values)}


def spellings(chosen: Chosen) -> list[tuple[str, str, Path | str]]:
    """(the form heard, how it is written, the file that says so) of each entry of the spelling list in effect."""
    return [(heard, written, chosen.origins[f"{SPELLINGS}.{heard}"])
            for heard, written in chosen.settings.spellings.items()]


@dataclass(frozen=True)
class Row:
    """A setting in effect, as `local-transcribe settings` shows it."""
    name: str  # "section.key"
    value: object
    origin: Path | str | None  # as in Chosen.origins; None: the default
    range: tuple | None  # a number's allowed values, from the first to the second included
    choices: tuple | None  # the allowed values of a setting that takes one of a few


def view(chosen: Chosen) -> list[Row]:
    """Every setting of `chosen`, in the order of the sections and keys: its value, where it comes from and the values
    allowed."""
    rows = []
    for name, value in flat(chosen.settings).items():
        section, key = name.split(".")
        allowed = SECTIONS[section][key].metadata
        rows.append(Row(name, value, chosen.origins.get(name), allowed.get("range"), allowed.get("choices")))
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


def brief(value) -> str:
    """shown(), a text over 60 characters cut, for the messages: a prompt can have a thousand."""
    return shown(value[:57] + "..." if isinstance(value, str) and len(value) > 60 else value)


def told_apart(one, other) -> tuple[str, str]:
    """brief() of two values that differ. Two texts of which it would cut the first difference out, such as a list of
    names and the same with one more at its end, are cut around that difference instead."""
    if isinstance(one, str) and isinstance(other, str) and max(len(one), len(other)) > 60:
        same = len(commonprefix([one, other]))
        if same >= 57:
            start = same - 30
            return tuple(shown(f"...{text[start:start + 54]}" + ("..." if len(text) > start + 54 else ""))
                         for text in (one, other))
    return brief(one), brief(other)


def _wanted(section: str, key: str) -> str:
    """What `section.key` takes, for the messages."""
    kind, allowed = SECTIONS[section][key].type, SECTIONS[section][key].metadata
    if kind is bool:
        return "true or false is wanted, without quotes"
    if kind is str:
        return allowed["wanted"] if "wanted" in allowed else (
            f"{listed([shown(choice) for choice in allowed['choices']], 'or')} is wanted")
    low, high = allowed["range"]
    if kind is float:
        return f"a number from {low} to {high} is wanted"
    unit = " of milliseconds" if key.endswith("_ms") else ""
    return f"a whole number{unit} from {low} to {high} is wanted"


def _value(origin, section: str, key: str, value):
    """`value` checked for `section.key`, as Settings holds it."""
    kind, allowed = SECTIONS[section][key].type, SECTIONS[section][key].metadata
    error = None
    if kind is bool:
        usable = type(value) is bool
    elif "choices" in allowed:
        usable = value in allowed["choices"]
    elif kind is str:
        usable = type(value) is str
        if usable:
            value = allowed["form"](value)
            error = allowed["error"](value)
    else:
        low, high = allowed["range"]
        # bool is an int in Python: true and false are refused, as a float is where whole numbers are wanted
        usable = type(value) in ((int,) if kind is int else (int, float)) and low <= value <= high  # nan is in no range
    if not usable:
        error = _wanted(section, key)
    if error is not None:
        raise SettingsError(f"{origin}: {section}.{key} = {brief(value)}: {error}")
    return kind(value)


def _home(key: str) -> str | None:
    return next((section for section, keys in SECTIONS.items() if key in keys), None)


def listed(names: list[str], last: str = "and") -> str:
    return f"{', '.join(names[:-1])} {last} {names[-1]}" if len(names) > 1 else names[0]


def a_setting(heard: str) -> str | None:
    """Why the form `heard` is no entry of the spelling list when it is the name of a setting; None for another. The
    template ends with [spellings]: a setting added at the end of the file falls there, and as text it would correct
    the word "name" or "model" in what was said, and set nothing."""
    home = _home(heard)
    return None if home is None else (f"{heard} is a setting, and goes under [{home}]; the spelling list cannot "
                                      f"correct the word {heard}")


def _spellings(origin, table: dict) -> dict[str, str]:
    """The entries of a parsed [spellings], each checked alone (spelling.error()), in the order of the file."""
    out = {}
    for heard, written in table.items():
        if isinstance(written, dict):
            # TOML reads a dot in a key without quotes as a table in a table
            raise SettingsError(f"{origin}: [{SPELLINGS}] {heard}: a form heard with a dot or a space in it goes in "
                                f"double quotes, as \"St. Zorblat\" = \"Saint-Zorblat\"")
        if (wrong := a_setting(heard)) is not None:
            raise SettingsError(f"{origin}: [{SPELLINGS}] {heard} = {brief(written)}: {wrong}")
        if type(written) is not str:
            raise SettingsError(f"{origin}: [{SPELLINGS}] {shown(heard)} = {brief(written)}: text in double quotes "
                                "is wanted, the form to write")
        heard, written = spelling.form(heard), spelling.form(written)
        if (wrong := spelling.error(heard, written)) is not None:
            raise SettingsError(f"{origin}: [{SPELLINGS}] {brief(heard)} = {brief(written)}: {wrong}")
        out[heard] = written
    return out


def _checked(origin, tables: dict) -> dict[str, dict]:
    """The values of a parsed settings file, of a run's options or of a kept profile, by section, each checked alone, in
    the order of the sections and keys; `origin` says in the messages which. The spelling list comes last, in the
    file's order, and is left out when it has no entry."""
    sections = listed([f"[{s}]" for s in SECTIONS])  # where a setting goes: the spelling list holds none
    out = {}
    for section, table in tables.items():
        if not isinstance(table, dict):  # tomllib takes a key before the first [section] as one outside any
            home = _home(section)
            where = f"under [{home}]" if home else f"under one of {sections}"
            raise SettingsError(f"{origin}: {section} = {brief(table)} is outside a section: it goes {where}")
        if section == SPELLINGS:
            out[SPELLINGS] = _spellings(origin, table)
            continue
        if section not in SECTIONS:
            raise SettingsError(f"{origin}: unknown section [{section}]: the sections are "
                                f"{listed([f'[{s}]' for s in (*SECTIONS, SPELLINGS)])}")
        for key, value in table.items():
            if key not in SECTIONS[section]:
                home = _home(key)
                hint = f" ({key} goes under [{home}])" if home else ""
                raise SettingsError(f"{origin}: unknown setting {key} in [{section}]{hint}: the settings of "
                                    f"[{section}] are {listed(list(SECTIONS[section]))}")
            out.setdefault(section, {})[key] = _value(origin, section, key, value)
    listing = out.pop(SPELLINGS, None)
    return {**{section: {key: out[section][key] for key in keys if key in out[section]}
               for section, keys in SECTIONS.items() if section in out},
            **({SPELLINGS: listing} if listing else {})}


def text_of(path) -> str | None:
    """The text of the settings file `path` (a Path, or the package's file); None when there is none."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        return data.decode("utf-8-sig")  # Notepad may write a BOM, which tomllib refuses
    except UnicodeDecodeError as e:
        line = data[:e.start].count(b"\n") + 1
        raise SettingsError(f"{path}: line {line} is not UTF-8 text: save the file as UTF-8") from None


def _read(path, text: str | None = None) -> dict[str, dict] | None:
    """The checked values of the settings file `path`; None when there is none. With `text`, those it would have with
    that content: what is about to be written to it."""
    text = text_of(path) if text is None else text
    if text is None:
        return None
    try:
        tables = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        # A word without quotes gives "Invalid value"
        raise SettingsError(f"{path}: {e}; text goes in double quotes, numbers without them") from None
    return _checked(path, tables)


def read_profile(path: Path) -> Profile:
    """The profile of the file `path`, whose name is the profile's; one that sets nothing when there is no file. A file
    that cannot be used raises SettingsError."""
    return Profile(unicodedata.normalize("NFC", path.stem), _read(path) or {}, path)


def kept_profile(project: dict, path: Path) -> Profile | None:
    """The profile that `project`, the content of the project.json `path`, keeps, or None. It is checked as a file is:
    another version, or a hand, may have written it."""
    kept = project.get("profile")
    if kept is None:
        return None
    if not (isinstance(kept, dict) and isinstance(kept.get("name"), str) and isinstance(kept.get("settings"), dict)):
        raise SettingsError(f"{path}: {KEPT} cannot be read")
    profile = Profile(kept["name"], {})
    return replace(profile, values=_checked(f"{path}, {profile.origin}", kept["settings"]))


def _made(values: dict[str, dict], origins: dict[str, object]) -> Settings:
    """The settings from all their values, checked together; `origins` tells where those that are set come from."""
    made = Settings(**{f.name: f.type(**values[f.name]) for f in fields(Settings) if f.name in SECTIONS},
                    spellings=dict(values.get(SPELLINGS, {})))
    s, t = made.speakers, made.subtitles

    def files(*names: str) -> str:
        found = list(dict.fromkeys(str(origins[n]) for n in names if n in origins))
        return listed(found) if found else str(_SHIPPED)

    longest = t.max_line // 2 - 2  # the name, its letter and ": " take half a line at most
    if len(s.name.replace(LETTER, "A")) > longest:
        raise SettingsError(f"{files('speakers.name', 'subtitles.max_line')}: speakers.name = {brief(s.name)} with "
                            f"subtitles.max_line = {t.max_line}: with its letter the name may have {longest} "
                            f"characters at most (with \": \" after it, half a line), it has "
                            f"{len(s.name.replace(LETTER, 'A'))}")
    if t.min_cue_ms > t.max_cue_ms:
        raise SettingsError(f"{files('subtitles.min_cue_ms', 'subtitles.max_cue_ms')}: subtitles.min_cue_ms = "
                            f"{t.min_cue_ms} is more than subtitles.max_cue_ms = {t.max_cue_ms}: it may be "
                            f"{t.max_cue_ms} at most")
    # A form written is one word to the subtitles, which no line breaks: after a speaker's name it has half a line
    for heard, written in made.spellings.items():
        if written != heard and len(written) > t.max_line // 2:  # written as heard, it takes an entry back
            raise SettingsError(f"{files(f'{SPELLINGS}.{heard}', 'subtitles.max_line')}: [{SPELLINGS}] {brief(heard)} "
                                f"= {brief(written)} with subtitles.max_line = {t.max_line}: the form to write may "
                                f"have {t.max_line // 2} characters at most (half a line), it has {len(written)}")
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
        raise SettingsError(f"{_SHIPPED}: {listed(missing)} missing")
    return _made(values, {})


DEFAULTS = _defaults()


def load(user: Path | None, project: Path | None = None, profile: Profile | None = None,
         options: dict | None = None, about_to_hold: dict | None = None) -> Chosen:
    """The settings in effect, a later one winning: the defaults, then those of the file `user` (the data folder's, for
    every video), then those of `profile`, then those of the file `project` (a project folder's, for its video), then a
    run's `options` ({a key of [transcribe]: its value, or None when it is not given}). A missing file is none; a file
    or an option that cannot be used raises SettingsError. A project folder's file is given by profiles.in_effect()
    alone, which knows the profile that goes with it. `about_to_hold` ({one of the two files: a text}) gives the
    settings as they would be with that text in the file: what writes a file checks it so before."""
    new = about_to_hold or {}
    layers = [] if user is None else [(user, _read(user, new.get(user)))]
    if profile is not None:
        layers.append((profile.origin, profile.values))
    if project is not None:
        layers.append((project, _read(project, new.get(project))))
    given = {key: value for key, value in (options or {}).items() if value is not None}
    layers.append((THIS_RUN, _checked(THIS_RUN, {"transcribe": given})))
    values, origins = asdict(DEFAULTS), {}
    for origin, tables in layers:
        for section, table in (tables or {}).items():
            for key, value in table.items():
                values[section][key] = value
                origins[f"{section}.{key}"] = origin
    return Chosen(_made(values, origins), origins, profile)


_KEY = re.compile(r"[a-z_]+ = ")
_HEADER = """\
# local-transcribe settings for {which}.
# {scope}
#
# Each setting below is commented out, at this version's default, under what it does and why. To
# change one, remove the "# " before its line and edit its value; the other lines can stay as they
# are. The program reads its defaults, then the data folder's settings.toml (every video), then the
# video's profile, then the project folder's settings.toml (that video), then the options of
# `transcribe`: a value set later wins. The next run {next_run}
# A subtitles or text file you edited is kept as it is. The command `settings VIDEO` shows the
# values in effect for a video, and `settings` alone for every video.
#
# Text goes in double quotes, numbers without them. Times are in milliseconds: 1000 is one second.

"""
_SCOPES = {
    EVERY: ("every video: the data folder's settings.toml",
            "A value set here applies to every video, unless its profile or its project folder sets it too."),
    PROFILE: ("a kind of video: a profile, whose name is this file's", """\
The command `transcribe VIDEO --profile NAME` takes the values set here, and the video's
# project keeps them as they are then: after a change here, give --profile again to a video that is
# to take it. Set what you know of these videos, and what you want of them:
#
#   You know                                     Set
#     the language                               language
#     names and terms Whisper spells wrong       prompt, once you have read what it costs
#     who speaks                                 nothing here: `name PROJECT B NAME --register`
#                                                once, and the next videos name that voice
#     how many speak, how it was recorded        nothing: the engines are given no such hint
#   You want                                     Set
#     subtitles for a narrow picture             max_line, and speakers = false to leave names out
#     to find a quote by the text's times        paragraph_max_ms, such as 15000
#     no guess at who said a word                join_gap_ms = 0
#     a quick first pass                         model = "large-v3-turbo-q8_0\""""),
    VIDEO: ("one video: the settings.toml of its project folder",
            "A value set here applies to this video only, over its profile and the data folder's settings.toml."),
}


def template(which: str) -> str:
    """The package's settings.toml for a user to edit, with every `key = value` line commented out, so that it changes
    nothing until a line is uncommented; under a header that says which file it is: the data folder's (EVERY), a
    profile (PROFILE) or a project folder's (VIDEO)."""
    shipped = _SHIPPED.read_text(encoding="utf-8")
    body = shipped[shipped.index("\n[") + 1:]  # from the first section: the package's header speaks of itself
    subject, scope = _SCOPES[which]
    # A project keeps its copy of a profile: a plain run of its video does not see what the file says by now
    next_run = ("with --profile NAME writes a video's\n# subtitles and text again with the new values; only a change "
                "under [transcribe] transcribes it or\n# finds its speakers again." if which == PROFILE else
                "of a video writes its subtitles and text again\n# with the new values; only a change under "
                "[transcribe] transcribes it or finds its speakers again.")
    return _HEADER.format(which=subject, scope=scope, next_run=next_run) + "".join(
        "# " + line if _KEY.match(line) else line for line in body.splitlines(keepends=True))


_SECTION = re.compile(r"\[([a-z_]+)\]\s*(#.*)?")
_SETTING = re.compile(r"(# ?)?([a-z_]+) = ")


def profile(name: str, values: dict[str, dict]) -> Profile:
    """The profile `name` that sets `values` ({section: {key: value}}) and nothing else, before any file holds it: each
    value checked as a file's is, which raises SettingsError."""
    return Profile(name, _checked(f"the profile {name}", values))


def set_in(text: str, values: dict[str, dict]) -> str | None:
    """The settings file `text` setting `values` ({section: {key: value}}, checked) and nothing else: the line of each
    one written with its value, the line of any other setting it sets commented out, at the default as template()
    writes it, its spelling list made the one of `values` entry by entry (spelt()), and every other line left as it
    is, a hand's comments among them. None when the result would not read back as `values`: a setting whose line is
    not there, or a value a hand wrote over several lines."""
    section, lines, written, defaults = None, [], set(), asdict(DEFAULTS)
    for line in text.splitlines(keepends=True):
        if (header := _SECTION.fullmatch(line.strip())) is not None:
            section = header[1]
        elif (found := _SETTING.match(line)) is not None and found[2] in SECTIONS.get(section, {}):
            commented, key, end = found[1] is not None, found[2], line[len(line.rstrip("\r\n")):]
            if key in values.get(section, {}) and (section, key) not in written:
                written.add((section, key))
                line = f"{key} = {shown(values[section][key])}{end}"
            elif not commented:
                line = f"# {key} = {shown(defaults[section][key])}{end}"
        lines.append(line)
    new = "".join(lines)
    try:
        wanted = values.get(SPELLINGS, {})
        there = _checked("", tomllib.loads(new)).get(SPELLINGS, {})
        for heard, to_write in [*((h, None) for h in there if h not in wanted),
                                *((h, w) for h, w in wanted.items() if there.get(h) != w)]:
            new = spelt(new, heard, to_write)
            if new is None:
                return None
        # Compared as written: 1 and true are equal in Python
        same = {s: {k: shown(v) for k, v in t.items()} for s, t in _checked("", tomllib.loads(new)).items()} == {
            s: {k: shown(v) for k, v in t.items()} for s, t in values.items() if t}
    except (tomllib.TOMLDecodeError, SettingsError):
        same = False
    return new if same else None


def spelt(text: str, heard: str, written: str | None, origin="the settings") -> str | None:
    """The settings file `text` with its spelling list writing the form `heard` as `written`, or without an entry for
    it (None), and every other line left as it is. The entry's line is changed or taken out where it is; a new one
    goes after the list's last entry, or after the explanation under [spellings] when it is the first; a file without
    the section gets it at its end. None when the result would not read back so: a list that a hand wrote in a way
    this does not follow. A `text` that cannot be used raises SettingsError, which names the file as `origin`."""
    before = _read(origin, text)
    lines = text.splitlines(keepends=True)
    end = "\r\n" if lines and lines[0].endswith("\r\n") else "\n"
    section, header, entries, mine = None, None, [], []  # of [spellings]: its header's line, its entries', heard's
    for k, line in enumerate(lines):
        if (found := _SECTION.fullmatch(line.strip())) is not None:
            section = found[1]
            header = k if section == SPELLINGS else header
        if section != SPELLINGS:
            continue
        try:
            ((key, value),) = tomllib.loads(line).items()
        except (tomllib.TOMLDecodeError, ValueError):
            continue  # a comment, or what is no entry on one line
        if isinstance(value, str):  # not the header, which alone reads as a key named spellings
            entries.append(k)
            if spelling.form(key) == heard:
                mine.append(k)
    entry = None if written is None else f"{shown(heard)} = {shown(written)}{end}"

    def insert(at: int, *new: str) -> None:
        if at and not lines[at - 1].endswith(("\n", "\r")):  # Notepad leaves the last line without its end
            lines[at - 1] += end
        lines[at:at] = new

    if mine:
        first, between = mine[0], lambda k: k < 0 or k >= len(lines) or not lines[k].strip()
        # Taken out, an entry alone between two empty lines leaves one of them: a file is then as it was before it
        alone = entry is None and first and between(first - 1) and between(first + 1)
        for k in mine[1:]:
            lines[k] = ""
        lines[first] = entry or ""
        if alone:
            lines[first - 1] = ""
    elif entry is not None and entries:
        insert(entries[-1] + 1, entry)
    elif entry is not None and header is not None:
        at = start = next((k for k in range(header + 1, len(lines)) if lines[k].strip()), len(lines))
        while at < len(lines) and lines[at].lstrip().startswith("#"):
            at += 1
        # After the explanation and an empty line; right under a header that has none
        insert(*((at, end, entry) if at > start else (header + 1, entry)))
    elif entry is not None:
        insert(len(lines), *([end] if lines else []), f"[{SPELLINGS}]{end}", entry)
    new = "".join(lines)
    wanted = {**before.get(SPELLINGS, {}), heard: written}
    if written is None:
        del wanted[heard]
    try:
        after = _checked("", tomllib.loads(new))
    except (tomllib.TOMLDecodeError, SettingsError):
        return None
    return new if after == {**{s: t for s, t in before.items() if s != SPELLINGS},
                            **({SPELLINGS: wanted} if wanted else {})} else None


def create(path: Path, which: str) -> bool:
    """Writes template(which) to `path`, and the folders above it, unless a file is there already; whether it was
    written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        f = open(path, "x", encoding="utf-8", newline="\n")  # never over a file, even one made meanwhile
    except FileExistsError:
        return False
    try:
        with f:
            f.write(template(which))
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return True
