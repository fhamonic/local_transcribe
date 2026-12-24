"""The window's own settings, without Qt: its language and a few values, in window.toml. The package's file holds the
defaults and says what each does; the same file in the app's data folder sets what a user changed. They are apart from
the core's settings.toml: nothing here changes a transcription, and no profile or project folder sets them."""
import re
from dataclasses import dataclass, fields
from pathlib import Path

from local_transcribe import fileio, paths
from local_transcribe_gui import texts
from local_transcribe_gui.texts import tomllib

FILE = "window.toml"
AUTO = "auto"  # the system's language
RANGES = {"stop_wait_s": (1, 120), "hear_s": (2, 600), "step_s": (1, 120)}
_SETTING = re.compile(r"^([a-z_]+) = ")
_STOPPED = re.compile(r"\(at line (\d+), column \d+\)")  # where TOML says it stopped reading
_SETS = re.compile(r"^\s*([a-z_]+)\s*=\s*(.*?)\s*$")


@dataclass(frozen=True)
class WindowSettings:
    language: str
    stop_wait_s: float
    hear_s: float
    step_s: float


class Unusable(ValueError):
    """Why a settings file cannot be used, as a key of the language files' [settings] and what fills its places: the
    window says it in its own language, which is chosen after the file is read."""

    def __init__(self, key: str, /, **values):
        super().__init__(key)
        self.key, self.values = key, values


def shipped() -> str:
    return (Path(__file__).parent / FILE).read_text(encoding="utf-8")


def path() -> Path:
    return paths.data_dir() / FILE


def _checked(values: dict) -> dict:
    known = [f.name for f in fields(WindowSettings)]
    for key, value in values.items():
        if key not in known:
            raise Unusable("settings.unknown", key=key, known=", ".join(known))
        if key == "language":
            allowed = [AUTO, *texts.available()]
            if value not in allowed:
                raise Unusable("settings.language", value=value, allowed=", ".join(allowed))
        else:
            low, high = RANGES[key]
            if type(value) not in (int, float) or not low <= value <= high:
                raise Unusable("settings.number", key=key, value=value, low=low, high=high)
    return values


def defaults() -> WindowSettings:
    return WindowSettings(**_checked(tomllib.loads(shipped())))


def read(file: Path | None = None) -> tuple[WindowSettings, Unusable | None]:
    """The settings in effect: the package's, with what `file` sets over them (the data folder's by default). A file
    that cannot be used sets nothing: the package's settings are given, with why."""
    file = path() if file is None else file
    try:
        text = file.read_bytes().decode("utf-8-sig")  # Notepad may write a mark at the start, which TOML refuses
    except FileNotFoundError:
        return defaults(), None
    except (OSError, UnicodeDecodeError) as e:
        return defaults(), Unusable("settings.unreadable", file=file, error=e)
    try:
        set_here = _checked(tomllib.loads(text))
    except tomllib.TOMLDecodeError as e:
        return defaults(), _unread(text, file, e)
    except Unusable as e:
        return defaults(), e
    return WindowSettings(**{**tomllib.loads(shipped()), **set_here}), None


def _unread(text: str, file: Path, error: Exception) -> Unusable:
    """Why TOML does not read `text`, the content of `file`. A word without its quotes and a number with a comma are
    what a hand writes first, and TOML answers both with "Invalid value" and a place: when the line it stopped at
    gives a setting such a value, what that line should say; TOML's own reason otherwise."""
    at = _STOPPED.search(str(error))
    lines = text.splitlines()
    found = _SETS.match(lines[int(at[1]) - 1]) if at is not None and 0 < int(at[1]) <= len(lines) else None
    if found is not None and found[1] == "language":
        word = found[2].split("#")[0].strip(" \t\u00a0\"'\u201c\u201d\u00ab\u00bb")
        if word:
            return Unusable("settings.quotes", line=int(at[1]), value=found[2], word=word)
    if found is not None and found[1] in RANGES:
        low, high = RANGES[found[1]]
        return Unusable("settings.not_number", line=int(at[1]), key=found[1], value=found[2], low=low, high=high)
    return Unusable("settings.unreadable", file=file, error=error)


def create(file: Path | None = None) -> Path:
    """Writes the settings file to edit when there is none, and gives its path: the package's file with each setting
    behind a #, so that it sets nothing until a user takes the # away."""
    file = path() if file is None else file
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"# {line}" if _SETTING.match(line) else line for line in shipped().split("\n")]
        fileio.write_text(file, "\n".join(lines))
    return file
