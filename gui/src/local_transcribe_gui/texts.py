"""The window's wording, without Qt: every word the window shows is in a file of languages/, one file a language, under
a key. The code names a key, `t("voices.title")`, and holds no wording of its own. What the core says (its messages,
its errors, its warnings) is the core's, in English, and is shown as it comes."""
import re
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10, where the core installs tomli
    import tomli as tomllib

FOLDER = Path(__file__).parent / "languages"
# What reading a language file may raise: no file, no TOML (a ValueError), or a [language] that is not what it says
_UNUSABLE = (OSError, ValueError, TypeError, AttributeError)
DEFAULT = "en"  # the language a key missing in another one is taken from
ONE, OTHER = "one", "other"  # the two forms of a wording that counts


def _read(code: str) -> dict:
    return tomllib.loads((FOLDER / f"{code}.toml").read_text(encoding="utf-8"))


def _flat(table: dict, prefix: str = "") -> dict[str, str]:
    """{"voices": {"title": "VOICES"}} as {"voices.title": "VOICES"}."""
    out = {}
    for key, value in table.items():
        if isinstance(value, dict):
            out.update(_flat(value, f"{prefix}{key}."))
        elif isinstance(value, str):
            out[f"{prefix}{key}"] = value
    return out


def available() -> dict[str, str]:
    """The languages there are: each file's code, with the language's name in its own words."""
    found = {}
    for file in sorted(FOLDER.glob("*.toml")):
        try:
            found[file.stem] = _Language(file.stem).name
        except _UNUSABLE:
            continue  # a file that cannot be used is no language
    return found


class _Language:
    def __init__(self, code: str):
        table = _read(code)
        about = table.pop("language", {})
        self.code, self.name = code, str(about.get("name") or code)
        self.singular = tuple(about.get("singular", (1,)))  # the counts that take the form `one`
        self.words = _flat(table)
        # The marks that the language sets off with a space: the space is made one that no line breaks at
        marks = str(about.get("no_break_before", ""))
        if marks:
            apart = re.compile(f" (?=[{re.escape(marks)}])")
            self.words = {key: apart.sub("\u00a0", text) for key, text in self.words.items()}


_fallback = _Language(DEFAULT)
_current = _fallback


def use(code: str) -> str:
    """Takes the language `code` for every wording asked for from now on, and gives the code taken: DEFAULT when there
    is no file for `code`, or when it cannot be read."""
    global _current
    try:
        _current = _fallback if code == DEFAULT else _Language(code)
    except _UNUSABLE:
        _current = _fallback
    return _current.code


def chosen(asked: str, system: list[str]) -> str:
    """The language to take: `asked` when it is one, else the first of the `system`'s languages ("fr-FR", "en") that
    there is a file for, else DEFAULT."""
    found = available()
    if asked in found:
        return asked
    for name in system:
        code = name.replace("_", "-").split("-")[0].lower()
        if code in found:
            return code
    return DEFAULT


def code() -> str:
    return _current.code


def has(key: str) -> bool:
    return key in _current.words or key in _fallback.words


def t(key: str, /, **values) -> str:
    """The wording of `key` in the language in use, with its {places} filled. A key the language lacks is taken from
    DEFAULT; one that no file has gives the key itself, which a test of the files then names."""
    text = _current.words.get(key)
    if text is None:
        text = _fallback.words.get(key, key)
    try:
        return text.format(**values) if values else text
    except (KeyError, IndexError, ValueError):
        return text  # a file written by hand with a place the code does not fill: shown as written


def counted(key: str, count: int, /, **values) -> str:
    """The wording of `key` for `count` things: its form `one` or `other`, as the language counts."""
    language = _current if f"{key}.{OTHER}" in _current.words else _fallback
    form = ONE if count in language.singular else OTHER
    return t(f"{key}.{form}", count=count, **values)
