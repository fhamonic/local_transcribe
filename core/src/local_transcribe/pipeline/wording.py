"""What a run says in words on the command line: the lines that tell what naming did and what it asks, with the
commands that answer, quoted for the user's shell; the warning for the words left without a speaker; counts and
scores as the messages show them."""
import os
import re
from pathlib import Path

from local_transcribe import naming, paths, settings

# The defaults of unlabelled_warning()'s share and minimum, explained in settings.toml
UNLABELLED_WARN_SHARE = settings.DEFAULTS.speakers.unlabelled_warn_share
UNLABELLED_WARN_MIN = settings.DEFAULTS.speakers.unlabelled_warn_min_words


def beside(value: float, *limits: float, decimals: int = 2) -> str:
    """`value` for a message, where it is read against `limits`: with `decimals` decimals, or more when those would
    put it on the other side of one of them (0.5996, under 0.6, is not 0.60)."""
    for n in range(decimals, 17):
        shown = f"{value:.{n}f}"
        if all((float(shown) < limit) == (value < limit) for limit in limits):
            return shown
    return repr(value)


def not_in_the_library(unreadable: bool) -> str:
    """What is said of a person the voice library does not hold; with `unreadable`, it leaves out files they may be
    in (Library.may_hold())."""
    return "is not in the voice library" + (", or in a file it leaves out" if unreadable else "")


# Special inside double quotes: in bash and zsh; in PowerShell, which also reads typographic double quotes as quotes
_SPECIAL = {False: set('"$`\\!'), True: set('"$`\u201c\u201d\u201e')}
_POWERSHELL_SINGLE_QUOTES = "'\u2018\u2019\u201a\u201b"


def shell_word(text: str, windows: bool = os.name == "nt") -> str:
    """`text` as one argument of a command printed for the user to paste: in double quotes, which let an apostrophe
    through; in single quotes when it holds a character special inside double quotes, an apostrophe then written as
    bash and zsh read it ('\\''), or doubled as PowerShell reads it, typographic ones included. cmd.exe has no way to
    quote a double quote."""
    if not set(text) & _SPECIAL[windows]:
        return f'"{text}"'
    if windows:
        return "'" + "".join(c * 2 if c in _POWERSHELL_SINGLE_QUOTES else c for c in text) + "'"
    return "'" + text.replace("'", "'\\''") + "'"


def this_program(windows: bool = os.name == "nt") -> str:
    """How a command printed for the user to paste calls this program: by name; in a bundle, which is not on the PATH,
    by its launcher's path. PowerShell runs a quoted path only after an &, which cmd.exe does not take there: a path
    that needs no quotes has none."""
    app = paths.app_dir()
    if app is None:
        return "local-transcribe"
    path = str(app / ("local-transcribe.exe" if windows else "local-transcribe"))
    if re.fullmatch(r"[\w:\\/.-]+" if windows else r"[\w/.-]+", path):
        return path
    return f"& {shell_word(path, windows)}" if windows else shell_word(path, windows)


def told(outcomes: dict[str, naming.Outcome], letters: dict[str, str], folder: Path,
         limits: settings.Voices = settings.DEFAULTS.voices, unreadable: bool = False,
         left_out: frozenset[str] = frozenset()) -> list[str]:
    """What a run says of naming: the speakers named by voice, on one line; then, a line each, the names the voice
    library does not know (E1), and the questions, with the commands that answer them. Each score is shown on its
    side of the `limits` it was read against. A person not in the library may be in a file it leaves out: any, with
    `unreadable`; else those whose ids are in `left_out`."""
    command = f"{this_program()} name {shell_word(str(folder))}"
    voiced = [f"{letters[label]} {o.name} ({beside(o.score, limits.name_min_score)})" for label, o in outcomes.items()
              if o.by == naming.VOICE]
    lines = [f"named by voice: {', '.join(voiced)}"] if voiced else []
    for label, o in outcomes.items():
        b = letters[label]
        if o.unknown:
            lines.append(f"{b}: {o.name} {not_in_the_library(unreadable or o.person in left_out)} (kept as named)")
        if o.ask is None:
            continue
        names = o.ask.names
        scores = [beside(s, limits.name_min_score, limits.ask_min_score) for s in o.ask.scores]
        if len(names) == 2:
            lines.append(f"{b}: {names[0]} or {names[1]}? ({scores[0]}, {scores[1]}); if {names[0]}: {command} "
                         f"{b} {shell_word(names[0])}, if {names[1]}: {command} {b} {shell_word(names[1])}")
            continue
        if o.ask.too:
            twin = (f"{beside(o.ask.twin, limits.twin_min_score)} with {letters[o.ask.twin_label]}"
                    if o.ask.twin is not None else scores[0])
            question = f"is this {names[0]} too? ({twin})"
        else:
            question = f"is this {names[0]}? ({scores[0]})"
        lines.append(f"{b}: {question}; if so: {command} {b} {shell_word(names[0])}, if not: {command} {b} --not "
                     f"{shell_word(names[0])}")
    return lines


def unlabelled_warning(labels: list[str | None], share: float = UNLABELLED_WARN_SHARE,
                       minimum: int = UNLABELLED_WARN_MIN) -> str | None:
    """The warning for the words left without a speaker (`labels`, each word's), when there are some, `share` of the
    words or more and `minimum` words or more; else None."""
    n = labels.count(None)
    if n == 0 or n < minimum or n / len(labels) < share:
        return None
    return (f"{n} {'word' if n == 1 else 'words'} ({100 * n / len(labels):.1f}%) {'has' if n == 1 else 'have'} no "
            "speaker: nemo-speech found none at or near them")


def how_many(words: int, sentences: int) -> str:
    """"1 word, 1 sentence", "14 words, 6 sentences"."""
    return ", ".join(f"{n} {what}" if n == 1 else f"{n} {what}s" for n, what in ((words, "word"),
                                                                                (sentences, "sentence")))
