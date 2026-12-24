"""The window's wording: each language file holds the same keys with the same places, the code names only keys that
the files have, the files hold no key that the code does not name, and a count takes its form as the language
counts."""
import ast
import re
from pathlib import Path

import pytest

from local_transcribe_gui import texts
from local_transcribe_gui.texts import counted, t

SOURCE = Path(texts.__file__).parent
PLACE = re.compile(r"\{(\w*)\}")


def words(code: str) -> dict[str, str]:
    table = texts._read(code)
    table.pop("language")
    return texts._flat(table)


def named_in_the_code() -> tuple[set[str], set[str]]:
    """The keys the code names whole, and the starts of those it builds, such as "state." for t(f"state.{state}"). A
    counted key stands for its two forms."""
    whole, starts = set(), set()
    for file in SOURCE.glob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Any text of the code that is a key: one may be picked before t() gets it
                if re.fullmatch(r"[a-z_]+(\.[a-z_]+)+", node.value):
                    whole.add(node.value)
            elif isinstance(node, ast.JoinedStr) and node.values and isinstance(node.values[0], ast.Constant):
                start = str(node.values[0].value)
                if re.fullmatch(r"[a-z_]+(\.[a-z_]+)*\.", start):
                    starts.add(start)
    return whole, starts


def test_every_language_has_the_keys_and_the_places_of_english():
    english = words("en")
    assert set(texts.available()) >= {"en", "fr"}
    for code in texts.available():
        theirs = words(code)
        assert sorted(set(english) - set(theirs)) == [], f"{code}.toml lacks these keys"
        assert sorted(set(theirs) - set(english)) == [], f"{code}.toml has keys that en.toml has not"
        differ = {key: (PLACE.findall(english[key]), PLACE.findall(theirs[key])) for key in english
                  if sorted(PLACE.findall(english[key])) != sorted(PLACE.findall(theirs[key]))}
        assert differ == {}, f"{code}.toml fills other places than en.toml"
        assert all(text.strip() for text in theirs.values()), f"{code}.toml has an empty wording"


def test_the_code_names_only_keys_of_the_files_and_the_files_only_keys_of_the_code():
    english = set(words("en"))
    whole, starts = named_in_the_code()
    forms = {f"{key}.{form}" for key in whole for form in (texts.ONE, texts.OTHER)}
    named = {key for key in whole | forms if key in english}
    # A text of the code shaped like a key and found in no file is a key misspelt, a module's or a file's name apart
    known_sections = {key.split(".")[0] for key in english}
    misspelt = sorted(key for key in whole if key.split(".")[0] in known_sections and key not in english
                      and f"{key}.{texts.OTHER}" not in english)
    assert misspelt == []
    for start in starts:
        assert any(key.startswith(start) for key in english), f"no key starts with {start}"
    unused = sorted(key for key in english - named if not any(key.startswith(start) for start in starts))
    assert unused == []


def test_the_code_holds_no_wording_of_its_own():
    """Two words with a space between them, outside the notes of the code: the window would show them in one language
    only. What the core says, which the code compares with, is apart, with where TOML's reader says it stopped, and
    so is what is no wording: a style, a page's marks."""
    from local_transcribe_gui import runs, window_settings
    of_the_core = {start for start, _ in runs._STEPS} | {"does not describe a finished transcription",
                                                         window_settings._STOPPED.pattern}
    found = []
    for file in SOURCE.glob("*.py"):
        tree = ast.parse(file.read_text(encoding="utf-8"))
        notes = {id(node.body[0].value) for node in ast.walk(tree)
                 if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and node.body
                 and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in notes:
                said = node.value.strip()
                if (re.search(r"[^\W\d_]{2,} [^\W\d_]{2,}", said) and not re.search(r"[<>={};]", said)
                        and said not in of_the_core):
                    found.append(f"{file.name}:{node.lineno}: {said}")
    assert found == []


def test_a_wording_fills_its_places_and_a_count_takes_its_form_as_the_language_counts():
    assert t("review.window", video="talk.mp4") == "talk.mp4 - text"
    assert [counted("state.to_name", n) for n in (0, 1, 2)] == ["0 voices to name", "1 voice to name",
                                                               "2 voices to name"]
    assert texts.use("fr") == "fr" and texts.code() == "fr"
    assert [counted("library.left_out", n) for n in (0, 1, 2)] == [
        "0 fichier de la bibliothèque est illisible.", "1 fichier de la bibliothèque est illisible.",
        "2 fichiers de la bibliothèque sont illisibles."]
    # French sets ? ! : ; and % off with a space, which no line may break at; a name put in a place stays as it is
    assert t("keep_voice.title", name="Zorblat ?") == "Garder la voix de Zorblat ?\u00a0?"
    assert t("run.status_of", video="a.mp4", done=1, total=2, step=t("run.percent", step="Transcription",
                                                                    percent=42)) == (
        "a.mp4 (1 sur 2)\u00a0: Transcription 42\u00a0%")
    assert "\u00a0" not in "".join(words("en").values())


def test_a_key_that_a_language_lacks_is_said_in_english_and_one_that_no_file_has_is_shown_as_it_is(monkeypatch,
                                                                                                tmp_path):
    for code in ("en", "fr"):
        (tmp_path / f"{code}.toml").write_text((texts.FOLDER / f"{code}.toml").read_text(encoding="utf-8"),
                                               encoding="utf-8")
    (tmp_path / "zz.toml").write_text('[language]\nname = "Zorblatian"\nsingular = [1, 2]\n[review]\n'
                                      'copied = "Zopied {oops}."\n[state.to_name]\none = "{count} zoice"\n'
                                      'other = "{count} zoices"\n', encoding="utf-8")
    (tmp_path / "broken.toml").write_text("[language\n", encoding="utf-8")
    (tmp_path / "odd.toml").write_text('language = "Oddish"\n', encoding="utf-8")
    (tmp_path / "count.toml").write_text('[language]\nname = "Countish"\nsingular = 1\n', encoding="utf-8")
    monkeypatch.setattr(texts, "FOLDER", tmp_path)
    assert texts.available() == {"en": "English", "fr": "Français", "zz": "Zorblatian"}
    assert texts.use("zz") == "zz"
    assert t("review.copy") == "Copy the text"
    assert t("review.copied") == "Zopied {oops}."  # a place the code does not fill stays as written
    assert [counted("state.to_name", n) for n in (1, 2, 3)] == ["1 zoice", "2 zoice", "3 zoices"]
    assert counted("library.left_out", 2) == "2 files of the library cannot be read."  # counted as English does
    assert t("no.such_key") == "no.such_key" and not texts.has("no.such_key") and texts.has("review.copy")
    assert [texts.use(code) for code in ("broken", "odd", "count", "nowhere")] == ["en"] * 4


@pytest.mark.parametrize("asked, system, taken", [
    ("auto", ["fr-FR", "fr", "en-US"], "fr"),
    ("auto", ["de-DE", "fr_CA"], "fr"),
    ("auto", ["de-DE", "ja"], "en"),
    ("auto", [], "en"),
    ("en", ["fr-FR"], "en"),
    ("fr", ["en-US"], "fr"),
    ("zz", ["fr-FR"], "fr"),  # a language that has no file, as a settings file of another version may ask for
])
def test_the_language_is_the_one_asked_for_else_the_first_of_the_system_that_has_a_file(asked, system, taken):
    assert texts.chosen(asked, system) == taken
