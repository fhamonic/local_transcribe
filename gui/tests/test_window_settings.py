"""The window's own settings: the package's file holds the defaults, the data folder's sets what a user changed, and
a file that cannot be used sets nothing and says why."""
import pytest

from local_transcribe import paths
from local_transcribe_gui import texts, window_settings
from local_transcribe_gui.texts import t
from local_transcribe_gui.window_settings import WindowSettings

DEFAULTS = WindowSettings(language="auto", stop_wait_s=10, hear_s=20, step_s=5)


def test_without_a_file_the_settings_are_those_of_the_package():
    assert window_settings.defaults() == DEFAULTS
    assert window_settings.read() == (DEFAULTS, None)
    assert window_settings.path() == paths.data_dir() / "window.toml"
    # Each setting of the package's file says its range, which is the one checked
    for key, (low, high) in window_settings.RANGES.items():
        said = window_settings.shipped().split(f"\n{key} = ")[0].split("\n\n")[-1]
        assert f"From {low} to {high}." in said


def test_the_file_written_to_edit_sets_nothing_until_a_line_loses_its_mark():
    file = window_settings.create()
    assert file == window_settings.path() and window_settings.read() == (DEFAULTS, None)
    text = file.read_text(encoding="utf-8")
    assert '\n# language = "auto"\n' in text and "\n# stop_wait_s = 10\n" in text and "\nlanguage" not in text
    file.write_text(text.replace('# language = "auto"', 'language = "fr"').replace("# hear_s = 20", "hear_s = 7.5"),
                    encoding="utf-8")
    assert window_settings.read() == (WindowSettings(language="fr", stop_wait_s=10, hear_s=7.5, step_s=5), None)
    assert window_settings.create() == file and 'language = "fr"' in file.read_text(encoding="utf-8")  # kept


@pytest.mark.parametrize("text, said", [
    ('language = "zz"\n', 'language = "zz": one of auto, en, fr is wanted'),
    ("hear_s = 1\n", "hear_s = 1: a number from 2 to 600 is wanted"),
    ("step_s = true\n", "step_s = True: a number from 1 to 120 is wanted"),
    ('stop_wait_s = "10"\n', "stop_wait_s = 10: a number from 1 to 120 is wanted"),
    ("volume = 3\n", "volume is not one of its settings, which are language, stop_wait_s, hear_s, step_s"),
    ("[window]\nstep_s = 2\n", "window is not one of its settings, which are language, stop_wait_s, hear_s, step_s"),
])
def test_a_file_that_asks_for_what_the_window_cannot_take_sets_nothing_and_says_why(text, said):
    # A setting that the file sets well is not taken either: a file is used whole or not at all
    good = "" if "[" in text else "hear_s = 30\n" if "step_s" in text else "step_s = 30\n"
    window_settings.path().parent.mkdir(parents=True)
    window_settings.path().write_text(good + text, encoding="utf-8")
    settings, why = window_settings.read()
    assert settings == DEFAULTS and t(why.key, **why.values) == said


@pytest.mark.parametrize("line, said", [
    ("language = fr", 'line 3, language = fr: the value goes between double quotes, as language = "fr"'),
    ("language=fr  # French", 'line 3, language = fr  # French: the value goes between double quotes, as language = '
                              '"fr"'),
    ('language = "fr', 'line 3, language = "fr: the value goes between double quotes, as language = "fr"'),
    ("language = \u00ab\u00a0fr\u00a0\u00bb", "line 3, language = \u00ab\u00a0fr\u00a0\u00bb: the value goes between "
                                             'double quotes, as language = "fr"'),
    ("hear_s = 2,5", "line 3, hear_s = 2,5: a number from 2 to 600 is wanted, written as 5 or 2.5"),
    ("step_s = 5 s", "line 3, step_s = 5 s: a number from 1 to 120 is wanted, written as 5 or 2.5"),
])
def test_a_word_without_its_quotes_or_a_number_written_another_way_is_told_with_its_line(line, said):
    # What a hand writes first: TOML only answers "Invalid value", or that it expected the end of the line
    window_settings.path().parent.mkdir(parents=True)
    window_settings.path().write_text(f"# The window's settings\n\n{line}\nstep_s = 30\n", encoding="utf-8")
    settings, why = window_settings.read()
    assert settings == DEFAULTS and t(why.key, **why.values) == said
    texts.use("fr")
    assert t(why.key, **why.values).startswith("ligne 3, ")


def test_a_file_that_is_no_toml_or_no_text_says_so_with_its_path_in_the_window_s_language():
    file = window_settings.path()
    file.parent.mkdir(parents=True)
    file.write_text("the language is French\n", encoding="utf-8")
    settings, why = window_settings.read()
    assert settings == DEFAULTS and t(why.key, **why.values).startswith(f"{file} cannot be read: ")
    texts.use("fr")
    assert t(why.key, **why.values).startswith(f"{file} est illisible\u00a0: ")
    file.write_bytes(b"\xff\xfe\x00")
    assert window_settings.read()[1].key == "settings.unreadable"
    file.write_text("language =\n", encoding="utf-8")  # no word to put between quotes
    assert window_settings.read()[1].key == "settings.unreadable"
    # Notepad's mark at the start of a file is no error
    file.write_bytes(b"\xef\xbb\xbfstep_s = 2\n")
    assert window_settings.read() == (WindowSettings("auto", 10, 20, 2), None)
