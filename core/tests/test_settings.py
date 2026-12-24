"""The settings: the defaults that come with the package, the users' files that change them (the data folder's, then
a project folder's) and a run's options, what is refused and how it is said, the template the `settings` command writes,
and the values reaching the subtitles, the text and the speakers."""
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from local_transcribe import cue_units, settings, speakers, srt, text, transcript
from local_transcribe.pipeline import render, wording
from local_transcribe.settings import SECTIONS, SettingsError
from local_transcribe.transcript import Word

SHIPPED = Path(settings.__file__).with_name("settings.toml")


def write(path: Path, content: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode("utf-8") if isinstance(content, str) else content)
    return path


def load(tmp_path: Path, user: str | bytes | None = None, project: str | bytes | None = None) -> settings.Chosen:
    """settings.load() of a data folder's file and a project folder's in tmp_path, each left out when None."""
    u, p = tmp_path / "data/settings.toml", tmp_path / "project/settings.toml"
    for path, content in ((u, user), (p, project)):
        if content is not None:
            write(path, content)
    return settings.load(u, p)


def test_the_defaults_are_those_of_the_shipped_file_and_of_the_modules_constants():
    assert settings.flat(settings.DEFAULTS) == {
        "transcribe.language": "auto", "transcribe.model": "auto", "transcribe.prompt": "", "transcribe.speakers": True,
        "speakers.name": "Speaker {letter}", "speakers.nearest_ms": 500, "speakers.join_gap_ms": 2000,
        "speakers.unlabelled_warn_share": 0.02, "speakers.unlabelled_warn_min_words": 20,
        "subtitles.max_line": 42, "subtitles.min_cue_ms": 1000, "subtitles.max_cue_ms": 7000,
        "text.paragraph_pause_ms": 2000, "text.paragraph_max_ms": 60000, "voices.min_speech_ms": 2000,
        "voices.name_min_score": 0.6, "voices.name_min_lead": 0.1, "voices.ask_min_score": 0.5,
        "voices.name_min_speech_ms": 10000, "voices.same_person_min_score": 0.6, "voices.twin_min_score": 0.6,
        "voices.twin_max_overlap_share": 0.1}
    assert (speakers.DISPLAY, speakers.NEAREST_MS, speakers.JOIN_GAP_MS) == ("Speaker {letter}", 500, 2000)
    assert (wording.UNLABELLED_WARN_SHARE, wording.UNLABELLED_WARN_MIN) == (0.02, 20)
    assert (cue_units.MAX_LINE, srt.MAX_LINES) == (42, 2)
    assert (text.PARAGRAPH_PAUSE_MS, text.PARAGRAPH_MAX_MS) == (2000, 60000)
    assert type(settings.DEFAULTS.speakers.unlabelled_warn_share) is float


def test_the_allowed_values():
    allowed = {f"{s}.{k}": f.metadata.get("range", f.metadata.get("choices"))
               for s, keys in SECTIONS.items() for k, f in keys.items()}
    assert allowed == {
        "transcribe.language": ("auto", "fr", "en"), "transcribe.prompt": None, "transcribe.speakers": None,
        "transcribe.model": ("auto", "large-v3", "large-v3-turbo", "large-v3-turbo-q8_0"),
        "speakers.name": None, "speakers.nearest_ms": (0, 5000), "speakers.join_gap_ms": (0, 60000),
        "speakers.unlabelled_warn_share": (0, 1), "speakers.unlabelled_warn_min_words": (0, 1_000_000),
        "subtitles.max_line": (33, 80), "subtitles.min_cue_ms": (0, 30000), "subtitles.max_cue_ms": (1000, 30000),
        "text.paragraph_pause_ms": (0, 3_600_000), "text.paragraph_max_ms": (1000, 3_600_000),
        "voices.min_speech_ms": (1000, 60000), "voices.name_min_score": (0.3, 0.95), "voices.name_min_lead": (0, 0.5),
        "voices.ask_min_score": (0.3, 0.95), "voices.name_min_speech_ms": (2000, 120000),
        "voices.same_person_min_score": (0.3, 0.95), "voices.twin_min_score": (0.3, 0.95),
        "voices.twin_max_overlap_share": (0, 1)}


def test_the_shipped_file_explains_each_setting_and_says_its_range():
    """Or its choices."""
    raw = SHIPPED.read_bytes()  # its line ends are the checkout's
    assert not raw.startswith(b"\xef\xbb\xbf")
    lines = raw.decode("utf-8").splitlines()
    assert lines[0].startswith("# ") and max(len(line) for line in lines) <= 100
    for section, keys in SECTIONS.items():
        for key, f in keys.items():
            at = lines.index(f"{key} = {settings.shown(getattr(getattr(settings.DEFAULTS, section), key))}")
            assert f"[{section}]" in lines[:at] and lines[at + 1] == ""
            above = []
            while lines[at - 1 - len(above)].startswith("# "):
                above.insert(0, lines[at - 1 - len(above)][2:])
            assert len(above) >= 2
            if "range" in f.metadata:
                low, high = f.metadata["range"]
                # Two have a setting for their highest
                high = {"min_cue_ms": "max_cue_ms", "ask_min_score": "name_min_score"}.get(key, high)
                assert " ".join(above).endswith(f"From {low} to {high}.")
            elif "choices" in f.metadata:
                *others, last = (f'"{choice}"' for choice in f.metadata["choices"])
                assert " ".join(above).endswith(f"One of {', '.join(others)} and {last}.")


def test_without_files_every_setting_is_its_default(tmp_path):
    chosen = load(tmp_path)
    assert (chosen.settings, chosen.origins, chosen.changed()) == (settings.DEFAULTS, {}, [])


def test_the_project_folders_file_wins_over_the_data_folders_and_each_value_names_its_file(tmp_path):
    chosen = load(tmp_path, user='[speakers]\njoin_gap_ms = 1000\nname = "Voix {letter}"\n[subtitles]\nmax_line = 36\n',
                  project="[speakers]\njoin_gap_ms = 3000\n[text]\nparagraph_max_ms = 60000\n")
    user, project = tmp_path / "data/settings.toml", tmp_path / "project/settings.toml"
    s = chosen.settings
    assert (s.speakers.join_gap_ms, s.speakers.name, s.subtitles.max_line) == (3000, "Voix {letter}", 36)
    assert s.text == settings.DEFAULTS.text and s.speakers.nearest_ms == 500
    assert chosen.origins == {"speakers.join_gap_ms": project, "speakers.name": user, "subtitles.max_line": user,
                              "text.paragraph_max_ms": project}
    # In the order of the sections and keys; a value set to its default is no change
    assert chosen.changed() == [("speakers.name", "Voix {letter}", user), ("speakers.join_gap_ms", 3000, project),
                                ("subtitles.max_line", 36, user)]


def test_a_runs_options_win_over_the_files_and_one_not_given_leaves_them(tmp_path):
    user = write(tmp_path / "data/settings.toml",
                 '[transcribe]\nlanguage = "fr"\nmodel = "large-v3"\nprompt = "Zorblat"\nspeakers = true\n')
    project = write(tmp_path / "project/settings.toml", "[transcribe]\nspeakers = false\n")
    chosen = settings.load(user, project, options={"language": None, "model": None, "prompt": None, "speakers": None})
    assert chosen.settings.transcribe == settings.Transcribe("fr", "large-v3", "Zorblat", False)
    assert chosen.origins == {"transcribe.language": user, "transcribe.model": user, "transcribe.prompt": user,
                              "transcribe.speakers": project}
    # The defaults, given, win too
    chosen = settings.load(user, project, options={"language": "auto", "model": None, "prompt": "", "speakers": True})
    assert chosen.settings.transcribe == settings.Transcribe("auto", "large-v3", "", True)
    assert chosen.origins == {"transcribe.language": settings.THIS_RUN, "transcribe.model": user,
                              "transcribe.prompt": settings.THIS_RUN, "transcribe.speakers": settings.THIS_RUN}
    assert chosen.changed() == [("transcribe.model", "large-v3", user)]
    with pytest.raises(SettingsError) as e:
        settings.load(user, project, options={"language": "de"})
    assert str(e.value) == 'this run\'s options: transcribe.language = "de": "auto", "fr" or "en" is wanted'


def test_a_prompt_is_kept_in_one_form_and_a_long_text_is_cut_in_the_messages(tmp_path):
    chosen = load(tmp_path, project='[transcribe]\nprompt = """\nZorblat,\n  l\'e\u0301te\u0301 """\n')
    assert chosen.settings.transcribe.prompt == "Zorblat, l'\u00e9t\u00e9"
    assert settings.brief("x" * 60) == f'"{"x" * 60}"' and settings.brief("x" * 61) == f'"{"x" * 57}..."'
    assert settings.brief(10 ** 70) == settings.shown(10 ** 70)
    # Two values that differ are never shown alike
    names = "Zorblat, Quibbix, Trellum, Vexilo, Brimvoxel, Vexmorn, Zorblatine"
    assert settings.told_apart(names, names + ", Grumblax, Quibbixette, Trellumine") == (
        '"...Brimvoxel, Vexmorn, Zorblatine"', '"...Brimvoxel, Vexmorn, Zorblatine, Grumblax, Quibbixette,..."')
    # One shown whole, the other cut before what it has more
    assert settings.told_apart("Quibbix, " * 6 + "Zorb", "Quibbix, " * 6 + "Zorb, Trellum") == (
        '"...uibbix, Quibbix, Quibbix, Zorb"', '"...uibbix, Quibbix, Quibbix, Zorb, Trellum"')
    assert settings.told_apart("x" * 57 + "...", "x" * 61) == (f'"...{"x" * 30}..."', f'"...{"x" * 34}"')
    assert settings.told_apart(names, "Quibbix") == (settings.brief(names), '"Quibbix"')
    assert settings.told_apart(42, 10 ** 70) == ("42", settings.shown(10 ** 70))
    with pytest.raises(SettingsError) as e:
        load(tmp_path, project=f'[transcribe]\nprompt = "{"Zorblat " * 100}"\n')
    assert str(e.value) == (f"{tmp_path / 'project/settings.toml'}: transcribe.prompt = \"{'Zorblat ' * 7}Z...\": it "
                            "is too long for Whisper, which would drop its beginning: remove about 360 of its 799 "
                            "characters (400 tokens, 223 at most)")


def test_the_view_gives_every_setting_its_value_its_file_and_the_values_allowed(tmp_path):
    chosen = load(tmp_path, user="[subtitles]\nmax_line = 36\n", project='[speakers]\nname = "Voix {letter}"\n')
    rows = settings.view(chosen)
    assert [row.name for row in rows] == list(settings.flat(settings.DEFAULTS))
    shown = {row.name: (row.value, row.origin, row.range) for row in rows}
    assert {row.name: row.choices for row in rows if row.choices} == {
        "transcribe.language": ("auto", "fr", "en"),
        "transcribe.model": ("auto", "large-v3", "large-v3-turbo", "large-v3-turbo-q8_0")}
    assert shown["subtitles.max_line"] == (36, tmp_path / "data/settings.toml", (33, 80))
    assert shown["speakers.name"] == ("Voix {letter}", tmp_path / "project/settings.toml", None)
    assert shown["voices.name_min_score"] == (0.6, None, (0.3, 0.95))
    assert [row.origin for row in rows].count(None) == len(rows) - 2


def test_a_bom_crlf_line_ends_and_empty_sections_are_read(tmp_path):
    raw = "\ufeff# Notepad's\r\n[speakers]\r\nname = \"Intervenant {letter}\"\r\n[text]\r\n".encode("utf-8")
    chosen = load(tmp_path, project=raw)
    assert chosen.settings.speakers.name == "Intervenant {letter}" and list(chosen.origins) == ["speakers.name"]


@pytest.mark.parametrize("content, message", [
    ("[speakers]\nname = \"Invité {letter}\"\n".encode("cp1252"), "line 2 is not UTF-8 text: save the file as UTF-8"),
    ("[speakers]\nname = Speaker\n", "Invalid value (at line 2, column 8); text goes in double quotes, numbers "
                                     "without them"),
    ("[speakers]\njoin_gap_ms = 1000\njoin_gap_ms = 2000\n", "Cannot overwrite a value (at line 3, column 19)"),
    ("join_gap_ms = 1000\n[speakers]\n", "join_gap_ms = 1000 is outside a section: it goes under [speakers]"),
    ("colour = 1\n", "colour = 1 is outside a section: it goes under one of [transcribe], [speakers], [subtitles], "
                     "[text] and [voices]"),
    ("[speaker]\nname = \"A {letter}\"\n", "unknown section [speaker]: the sections are [transcribe], [speakers], "
                                           "[subtitles], [text], [voices] and [spellings]"),
    ("[subtitles]\nmax_lines = 2\n", "unknown setting max_lines in [subtitles]: the settings of [subtitles] are "
                                     "max_line, min_cue_ms and max_cue_ms"),
    ("[speakers]\nmax_line = 30\n", "unknown setting max_line in [speakers] (max_line goes under [subtitles]): the "
                                    "settings of [speakers] are name, nearest_ms, join_gap_ms, unlabelled_warn_share "
                                    "and unlabelled_warn_min_words"),
    ("[speakers.extra]\n", "unknown setting extra in [speakers]"),
    ("[speakers]\njoin_gap_ms = true\n", "speakers.join_gap_ms = true: a whole number of milliseconds from 0 to 60000 "
                                         "is wanted"),
    ("[speakers]\njoin_gap_ms = 2000.0\n", "speakers.join_gap_ms = 2000.0: a whole number of milliseconds"),
    ("[speakers]\njoin_gap_ms = \"2000\"\n", 'speakers.join_gap_ms = "2000": a whole number of milliseconds'),
    ("[speakers]\njoin_gap_ms = {a = 1}\n", "speakers.join_gap_ms = a table: a whole number of milliseconds from 0 to "
                                            "60000 is wanted"),
    ("[subtitles]\nmax_line = 32.5\n", "subtitles.max_line = 32.5: a whole number from 33 to 80 is wanted"),
    ("[speakers]\nunlabelled_warn_share = false\n", "speakers.unlabelled_warn_share = false: a number from 0 to 1 is "
                                                    "wanted"),
    ("[speakers]\nunlabelled_warn_share = nan\n", "speakers.unlabelled_warn_share = nan: a number from 0 to 1"),
    ("[speakers]\nunlabelled_warn_share = inf\n", "speakers.unlabelled_warn_share = inf: a number from 0 to 1"),
    ("[speakers]\nname = 5\n", 'speakers.name = 5: text in double quotes is wanted, with {letter} in it once, such '
                               'as "Speaker {letter}"'),
    ("[speakers]\nname = [\"A {letter}\"]\n", "speakers.name = an array: text in double quotes"),
    ("speakers = false\n", "speakers = false is outside a section: it goes under [transcribe]"),
    ("[transcribe]\nlanguage = \"french\"\n", 'transcribe.language = "french": "auto", "fr" or "en" is wanted'),
    ("[transcribe]\nmodel = 3\n", 'transcribe.model = 3: "auto", "large-v3", "large-v3-turbo" or "large-v3-turbo-q8_0" '
                                  "is wanted"),
    ("[transcribe]\nprompt = [\"Zorblat\"]\n", "transcribe.prompt = an array: text in double quotes is wanted, such as "
                                              '"Zorblat, Quibbix, Trellum"'),
    ("[transcribe]\nspeakers = \"false\"\n", 'transcribe.speakers = "false": true or false is wanted, without quotes'),
    ("[transcribe]\nspeakers = 0\n", "transcribe.speakers = 0: true or false is wanted, without quotes"),
])
def test_a_file_that_cannot_be_used_is_refused_with_its_path_the_setting_and_what_is_allowed(tmp_path, content,
                                                                                               message):
    with pytest.raises(SettingsError) as e:
        load(tmp_path, project=content)
    assert str(e.value).startswith(f"{tmp_path / 'project/settings.toml'}: ")
    assert message in str(e.value)
    assert isinstance(e.value, ValueError)  # the command line's "error: ..." and exit 1


def numeric():
    return [(s, k, f.type, *f.metadata["range"]) for s, keys in SECTIONS.items() for k, f in keys.items()
            if "range" in f.metadata]


@pytest.mark.parametrize("section, key, kind, low, high", numeric())
def test_each_number_is_taken_at_its_bounds_and_refused_beyond(tmp_path, section, key, kind, low, high):
    for value in (low, high):
        # min_cue_ms is at most max_cue_ms, the name half a line, and the ask floor at most the naming score: room is
        # made for them
        extra = {"min_cue_ms": "max_cue_ms = 30000\n", "max_line": '[speakers]\nname = "{letter}"\n',
                 "ask_min_score": "name_min_score = 0.95\n", "name_min_score": "ask_min_score = 0.3\n"}.get(key, "")
        chosen = load(tmp_path, project=f"[{section}]\n{key} = {value}\n{extra}")
        assert getattr(getattr(chosen.settings, section), key) == value
        assert type(getattr(getattr(chosen.settings, section), key)) is kind
    step = 1 if kind is int else 0.01
    for value in (low - step, high + step):
        with pytest.raises(SettingsError, match=f"{section}.{key} = {value}: .* from {low} to {high} is wanted"):
            load(tmp_path, project=f"[{section}]\n{key} = {value}\n")


@pytest.mark.parametrize("name", ["Intervenant {letter}", "{letter}", "Voix\u00a0{letter}", "{letter} (%s)",
                                  "Speaker {letter} é", "Intervenant {letter} "])
def test_a_name_with_its_letter_once_is_taken(tmp_path, name):
    assert load(tmp_path, project=f"[speakers]\nname = {json.dumps(name)}\n").settings.speakers.name == name


BRACES = "{letter} must be in it once, where the speaker's letter goes, and no other { or }"
BREAK = "no line break or control character may be in it"
SPACE = "it may not start with a space: a subtitle line would start with it"


@pytest.mark.parametrize("name, shown, error", [
    ("Speaker", '"Speaker"', BRACES),
    ("{letter} {letter}", '"{letter} {letter}"', BRACES),
    ("Speaker {Letter}", '"Speaker {Letter}"', BRACES),
    ("Speaker {letter} {0}", '"Speaker {letter} {0}"', BRACES),
    ("Speaker {letter}}", '"Speaker {letter}}"', BRACES),
    ("Speaker {letter} {", '"Speaker {letter} {"', BRACES),
    ("Speaker\n{letter}", '"Speaker\\n{letter}"', BREAK),
    ("Speaker\t{letter}", '"Speaker\\t{letter}"', BREAK),
    ("\t{letter}", '"\\t{letter}"', BREAK),  # a control character first is one too
    ("Speaker\u2028{letter}", '"Speaker\\u2028{letter}"', BREAK),
    ("Speaker\u2029{letter}", '"Speaker\\u2029{letter}"', BREAK),
    ("Speaker\x85{letter}", '"Speaker\\u0085{letter}"', BREAK),
    (" {letter}", '" {letter}"', SPACE),
    ("\u00a0Speaker {letter}", '"\u00a0Speaker {letter}"', SPACE),
])
def test_a_name_without_its_letter_once_with_a_control_character_or_a_space_first_is_refused(tmp_path, name, shown,
                                                                                               error):
    with pytest.raises(SettingsError) as e:
        load(tmp_path, project=f"[speakers]\nname = {json.dumps(name)}\n")
    assert str(e.value) == f"{tmp_path / 'project/settings.toml'}: speakers.name = {shown}: {error}"


def test_the_name_takes_half_a_line_at_most_and_the_files_involved_are_named(tmp_path):
    user, project = tmp_path / "data/settings.toml", tmp_path / "project/settings.toml"
    # 14 characters with its letter, and ": ": half of 33
    long_name = '[speakers]\nname = "Intervenante {letter}"\n'
    assert load(tmp_path, user=long_name, project="[subtitles]\nmax_line = 33\n").settings.subtitles.max_line == 33
    with pytest.raises(SettingsError) as e:
        load(tmp_path, user='[speakers]\nname = "Intervenantes {letter}"\n', project="[subtitles]\nmax_line = 33\n")
    assert str(e.value) == (f'{user} and {project}: speakers.name = "Intervenantes {{letter}}" with subtitles.max_line '
                            "= 33: with its letter the name may have 14 characters at most (with \": \" after it, "
                            "half a line), it has 15")
    # A name set by a file, at the default width: that file alone is named
    (tmp_path / "data/settings.toml").unlink()
    write(project, "[speakers]\nname = \"Speaker {letter} the second\"\n")  # 20 characters, at 42
    with pytest.raises(SettingsError, match=f"^{re.escape(str(project))}: speakers.name"):
        settings.load(user, project)
    # A file that sets both is named once
    write(project, '[speakers]\nname = "Intervenantes {letter}"\n[subtitles]\nmax_line = 33\n')
    with pytest.raises(SettingsError, match=f"^{re.escape(str(project))}: speakers.name"):
        settings.load(user, project)


def test_the_files_are_checked_together_once_merged_not_each_alone(tmp_path):
    # Alone, each data folder's file would be refused: the project folder's changes the default it clashes with
    chosen = load(tmp_path, user="[subtitles]\nmin_cue_ms = 8000\n", project="[subtitles]\nmax_cue_ms = 9000\n")
    assert (chosen.settings.subtitles.min_cue_ms, chosen.settings.subtitles.max_cue_ms) == (8000, 9000)
    chosen = load(tmp_path, user='[speakers]\nname = "Speaker {letter} the second"\n',  # 20 characters: from 44
                  project="[subtitles]\nmax_line = 44\n")
    assert (chosen.settings.speakers.name, chosen.settings.subtitles.max_line) == ("Speaker {letter} the second", 44)


def test_the_shortest_subtitle_may_not_be_longer_than_the_longest(tmp_path):
    user, project = tmp_path / "data/settings.toml", tmp_path / "project/settings.toml"
    chosen = load(tmp_path, user="[subtitles]\nmin_cue_ms = 5000\n", project="[subtitles]\nmax_cue_ms = 5000\n")
    assert (chosen.settings.subtitles.min_cue_ms, chosen.settings.subtitles.max_cue_ms) == (5000, 5000)
    with pytest.raises(SettingsError) as e:
        load(tmp_path, user="[subtitles]\nmin_cue_ms = 5000\n", project="[subtitles]\nmax_cue_ms = 4999\n")
    assert str(e.value) == (f"{user} and {project}: subtitles.min_cue_ms = 5000 is more than subtitles.max_cue_ms = "
                            "4999: it may be 4999 at most")


def test_the_ask_floor_may_not_be_above_the_naming_score(tmp_path):
    user, project = tmp_path / "data/settings.toml", tmp_path / "project/settings.toml"
    chosen = load(tmp_path, user="[voices]\nask_min_score = 0.7\n", project="[voices]\nname_min_score = 0.7\n")
    assert (chosen.settings.voices.ask_min_score, chosen.settings.voices.name_min_score) == (0.7, 0.7)
    with pytest.raises(SettingsError) as e:
        load(tmp_path, user="[voices]\nask_min_score = 0.7\n", project="[voices]\nname_min_score = 0.65\n")
    assert str(e.value) == (f"{user} and {project}: voices.ask_min_score = 0.7 is more than voices.name_min_score = "
                            "0.65: it may be 0.65 at most")
    # Set alone, against the other's default: that file alone is named
    user.unlink()
    with pytest.raises(SettingsError, match=f"^{re.escape(str(project))}: voices.ask_min_score = 0.5 is more than "
                                            "voices.name_min_score = 0.45"):
        load(tmp_path, project="[voices]\nname_min_score = 0.45\n")


def test_a_refused_data_folders_file_is_refused_whatever_the_project_folders_says(tmp_path):
    with pytest.raises(SettingsError, match=f"^{re.escape(str(tmp_path / 'data/settings.toml'))}: "):
        load(tmp_path, user="[speakers]\nnearest_ms = -1\n", project="[speakers]\nnearest_ms = 100\n")


def uncommented(template: str, key: str, value: str) -> str:
    line = next(line for line in template.splitlines() if line.startswith(f"# {key} = "))
    return template.replace(line + "\n", f"{key} = {value}\n")


OTHER = {"language": '"fr"', "model": '"large-v3"', "prompt": '"Zorblat"', "speakers": "false",
         "name": '"Voix {letter}"', "unlabelled_warn_share": "0.5", "max_line": "60", "min_cue_ms": "700",
         "name_min_score": "0.7", "name_min_lead": "0.2", "ask_min_score": "0.55", "name_min_speech_ms": "20000",
         "same_person_min_score": "0.7", "twin_min_score": "0.7", "twin_max_overlap_share": "0.2"}


@pytest.mark.parametrize("which", [settings.EVERY, settings.PROFILE, settings.VIDEO])
def test_the_template_changes_nothing_until_a_line_is_uncommented_and_then_only_that_setting(tmp_path, which):
    template = settings.template(which)
    chosen = load(tmp_path, project=template)
    assert (chosen.settings, chosen.origins) == (settings.DEFAULTS, {})
    path = tmp_path / "project/settings.toml"
    for section, keys in SECTIONS.items():
        for key in keys:
            name = f"{section}.{key}"
            default = settings.shown(settings.flat(settings.DEFAULTS)[name])
            assert f"\n# {key} = {default}\n" in template
            chosen = load(tmp_path, project=uncommented(template, key, default))
            assert (chosen.settings, chosen.origins, chosen.changed()) == (settings.DEFAULTS, {name: path}, [])
            value = OTHER.get(key, "1000")
            chosen = load(tmp_path, project=uncommented(template, key, value))
            changed = [(n, settings.shown(v)) for n, v, _ in chosen.changed()]
            assert changed == [(name, value)] and chosen.origins == {name: path}


def test_the_template_keeps_every_explanation_under_a_header_that_says_which_file_it_is():
    shipped = SHIPPED.read_text(encoding="utf-8")
    body = shipped[shipped.index("\n[") + 1:]
    every = "A value set here applies to every video, unless its profile or its project folder sets it too."
    one = "A value set here applies to this video only, over its profile and the data folder's settings.toml."
    kind = ("The command `transcribe VIDEO --profile NAME` takes the values set here, and the video's\n# project "
            "keeps them as they are then: after a change here, give --profile again to a video that is\n# to take it. "
            "Set what you know of these videos, and what you want of them:")
    for which, subject, scope in ((settings.EVERY, "every video: the data folder's settings.toml", every),
                                  (settings.PROFILE, "a kind of video: a profile, whose name is this file's", kind),
                                  (settings.VIDEO, "one video: the settings.toml of its project folder", one)):
        template = settings.template(which)
        assert template.startswith(f"# local-transcribe settings for {subject}.\n# {scope}\n#\n")
        assert [other for other in (every, kind, one) if other in template] == [scope]
        # The package's own header, which says not to edit its file, is left out
        assert shipped.splitlines()[0] not in template.splitlines()
        header = template[:template.index("\n[") + 1]
        assert "this version's default" in header and 'remove the "# " before its line and edit its value' in header
        assert ("then the data folder's settings.toml (every video), then the\n# video's profile, then the project "
                "folder's settings.toml (that video), then the options of\n# `transcribe`") in header
        # A plain run takes the project's copy of a profile, not what its file says by now
        assert ("The next run of a video writes its subtitles" in header) == (which != settings.PROFILE)
        assert ("The next run with --profile NAME writes a video's" in header) == (which == settings.PROFILE)
        # A command is told without the program's name, which is no command in a bundle: it is not on the PATH
        assert "The command `settings VIDEO` shows" in header and "`local-transcribe" not in template
        assert re.sub(r"(?m)^# (\w+ = )", r"\1", template[len(header):]) == body
        assert max(len(line) for line in template.splitlines()) <= 100


def test_create_writes_the_template_once_with_its_folders(tmp_path):
    path = tmp_path / "a/b/settings.toml"
    assert settings.create(path, settings.VIDEO) is True
    assert path.read_bytes() == settings.template(settings.VIDEO).encode("utf-8")
    path.write_text("[speakers]\n", encoding="utf-8")
    assert settings.create(path, settings.EVERY) is False and path.read_text(encoding="utf-8") == "[speakers]\n"


def test_create_leaves_no_half_written_file(tmp_path, monkeypatch):
    def full_disk(which):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(settings, "template", full_disk)
    path = tmp_path / "settings.toml"
    with pytest.raises(OSError):
        settings.create(path, settings.EVERY)
    assert not path.exists()  # the next `settings` writes it, instead of keeping an empty file as the user's


def test_a_settings_file_that_cannot_be_read_is_an_error_not_a_missing_file(tmp_path):
    (tmp_path / "project/settings.toml").mkdir(parents=True)  # read, a folder gives an OSError, as a locked file does
    with pytest.raises(OSError):
        load(tmp_path)


@pytest.mark.parametrize("value, shown", [(True, "true"), (2000, "2000"), (0.02, "0.02"), ('Voix "{letter}"\\',
                                                                                         '"Voix \\"{letter}\\"\\\\"'),
                                         ("Invité {letter}", '"Invité {letter}"'), ("a\x7fb", '"a\\u007fb"'),
                                         ("a\u2029b", '"a\\u2029b"'), ({"a": 1}, "a table")])
def test_values_are_shown_as_a_settings_file_writes_them(value, shown):
    assert settings.shown(value) == shown


# The values reach every output: with them given, no function reads the modules' constants


def two_speakers():
    """Words and diarization.json turns where each setting shows: speaker_1's long sentence, a word 305 ms past its
    turn and another 1 s after that one, then speaker_2's sentences, 400 ms apart, and one 1.2 s after them."""
    said = list(zip(range(0, 2700, 300), "Nous partirons demain matin vers huit heures très précises.".split()))
    said += [(3300, "Oui."), (4300, "Bon."), (8000, "Très"), (8400, "bien."), (8800, "Merci."), (9200, "Je"),
             (9500, "viendrai"), (9800, "aussi."), (11000, "Au"), (11300, "revoir.")]
    words = [Word(f" {w}", t, t, 0.9) for t, w in said]
    exclusive = {"speaker_1": [[0.0, 3.0]], "speaker_2": [[8.0, 12.0]]}
    return words, {"exclusive_diarization": exclusive, "diarization": exclusive}


def outputs(values: settings.Settings) -> tuple:
    """What transcribe_video makes of two_speakers() under `values`: _said(), the subtitles, the text, the warning."""
    words, content = two_speakers()
    said = render._said(words, content, values)
    return (said, srt.cues(words, said.sentences, said.names, values.subtitles),
            text.render(said.sentences, said.names, values.text.paragraph_pause_ms, values.text.paragraph_max_ms),
            wording.unlabelled_warning(said.labels, values.speakers.unlabelled_warn_share,
                                       values.speakers.unlabelled_warn_min_words))


def observed(values: settings.Settings) -> dict:
    said, cues, plain, warning = outputs(values)
    return {"names": sorted(set(said.names) - {None}), **{k: said.attachment.counts[k] for k in ("nearest", "joined",
                                                                                                 "unlabelled")},
            "widest": max(len(line) for c in cues for line in c.lines), "cues": len(cues),
            "shortest": min(c.end_ms - c.start_ms for c in cues), "paragraphs": plain.count("\n\n") + 1,
            "warned": warning is not None}


# The subtitles' shortest is " Merci.", which the next cue ends; the text has one paragraph per speaker
DEFAULT = {"names": ["Speaker A", "Speaker B"], "nearest": 1, "joined": 1, "unlabelled": 0, "widest": 37, "cues": 7,
           "shortest": 400, "paragraphs": 2, "warned": False}


@pytest.mark.parametrize("section, key, value, change", [
    ("speakers", "name", "Voix {letter}", {"names": ["Voix A", "Voix B"], "widest": 35}),
    ("speakers", "nearest_ms", 200, {"nearest": 0, "joined": 2}),  # " Oui." is joined instead
    ("speakers", "join_gap_ms", 999, {"joined": 0, "unlabelled": 1, "paragraphs": 3}),
    ("subtitles", "max_line", 33, {"widest": 32, "cues": 8}),
    ("subtitles", "min_cue_ms", 100, {"shortest": 100}),
    ("subtitles", "max_cue_ms", 1000, {"widest": 38, "cues": 9}),
    ("text", "paragraph_pause_ms", 1000, {"paragraphs": 4}),
    ("text", "paragraph_max_ms", 1000, {"paragraphs": 6}),
])
def test_each_setting_alone_changes_what_it_shapes(section, key, value, change):
    assert observed(settings.DEFAULTS) == DEFAULT
    values = replace(settings.DEFAULTS, **{section: replace(getattr(settings.DEFAULTS, section), **{key: value})})
    assert observed(values) == {**DEFAULT, **change}


def test_the_unlabelled_warning_takes_its_share_and_minimum():
    labels = ["speaker_1"] * 7 + [None] * 3
    assert wording.unlabelled_warning(labels) is None  # 3 words, under 20
    assert wording.unlabelled_warning(labels, 0.3, 3) == (
        "3 words (30.0%) have no speaker: nemo-speech found none at or near them")
    assert wording.unlabelled_warning(labels, 0.31, 3) is None and wording.unlabelled_warning(labels, 0.3, 4) is None


CHANGED = settings.Settings(
    settings.DEFAULTS.transcribe,
    settings.Speakers("Voix {letter}", nearest_ms=200, join_gap_ms=0, unlabelled_warn_share=0.1,
                      unlabelled_warn_min_words=1),
    settings.Subtitles(max_line=33, min_cue_ms=100, max_cue_ms=2000),
    settings.Text(paragraph_pause_ms=1000, paragraph_max_ms=1000),
    replace(settings.DEFAULTS.voices, min_speech_ms=1000))


def test_given_settings_no_function_reads_the_modules_constants(monkeypatch):
    before = [outputs(values) for values in (settings.DEFAULTS, CHANGED)]
    assert before[0] != before[1]
    for module, names in ((cue_units, ("MAX_LINE",)), (speakers, ("NEAREST_MS", "JOIN_GAP_MS")),
                          (text, ("PARAGRAPH_PAUSE_MS", "PARAGRAPH_MAX_MS")),
                          (wording, ("UNLABELLED_WARN_SHARE", "UNLABELLED_WARN_MIN"))):
        for name in names:
            monkeypatch.setattr(module, name, 3)
    monkeypatch.setattr(speakers, "DISPLAY", "Nobody {letter}")
    assert [outputs(values) for values in (settings.DEFAULTS, CHANGED)] == before


def test_the_unlabelled_warning_needs_a_word_without_a_speaker_whatever_its_minimum():
    assert wording.unlabelled_warning([], 0, 0) is None
    assert wording.unlabelled_warning(["speaker_1"] * 5, 0, 0) is None
    assert wording.unlabelled_warning(["speaker_1", None], 0.5, 1) == (
        "1 word (50.0%) has no speaker: nemo-speech found none at or near them")
    assert wording.unlabelled_warning(["speaker_1", None], 0.51, 1) is None
    assert wording.unlabelled_warning(["speaker_1"] * 3 + [None] * 2, 0.1, 3) is None


def test_with_no_shortest_time_a_cue_still_lasts_a_millisecond():
    words = [Word(" Oui.", 1000, 1000, 1.0), Word(" Non.", 1000, 900, 1.0)]
    layout = replace(settings.DEFAULTS.subtitles, min_cue_ms=0)
    cues = srt.cues(words, transcript.sentences(words), layout=layout)
    assert [(c.start_ms, c.end_ms) for c in cues] == [(1000, 1001), (1001, 1002)]


def notes_then_a_word() -> tuple[list[Word], dict]:
    """Twenty " ♪" in speaker_1's turn, then " Bonjour." in speaker_2's. The notes make 39 characters: at a width of 33
    they are cut after 17, and the last three go with " Bonjour."; at 42 they stay together, and " Bonjour." alone."""
    words = [Word(" ♪", 100 * i, 100 * i + 100, 0.9) for i in range(20)] + [Word(" Bonjour.", 2300, 2800, 0.9)]
    exclusive = {"speaker_1": [[0.0, 2.2]], "speaker_2": [[2.3, 4.0]]}
    return words, {"exclusive_diarization": exclusive, "diarization": exclusive}


def with_width(width: int) -> settings.Settings:
    return replace(settings.DEFAULTS, subtitles=replace(settings.DEFAULTS.subtitles, max_line=width))


def test_the_speakers_are_grouped_at_the_subtitles_width():
    words, content = notes_then_a_word()
    exclusive = content["exclusive_diarization"]
    said = render._said(words, content, with_width(33))
    assert said.labels == speakers.attach(words, exclusive, exclusive, width=33).labels
    # The last three notes share " Bonjour."'s speaker: a speaker change at 33 falls where srt.cues() may cut
    assert said.labels == ["speaker_1"] * 17 + ["speaker_2"] * 4
    assert render._said(words, content, with_width(42)).labels == ["speaker_1"] * 20 + ["speaker_2"]


def test_a_run_without_letters_is_cut_at_the_layouts_width():
    words, _ = notes_then_a_word()
    cues = srt.cues(words, transcript.sentences(words), layout=with_width(33).subtitles)
    assert [c.lines for c in cues] == [[" ".join(["♪"] * 17), "♪ ♪ ♪ Bonjour."]]


def test_what_a_cut_carries_over_is_checked_against_the_layouts_longest_cue():
    words = [Word(" Oui,", 0, 100, 0.9), Word(" bon", 100, 200, 0.9), Word(" alors", 200, 300, 0.9),
             Word(" voilà.", 3200, 3300, 0.9)]
    layout = replace(settings.DEFAULTS.subtitles, max_cue_ms=3000)
    cues = srt.cues(words, transcript.sentences(words), layout=layout)
    # Cut after the comma, " bon alors" would last 3.2 s with " voilà.": it goes alone
    assert [(c.start_ms, c.end_ms, c.lines) for c in cues] == [(0, 100, ["Oui,"]), (100, 1100, ["bon alors"]),
                                                              (3200, 4200, ["voilà."])]


def test_a_word_longer_than_the_layouts_longest_cue_is_cut_short():
    words = [Word(" Bonjour.", 0, 3000, 0.9)]
    cues = srt.cues(words, transcript.sentences(words), layout=replace(settings.DEFAULTS.subtitles, max_cue_ms=1000))
    assert [(c.start_ms, c.end_ms) for c in cues] == [(0, 1000)]


def test_set_in_writes_every_kind_of_value_so_that_a_file_reads_it_back(tmp_path):
    values = {"transcribe": {"language": "fr", "prompt": 'Zorblat "the Quick", Trellum Ézquiv, C:\\Quibbix',
                             "speakers": False},
              "speakers": {"name": 'Voix "{letter}"', "unlabelled_warn_share": 0.5},
              "subtitles": {"max_line": 80}, "voices": {"name_min_lead": 0, "twin_max_overlap_share": 1.0}}
    template = settings.template(settings.EVERY)
    text = settings.set_in(template, settings.profile("p", values).values)
    chosen = settings.load(write(tmp_path / "settings.toml", text))
    assert {name: chosen.origins[name] for name in chosen.origins} == {
        f"{section}.{key}": tmp_path / "settings.toml" for section, table in values.items() for key in table}
    assert [(name, value) for name, value, _ in chosen.changed()] == [
        (f"{section}.{key}", value) for section, table in values.items() for key, value in table.items()]
    # A setting written, then left out, is back at the default the template shows; and so is the file
    assert settings.set_in(text, {}) == template
    assert settings.set_in(template, {}) == template


def test_set_in_gives_none_for_a_file_that_would_not_read_back_as_the_values():
    wanted = settings.profile("p", {"subtitles": {"max_line": 40}}).values
    assert settings.set_in("[subtitles]\n# max_line = 42\n", wanted) == "[subtitles]\nmax_line = 40\n"
    # A setting on two lines is written on the first, and the other is commented out
    assert settings.set_in("[subtitles]\n# max_line = 42\nmax_line = 50\n", wanted) == (
        "[subtitles]\nmax_line = 40\n# max_line = 42\n")
    for text in ("", "[text]\n# max_line = 42\n", "# max_line = 42\n", "[subtitles\n",
                 '[subtitles]\n# max_line = 42\n[transcribe]\nprompt = """\nZorblat"""\n'):
        assert settings.set_in(text, wanted) is None, text
    # Checked first, a whole number given where any number goes is written as the settings hold it
    lead = settings.profile("p", {"voices": {"name_min_lead": 0}}).values
    assert settings.set_in("[voices]\n# name_min_lead = 0.1\n", lead) == "[voices]\nname_min_lead = 0.0\n"


LIST = '[spellings]\n"Trellem" = "Trellum"\n"Quibix" = "Quibbix"\n"le van" = "levain"\n'


def test_the_spelling_lists_of_the_files_add_up_and_a_later_file_changes_an_entry_or_takes_it_back(tmp_path):
    chosen = load(tmp_path, user=LIST, project='[subtitles]\nmax_line = 36\n[spellings]\n"Quibix" = "Quibbyx"\n'
                                               '"Zorblatt" = "Zorblat"\n"le van" = "le van"\n')
    user, project = tmp_path / "data/settings.toml", tmp_path / "project/settings.toml"
    assert chosen.settings.spellings == {"Trellem": "Trellum", "Quibix": "Quibbyx", "le van": "le van",
                                         "Zorblatt": "Zorblat"}
    assert settings.spellings(chosen) == [("Trellem", "Trellum", user), ("Quibix", "Quibbyx", project),
                                          ("le van", "le van", project), ("Zorblatt", "Zorblat", project)]
    # The list is no setting: its keys are the user's
    assert chosen.changed() == [("subtitles.max_line", 36, project)]
    assert [row.name for row in settings.view(chosen)] == list(settings.flat(settings.DEFAULTS))
    assert settings.recorded(chosen.settings)["spellings"] == chosen.settings.spellings
    # Without an entry, a project.json says nothing of it: one made before there was a list stays as it is
    assert settings.DEFAULTS.spellings == {} and "spellings" not in settings.recorded(settings.DEFAULTS)
    assert "spellings" not in settings.recorded(load(tmp_path, user="[spellings]\n", project="").settings)


def test_a_form_is_read_in_one_form_whatever_its_spaces_and_the_form_of_its_accents(tmp_path):
    chosen = load(tmp_path, user='[spellings]\n" le  van\\t" = " le\\nvain "\n"e\u0301te\u0301" = "E\u0301te\u0301"\n'
                                 'Trellem = "Trellum"\n')
    assert chosen.settings.spellings == {"le van": "le vain", "été": "Été", "Trellem": "Trellum"}


@pytest.mark.parametrize("content, message", [
    ('[spellings]\n"Trellem" = 5\n', '[spellings] "Trellem" = 5: text in double quotes is wanted, the form to write'),
    ('[spellings]\n"Trellem" = ["Trellum"]\n', '[spellings] "Trellem" = an array: text in double quotes is wanted'),
    ('[spellings]\nSt.Zorblat = "Saint-Zorblat"\n', '[spellings] St: a form heard with a dot or a space in it goes in '
                                                    'double quotes, as "St. Zorblat" = "Saint-Zorblat"'),
    ('[spellings]\nle van = "levain"\n', "(at line 2, column 4); text goes in double quotes, numbers without them"),
    ('[spellings]\n"" = "Trellum"\n', '[spellings] "" = "Trellum": the form heard: nothing is between the quotes'),
    ('[spellings]\n"..." = "Trellum"\n', '[spellings] "..." = "Trellum": the form heard: it holds no letter and no '
                                         "digit"),
    ('[spellings]\n"Trellem" = " "\n', '[spellings] "Trellem" = "": the form to write: nothing is between the quotes'),
    ('[spellings]\n"Dr" = "Dr."\n', '[spellings] "Dr" = "Dr.": the form to write may not end with . ? ! or …: the mark '
                                    "after the form heard is kept as it is"),
    (f'[spellings]\n"{"x" * 101}" = "Trellum"\n', f'[spellings] "{"x" * 57}..." = "Trellum": the form heard has 101 '
                                                  "characters: it may have 100 at most"),
    ('spellings = "Trellum"\n', 'spellings = "Trellum" is outside a section: it goes under one of [transcribe]'),
    ('[spellings]\nmax_line = 40\n', "[spellings] max_line = 40: max_line is a setting, and goes under [subtitles]"),
    ('[spellings]\n"name" = "nom"\n', '[spellings] name = "nom": name is a setting, and goes under [speakers]'),
])
def test_a_spelling_list_that_cannot_be_used_is_refused_with_its_path_and_its_entry(tmp_path, content, message):
    with pytest.raises(SettingsError) as e:
        load(tmp_path, project=content)
    assert str(e.value).startswith(f"{tmp_path / 'project/settings.toml'}: ")
    assert message in str(e.value)


@pytest.mark.parametrize("which", [settings.EVERY, settings.VIDEO])
def test_a_setting_added_at_the_end_of_a_template_is_told_where_it_goes(tmp_path, which):
    """The template ends with the spelling list, where text is a correction: `name = "..."` there would set nothing, and
    write the word "name" another way in what was said."""
    for line, home in (("max_line = 40", "subtitles"), ('name = "Intervenant {letter}"', "speakers"),
                       ('language = "fr"', "transcribe"), ("speakers = false", "transcribe")):
        with pytest.raises(SettingsError) as e:
            load(tmp_path, project=settings.template(which) + line + "\n")
        key = line.split(" = ")[0]
        assert str(e.value).endswith(f"[spellings] {line}: {key} is a setting, and goes under [{home}]; the spelling "
                                     f"list cannot correct the word {key}")


def test_a_form_to_write_takes_half_a_line_at_most_unless_it_takes_an_entry_back(tmp_path):
    user, project = tmp_path / "data/settings.toml", tmp_path / "project/settings.toml"
    half, more = "Trellum-Zorblat-Quibb", "Trellum-Zorblat-Quibbi"  # 21 characters, half of 42, and 22
    assert load(tmp_path, user=f'[spellings]\n"TZQ" = "{half}"\n').settings.spellings == {"TZQ": half}
    with pytest.raises(SettingsError) as e:
        load(tmp_path, user=f'[spellings]\n"TZQ" = "{more}"\n')
    assert str(e.value) == (f'{user}: [spellings] "TZQ" = "{more}" with subtitles.max_line = 42: the form to write '
                            "may have 21 characters at most (half a line), it has 22")
    # A width set by another file: both are named
    with pytest.raises(SettingsError) as e:
        load(tmp_path, user=f'[spellings]\n"TZQ" = "{half}"\n', project="[subtitles]\nmax_line = 33\n")
    assert str(e.value) == (f'{user} and {project}: [spellings] "TZQ" = "{half}" with subtitles.max_line = 33: the '
                            "form to write may have 16 characters at most (half a line), it has 21")
    # Written as it is heard, a form is not written at all: it takes back an entry, however long
    back = load(tmp_path, user=f'[spellings]\n"{more}" = "TZQ"\n', project=f'[spellings]\n"{more}" = "{more}"\n')
    assert settings.spellings(back) == [(more, more, project)]


@pytest.mark.parametrize("which", [settings.EVERY, settings.PROFILE, settings.VIDEO])
def test_the_template_explains_the_spelling_list_and_holds_no_entry(tmp_path, which):
    template = settings.template(which)
    assert load(tmp_path, project=template).settings.spellings == {}
    explained = template[template.index("\n[spellings]\n"):]
    assert '\n#   "Trellem" = "Trellum"\n' in explained and "There is no entry by default.\n" in explained
    # An example with its "#   " taken away is an entry
    chosen = load(tmp_path, project=template.replace('#   "le van" = "levain"', '"le van" = "levain"'))
    assert chosen.settings.spellings == {"le van": "levain"} and chosen.changed() == []


def test_spelt_writes_an_entry_after_the_explanation_then_after_the_last_one_and_takes_it_out_again():
    template = settings.template(settings.VIDEO)
    last = "# as it is heard: \"Trellem\" = \"Trellem\". There is no entry by default.\n"
    assert template.count(last + "\n# Not here, on purpose:\n") == 1
    one = settings.spelt(template, "Trellem", "Trellum")
    assert one == template.replace(last, last + '\n"Trellem" = "Trellum"\n')
    two = settings.spelt(one, 'le "van"', "C:\\levain")
    assert two == template.replace(last, last + '\n"Trellem" = "Trellum"\n"le \\"van\\"" = "C:\\\\levain"\n')
    changed = settings.spelt(two, "Trellem", "Trélum")
    assert changed == template.replace(last, last + '\n"Trellem" = "Trélum"\n"le \\"van\\"" = "C:\\\\levain"\n')
    assert settings.spelt(changed, "Trellem", "Trélum") == changed
    assert settings.spelt(two, 'le "van"', None) == one
    # The last one taken out, the file is as it was; and so with nothing to take out
    assert settings.spelt(one, "Trellem", None) == template == settings.spelt(template, "Trellem", None)


@pytest.mark.parametrize("text, heard, to_write, new", [
    ("", "Trellem", "Trellum", '[spellings]\n"Trellem" = "Trellum"\n'),
    # Notepad leaves the last line without its end
    ("[subtitles]\nmax_line = 40", "Trellem", "Trellum", '[subtitles]\nmax_line = 40\n\n[spellings]\n"Trellem" = '
                                                         '"Trellum"\n'),
    ('[spellings]\r\n"Quibix" = "Quibbix"', "Trellem", "Trellum", '[spellings]\r\n"Quibix" = "Quibbix"\r\n"Trellem" = '
                                                                  '"Trellum"\r\n'),
    ("[spellings]", "Trellem", "Trellum", '[spellings]\n"Trellem" = "Trellum"\n'),
    # Before another section, and under a header that has a comment and no explanation
    ('[spellings]  # names\n"Quibix" = "Quibbix"\n\n[text]\n', "Trellem", "Trellum",
     '[spellings]  # names\n"Quibix" = "Quibbix"\n"Trellem" = "Trellum"\n\n[text]\n'),
    ("[spellings]\n\n[text]\nparagraph_max_ms = 1000\n", "Trellem", "Trellum",
     '[spellings]\n"Trellem" = "Trellum"\n\n[text]\nparagraph_max_ms = 1000\n'),
    # The header alone reads as a key of that name
    ("[spellings]\n", "spellings", "Spellings", '[spellings]\n"spellings" = "Spellings"\n'),
    # A hand's entry: without quotes, with a comment after it, twice in two forms of its accents
    ('[spellings]\nTrellem = "Trellum"  # the baker\n"Quibix" = "Quibbix"\n', "Trellem", "Trélum",
     '[spellings]\n"Trellem" = "Trélum"\n"Quibix" = "Quibbix"\n'),
    ('[spellings]\n"e\u0301te\u0301" = "x"\n"Quibix" = "Quibbix"\n"été" = "y"\n', "été", "Été",
     '[spellings]\n"été" = "Été"\n"Quibix" = "Quibbix"\n'),
    ('[spellings]\n# the bakers\n"Trellem" = "Trellum"\n\n"Quibix" = "Quibbix"\n', "Trellem", None,
     '[spellings]\n# the bakers\n\n"Quibix" = "Quibbix"\n'),
    ('[spellings]\n"Trellem" = "Trellum"\n\n"Quibix" = "Quibbix"\n\n[text]\n', "Quibix", None,
     '[spellings]\n"Trellem" = "Trellum"\n\n[text]\n'),
    # A value over several lines is left where it is
    ('[spellings]\n"Quibix" = """\nQuibbix"""\n', "Trellem", "Trellum",
     '[spellings]\n"Trellem" = "Trellum"\n"Quibix" = """\nQuibbix"""\n'),
])
def test_spelt_leaves_every_other_line_as_it_is(tmp_path, text, heard, to_write, new):
    assert settings.spelt(text, heard, to_write) == new
    before, after = (load(tmp_path, project=content.encode("utf-8")).settings for content in (text, new))
    wanted = {**before.spellings, heard: to_write}
    assert after == replace(before, spellings={h: w for h, w in wanted.items() if w is not None})


def test_spelt_gives_none_for_a_list_it_does_not_follow_and_refuses_a_file_that_cannot_be_used():
    for text in ('[spellings]\n"Trellem" = """\nTrellum"""\n',  # the entry's value is over several lines
                 '[ spellings ]\n"Quibix" = "Quibbix"\n',  # a header it does not know: a second one is refused
                 'spellings = {"Quibix" = "Quibbix"}\n'):
        assert settings.spelt(text, "Trellem", "Trélum") is None, text
    with pytest.raises(SettingsError, match=r'^FILE: \[spellings\] "Dr" = "Dr\.": the form to write may not end'):
        settings.spelt('[spellings]\n"Dr" = "Dr."\n', "Trellem", "Trellum", "FILE")
    with pytest.raises(SettingsError, match="^FILE: .*; text goes in double quotes"):
        settings.spelt("[spellings\n", "Trellem", "Trellum", "FILE")


def test_set_in_makes_the_spelling_list_the_one_given_entry_by_entry(tmp_path):
    text = '[transcribe]\nprompt = "x"\n\n[spellings]\n# the bakers\n"Trellem" = "Trellum"\n"Quibix" = "Quibbix"\n'
    same = settings.profile("p", {"transcribe": {"prompt": "x"},
                                  "spellings": {"Quibix": "Quibbix", "Trellem": "Trellum"}}).values
    assert settings.set_in(text, same) == text
    other = settings.profile("p", {"spellings": {"Quibix": "Quibbyx", "le van": "levain"}}).values
    assert settings.set_in(text, other) == ('[transcribe]\n# prompt = ""\n\n[spellings]\n# the bakers\n'
                                            '"Quibix" = "Quibbyx"\n"le van" = "levain"\n')
    assert settings.set_in(text, {}) == '[transcribe]\n# prompt = ""\n\n[spellings]\n# the bakers\n'
    # In the template, which holds no entry; and out of it again
    template = settings.template(settings.PROFILE)
    written = settings.set_in(template, other)
    chosen = settings.load(write(tmp_path / "settings.toml", written))
    assert chosen.settings.spellings == {"Quibix": "Quibbyx", "le van": "levain"} and chosen.changed() == []
    assert settings.set_in(written, {}) == template
    # A list that spelt() does not follow gives None, as a setting whose line is not there
    assert settings.set_in('[spellings]\n"Trellem" = """\nTrellum"""\n', other) is None
