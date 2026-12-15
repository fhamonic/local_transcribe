"""Profiles, settings for a kind of video: how one is found, where its values stand among the other settings, what a run
says of it, and the copy a project keeps of the one it was given."""
import ast
import json
import unicodedata
from pathlib import Path

import pytest

from local_transcribe import profiles, settings
from test_layers import imported, sources

PODCAST = '[transcribe]\nlanguage = "en"\nprompt = "Zorblat, Quibbix"\n[subtitles]\nmax_line = 34\n'
VALUES = {"transcribe": {"language": "en", "prompt": "Zorblat, Quibbix"}, "subtitles": {"max_line": 34}}


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def data(tmp_path, monkeypatch) -> Path:
    """The data folder, not there yet."""
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    return tmp_path / "data"


NAMES, GUEST = '"Zorblat, Quibbix"', '"Zorblat, Quibbix, Trellum"'


@pytest.mark.parametrize("name, layers, value, said", [
    ("subtitles.max_line", {"data": 36}, 36, ["setting subtitles.max_line = 36, from <data>"]),
    ("subtitles.max_line", {"profile": 34}, 34, ["setting subtitles.max_line = 34, from <profile>"]),
    ("speakers.name", {"video": "Voix {letter}"}, "Voix {letter}", ['setting speakers.name = "Voix {letter}", from '
                                                                    "<video>"]),
    ("transcribe.language", {"option": "fr"}, "fr", []),
    ("transcribe.language", {"data": "fr", "profile": "en"}, "en", ['setting transcribe.language = "en", from '
                                                                    "<profile>"]),
    ("subtitles.max_line", {"data": 36, "video": 42}, 42, []),
    ("transcribe.model", {"data": "large-v3-turbo", "option": "large-v3"}, "large-v3", []),
    ("transcribe.prompt", {"profile": "Zorblat, Quibbix", "video": "Zorblat, Quibbix, Trellum"},
     "Zorblat, Quibbix, Trellum",
     [f"setting transcribe.prompt = {GUEST}, from <video>",
      f"profile podcast's transcribe.prompt = {NAMES} gives way to {GUEST}, from <video>"]),
    ("transcribe.prompt", {"profile": "Zorblat, Quibbix", "option": ""}, "",
     [f"profile podcast's transcribe.prompt = {NAMES} gives way to \"\", from this run's options"]),
    ("transcribe.speakers", {"video": False, "option": True}, True, []),
    # Back to the default, which the profile changes; and the same value as the profile's
    ("subtitles.max_line", {"profile": 34, "video": 42}, 42, ["profile podcast's subtitles.max_line = 34 gives way to "
                                                              "42, from <video>"]),
    ("subtitles.max_line", {"profile": 34, "video": 34}, 34, ["setting subtitles.max_line = 34, from <video>"]),
])
def test_each_layer_wins_over_the_ones_before(data, tmp_path, name, layers, value, said):
    section, key = name.split(".")
    files = {"data": data / "settings.toml", "profile": data / "profiles/podcast.toml",
             "video": tmp_path / "project/settings.toml"}
    for layer, path in files.items():
        if layer in layers:
            write(path, f"[{section}]\n{key} = {settings.shown(layers[layer])}\n")
    chosen = profiles.in_effect(tmp_path / "project", {}, "podcast" if "profile" in layers else None,
                                {"language": None, key: layers.get("option")})
    assert settings.flat(chosen.settings) == {**settings.flat(settings.DEFAULTS), name: value}
    expected = ["profile podcast, from <profile>"] if "profile" in layers else []
    expected += said
    for layer, path in files.items():
        expected = [line.replace(f"<{layer}>", str(path)) for line in expected]
    assert profiles.told(chosen) == expected
    assert profiles.told(chosen, transcribing=False) == [line for line in expected if "transcribe." not in line]


def test_a_profile_is_found_in_any_case_and_accents_form(data):
    decomposed = unicodedata.normalize("NFD", "Été")
    path = write(data / "profiles" / f"{decomposed}.TOML", PODCAST)
    for typed in ("Été", "été", "ÉTÉ", decomposed):
        assert profiles.find(typed) == settings.Profile("Été", VALUES, path)
    # In the settings' order, whatever the file's: a project keeps the same text for the same values
    write(path, '[subtitles]\nmax_line = 34\n[transcribe]\nprompt = "Zorblat, Quibbix"\nlanguage = "en"\n')
    assert json.dumps(profiles.find("été").kept()["settings"]) == json.dumps(VALUES)
    # A name no new profile may have, but a file's
    path = write(data / "profiles/podcast - Copie.toml", "")
    assert profiles.find("Podcast - copie") == settings.Profile("podcast - Copie", {}, path)
    with pytest.raises(settings.SettingsError) as e:
        profiles.find(write(data / "profiles/wide.toml", "[subtitles]\nmax_line = 100\n").stem)
    assert str(e.value) == (f"{data / 'profiles/wide.toml'}: subtitles.max_line = 100: a whole number from 33 to 80 is "
                            "wanted")


def test_two_files_with_one_name_are_refused_together(data):
    files = [write(data / "profiles" / f"{unicodedata.normalize(form, 'été')}.toml", "") for form in ("NFC", "NFD")]
    with pytest.raises(ValueError) as e:
        profiles.find("Été")
    assert str(e.value) == (f"{files[1]} and {files[0]} are one name in two spellings: rename one of them")


def test_an_unknown_profile_is_refused_with_those_there_are(data):
    def refusal(name: str) -> str:
        with pytest.raises(ValueError) as e:
            profiles.find(name)
        return str(e.value)
    folder = data / "profiles"
    assert refusal("podcats") == f"no profile podcats in {folder}: there is none yet"
    write(folder / "podcast.toml", "")
    # None of these is one
    write(folder / "._podcast.toml", "")
    write(folder / "notes.txt", "")
    write(folder / "old.toml/wide.toml", "")
    write(data / "settings.toml", "")
    for typed in ("podcats", "../settings", "podcast.toml", "old"):
        assert refusal(typed) == f"no profile {typed} in {folder}: there is podcast"
    write(folder / "Phone.toml", "[")
    assert refusal("podcats") == f"no profile podcats in {folder}: there are Phone and podcast"


def test_what_is_said_of_a_kept_profile(data, tmp_path, monkeypatch):
    path = write(data / "profiles/été.toml", PODCAST)
    project = {"profile": profiles.find("été").kept()}
    assert project == {"profile": {"name": "été", "settings": VALUES}}

    def said() -> str:
        """The line on the profile, whose values are the copy's whatever its file holds."""
        chosen = profiles.in_effect(tmp_path / "project", project)
        assert chosen.profile.values == VALUES and chosen.settings.subtitles.max_line == 34
        assert profiles.told(chosen) == [profiles.line(chosen),
                                         'setting transcribe.language = "en", from the kept profile été',
                                         'setting transcribe.prompt = "Zorblat, Quibbix", from the kept profile été',
                                         "setting subtitles.max_line = 34, from the kept profile été"]
        return profiles.line(chosen)
    kept = "profile été, kept by this project"
    changed = f"{kept}; {path} has changed since: give --profile again to take it as it is now"
    for text, line in ((PODCAST, kept), (f"# Trellum\n{PODCAST}", kept), (PODCAST.replace("34", "36"), changed),
                       ("", changed), ("[transcribe\n", changed), (PODCAST, kept)):
        write(path, text)
        assert said() == line, text
    other = write(path.with_name(f"{unicodedata.normalize('NFD', 'été')}.toml"), "")
    assert said() == kept  # which of the two files it was cannot be told
    other.unlink()
    path.rename(path.with_name("show.toml"))
    assert said() == kept
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "another machine's"))
    assert said() == kept
    # One given now is said with its file
    monkeypatch.setenv("LT_DATA_DIR", str(data))
    chosen = profiles.in_effect(tmp_path / "project", project, "show")
    assert profiles.line(chosen) == f"profile show, from {data / 'profiles/show.toml'}"
    path = write(data / "profiles/empty.toml", settings.template(False))
    assert profiles.told(profiles.in_effect(tmp_path / "project", project, "Empty")) == [
        f"profile empty, from {path}: it sets nothing, every line of it is commented out"]


def test_the_profiles_are_not_read_for_a_project_that_keeps_none(data, tmp_path, monkeypatch):
    def read():
        raise AssertionError("the profiles are read")
    monkeypatch.setattr(profiles, "_files", read)
    for project, name in (({}, None), ({"profile": {"name": "podcast", "settings": VALUES}}, profiles.NONE)):
        chosen = profiles.in_effect(tmp_path / "project", project, name)
        assert chosen == settings.Chosen(settings.DEFAULTS, {}, None)
        assert profiles.told(chosen) == [] and profiles.changed_since(chosen) is None


def test_a_kept_profile_this_version_cannot_use_is_refused_with_the_way_out(data, tmp_path):
    project = tmp_path / "project"

    def refusal(kept) -> str:
        with pytest.raises(settings.SettingsError) as e:
            profiles.in_effect(project, {"profile": kept})
        assert profiles.in_effect(project, {"profile": kept}, profiles.NONE).profile is None
        return str(e.value)
    way_out = "; run local-transcribe transcribe on its video again with --profile NAME or --no-profile"
    held = project / "project.json"
    assert refusal({"name": "podcast", "settings": {"transcribe": {"speed": 2}}}) == (
        f"{held}, the kept profile podcast: unknown setting speed in [transcribe]: the settings of [transcribe] are "
        f"language, model, prompt and speakers{way_out}")
    for kept in ("podcast", [], {"name": "podcast"}, {"name": 3, "settings": {}}, {"name": "podcast", "settings": []}):
        assert refusal(kept) == f"{held}: the kept profile cannot be read{way_out}"
    slow = {"name": "slow", "settings": {"subtitles": {"min_cue_ms": 6500}}}
    assert profiles.in_effect(project, {"profile": slow}).settings.subtitles.min_cue_ms == 6500
    path = write(data / "settings.toml", "[subtitles]\nmax_cue_ms = 6000\n")
    clash = "subtitles.min_cue_ms = 6500 is more than subtitles.max_cue_ms = 6000: it may be 6000 at most"
    assert refusal(slow) == f"the kept profile slow and {path}: {clash}{way_out}"
    # A profile given now, or a file that is wrong alone, is corrected where it is
    given = write(data / "profiles/slow.toml", "[subtitles]\nmin_cue_ms = 6500\n")
    with pytest.raises(settings.SettingsError) as e:
        profiles.in_effect(project, {"profile": slow}, "slow")
    assert str(e.value) == f"{given} and {path}: {clash}"
    write(path, "[subtitles]\nmax_line = 100\n")
    with pytest.raises(settings.SettingsError) as e:
        profiles.in_effect(project, {"profile": slow})
    assert str(e.value) == f"{path}: subtitles.max_line = 100: a whole number from 33 to 80 is wanted"


def test_only_profiles_reads_a_project_folders_settings():
    """A command that gave settings.load() a project folder's file itself would miss the profile the project keeps."""
    modules, found = sources(), []
    for module, tree in modules.items():
        names = {(name, bound) for node in ast.walk(tree) for bound, source, name in imported(node, module, modules)
                 if source == "settings"}
        assert "load" not in {name for name, _ in names}, f"{module} imports load by name"
        loads = {f"{bound}.load" for name, bound in names if name is None}
        found += [module for call in ast.walk(tree) if isinstance(call, ast.Call) and ast.unparse(call.func) in loads
                  and (len(call.args) > 1 or "project" in {keyword.arg for keyword in call.keywords})]
    assert found == ["profiles"]
