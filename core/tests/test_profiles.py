"""Profiles, settings for a kind of video: how one is found, where its values stand among the other settings, what a run
says of it, and the copy a project keeps of the one it was given."""
import ast
import json
import re
import unicodedata
from pathlib import Path

import pytest

from local_transcribe import cli, pipeline, profiles, settings
from local_transcribe.pipeline import transcription_step
from local_transcribe.proc import EngineError
from test_cli import WRITTEN, shown
from test_layers import imported, sources
from test_pipeline import project, run  # noqa: F401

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
    for read in (profiles.find, profiles.to_edit):
        with pytest.raises(ValueError) as e:
            read("Été")
        assert str(e.value) == f"{files[1]} and {files[0]} are one name in two spellings: rename one of them"


def test_an_unknown_profile_is_refused_with_those_there_are(data):
    def refusal(name: str) -> str:
        with pytest.raises(ValueError) as e:
            profiles.find(name)
        return str(e.value)
    folder, writes = data / "profiles", "; settings --profile NAME writes one"
    assert refusal("podcats") == f"no profile podcats in {folder}: there is none yet{writes}"
    write(folder / "podcast.toml", "")
    # None of these is one
    write(folder / "._podcast.toml", "")
    write(folder / "notes.txt", "")
    write(folder / "old.toml/wide.toml", "")
    write(data / "settings.toml", "")
    for typed in ("podcats", "../settings", "podcast.toml", "old"):
        assert refusal(typed) == f"no profile {typed} in {folder}: there is podcast{writes}"
    write(folder / "Phone.toml", "[")
    assert refusal("podcats") == f"no profile podcats in {folder}: there are Phone and podcast{writes}"


FORM = "use letters, digits, - and _, with a letter or a digit first"
DEVICE = "Windows keeps this name for a device"


def test_a_new_profiles_name_is_a_file_name_everywhere(data):
    for name in ("podcast", "Émission-2_fr", "字幕", "हिन्दी", "2026", "x" * 60, "com10"):
        assert profiles.to_edit(unicodedata.normalize("NFD", name)) == data / "profiles" / f"{name}.toml"
    for name, error in (("", FORM), ("a b", FORM), ("a.toml", FORM), ("../x", FORM), ("-x", FORM), ("_", FORM),
                        ("com\u00b9", FORM), ("a\u200db", FORM), ("\ud800", FORM), ("x" * 61, "60 characters at most"),
                        ("CON", DEVICE), ("nul", DEVICE), ("lpt9", DEVICE)):
        with pytest.raises(ValueError) as e:
            profiles.to_edit(name)
        assert str(e.value) == f"{settings.brief(name)} cannot name a profile: {error}", ascii(name)
    assert not data.exists()


def test_settings_writes_a_profile_once_and_shows_it(data, capsys):
    write(data / "settings.toml", "[subtitles]\nmax_line = 36\nmax_cue_ms = 6000\n")
    origins = {"subtitles.max_line": ("36", data / "settings.toml"), "subtitles.max_cue_ms": ("6000",
                                                                                              data / "settings.toml")}
    path = data / "profiles/Été.toml"
    assert cli.main(["settings", "--profile", "Été"]) == 0
    assert capsys.readouterr().out.splitlines() == [f"{path}{WRITTEN}", *shown(origins)]
    assert path.read_bytes() == settings.template(settings.PROFILE).encode("utf-8")
    names = "Zorblat, " * 9 + "Quibbix"  # a prompt is shown whole
    write(path, path.read_text(encoding="utf-8").replace("# max_line = 42", "max_line = 34").replace(
        '# prompt = ""', f'prompt = "{names}"'))
    edited = path.read_bytes()
    origins.update({"subtitles.max_line": ("34", path), "transcribe.prompt": (f'"{names}"', path)})
    assert cli.main(["settings", "--profile", "ÉTÉ"]) == 0
    assert capsys.readouterr().out.splitlines() == [f"{path}: there already, left as it is", *shown(origins)]
    assert path.read_bytes() == edited
    # Refused before anything is written or printed
    write(path, "[subtitles]\nmin_cue_ms = 6500\n")
    for name, error in (("a b", f'"a b" cannot name a profile: {FORM}'),
                        ("Été", f"{path} and {data / 'settings.toml'}: subtitles.min_cue_ms = 6500 is more than "
                                "subtitles.max_cue_ms = 6000: it may be 6000 at most")):
        assert cli.main(["settings", "--profile", name]) == 1
        assert capsys.readouterr() == ("", f"error: {error}\n")
    for args in (["--profile="], ["talk.mp3", "--profile", "new"], ["-o", "folder", "--profile", "new"]):
        with pytest.raises(SystemExit) as e:
            cli.main(["settings", *args])
        assert e.value.code == 2 and "--profile" in capsys.readouterr().err.splitlines()[-1]
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def unreadable(monkeypatch) -> None:
    """Has the disk refuse every profile's file, as it does one of another user."""
    def read_profile(path):
        raise PermissionError("the disk refuses")
    monkeypatch.setattr(settings, "read_profile", read_profile)


def test_profiles_are_listed_with_what_they_set_and_why_they_cannot_be_used(data, capsys, monkeypatch):
    def listed() -> list[str]:
        assert cli.main(["profiles"]) == 0
        return capsys.readouterr().out.splitlines()
    folder = data / "profiles"
    assert listed() == [f"{folder}: no profile yet; settings --profile NAME writes one"]
    assert not data.exists()
    write(folder / "podcast.toml", PODCAST.replace("Quibbix", "Quibbix, " * 8 + "Trellum"))
    podcast = ('podcast: transcribe.language = "en", transcribe.prompt = "Zorblat, ' + "Quibbix, " * 8 + 'Trellum", '
               "subtitles.max_line = 34")
    assert listed() == [f"{folder}: 1 profile", podcast]
    write(folder / "Draft.toml", settings.template(settings.PROFILE))
    wide = write(folder / "wide.toml", "[subtitles]\nmax_line = 100\n")
    two = [write(folder / f"{unicodedata.normalize(form, 'été')}.toml", "") for form in ("NFD", "NFC")]
    same = f"été: {two[0]} and {two[1]} are one name in two spellings: rename one of them"
    assert listed() == [f"{folder}: 5 profiles", "Draft: sets nothing yet", podcast,
                        f"wide: {wide}: subtitles.max_line = 100: a whole number from 33 to 80 is wanted", same, same]
    for path in (*two, wide, folder / "Draft.toml"):
        path.unlink()
    unreadable(monkeypatch)
    assert listed() == [f"{folder}: 1 profile", "podcast: the disk refuses"]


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
    with monkeypatch.context() as patch:
        unreadable(patch)
        assert said() == changed
    path.rename(path.with_name("show.toml"))
    assert said() == kept
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "another machine's"))
    assert said() == kept
    # One given now is said with its file
    monkeypatch.setenv("LT_DATA_DIR", str(data))
    chosen = profiles.in_effect(tmp_path / "project", project, "show")
    assert profiles.line(chosen) == f"profile show, from {data / 'profiles/show.toml'}"
    path = write(data / "profiles/empty.toml", settings.template(settings.PROFILE))
    assert profiles.told(profiles.in_effect(tmp_path / "project", project, "Empty")) == [
        f"profile empty, from {path}: it sets nothing, every line of it is commented out"]


def test_the_profiles_are_not_read_for_a_project_that_keeps_none(data, tmp_path, monkeypatch):
    def read():
        raise AssertionError("the profiles are read")
    monkeypatch.setattr(profiles, "_files", read)
    for project, name in (({}, None), ({"profile": None}, None),
                          ({"profile": {"name": "podcast", "settings": VALUES}}, profiles.NONE)):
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
    way_out = "; transcribe its video again with --profile NAME or --no-profile"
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


# With the engines' stand-ins. The profile sets speakers = false: a run without them is shorter
QUICK = '[transcribe]\nprompt = "Zorblat, Quibbix"\nspeakers = false\n[subtitles]\nmax_line = 34\n'
KEPT = {"name": "podcast", "settings": {"transcribe": {"prompt": "Zorblat, Quibbix", "speakers": False},
                                        "subtitles": {"max_line": 34}}}


@pytest.fixture
def podcast(run) -> Path:
    return write(run.tmp / "data/profiles/podcast.toml", QUICK)


def prompts(run) -> list[str | None]:
    """The prompt of each transcription asked so far."""
    return [r["fields"].get("prompt") for r in run.records("request") if r["request"] == "transcribe"]


def test_a_project_keeps_its_profile_whatever_becomes_of_it(run, podcast, monkeypatch):
    monkeypatch.setenv("FAKE_WHISPER_VAD", json.dumps({"transcribe": [[20, 45]]}))
    folder = run(profile="Podcast")
    assert run.messages[:4] == [f"profile podcast, from {podcast}",
                                f'setting transcribe.prompt = "Zorblat, Quibbix", from {podcast}',
                                f"setting transcribe.speakers = false, from {podcast}",
                                f"setting subtitles.max_line = 34, from {podcast}"]
    p = project(folder)
    assert p["profile"] == KEPT and list(p)[list(p).index("media") + 1] == "profile"
    assert p["settings"] == settings.recorded(settings.load(podcast).settings) and prompts(run) == [" Zorblat, Quibbix"]
    # Without the profile, the other folder's run would differ by more than the prompt
    assert p["warnings"] == [
        "25 s of speech have no words near them, after 0:10: with a prompt, Whisper can skip speech; listen there, or "
        'compare with a run without it: --profile "podcast" --prompt= -o ANOTHER_FOLDER']
    made = ("whisper.json", "transcript.json", "talk.srt", "talk.txt")
    files, before, work = [(folder / name).read_bytes() for name in made], (folder / "project.json").read_bytes(), None
    kept = "profile podcast, kept by this project"
    for what in ("nothing", "edited", "deleted"):
        if what == "edited":
            write(podcast, QUICK.replace("Quibbix", "Trellum").replace("34", "60"))
        elif what == "deleted":
            podcast.unlink()
        work, line = run.work(), kept + (f"; {podcast} has changed since: give --profile again to take it as it is now"
                                         if what == "edited" else "")
        run.messages.clear()
        pipeline.name_project(folder, report=run.messages.append)
        assert (folder / "project.json").read_bytes() == before
        assert run.messages[:2] == [line, "setting subtitles.max_line = 34, from the kept profile podcast"]
        run.messages.clear()
        run()
        assert run.messages[0] == line and run.work() == work
        assert [(folder / name).read_bytes() for name in made] == files and project(folder)["profile"] == KEPT
        assert project(folder)["warnings"] == p["warnings"]
        before = (folder / "project.json").read_bytes()


def test_the_same_profile_given_again_takes_its_new_values(run, podcast, monkeypatch):
    folder = run(profile="podcast", prompt="Vexilo")
    # The option counts for that run alone: the project keeps the profile's prompt, which waits
    assert prompts(run) == [" Vexilo"] and project(folder)["profile"] == KEPT
    run.messages.clear()
    pipeline.name_project(folder, report=run.messages.append)
    assert run.messages[2] == (
        'setting transcribe.prompt = "Zorblat, Quibbix", from the kept profile podcast, waits for the next transcribe: '
        'the words were made with "Vexilo"')
    write(podcast, QUICK.replace("Quibbix", "Trellum"))
    run.messages.clear()
    run(profile="podcast")
    again = "transcribing again with prompt = {} (it was {}); Ctrl+C keeps the transcription there is"
    changed = ", but the project's profile has changed already: its next run may transcribe again"
    assert again.format('"Zorblat, Trellum"', '"Vexilo"') + changed in run.messages
    assert prompts(run)[1:] == [" Zorblat, Trellum"]
    assert project(folder)["profile"]["settings"]["transcribe"]["prompt"] == "Zorblat, Trellum"

    def stop(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(transcription_step, "Transcription", stop)
    # The profile the project has, with a prompt for this run alone; then none
    for options, prompt, but in (({"profile": "podcast", "prompt": "Vexilo"}, '"Vexilo"', ""),
                                 ({"profile": profiles.NONE}, '""', changed)):
        with pytest.raises(KeyboardInterrupt):
            run(**options)
        assert run.messages[-1] == again.format(prompt, '"Zorblat, Trellum"') + but


def test_a_run_that_fails_keeps_its_choice_of_a_profile_or_of_none(run, podcast, monkeypatch):
    folder = run.source.parent / "talk.mp3.transcript"
    for name, kept in (("podcast", KEPT), (profiles.NONE, None)):
        with pytest.raises(EngineError):
            run("cpu=crash", device="cpu", profile=name)
        assert project(folder).get("profile") == kept
        _, chosen = pipeline.video_settings(run.source)  # what the next `transcribe` takes
        assert profiles.line(chosen) == (kept and "profile podcast, kept by this project")

    def stop(*args):
        raise KeyboardInterrupt
    # Stopped at its first step, after the folder is claimed
    monkeypatch.setattr(transcription_step, "audio_step", stop)
    with pytest.raises(KeyboardInterrupt):
        run(device="cpu", profile="podcast")
    assert project(folder)["profile"] == KEPT


def test_another_video_in_the_folder_does_not_take_its_profile(run, podcast):
    folder = run(profile="podcast", out=run.tmp / "out")
    run.messages.clear()
    run(source=run.video("videos/other.mp3"), out=folder, speakers=False)
    assert "profile" not in project(folder) and prompts(run) == [" Zorblat, Quibbix", None]
    assert run.messages[:2] == [
        f"the project in {folder} is of another video, or of this one under another name: its profile podcast is not "
        'taken; transcribe with --profile "podcast" to take it', "extracting the audio (0.2 min)"]
    # Not said of a profile that was chosen, nor once the folder is this video's
    for options in ({"profile": profiles.NONE}, {}):
        run.messages.clear()
        run(source=run.video("videos/other.mp3"), out=folder, speakers=False, **options)
        assert not [message for message in run.messages if "podcast" in message]


def test_the_videos_own_file_wins_over_a_profile_given_now_and_the_run_says_so(run, podcast):
    own = write(run.source.parent / "talk.mp3.transcript/settings.toml",
                '[transcribe]\nprompt = ""\n[subtitles]\nmax_line = 42\n')
    p = project(run(profile="podcast"))
    assert run.messages[:4] == [
        f"profile podcast, from {podcast}",
        f'profile podcast\'s transcribe.prompt = "Zorblat, Quibbix" gives way to "", from {own}',
        f"setting transcribe.speakers = false, from {podcast}",
        f"profile podcast's subtitles.max_line = 34 gives way to 42, from {own}"]
    assert prompts(run) == [None] and p["settings"] == settings.recorded(settings.DEFAULTS)
    assert p["profile"] == KEPT  # whole: the project's file may change


def test_what_settings_shows_for_a_video_is_what_transcribe_uses(run, podcast, capsys):
    folder = run(profile="podcast")
    write(folder / "settings.toml", "[subtitles]\nmin_cue_ms = 700\n")
    write(podcast, QUICK.replace("34", "60"))
    assert cli.main(["settings", str(run.source)]) == 0
    file, line, *rows = capsys.readouterr().out.splitlines()
    assert file == f"{folder / 'settings.toml'}: there already, left as it is" and len(rows) == 22
    run.messages.clear()
    run()
    assert run.messages[0] == line == (f"profile podcast, kept by this project; {podcast} has changed since: give "
                                       "--profile again to take it as it is now")
    said = [re.fullmatch(r"setting (.+), from (.+)", m) for m in run.messages]
    changed = [row for row in rows if not row.endswith("  (default)")]
    assert [f"{m[1]}  (from {m[2]})" for m in said if m] == changed == [
        'transcribe.prompt = "Zorblat, Quibbix"  (from the kept profile podcast)',
        "transcribe.speakers = false  (from the kept profile podcast)",
        "subtitles.max_line = 34  (from the kept profile podcast)",
        f"subtitles.min_cue_ms = 700  (from {folder / 'settings.toml'})"]


def test_a_profile_written_sets_its_values_alone_in_a_file_like_the_one_to_edit(data):
    path = profiles.write("podcast", VALUES)
    assert path == data / "profiles/podcast.toml" and settings.read_profile(path).values == VALUES
    text = path.read_text(encoding="utf-8")
    assert 'language = "en"\n' in text and 'prompt = "Zorblat, Quibbix"\n' in text and "\nmax_line = 34\n" in text
    # Every other line is the template's, which `settings --profile NAME` writes: nothing else is set
    template = settings.template(settings.PROFILE).splitlines()
    assert [line for line in text.splitlines() if line not in template] == [
        'language = "en"', 'prompt = "Zorblat, Quibbix"', "max_line = 34"]
    assert profiles.find("Podcast").values == VALUES
    # A name in another form of its accents, or of other capitals, is the same profile
    assert profiles.write("PODCAST", {"text": {"paragraph_max_ms": 15000}}) == path
    assert [p.values for p in profiles.listing()] == [{"text": {"paragraph_max_ms": 15000}}]
    assert path.read_text(encoding="utf-8").replace("paragraph_max_ms = 15000", "# paragraph_max_ms = 60000") == (
        settings.template(settings.PROFILE))


def test_writing_a_profile_again_keeps_the_other_lines_of_its_file(data):
    path = write(data / "profiles/podcast.toml", "# For the Zorblat show.\n[transcribe]\n# Their own words:\n"
                 'prompt = "Zorblat"\n\n[subtitles]\nmax_line = 34  # narrow\n# min_cue_ms = 1000\n')
    assert profiles.write("podcast", {"transcribe": {"prompt": "Zorblat, Quibbix"}, "subtitles": {
        "min_cue_ms": 1200}}) == path
    assert path.read_text(encoding="utf-8") == (
        "# For the Zorblat show.\n[transcribe]\n# Their own words:\n"
        'prompt = "Zorblat, Quibbix"\n\n[subtitles]\n# max_line = 42\nmin_cue_ms = 1200\n')
    assert not list(path.parent.glob("*.part"))


@pytest.mark.parametrize("by_hand", [
    '[transcribe]\nprompt = """\nZorblat,\nQuibbix"""\n',  # a value over several lines
    "[subtitles]\nmax_line = 34\n",  # no line of the setting to write
    "max_line = 34\n",  # which no run takes
])
def test_a_file_that_cannot_be_changed_line_by_line_is_written_anew(data, by_hand):
    path = write(data / "profiles/podcast.toml", by_hand)
    profiles.write("podcast", {"transcribe": {"prompt": "Trellum"}})
    assert path.read_text(encoding="utf-8") == settings.template(settings.PROFILE).replace(
        '# prompt = ""', 'prompt = "Trellum"')


@pytest.mark.parametrize("name, values, error", [
    ("my show", {}, "^\"my show\" cannot name a profile: use letters, digits, - and _"),
    ("podcast", {"subtitles": {"max_line": 20}}, "^the profile podcast: subtitles.max_line = 20: a whole number from "
                                                   "33 to 80 is wanted$"),
    ("podcast", {"subtitles": {"width": 40}}, "^the profile podcast: unknown setting width in \\[subtitles\\]"),
    ("podcast", {"subtitles": {"min_cue_ms": 8000}}, "subtitles.min_cue_ms = 8000 is more than subtitles.max_cue_ms"),
])
def test_a_profile_that_no_run_could_take_is_not_written(data, name, values, error):
    with pytest.raises(ValueError, match=error):
        profiles.write(name, values)
    assert not data.exists()


def test_a_profile_removed_is_gone_but_for_the_copies_that_projects_keep(data, tmp_path):
    path = profiles.write("podcast", VALUES)
    assert profiles.remove("Podcast") == path and not path.exists() and profiles.listing() == []
    with pytest.raises(ValueError, match=f"^no profile podcast in {re.escape(str(path.parent))}$"):
        profiles.remove("podcast")
    kept = profiles.in_effect(tmp_path / "talk.mp3.transcript", {"profile": {"name": "podcast", "settings": VALUES}})
    assert kept.settings.subtitles.max_line == 34 and kept.profile.name == "podcast"


BAKERS = '[transcribe]\nprompt = "Zorblat"\n\n[spellings]\n# the bakers\n"Trellem" = "Trellum"\n"Quibix" = "Quibbix"\n'
BAKERS_LIST = {"Trellem": "Trellum", "Quibix": "Quibbix"}


def test_a_profiles_spelling_list_stands_between_the_data_folders_and_the_videos(data, tmp_path):
    every = write(data / "settings.toml", '[spellings]\n"Trellem" = "Trelum"\n"le van" = "levain"\n')
    podcast = write(data / "profiles/podcast.toml", BAKERS)
    own = write(tmp_path / "project/settings.toml", '[spellings]\n"Quibix" = "Quibix"\n"Zorblatt" = "Zorblat"\n')
    chosen = profiles.in_effect(tmp_path / "project", {}, "podcast")
    assert settings.spellings(chosen) == [("Trellem", "Trellum", podcast), ("le van", "levain", every),
                                          ("Quibix", "Quibix", own), ("Zorblatt", "Zorblat", own)]
    # A run says how many entries each file gives, not each entry: a channel's list has a line a name
    assert profiles.told(chosen) == [
        f"profile podcast, from {podcast}", f'setting transcribe.prompt = "Zorblat", from {podcast}',
        f"spellings: 1 entry from {podcast}", f"spellings: 1 entry from {every}", f"spellings: 2 entries from {own}"]
    assert profiles.told(chosen, transcribing=False)[1:] == profiles.told(chosen)[2:]


def test_the_commands_show_each_entry_in_effect_and_count_those_of_a_profile(data, capsys):
    every = write(data / "settings.toml", '[spellings]\n"le van" = "levain"\n"St. Trellem" = "Saint-Trellum"\n')
    write(data / "profiles/podcast.toml", BAKERS)
    write(data / "profiles/guest.toml", '[spellings]\n"Zorblatt" = "Zorblat"\n')
    assert cli.main(["settings"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"{every}: there already, left as it is", *shown(), f'spellings: "le van" = "levain"  (from {every})',
        f'spellings: "St. Trellem" = "Saint-Trellum"  (from {every})']
    assert cli.main(["profiles"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"{data / 'profiles'}: 2 profiles", "guest: spellings: 1 entry",
        'podcast: transcribe.prompt = "Zorblat", spellings: 2 entries']


def test_a_project_keeps_its_profiles_spelling_list_and_writes_its_video_with_it(run, data, capsys):
    podcast = write(data / "profiles/podcast.toml", '[spellings]\n"Americans" = "Zorblatians"\n')
    folder = run(profile="podcast")
    assert run.messages[:2] == [f"profile podcast, from {podcast}", f"spellings: 1 entry from {podcast}"]
    assert project(folder)["profile"] == {"name": "podcast", "settings": {"spellings": {"Americans": "Zorblatians"}}}
    assert "Zorblatians, ask" in (folder / "talk.srt").read_text(encoding="utf-8")
    # The file changed, the project's copy is the one a later run takes, and `settings VIDEO` shows
    write(podcast, '[spellings]\n"Americans" = "Trellumites"\n')
    run.messages.clear()
    run()
    assert run.messages[:2] == [
        f"profile podcast, kept by this project; {podcast} has changed since: give --profile again to take it as it "
        "is now", "spellings: 1 entry from the kept profile podcast"]
    assert "Zorblatians, ask" in (folder / "talk.srt").read_text(encoding="utf-8")
    assert cli.main(["settings", str(run.source)]) == 0
    rows = capsys.readouterr().out.splitlines()
    assert len(rows) == 25 and rows[-1] == 'spellings: "Americans" = "Zorblatians"  (from the kept profile podcast)'


def test_writing_a_profile_keeps_changes_and_takes_out_the_entries_of_its_spelling_list(data):
    path = write(data / "profiles/podcast.toml", BAKERS)
    shown_by_a_form = profiles.find("podcast").values
    assert shown_by_a_form == {"transcribe": {"prompt": "Zorblat"}, "spellings": BAKERS_LIST}
    # A form that shows some of the settings sends back the others as it read them: the list stays
    profiles.write("podcast", {**shown_by_a_form, "subtitles": {"max_line": 34}})
    assert path.read_text(encoding="utf-8") == settings.template(settings.PROFILE).replace(
        '# prompt = ""', 'prompt = "Zorblat"').replace("# max_line = 42", "max_line = 34").replace(
        "There is no entry by default.\n", 'There is no entry by default.\n\n"Trellem" = "Trellum"\n"Quibix" = '
        '"Quibbix"\n')
    # With the setting's line there, the file's own lines stay
    write(path, BAKERS + "\n[subtitles]\n# max_line = 42\n")
    profiles.write("podcast", {"subtitles": {"max_line": 34}, "spellings": {"Quibix": "Quibbyx", "le van": "levain"}})
    assert path.read_text(encoding="utf-8") == (
        '[transcribe]\n# prompt = ""\n\n[spellings]\n# the bakers\n"Quibix" = "Quibbyx"\n"le van" = "levain"\n\n'
        "[subtitles]\nmax_line = 34\n")
    profiles.write("podcast", {"subtitles": {"max_line": 34}})
    assert profiles.find("podcast").values == {"subtitles": {"max_line": 34}}
    # A list with a form too long for the profile's line is not written
    with pytest.raises(settings.SettingsError, match="the form to write may have 16 characters at most"):
        profiles.write("podcast", {"subtitles": {"max_line": 33}, "spellings": {"TZQ": "Trellum-Zorblat-Quibb"}})
    assert profiles.find("podcast").values == {"subtitles": {"max_line": 34}}


def test_set_spelling_writes_an_entry_for_every_video_or_for_one_in_a_file_like_the_one_to_edit(data, tmp_path):
    folder = tmp_path / "talk.mp3.transcript"
    last = "There is no entry by default.\n"
    assert profiles.set_spelling(" Trel  lem ", "Trellum") == data / "settings.toml"
    assert (data / "settings.toml").read_text(encoding="utf-8") == settings.template(settings.EVERY).replace(
        last, last + '\n"Trel lem" = "Trellum"\n')
    assert profiles.set_spelling("Quibix", "Quibbix", folder) == folder / "settings.toml"
    assert (folder / "settings.toml").read_text(encoding="utf-8") == settings.template(settings.VIDEO).replace(
        last, last + '\n"Quibix" = "Quibbix"\n')
    assert settings.spellings(profiles.in_effect(folder, {})) == [
        ("Trel lem", "Trellum", data / "settings.toml"), ("Quibix", "Quibbix", folder / "settings.toml")]
    # Changed where it is, and taken out; another file's entry is taken back by the form as it is heard
    profiles.set_spelling("Quibix", "Quibbyx", folder)
    profiles.set_spelling("Trel lem", "Trel lem", folder)
    assert settings.spellings(profiles.in_effect(folder, {})) == [
        ("Trel lem", "Trel lem", folder / "settings.toml"), ("Quibix", "Quibbyx", folder / "settings.toml")]
    for heard in ("Quibix", "Trel lem", "Zorblatt"):
        profiles.set_spelling(heard, None, folder)
    assert (folder / "settings.toml").read_text(encoding="utf-8") == settings.template(settings.VIDEO)
    assert profiles.set_spelling("Trel lem", None) == data / "settings.toml"
    assert (data / "settings.toml").read_text(encoding="utf-8") == settings.template(settings.EVERY)
    assert not list(data.glob("*.part")) and not list(folder.glob("*.part"))


def test_set_spelling_without_write_checks_and_writes_nothing(data, tmp_path):
    folder = tmp_path / "talk.mp3.transcript"
    assert profiles.set_spelling("Trellem", "Trellum", folder, write=False) == folder / "settings.toml"
    assert profiles.set_spelling("Trellem", "Trellum", write=False) == data / "settings.toml"
    assert not folder.exists() and not data.exists()
    own = write(folder / "settings.toml", "[subtitles]\nmax_line = 33\n")
    with pytest.raises(settings.SettingsError, match="the form to write may have 16 characters at most"):
        profiles.set_spelling("TZQ", "Trellum-Zorblat-Quibb", folder, write=False)
    profiles.set_spelling("TZQ", "Trellum-Zorblat", folder, write=False)
    assert own.read_text(encoding="utf-8") == "[subtitles]\nmax_line = 33\n"


def test_set_spelling_makes_no_file_to_take_out_an_entry_that_no_file_holds(data, tmp_path):
    assert profiles.set_spelling("Trellem", None) == data / "settings.toml"
    assert profiles.set_spelling("Trellem", None, tmp_path / "p") == tmp_path / "p/settings.toml"
    assert not data.exists() and not (tmp_path / "p").exists()


@pytest.mark.parametrize("every, own, heard, to_write, error", [
    (None, None, "...", "Trellum", r'^\[spellings\] "\.\.\." = "Trellum": the form heard: it holds no letter and no '
                                   "digit$"),
    (None, None, "Dr", "Dr.", r'^\[spellings\] "Dr" = "Dr\.": the form to write may not end with'),
    # A setting's name: a file's reading refuses it, so it is refused before a file is made unreadable with it
    (None, None, "name", "nom", r'^\[spellings\] "name" = "nom": name is a setting, and goes under \[speakers\]; the '
                                "spelling list cannot correct the word name$"),
    # With the settings in effect for the video: its line's width comes from the data folder's file
    ("[subtitles]\nmax_line = 33\n", None, "TZQ", "Trellum-Zorblat-Quibb",
     r'^<own> and <every>: \[spellings\] "TZQ" = "Trellum-Zorblat-Quibb" with subtitles.max_line = 33: the form to '
     r"write may have 16 characters at most \(half a line\), it has 21$"),
    # A file that cannot be read as it is, and a list that a hand wrote in its own way
    (None, "[spellings\n", "Trellem", "Trellum", "^<own>: .*; text goes in double quotes, numbers without them$"),
    (None, '[spellings]\n"Trellem" = """\nTrelum"""\n', "Trellem", "Trellum",
     r"^<own>: its \[spellings\] cannot be changed from here: change it in an editor$"),
    ("[subtitles]\nmax_line = 20\n", None, "Trellem", "Trellum", "^<every>: subtitles.max_line = 20: a whole number"),
])
def test_set_spelling_writes_nothing_when_the_entry_or_a_file_cannot_be_used(data, tmp_path, every, own, heard,
                                                                              to_write, error):
    folder = tmp_path / "talk.mp3.transcript"
    files = {"every": data / "settings.toml", "own": folder / "settings.toml"}
    for name, text in (("every", every), ("own", own)):
        if text is not None:
            write(files[name], text)
    for name, path in files.items():
        error = error.replace(f"<{name}>", re.escape(str(path)))
    with pytest.raises(settings.SettingsError, match=error):
        profiles.set_spelling(heard, to_write, folder)
    assert [path.read_text(encoding="utf-8") if path.exists() else None for path in files.values()] == [every, own]


def test_set_spelling_takes_out_an_entry_that_stops_the_videos_settings_from_being_used(data, tmp_path):
    folder = tmp_path / "talk.mp3.transcript"
    own = write(folder / "settings.toml", '[spellings]\n"TZQ" = "Trellum-Zorblat-Quibb"\n"Quibix" = "Quibbix"\n')
    write(data / "settings.toml", "[subtitles]\nmax_line = 33\n")  # narrowed after the entry was written
    with pytest.raises(settings.SettingsError, match="the form to write may have 16 characters at most"):
        profiles.in_effect(folder, {})
    with pytest.raises(settings.SettingsError, match="the form to write may have 16 characters at most"):
        profiles.set_spelling("Quibix", "Quibbyx", folder)
    profiles.set_spelling("TZQ", None, folder)
    assert own.read_text(encoding="utf-8") == '[spellings]\n"Quibix" = "Quibbix"\n'
    assert profiles.in_effect(folder, {}).settings.spellings == {"Quibix": "Quibbix"}


def test_set_spelling_checks_a_videos_entry_with_the_profile_its_project_keeps(data, tmp_path):
    folder = tmp_path / "talk.mp3.transcript"
    kept = {"profile": {"name": "podcast", "settings": {"subtitles": {"max_line": 33}}}}
    write(folder / "project.json", json.dumps(kept))
    # What to change is the entry: nothing is said of transcribing the video again with another profile
    with pytest.raises(settings.SettingsError, match=r"settings\.toml and the kept profile podcast: \[spellings\] "
                                                     r".* \(half a line\), it has 21$"):
        profiles.set_spelling("TZQ", "Trellum-Zorblat-Quibb", folder)
    assert not (folder / "settings.toml").exists()
    profiles.set_spelling("TZQ", "Trellum-Zorblat", folder)
    assert profiles.in_effect(folder, kept).settings.spellings == {"TZQ": "Trellum-Zorblat"}
