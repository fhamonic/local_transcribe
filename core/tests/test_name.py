"""`name` and the voice library's commands on a project folder: rendering again without the video or the engines (no
file changed when nothing changes), two labels of one name, registering a voice then naming it by voice in a second
project transcribed, the questions and their commands, decisions carried to another diarization, a missing
voiceprints entry or one not made of the folder's turns and audio under this recipe, exports edited by hand, a name
the library does not know, files of the library that cannot be read, files that are not those project.json names, what
is given instead of a project folder, a project folder that cannot be written, `voices add` from a project and from a
file, `voices list` and `voices rename`, a project made on another system, a run without the voices extra, and a
`name` run during a transcription. One project is made per session by a whole run with the fake engines and the
stand-in Embedder, and copied for each test with its data folder."""
import argparse
import json
import math
import re
import shlex
import shutil
import sys
from dataclasses import replace
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest

from conftest import NO_EXTRA, ffmpeg_or_skip
from local_transcribe import (cli, diarize, edits, library, media, models, naming, pipeline, settings, speakers, srt,
                              steps, transcript, voiceprint)
from test_pipeline import (M1_SENTENCES, M1_SRT, M1_TEXT, SPEAKERS_SRT, SPEAKERS_TEXT, Run, project, stand_in_embedder,
                           stand_in_row)

FIXTURES = Path(__file__).parent / "fixtures"
CONSENT = "a voiceprint is biometric data: register someone's voice only with their agreement"
# speaker_1 is A, speaker_2 B (test_pipeline.py's SPEAKERS_SRT)


@pytest.fixture(scope="session")
def prebuilt(tmp_path_factory) -> Path:
    """A folder holding a project made by a whole run, videos/talk.mp3.transcript, its video and its data folder
    (data/, with the voiceprints' cache entry)."""
    if sys.platform == "win32":
        pytest.skip("the fake server is started through its shebang")
    ffmpeg_or_skip()
    tmp = tmp_path_factory.mktemp("prebuilt")
    with pytest.MonkeyPatch.context() as mp:
        Run(tmp, mp)()
    return tmp


@pytest.fixture
def made(prebuilt, tmp_path, monkeypatch) -> Path:
    """A copy of the prebuilt project and of its data folder, which LT_DATA_DIR names."""
    folder = tmp_path / "talk.mp3.transcript"
    shutil.copytree(prebuilt / "videos/talk.mp3.transcript", folder)
    shutil.copytree(prebuilt / "data", tmp_path / "data")
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("LT_VOICES_DIR", raising=False)
    return folder


def state(folder: Path) -> dict:
    """Every file under `folder`: its bytes and its time."""
    return {p.relative_to(folder): (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()}


def command(capsys, *args) -> tuple[int, list[str]]:
    """cli.main(args): its exit code and the lines it wrote to stderr."""
    code = cli.main([str(a) for a in args])
    return code, capsys.readouterr().err.splitlines()


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def files_line(folder: Path) -> str:
    return f"14 words, 6 sentences; subtitles: {folder / 'talk.srt'}; text: {folder / 'talk.txt'}"


def entry_vectors(folder: Path) -> dict:
    """The voiceprints of the project in `folder`, from its cache entry."""
    p = project(folder)
    return pipeline._voiceprints_of(p["id"], p["steps"]["embed"], ["speaker_1", "speaker_2"])


def test_name_right_after_transcribe_changes_no_file_and_says_nothing_new(made, prebuilt, capsys, tmp_path):
    # Without a voice library or edits.json, transcribe made Milestone 2's exports and created neither
    assert (read(made / "talk.srt"), read(made / "talk.txt")) == (SPEAKERS_SRT, SPEAKERS_TEXT)
    assert not (prebuilt / "data/voices").exists() and not (made / "edits.json").exists()
    before = state(made)
    assert command(capsys, "name", made) == (0, [files_line(made)])
    assert state(made) == before and not (tmp_path / "data/voices").exists()
    # A choice that changes nothing makes no edits.json
    assert command(capsys, "name", made, "A", "--auto") == (0, [files_line(made)])
    assert state(made) == before
    # An empty voice library: still nothing new said, nothing in the project folder changed; the project, whose
    # voiceprints are there, is registered naming nobody
    (tmp_path / "data/voices").mkdir()
    assert command(capsys, "name", made) == (0, [files_line(made)])
    assert state(made) == before
    assert library.registry() == {project(made)["id"]: {"folder": str(made), "people": []}}
    # A registry that cannot be read is warned of, after the result
    registry = tmp_path / "data/voices/projects.json"
    registry.write_text("[]", encoding="utf-8")
    assert command(capsys, "name", made) == (0, [files_line(made), "warning: the voice library's registry was not "
                                                 f"updated: {registry} is not the voice library's registry"])
    assert state(made) == before


def test_two_labels_of_one_name_are_one_speaker_in_the_exports_and_transcript_json_keeps_them(made, capsys):
    first = json.loads(read(made / "transcript.json"))
    assert command(capsys, "name", made, "A", "Trellum")[0] == 0
    assert command(capsys, "name", made, "speaker_2", "Trellum")[0] == 0
    # One speaker: cut at punctuation alone, with no names, as without speakers
    assert (read(made / "talk.srt"), read(made / "talk.txt")) == (M1_SRT, M1_TEXT)
    t = json.loads(read(made / "transcript.json"))
    assert t["speakers"] == first["speakers"] and t["words"] == first["words"]
    assert t["sentences"] == [[*s, 0] for s in M1_SENTENCES]
    p = project(made)
    assert [(s["name"], s["person"], s["by"]) for s in p["speakers"]] == [("Trellum", None, "you")] * 2
    labels = json.loads(read(made / "edits.json"))["speakers"]["labels"]
    assert labels == {"speaker_1": {"name": "Trellum", "turns": [[0, 2000], [4000, 6000], [8000, 10000]]},
                      "speaker_2": {"name": "Trellum", "turns": [[2000, 4000], [6000, 8000], [10000, 11000]]}}


def test_two_labels_of_one_name_in_sentences_of_their_own_are_one_speaker_too():
    words = [transcript.Word(" One", 0, 500, 0.9), transcript.Word(" two.", 500, 1000, 0.9),
             transcript.Word(" Three", 3000, 3500, 0.9), transcript.Word(" four.", 3500, 4000, 0.9)]
    exclusive = {"speaker_1": [[0.0, 2.0]], "speaker_2": [[2.5, 5.0]]}
    named = {"speaker_1": "Trellum", "speaker_2": "Trellum"}
    said = pipeline._said(words, {"exclusive_diarization": exclusive, "diarization": exclusive}, settings.DEFAULTS,
                          named)
    assert said.sentence_labels == ["speaker_1", "speaker_2"] and said.names is None
    assert speakers.names(said.sentence_labels, said.letters, named=named) is None


def test_a_registered_voice_names_its_speaker_by_voice_in_another_project_transcribed(made, prebuilt, capsys,
                                                                                      tmp_path, monkeypatch):
    # The stand-in's speakers have under 10 s of pieces: named by voice from 2 s here
    data = tmp_path / "data/settings.toml"
    data.write_text("[voices]\nname_min_speech_ms = 2000\n", encoding="utf-8")
    code, err = command(capsys, "name", made, "a", "Zorblat", "--register")
    assert code == 0, err
    assert err == [f"setting voices.name_min_speech_ms = 2000, from {data}", CONSENT,
                   "A's voiceprint is now a sample of Zorblat (new in the voice library)", files_line(made)]
    (person,) = library.read().people
    (sample,) = person.samples
    p, vectors = project(made), entry_vectors(made)
    assert sample["vector"] == vectors["speaker_1"]["vector"] and sample["recording"] == p["steps"]["audio"]["output"][
        "pcm_sha256"]
    assert (sample["seconds"], sample["pieces"]) == (vectors["speaker_1"]["seconds"], 3)
    assert sample["source"] == {"kind": "project-speaker", "project_id": p["id"], "folder": str(made),
                                "file": p["source"]["path"], "label": "speaker_1",
                                "turns_sha256": p["steps"]["embed"]["input"]["turns_sha256"]}
    assert json.loads(read(made / "edits.json"))["speakers"]["labels"] == {
        "speaker_1": {"person": person.id, "name": "Zorblat", "turns": [[0, 2000], [4000, 6000], [8000, 10000]]}}
    assert read(made / "talk.srt").startswith("1\n00:00:00,000 --> 00:00:01,570\nZorblat: And so, my\n\n")
    assert library.registry() == {p["id"]: {"folder": str(made), "people": [person.id]}}
    assert [(s["name"], s["by"]) for s in p["speakers"]] == [("Zorblat", "you"), ("Speaker B", None)]
    assert p["settings"]["voices"]["name_min_speech_ms"] == 2000
    # A second project of the video, with an id and voiceprints of its own, transcribed again: all reused. Its
    # edits.json names B, but for an earlier diarization, in which B's turns were speaker_7's
    second = tmp_path / "second"
    shutil.copytree(prebuilt / "videos/talk.mp3.transcript", second)
    other = "e" * 32
    pipeline.write_json(second / "project.json", {**project(second), "id": other})
    shutil.copytree(tmp_path / "data/vectors" / p["id"], tmp_path / "data/vectors" / other)
    b_turns = [[2000, 4000], [6000, 8000], [10000, 11000]]
    pipeline.write_json(second / "edits.json", {"format": 1, "speakers": {
        "turns_sha256": "0" * 64, "labels": {"speaker_7": {"name": "Trellum", "turns": b_turns}}, "removed": []}})
    # A removed.json that cannot be read is warned of: the people it removes may be named again
    removed = tmp_path / "data/voices/removed.json"
    removed.write_text("{", encoding="utf-8")
    run = Run(tmp_path / "engines", monkeypatch)
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    run(out=second, source=prebuilt / "videos/talk.mp3")
    q = project(second)
    assert q["reused"] == ["audio", "transcribe", "diarize", "embed"]
    assert f"warning: {removed} {REMOVED_UNREAD}" in run.messages
    assert run.messages[-3:] == [
        "the speaker named Trellum on an earlier diarization is now B, which holds 100% of that speech",
        "named by voice: A Zorblat (1.00)", files_line(second)]
    assert json.loads(read(second / "edits.json")) == {"format": 1, "speakers": {
        "turns_sha256": q["steps"]["embed"]["input"]["turns_sha256"],
        "labels": {"speaker_2": {"name": "Trellum", "turns": b_turns}}, "removed": []}}
    assert [(s["name"], s["person"], s["by"]) for s in q["speakers"]] == [("Zorblat", person.id, "voice"),
                                                                          ("Trellum", None, "you")]
    assert q["speakers"][0]["score"] == 1.0 and q["questions"] == []
    assert read(second / "talk.srt") == read(made / "talk.srt").replace("Speaker B", "Trellum")
    assert library.registry() == {p["id"]: {"folder": str(made), "people": [person.id]},
                                  other: {"folder": str(second), "people": [person.id]}}
    # Registered once: the same speaker again is refused, nothing written
    before = (state(tmp_path / "data/voices"), state(second))
    code, err = command(capsys, "name", second, "A", "Zorblat", "--register")
    assert (code, err[-1]) == (1, "error: this voice is already a sample of Zorblat")
    assert (state(tmp_path / "data/voices"), state(second)) == before


REMOVED_UNREAD = "cannot be read: people removed from the voice library may be named again until it is corrected"


def at(vector: list[float], score: float, axis: int) -> list[float]:
    """A unit vector whose cosine with the unit `vector` is `score`, the rest of its length along another direction
    (`axis` with `vector`'s part on it taken out)."""
    other = [(1.0 if i == axis else 0.0) - vector[axis] * x for i, x in enumerate(vector)]
    norm = math.sqrt(sum(x * x for x in other))
    return [score * x + math.sqrt(1 - score * score) * y / norm for x, y in zip(vector, other)]


def person_scoring(name: str, vector: list[float], score: float, axis: int = 0) -> library.Person:
    """A person of the library whose reference scores `score` against `vector`."""
    unit = voiceprint.vector_of([vector])
    source = {"kind": library.FILE_RANGES, "file": "/v.mp3", "bytes": 1, "ranges_ms": [[0, 1000 + axis]]}
    return library.add(name, library.sample(at(unit, score, axis), 30.0, 3, f"elsewhere{axis}", source), False,
                       0.6).person


def test_a_question_says_its_score_and_the_commands_that_answer_it(made, capsys):
    vectors = entry_vectors(made)
    quibbix = person_scoring("Quibbix", vectors["speaker_1"]["vector"], 0.55)
    code, err = command(capsys, "name", made)
    assert code == 0
    assert err == [f'A: is this Quibbix? (0.55); if so: local-transcribe name "{made}" A "Quibbix", if not: '
                   f'local-transcribe name "{made}" A --not "Quibbix"', files_line(made)]
    p = project(made)
    assert p["questions"] == [{"label": "speaker_1", "letter": "A", "ask": {
        "people": [quibbix.id], "names": ["Quibbix"], "scores": [0.55], "too": False, "twin": None}}]
    assert (p["speakers"][0]["score"], p["speakers"][0]["by"]) == (0.55, None)
    assert command(capsys, "name", made, "A", "--not", "quibbix")[0] == 0
    p = project(made)
    assert p["questions"] == [] and p["speakers"][0]["score"] is None
    assert json.loads(read(made / "edits.json"))["speakers"]["labels"]["speaker_1"]["not"] == [quibbix.id]
    # The registry lists the people edits.json holds, a refusal's too
    assert library.registry() == {p["id"]: {"folder": str(made), "people": [quibbix.id]}}
    # Naming A that person takes back the refusal; --auto then leaves no decision, and the question comes back
    assert command(capsys, "name", made, "A", "Quibbix")[0] == 0
    assert [(s["name"], s["person"], s["by"]) for s in project(made)["speakers"]][0] == ("Quibbix", quibbix.id, "you")
    assert json.loads(read(made / "edits.json"))["speakers"]["labels"]["speaker_1"] == {
        "person": quibbix.id, "name": "Quibbix", "turns": [[0, 2000], [4000, 6000], [8000, 10000]]}
    assert command(capsys, "name", made, "A", "--auto")[1] == err
    assert json.loads(read(made / "edits.json"))["speakers"]["labels"] == {}
    # B kept unnamed: never named or asked about by voice, even for a person its voice is close to
    person_scoring("Vexmorn", vectors["speaker_2"]["vector"], 0.9, axis=1)
    assert command(capsys, "name", made, "B", "--unnamed")[0] == 0
    assert json.loads(read(made / "edits.json"))["speakers"]["labels"] == {
        "speaker_2": {"unnamed": True, "turns": [[2000, 4000], [6000, 8000], [10000, 11000]]}}
    p = project(made)
    assert [(s["name"], s["person"], s["by"], s["score"]) for s in p["speakers"]][1] == ("Speaker B", None, "you", None)
    assert [q["label"] for q in p["questions"]] == ["speaker_1"]


def test_the_lines_of_named_speakers_unknown_names_and_each_kind_of_question():
    ask = naming.Ask
    outcomes = {
        "speaker_1": naming.Outcome("Zorblat", "1" * 32, "voice", 0.912, None),
        "speaker_2": naming.Outcome("Speaker B", None, None, 0.62, ask(["1", "2"], ["Quibbix", "Vexmorn"],
                                                                       [0.62, 0.58])),
        "speaker_3": naming.Outcome("Speaker C", None, None, 0.7, ask(["1"], ["Zorblat"], [0.7], True, 0.71,
                                                                      "speaker_1")),
        "speaker_4": naming.Outcome("Grozzik", "9" * 32, "you", None, None, unknown=True),
        "speaker_5": naming.Outcome("Plorvic", "3" * 32, "voice", 0.774, None)}
    letters = {f"speaker_{n}": letter for n, letter in zip(range(1, 6), "ABCDE")}
    folder = Path("/projects/talk.mp3.transcript")
    c = f'local-transcribe name "{folder}"'
    assert pipeline._told(outcomes, letters, folder) == [
        "named by voice: A Zorblat (0.91), E Plorvic (0.77)",
        f'B: Quibbix or Vexmorn? (0.62, 0.58); if Quibbix: {c} B "Quibbix", if Vexmorn: {c} B "Vexmorn"',
        f'C: is this Zorblat too? (0.71 with A); if so: {c} C "Zorblat", if not: {c} C --not "Zorblat"',
        "D: Grozzik is not in the voice library (kept as named)"]
    # A score is shown on its side of the limits it was read against: 0.5996 is under name_min_score's 0.6
    asked = {"speaker_1": naming.Outcome("Speaker A", None, None, 0.5996, ask(["1"], ["Zorblat"], [0.5996]))}
    assert pipeline._told(asked, letters, folder, settings.DEFAULTS.voices)[0].startswith(
        "A: is this Zorblat? (0.5996); if so")
    # With files the library leaves out, a person not in it may be in one: any, or those it may hold
    hedged = ["D: Grozzik is not in the voice library, or in a file it leaves out (kept as named)"]
    unknown = {"speaker_4": outcomes["speaker_4"]}
    assert pipeline._told(unknown, letters, folder, unreadable=True) == hedged
    assert pipeline._told(unknown, letters, folder, left_out=frozenset({"9" * 32})) == hedged
    assert pipeline._told(unknown, letters, folder, left_out=frozenset({"1" * 32})) == [
        "D: Grozzik is not in the voice library (kept as named)"]


@pytest.mark.parametrize("text", ["Zorblat", "l'\u00e9t\u00e9", "Zor \"Z\" Blat", "/videos/50$ talk", "a`b", "a\\b",
                                  "Zorblat!", "it's $5", "/videos/l'\u00e9t\u00e9 50$"])
def test_a_printed_argument_is_read_back_as_it_is_by_bash_in_double_quotes_unless_it_must_not_be(text):
    word = pipeline.shell_word(text, windows=False)
    assert shlex.split(f"name {word}") == ["name", text]
    assert (word == f'"{text}"') == (not set(text) & set('"$`\\!'))


@pytest.mark.parametrize("text, word", [
    ("C:\\Vid\u00e9os\\l'\u00e9t\u00e9", '"C:\\Vid\u00e9os\\l\'\u00e9t\u00e9"'),
    ("C:\\50$\\talk", "'C:\\50$\\talk'"),
    ('Zor "Z" l\'Blat', "'Zor \"Z\" l''Blat'"),
    ("l\u2019\u00e9t\u00e9 $5", "'l\u2019\u2019\u00e9t\u00e9 $5'"),
    ("\u201cZorblat\u201d", "'\u201cZorblat\u201d'"),
])
def test_a_printed_argument_is_quoted_as_powershell_reads_it_on_windows(text, word):
    assert pipeline.shell_word(text, windows=True) == word


def test_a_question_about_a_name_a_shell_would_change_prints_a_command_that_gives_it_back():
    name, folder = 'Zor "Z" Blat', Path("/projects/50$ talk.mp3.transcript")
    asked = {"speaker_1": naming.Outcome("Speaker A", None, None, 0.55, naming.Ask(["1"], [name], [0.55]))}
    (line,) = pipeline._told(asked, {"speaker_1": "A"}, folder)
    w = pipeline.shell_word
    assert line == (f"A: is this {name}? (0.55); if so: local-transcribe name {w(str(folder))} A {w(name)}, if not: "
                    f"local-transcribe name {w(str(folder))} A --not {w(name)}")
    if sys.platform != "win32":
        so = line.split("if so: ")[1].split(", if not: ")[0]
        assert shlex.split(so) == ["local-transcribe", "name", str(folder), "A", name]


def test_decisions_follow_the_speakers_to_another_diarization_and_are_told(made, capsys):
    # Written for a diarization where A's turns were speaker_9's
    earlier = {"format": 1, "speakers": {"turns_sha256": "0" * 64, "labels": {
        "speaker_9": {"name": "Trellum", "turns": [[0, 2000], [4000, 6000], [8000, 10000]]},
        "speaker_8": {"name": "Plorvic", "turns": [[20000, 30000]]}}, "removed": []}}
    pipeline.write_json(made / "edits.json", earlier)
    code, err = command(capsys, "name", made)
    assert code == 0
    assert err == ["the speaker named Trellum on an earlier diarization is now A, which holds 100% of that speech",
                   "Plorvic's speaker of an earlier diarization is no longer found: name it again", files_line(made)]
    sha = project(made)["steps"]["embed"]["input"]["turns_sha256"]
    assert json.loads(read(made / "edits.json")) == {"format": 1, "speakers": {"turns_sha256": sha, "labels": {
        "speaker_1": {"name": "Trellum", "turns": [[0, 2000], [4000, 6000], [8000, 10000]]}}, "removed": []}}
    assert "Trellum: And so, my" in read(made / "talk.srt")
    # Told once: the next run has nothing to carry
    assert command(capsys, "name", made)[1] == [files_line(made)]


def test_without_its_voiceprints_entry_decisions_still_apply_and_nothing_is_registered(made, capsys, tmp_path):
    vector = entry_vectors(made)["speaker_1"]["vector"]
    # An entry whose record is not the one project.json names is none; without a voice library, nothing new is said
    p = project(made)
    path = pipeline._entry_path(p["id"], p["steps"]["embed"])
    data = json.loads(read(path))
    data["steps"]["embed"]["seconds"] += 1
    path.write_text(json.dumps(data), encoding="utf-8")
    assert command(capsys, "name", made) == (0, [files_line(made)])
    person_scoring("Quibbix", vector, 0.9)
    assert command(capsys, "name", made) == (0, [pipeline.NO_VOICEPRINTS, files_line(made)])
    shutil.rmtree(tmp_path / "data/vectors")
    code, err = command(capsys, "name", made)
    assert (code, err) == (0, [pipeline.NO_VOICEPRINTS, files_line(made)])
    assert pipeline.NO_VOICEPRINTS == ("no voiceprints for this project: run local-transcribe transcribe on its "
                                       "video to make them")
    before = state(made)
    code, err = command(capsys, "name", made, "B", "Zorblat", "--register")
    assert (code, err[-1]) == (1, f"error: B has no voiceprint to register: {pipeline.NO_VOICEPRINTS}")
    assert state(made) == before and [p.name for p in library.read().people] == ["Quibbix"]
    assert command(capsys, "name", made, "B", "Trellum")[0] == 0
    assert "Speaker A: And so, my" in read(made / "talk.srt") and "Trellum: fellow" in read(made / "talk.srt")
    assert library.registry() == {}


REGISTER_A = f"error: A has no voiceprint to register: {pipeline.NO_VOICEPRINTS}"


def test_voiceprints_not_made_of_the_turns_and_audio_the_folder_holds_are_none(made, capsys, tmp_path):
    entry = pipeline._opened(made).vectors()["speaker_1"]
    # A redo stopped after its new diarization: the entry's labels, on each other's turns
    written = (made / "diarization.json").read_bytes()
    data = json.loads(written)
    for segment in data["engine_output"]["segments"]:
        segment["speaker"] = 3 - segment["speaker"]
    pipeline.write_json(made / "diarization.json", data)
    before = state(made)
    assert command(capsys, "name", made, "A", "Zorblat", "--register") == (1, [REGISTER_A])
    assert state(made) == before and not (tmp_path / "data/voices").exists()
    (made / "diarization.json").write_bytes(written)
    # A run stopped after the audio of another video; a sample is of the recording its voiceprint was made of
    p = project(made)
    audio = p["steps"]["audio"]
    pipeline.write_json(made / "project.json", {**p, "steps": {**p["steps"], "audio": {
        **audio, "output": {**audio["output"], "pcm_sha256": "0" * 64}}}})
    code, err = command(capsys, "voices", "add", "Zorblat", "--project", made, "--speaker", "A")
    assert (code, err[-1]) == (1, f"error: A has no voiceprint to add: {pipeline.NO_VOICEPRINTS}")
    assert pipeline._opened(made).sample("speaker_1", entry)["recording"] == p["steps"]["embed"]["input"]["pcm_sha256"]


def test_voiceprints_made_under_another_model_or_recipe_are_none(made, capsys, tmp_path, monkeypatch):
    for name, value in (("RECIPE", "another-model/another-fbank/1"), ("MODEL", "another-model")):
        with monkeypatch.context() as m:
            m.setattr(voiceprint, name, value)
            assert command(capsys, "name", made, "A", "Zorblat", "--register") == (1, [REGISTER_A])
    assert not (tmp_path / "data/voices").exists()
    assert command(capsys, "name", made, "A", "Zorblat", "--register")[0] == 0


def test_subtitles_edited_by_hand_are_kept_and_the_names_go_beside_them(made, capsys):
    edited = read(made / "talk.srt").replace("Americans", "Americans (sic)")
    (made / "talk.srt").write_text(edited, encoding="utf-8")
    code, err = command(capsys, "name", made, "A", "Trellum")
    assert code == 0 and read(made / "talk.srt") == edited
    assert read(made / "talk.speakers.srt") == SPEAKERS_SRT.replace("Speaker A", "Trellum")
    assert err[0] == ("warning: talk.srt was edited since it was written: kept as it is; this run's subtitles, with "
                      "the speakers, are in talk.speakers.srt; to have talk.srt written again, delete it and run again")
    assert project(made)["exports"]["talk.speakers.srt"] == models.sha256(made / "talk.speakers.srt")
    # project.json, whose exports are now in another order than a run seeds them in, is not written again for that
    before = state(made)
    assert command(capsys, "name", made)[0] == 0 and state(made) == before


def test_a_person_the_library_does_not_know_keeps_the_name_written_and_edits_json_stays(made, capsys, tmp_path,
                                                                                         monkeypatch):
    monkeypatch.setenv("LT_VOICES_DIR", str(tmp_path / "empty"))
    unknown = {"format": 1, "speakers": {"turns_sha256": project(made)["steps"]["embed"]["input"]["turns_sha256"],
                                       "labels": {"speaker_2": {"person": "f" * 32, "name": "Grozzik",
                                                                "turns": [[2000, 4000], [6000, 8000], [10000, 11000]]}},
                                       "removed": []}}
    pipeline.write_json(made / "edits.json", unknown)
    written = (made / "edits.json").read_bytes()
    code, err = command(capsys, "name", made)
    assert (code, err) == (0, ["B: Grozzik is not in the voice library (kept as named)", files_line(made)])
    assert (made / "edits.json").read_bytes() == written and "Grozzik: fellow" in read(made / "talk.srt")
    # Its voice is added to the library by `name --register`, which names B the person it adds it to
    assert command(capsys, "voices", "add", "Quibbix", "--project", made, "--speaker", "B") == (1, [
        f"error: B is named Grozzik in {made}, a voice not in this voice library; to register B's voice as Quibbix's "
        f'and name B so there: local-transcribe name "{made}" B "Quibbix" --register'])
    assert not (tmp_path / "empty").exists()
    # Removed from the library: the decision is ignored, and left for `voices remove` to clean
    (tmp_path / "empty").mkdir()
    removed = tmp_path / "empty/removed.json"
    removed.write_text(json.dumps({"format": 1, "removed": [{"id": "f" * 32, "date": "2026-12-10"}]}))
    assert command(capsys, "name", made) == (0, [files_line(made)])
    assert (made / "edits.json").read_bytes() == written and "Speaker B: fellow" in read(made / "talk.srt")
    # Carried from an earlier diarization, the decision is told as a removed voice's, its name never shown
    b_turns = unknown["speakers"]["labels"]["speaker_2"]["turns"]
    pipeline.write_json(made / "edits.json", {"format": 1, "speakers": {"turns_sha256": "0" * 64, "labels": {
        "speaker_9": {"person": "f" * 32, "name": "Grozzik", "turns": b_turns},
        "speaker_8": {"person": "f" * 32, "name": "Grozzik", "turns": [[500000, 600000]]}}, "removed": []}})
    assert command(capsys, "name", made) == (0, [
        "the speaker of a removed voice on an earlier diarization is now B, which holds 100% of that speech",
        "the speaker of a removed voice on an earlier diarization is no longer found: its decision is dropped",
        files_line(made)])
    # A removed.json that cannot be read is warned of: the removed person's name comes back. Neither it nor a file
    # that is no person's may hold Grozzik, or a person --not names
    removed.write_text("{", encoding="utf-8")
    notes = tmp_path / "empty/notes.json"
    notes.write_text("{}", encoding="utf-8")
    left_out = [f"warning: {removed} {REMOVED_UNREAD}",
                f"warning: {notes} is not named as a person's file is (32 hexadecimal digits, then .json): left out"]
    assert command(capsys, "name", made) == (0, [
        *left_out, "B: Grozzik is not in the voice library (kept as named)", files_line(made)])
    assert command(capsys, "name", made, "A", "--not", "Zorblat") == (1, [
        *left_out, "error: Zorblat is not in the voice library: --not takes the name of one of its people"])


def test_a_persons_file_the_library_cannot_read_is_warned_of_and_its_name_may_be_theirs(made, capsys, tmp_path):
    assert command(capsys, "name", made, "A", "Zorblat", "--register")[0] == 0
    (zorblat,) = library.read().people
    path = tmp_path / f"data/voices/{zorblat.id}.json"
    path.write_text(json.dumps({**zorblat.content(), "format": 2}), encoding="utf-8")  # a newer version's
    left_out, unread = f"warning: {path} cannot be read: left out", "or in a file it leaves out"
    assert command(capsys, "name", made) == (0, [
        left_out, f"A: Zorblat is not in the voice library, {unread} (kept as named)", files_line(made)])
    before = state(made)
    assert command(capsys, "name", made, "B", "--not", "Zorblat") == (1, [
        left_out, f"error: Zorblat is not in the voice library, {unread}: --not takes the name of one of its people"])
    assert state(made) == before
    # Nor is A's voice added to anyone, while the person it is named may be in that file
    voices = state(path.parent)
    assert command(capsys, "voices", "add", "Zorblat", "--project", made, "--speaker", "A") == (1, [
        f"error: A is named Zorblat in {made}, a voice not in this voice library, or in a file it leaves out: "
        f"{path.name} cannot be read. Correct it, or move it out of {path.parent}, then run again"])
    assert (state(made), state(path.parent)) == (before, voices)
    # Named all the same, B gets the name alone
    code, err = command(capsys, "name", made, "B", "zorblat")
    assert code == 0 and err[:2] == [left_out, (
        "warning: zorblat may be in a file the voice library leaves out: B is named zorblat, but not as that person; "
        f'once the file is corrected: local-transcribe name "{made}" B "zorblat"')]
    assert json.loads(read(made / "edits.json"))["speakers"]["labels"]["speaker_2"] == {
        "name": "zorblat", "turns": [[2000, 4000], [6000, 8000], [10000, 11000]]}
    # Read, but of a name not allowed: A's person is in it, and no one of another name
    path.write_text(json.dumps({**zorblat.content(), "name": "Zorblat "}), encoding="utf-8")
    assert command(capsys, "name", made, "B", "Vexmorn") == (0, [
        f"warning: {path} has a name that is not allowed (a name may not start or end with a space): left out",
        f"A: Zorblat is not in the voice library, {unread} (kept as named)", files_line(made)])


@pytest.mark.parametrize("args, message", [
    (["B"], "after the speaker B, give one of NAME, --not NAME, --unnamed and --auto"),
    (["B", "Zorblat", "--unnamed"], "after the speaker B, give one of NAME"),
    (["--unnamed"], "give the speaker B, then NAME, --not NAME, --unnamed or --auto"),
    (["B", "--not", "Zorblat", "--register"], "--register goes with a NAME"),
    (["B", "Zorblat", "--same-person"], "--same-person goes with --register"),
])
def test_name_options_that_do_not_go_together_are_usage_errors(tmp_path, capsys, args, message):
    with pytest.raises(SystemExit) as e:  # before the folder is looked at: there is none
        cli.main(["name", str(tmp_path / "talk.mp3.transcript"), *args])
    assert e.value.code == 2 and message in capsys.readouterr().err


@pytest.mark.parametrize("args, message", [
    ([], "give --project DIR with --speaker B, or --file VIDEO with --range START-END"),
    (["--project", "p", "--speaker", "B", "--file", "v.mp3", "--range", "1-5"], "give --project DIR with --speaker B"),
    (["--project", "p"], "--project goes with --speaker B, and without --range or --models-dir"),
    (["--project", "p", "--speaker", "B", "--range", "1-5"], "--project goes with --speaker B"),
    (["--project", "p", "--speaker", "B", "--models-dir", "m"], "--project goes with --speaker B"),
    (["--file", "v.mp3"], "--file goes with one --range START-END or more, and without --speaker"),
    (["--file", "v.mp3", "--range", "1-5", "--speaker", "B"], "--file goes with one --range START-END or more"),
])
def test_voices_add_options_that_do_not_go_together_are_usage_errors(capsys, args, message):
    with pytest.raises(SystemExit) as e:
        cli.main(["voices", "add", "Zorblat", *args])
    assert e.value.code == 2 and message in capsys.readouterr().err


def test_a_range_is_start_end_each_in_hours_minutes_seconds_and_milliseconds():
    assert cli.time_range("1:02:03-1:02:04") == (3723000, 3724000)
    assert cli.time_range("1:02-1:15") == (62000, 75000) and cli.time_range("62-75.5") == (62000, 75500)
    # Minutes and seconds go past 59 only when they come first
    assert cli.time_range("75-80") == (75000, 80000) and cli.time_range("90:00-91:00") == (5400000, 5460000)
    assert cli.time_range("0:59.999-1:00") == (59999, 60000)
    for text in ("0:05-0:05", "0:06-0:05", "0:01.2345-0:02", "0:01", "1:2:3:4-5"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli.time_range(text)
    for text in ("1:75-3:00", "1:99:99-3:00:00", "0:60-1:30", "0:10-0:60.5"):  # 1:75 is a typo, not 2:15
        with pytest.raises(argparse.ArgumentTypeError, match="minutes and seconds after a colon must be under 60$"):
            cli.time_range(text)


@pytest.mark.parametrize("args, message", [
    (["E", "Zorblat"], "{made} has no speaker E: its speakers are A, B"),
    (["B", "--not", "Zorblat"], "Zorblat is not in the voice library: --not takes the name of one of its people"),
    (["B", " Zorblat"], '" Zorblat": a name may not start or end with a space'),
    (["B", " Zorblat", "--register"], '" Zorblat": a name may not start or end with a space'),
    (["B", "Zorblat", "--register"], None),
])
def test_what_name_refuses_it_says_and_writes_nothing(made, capsys, tmp_path, args, message):
    if message is None:  # B's voiceprint lost: too little speech of its own
        p = project(made)
        path = pipeline._entry_path(p["id"], p["steps"]["embed"])
        data = json.loads(read(path))
        data["labels"]["speaker_2"].update(vector=None, status=voiceprint.LITTLE_SPEECH)
        path.write_text(json.dumps(data), encoding="utf-8")
        message = "B has no voiceprint to register: too little speech of its own"
    before = state(made)
    code, err = command(capsys, "name", made, *args)
    assert (code, err[-1]) == (1, f"error: {message.format(made=made)}")
    assert state(made) == before and not (tmp_path / "data/voices").exists()
    assert command(capsys, "name", tmp_path)[1] == [
        f"error: {tmp_path} holds no project of local-transcribe: run local-transcribe transcribe first"]


def test_what_is_given_instead_of_a_project_folder_is_said(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    # A video whose project is beside it, one whose project is in the data folder, another file
    for folder in (tmp_path / "talk.mp3.transcript", tmp_path / "data/projects/clip.mp4.transcript"):
        folder.mkdir(parents=True)
        (folder / "project.json").write_text("{}", encoding="utf-8")
    for name in ("talk.mp3", "clip.mp4", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "held/project.json").mkdir(parents=True)
    (tmp_path / "torn").mkdir()
    (tmp_path / "torn/project.json").write_text("{", encoding="utf-8")
    try:
        (tmp_path / "held/project.json").read_text(encoding="utf-8")
    except OSError as e:
        why = e.strerror
    for given, message in (
            ("nope.transcript", "{}: no such folder"),
            ("talk.mp3", f"{{}} is a file: give its project folder, {tmp_path / 'talk.mp3.transcript'}"),
            ("clip.mp4", f"{{}} is a file: give its project folder, {tmp_path / 'data/projects/clip.mp4.transcript'}"),
            ("notes.txt", "{} is a file: give its project folder"),
            ("data", "{} holds no project of local-transcribe: run local-transcribe transcribe first"),
            ("held", f"{tmp_path / 'held/project.json'} cannot be read: {why}")):
        path = tmp_path / given
        assert command(capsys, "name", path, "A", "Zorblat") == (1, [f"error: {message.format(path)}"])
    code, err = command(capsys, "voices", "add", "Zorblat", "--project", tmp_path / "torn", "--speaker", "A")
    assert code == 1 and err[-1].startswith(f"error: {tmp_path / 'torn/project.json'} cannot be read: not JSON (")


M1_KEYS = ("app", "engine", "language", "media", "model", "seconds", "source", "warnings")  # Milestone 1's project.json
BROKEN_WHISPER = "{} cannot be read (TypeError(\"'int' object is not subscriptable\"))"  # a segment that is a number


def test_files_that_are_not_those_project_json_names_or_cannot_be_used_are_refused_and_left_as_they_are(
        made, prebuilt, capsys, tmp_path, monkeypatch):
    again = "run local-transcribe transcribe on its video again"

    def another(step):
        return lambda d: {**d, "steps": {**d["steps"], step: {**d["steps"][step], "model": "another"}}}
    for name, change, message in (
            ("diarization.json", another("diarize"), "{} is not the diarization project.json names"),
            ("whisper.json", another("transcribe"), "{} is not the transcription project.json names"),
            ("whisper.json", lambda d: {**d, "segments": [*d["segments"], 5]}, BROKEN_WHISPER),
            ("project.json", lambda d: {k: d[k] for k in M1_KEYS}, "{} was made by an earlier version of "
                                                                   "local-transcribe")):
        written = (made / name).read_bytes()
        pipeline.write_json(made / name, change(json.loads(written)))
        before = state(made)
        code, err = command(capsys, "name", made, "A", "Trellum")
        assert (code, err[-1]) == (1, f"error: {message.format(made / name)}: {again}")
        assert state(made) == before
        (made / name).write_bytes(written)
    # An edits.json that cannot be used: refused by every command that reads it, and kept as it is
    (made / "edits.json").write_text("{", encoding="utf-8")
    before, unusable = state(made), f"{made / 'edits.json'}: not JSON"
    code, err = command(capsys, "name", made, "A", "Trellum")
    assert code == 1 and err[-1].startswith(f"error: {unusable}")
    code, err = command(capsys, "voices", "add", "Zorblat", "--project", made, "--speaker", "A")
    assert code == 1 and err[-1].startswith(f"error: {unusable}") and library.read().people == []
    run = Run(tmp_path / "engines", monkeypatch)
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    with pytest.raises(ValueError, match=f"^{re.escape(unusable)}"):
        run(out=made, source=prebuilt / "videos/talk.mp3")
    assert state(made) == before


def test_voices_add_from_a_project_leaves_its_files_and_says_how_to_name_it_there(made, capsys, tmp_path):
    # A is named Quibbix by voice
    (tmp_path / "data/settings.toml").write_text("[voices]\nname_min_speech_ms = 2000\n", encoding="utf-8")
    quibbix = person_scoring("Quibbix", entry_vectors(made)["speaker_1"]["vector"], 0.9)
    sha = project(made)["steps"]["embed"]["input"]["turns_sha256"]
    b_named = edits.decided(None, sha, "speaker_2", [[0, 1]], name="Trellum")
    # Refused for a speaker the user named otherwise or kept unnamed, also in an edits.json of an earlier diarization
    earlier = {"format": 1, "speakers": {"turns_sha256": "0" * 64, "labels": {
        "speaker_9": {"name": "Plorvic", "turns": [[0, 2000], [4000, 6000], [8000, 10000]]}}, "removed": []}}
    for written, speaker, was in ((b_named, "B", "named Trellum"), (earlier, "A", "named Plorvic"),
                                  (edits.decided(None, sha, "speaker_2", [[0, 1]], unnamed=True), "B", "kept unnamed")):
        pipeline.write_json(made / "edits.json", written)
        code, err = command(capsys, "voices", "add", "Zorblat", "--project", made, "--speaker", speaker)
        assert (code, err[-1]) == (1, f"error: {speaker} is {was} in {made}: its voice is not Zorblat's")
    pipeline.write_json(made / "edits.json", b_named)
    assert command(capsys, "name", made)[0] == 0 and project(made)["speakers"][0]["person"] == quibbix.id
    (tmp_path / "data/voices/projects.json").unlink()  # `voices add` registers the project itself
    before = state(made)
    code, err = command(capsys, "voices", "add", "Zorblat", "--project", made, "--speaker", "A")
    assert code == 0
    assert err == [CONSENT, f"the voiceprint of A in {made} is now a sample of Zorblat (new in the voice library)",
                   f'to name it there: local-transcribe name "{made}" A "Zorblat"']
    assert state(made) == before
    # Registered with the people its exports name
    assert library.registry() == {project(made)["id"]: {"folder": str(made), "people": [quibbix.id]}}
    code, err = command(capsys, "voices", "add", "Vexmorn", "--project", made, "--speaker", "a")
    assert (code, err[-1]) == (1, "error: this voice is already a sample of Zorblat")
    # The free name the user gave B is the name it may be added under
    assert command(capsys, "voices", "add", "trellum", "--project", made, "--speaker", "B")[0] == 0
    assert [(p.name, len(p.samples)) for p in library.read().people] == [("Quibbix", 1), ("trellum", 1),
                                                                         ("Zorblat", 1)]
    # Without a voiceprint: too little speech of its own, or no voiceprints entry
    p = project(made)
    path = pipeline._entry_path(p["id"], p["steps"]["embed"])
    data = json.loads(read(path))
    data["labels"]["speaker_2"].update(vector=None, status=voiceprint.LITTLE_SPEECH)
    path.write_text(json.dumps(data), encoding="utf-8")
    code, err = command(capsys, "voices", "add", "Trellum", "--project", made, "--speaker", "B")
    assert (code, err[-1]) == (1, "error: B has no voiceprint to add: too little speech of its own")
    shutil.rmtree(tmp_path / "data/vectors")
    code, err = command(capsys, "voices", "add", "Trellum", "--project", made, "--speaker", "B")
    assert (code, err[-1]) == (1, f"error: B has no voiceprint to add: {pipeline.NO_VOICEPRINTS}")


def test_voices_add_from_a_project_takes_a_speaker_the_user_named_a_person_as_that_persons_voice_only(made, capsys,
                                                                                                       tmp_path):
    # Both close to B's voice: only the user's decision tells them apart
    b = entry_vectors(made)["speaker_2"]["vector"]
    quibbix = person_scoring("Quibbix", b, 0.9, axis=1)
    person_scoring("Zorblat", b, 0.9, axis=2)
    sha = project(made)["steps"]["embed"]["input"]["turns_sha256"]
    pipeline.write_json(made / "edits.json", edits.decided(None, sha, "speaker_2", [[0, 1]], person=quibbix.id,
                                                           name="Quibbix"))
    before = (state(made), state(tmp_path / "data/voices"))
    assert command(capsys, "voices", "add", "Zorblat", "--project", made, "--speaker", "B") == (1, [
        f"error: B is named Quibbix in {made}: its voice is not Zorblat's"])
    assert (state(made), state(tmp_path / "data/voices")) == before
    assert command(capsys, "voices", "add", "quibbix", "--project", made, "--speaker", "B") == (0, [
        CONSENT, f"the voiceprint of B in {made} is now a sample of Quibbix (0.90 against Quibbix's voice)",
        f'to name it there: local-transcribe name "{made}" B "Quibbix"'])
    assert [(p.name, len(p.samples)) for p in library.read().people] == [("Quibbix", 2), ("Zorblat", 1)]


def test_a_voice_under_same_person_min_score_against_the_person_named_is_added_only_with_same_person(made, capsys,
                                                                                                     tmp_path):
    person_scoring("Quibbix", entry_vectors(made)["speaker_1"]["vector"], 0.3)
    before = (state(made), state(tmp_path / "data/voices"))
    for args in (["name", made, "A", "Quibbix", "--register"],
                 ["voices", "add", "Quibbix", "--project", made, "--speaker", "A"]):
        code, err = command(capsys, *args)
        assert (code, err[-1]) == (1, "error: this voice scores 0.30 against Quibbix's, under voices."
                                      "same_person_min_score = 0.6: it may be another person's. If it is Quibbix's, "
                                      "add --same-person; if it is someone else's, give another name")
        assert (state(made), state(tmp_path / "data/voices")) == before
    assert command(capsys, "name", made, "A", "Quibbix", "--register", "--same-person")[0] == 0
    assert [(p.name, len(p.samples)) for p in library.read().people] == [("Quibbix", 2)]


@pytest.fixture
def stand_in(monkeypatch, tmp_path):
    """voices add --file with the stand-in Embedder, a models.ensure that downloads nothing, and a data folder of the
    test's own, which holds the models' folder: tmp_path/data, which LT_DATA_DIR names. What writes there first makes
    it; `made` copies the prebuilt one there."""
    ffmpeg_or_skip()
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    # paths.models_dir() takes LT_MODELS_DIR first: one exported for the engine tests would get ensure's file
    monkeypatch.delenv("LT_MODELS_DIR", raising=False)
    embedded = []
    monkeypatch.setattr(voiceprint, "Embedder", stand_in_embedder(embedded))

    def ensure(name, folder, on_progress=None, entry=None, on_wait=None):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).touch()
        return folder / name
    monkeypatch.setattr(models, "ensure", ensure)
    return embedded


def test_voices_add_from_a_file_embeds_its_ranges_as_stretches(stand_in, capsys, tmp_path):
    video = FIXTURES / "jfk.mp3"
    code, err = command(capsys, "voices", "add", "Zorblat", "--file", video, "--range", "0:04-0:09.5", "--range",
                        "0.5-3", "--models-dir", tmp_path / "models")
    assert code == 0, err
    assert err == ["warning: 0:00.500-0:03 lasts under 3 s: a voiceprint of short stretches is less reliable", CONSENT,
                   "the voiceprint of jfk.mp3 at 0:00.500-0:03, 0:04-0:09.500 is now a sample of Zorblat (new in the "
                   "voice library)"]
    (sample,) = library.read().people[0].samples
    assert sample["source"] == {"kind": "file-ranges", "file": str(video), "bytes": video.stat().st_size,
                                "ranges_ms": [[500, 3000], [4000, 9500]]}
    assert (sample["seconds"], sample["pieces"], len(stand_in), [len(p) for p in stand_in[0]]) == (
        8.0, 2, 1, [2 * 16000 * 2.5, 2 * 16000 * 5.5])
    assert sample["vector"] == [round(x, 7) for x in voiceprint.vector_of(map(stand_in_row, stand_in[0]))]


AT_MOST = "(20 ranges at most, evenly spread, and 10 s at most of each)"


@pytest.mark.parametrize("ranges, message", [
    (["0:01-0:01.900"], "0:01-0:01.900 lasts under 1 s: a range lasts 1 s or more"),
    (["0:01-0:03", "0:02.5-0:05"], "0:01-0:03 and 0:02.500-0:05 overlap"),
    (["0:01-0:02.5"], f"the ranges give 1.5 s of speech {AT_MOST}, under voices.min_speech_ms = 2000"),
    (["0:09-0:13"], "0:09-0:13 ends after the audio, which lasts 0:11"),
])
def test_voices_add_from_a_file_refuses_ranges_that_cannot_make_a_voiceprint(stand_in, capsys, tmp_path, ranges,
                                                                              message):
    args = [a for r in ranges for a in ("--range", r)]
    code, err = command(capsys, "voices", "add", "Zorblat", "--file", FIXTURES / "jfk.mp3", *args)
    assert (code, err[-1]) == (1, f"error: {message}")
    assert library.read().people == [] and stand_in == []


def test_voices_add_from_a_file_takes_ranges_at_their_limits(stand_in, capsys, tmp_path):
    # 1 s exactly, touching the next, 3 s exactly (not warned of), the last ending with the audio (11 s): 7 s of
    # pieces, the least speech exactly
    data = tmp_path / "data/settings.toml"
    data.parent.mkdir()
    data.write_text("[voices]\nmin_speech_ms = 7000\n", encoding="utf-8")
    code, err = command(capsys, "voices", "add", "Zorblat", "--file", FIXTURES / "jfk.mp3", "--range", "0:01-0:02",
                        "--range", "0:02-0:05", "--range", "0:08-0:11")
    assert (code, err) == (0, [
        "warning: 0:01-0:02 lasts under 3 s: a voiceprint of short stretches is less reliable", CONSENT,
        "the voiceprint of jfk.mp3 at 0:01-0:02, 0:02-0:05, 0:08-0:11 is now a sample of Zorblat (new in the voice "
        "library)"])
    (sample,) = library.read().people[0].samples
    assert (sample["seconds"], sample["pieces"]) == (7.0, 3)
    # Just under it: shown under it
    code, err = command(capsys, "voices", "add", "Quibbix", "--file", FIXTURES / "jfk.mp3", "--range", "0:01-0:02",
                        "--range", "0:02-0:05", "--range", "0:08-0:10.990")
    assert (code, err[-1]) == (1, f"error: the ranges give 6.99 s of speech {AT_MOST}, under voices.min_speech_ms = "
                                  "7000")
    # The least speech is the pieces', each cut to its central 10 s: 11 s of range give 10
    data.write_text("[voices]\nmin_speech_ms = 10500\n", encoding="utf-8")
    code, err = command(capsys, "voices", "add", "Quibbix", "--file", FIXTURES / "jfk.mp3", "--range", "0-11")
    assert (code, err[-1]) == (1, f"error: the ranges give 10.0 s of speech {AT_MOST}, under voices.min_speech_ms = "
                                  "10500")


def test_same_person_and_its_setting_reach_every_command_that_adds_a_sample(stand_in, made, capsys, tmp_path,
                                                                             monkeypatch):
    (tmp_path / "data/settings.toml").write_text("[voices]\nsame_person_min_score = 0.77\n", encoding="utf-8")
    seen, add = [], library.add

    def spy(name, new, same_person, min_score, *args, **kwargs):
        seen.append((same_person, min_score))
        return add(name, new, same_person, min_score, *args, **kwargs)
    monkeypatch.setattr(library, "add", spy)
    assert command(capsys, "name", made, "A", "Zorblat", "--register", "--same-person")[0] == 0
    assert command(capsys, "voices", "add", "Quibbix", "--project", made, "--speaker", "B", "--same-person")[0] == 0
    assert command(capsys, "voices", "add", "Vexmorn", "--file", FIXTURES / "jfk.mp3", "--range", "0:01-0:05",
                   "--same-person")[0] == 0
    assert seen == [(True, 0.77)] * 3
    listed = []
    monkeypatch.setattr(library, "listing", lambda found, min_score: listed.append(min_score) or [])
    assert cli.main(["voices", "list"]) == 0 and listed == [0.77]


def test_voices_add_from_a_file_refuses_a_name_or_a_run_without_the_voices_extra_before_extracting_or_fetching(
        tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    for module, _ in voiceprint.PACKAGES:
        monkeypatch.setitem(sys.modules, module, None)

    def never(*args, **kwargs):
        raise AssertionError("not for a run refused")
    monkeypatch.setattr(media, "extract_wav", never)
    monkeypatch.setattr(models, "ensure", never)
    assert command(capsys, "voices", "add", "Zorb\nlat", "--file", FIXTURES / "jfk.mp3", "--range", "0:01-0:05") == (
        1, ['error: "Zorb\\nlat": no line break, control or format character may be in a name'])
    code, err = command(capsys, "voices", "add", "Zorblat", "--file", FIXTURES / "jfk.mp3", "--range", "0:01-0:05")
    assert code == 1 and err[-1].startswith(f"error: {NO_EXTRA} (no numpy)")


def test_voices_list_and_rename_which_writes_again_the_projects_that_name_the_person(made, capsys, tmp_path):
    assert command(capsys, "name", made, "A", "Zorblat", "--register")[0] == 0
    person = library.read().people[0]
    library.register("f" * 32, tmp_path / "gone", [person.id], keep=True)
    # A project there that names someone else is left as it is
    (tmp_path / "other").mkdir()
    pipeline.write_json(tmp_path / "other/project.json", {"id": "e" * 32})
    library.register("e" * 32, tmp_path / "other", [], keep=True)
    assert cli.main(["voices", "list"]) == 0
    assert capsys.readouterr().out.splitlines() == [f"Zorblat: 1 sample from 1 recording, "
                                                    f"{person.samples[0]['seconds']:.1f} s of speech"]
    code, err = command(capsys, "voices", "rename", "zorblat", "Vexmorn")
    assert code == 0
    assert err == ["renamed Zorblat to Vexmorn", f"rendering {made} again", files_line(made),
                   f"1 project rendered again; not reachable, to render with local-transcribe name when it is: "
                   f"{tmp_path / 'gone'}"]
    assert read(made / "talk.srt") == SPEAKERS_SRT.replace("Speaker A", "Vexmorn")
    assert json.loads(read(made / "edits.json"))["speakers"]["labels"]["speaker_1"]["name"] == "Zorblat"
    assert command(capsys, "voices", "rename", "Trellum", "Grozzik")[1] == [
        "error: Trellum is not in the voice library"]
    # A rename stopped before the projects were written again: renaming to the same name writes them, and not the
    # person's file
    library.rename("Vexmorn", "Plindra")
    path = tmp_path / f"data/voices/{person.id}.json"
    written = (path.read_bytes(), path.stat().st_mtime_ns)
    assert command(capsys, "voices", "rename", "Plindra", "Plindra") == (0, [
        "renamed Plindra to Plindra", f"rendering {made} again", files_line(made),
        f"1 project rendered again; not reachable, to render with local-transcribe name when it is: "
        f"{tmp_path / 'gone'}"])
    assert read(made / "talk.srt") == SPEAKERS_SRT.replace("Speaker A", "Plindra")
    assert (path.read_bytes(), path.stat().st_mtime_ns) == written


def test_voices_rename_goes_on_past_a_project_it_cannot_render_and_lists_it(made, capsys, tmp_path):
    assert command(capsys, "name", made, "A", "Zorblat", "--register")[0] == 0
    # Registered after it: a copy with an id and voiceprints of its own
    second, other = tmp_path / "second", "e" * 32
    shutil.copytree(made, second)
    pipeline.write_json(second / "project.json", {**project(second), "id": other})
    shutil.copytree(tmp_path / "data/vectors" / project(made)["id"], tmp_path / "data/vectors" / other)
    assert command(capsys, "name", second)[0] == 0
    whisper = json.loads(read(made / "whisper.json"))
    pipeline.write_json(made / "whisper.json", {**whisper, "segments": [*whisper["segments"], 5]})
    broken = BROKEN_WHISPER.format(made / "whisper.json") + ": run local-transcribe transcribe on its video again"
    assert command(capsys, "voices", "rename", "Zorblat", "Quibbix") == (0, [
        "renamed Zorblat to Quibbix", f"rendering {made} again", f"warning: {made} was not rendered again: {broken}",
        f"rendering {second} again", files_line(second),
        f"1 project rendered again; not reachable, to render with local-transcribe name when it is: {made}"])
    assert read(second / "talk.srt") == SPEAKERS_SRT.replace("Speaker A", "Quibbix")


def test_a_name_of_60_characters_longer_than_a_line_gets_a_cue_with_the_first_word_and_the_rest_follows():
    # A person's name may be longer than speakers.name's half line: the layout ends, the name's line runs over
    words = [transcript.Word(f" {w}", 100 * k, 100 * k, 0.9) for k, w in enumerate("One two three. Four five.".split())]
    long = "Z" * 60
    cues = srt.cues(words, transcript.sentences(words), [long, "B"], replace(settings.DEFAULTS.subtitles, max_line=33))
    assert [c.lines for c in cues] == [[f"{long}: One"], ["two three."], ["B: Four five."]]


def unit(parts: dict[int, float]) -> list[float]:
    """The unit vector along the components `parts` ({axis: value})."""
    v = [0.0] * voiceprint.DIM
    for axis, value in parts.items():
        v[axis] = value
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


def test_naming_gets_each_labels_overlapping_turns_and_the_speech_of_its_voiceprints_pieces():
    zorblat = naming.Person("1" * 32, "Zorblat", unit({1: 1.0}))
    # Their exclusive turns do not meet; their overlapping turns share 10 s, half of B's
    content = {"exclusive_diarization": {"speaker_1": [[0.0, 20.0]], "speaker_2": [[30.0, 40.0]]},
               "diarization": {"speaker_1": [[0.0, 30.0]], "speaker_2": [[20.0, 40.0]]}}
    vectors = {"speaker_1": {"vector": unit({1: 0.9, 200: 0.436}), "seconds": 30.0},
               "speaker_2": {"vector": unit({1: 0.85, 200: 0.527}), "seconds": 30.0}}
    out = pipeline._outcomes(content, settings.DEFAULTS, pipeline._Voices(vectors, [zorblat], {}))
    assert out["speaker_1"].by == "voice" and out["speaker_2"].ask.too
    # A's voiceprint was made from 9.99 s of pieces, whatever its turns: only asked
    vectors["speaker_1"]["seconds"] = 9.99
    out = pipeline._outcomes(content, settings.DEFAULTS, pipeline._Voices(vectors, [zorblat], {}))
    assert out["speaker_1"].by is None and out["speaker_1"].ask.people == [zorblat.id]


def test_a_project_made_on_another_system_keeps_the_names_of_its_exports(made, capsys):
    # A source path as Windows records it
    p = project(made)
    pipeline.write_json(made / "project.json", {**p, "source": {**p["source"], "path": "D:\\films\\talk.mp3"}})
    files = sorted(path.name for path in made.iterdir())
    assert command(capsys, "name", made, "A", "Trellum") == (0, [files_line(made)])
    assert sorted(path.name for path in made.iterdir()) == sorted([*files, "edits.json"])
    assert read(made / "talk.srt") == SPEAKERS_SRT.replace("Speaker A", "Trellum")


def test_a_source_path_is_read_as_its_system_does_and_name_refuses_exports_windows_would_not_put_in_the_folder(
        tmp_path, capsys, monkeypatch):
    # A source path as Windows records it; and a POSIX file name may hold a backslash
    assert pipeline._recorded_source("D:\\films\\talk.mp3").stem == "talk"
    assert pipeline._recorded_source("\\\\server\\films\\talk.mp3").stem == "talk"
    assert pipeline._recorded_source("/films/a\\b.mp3").stem == "a\\b"
    # Named on Windows (its paths' rules, on any system), a project made on Linux whose video's name Windows reads as a
    # subfolder, a parent folder, a drive or a path on one, or refuses
    plain = pipeline._plain_name
    monkeypatch.setattr(pipeline, "_plain_name", lambda name, system=PureWindowsPath: plain(name, system))
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    folder = tmp_path / "talk.transcript"
    folder.mkdir()

    def made_of(path: str) -> None:
        pipeline.write_json(folder / "project.json", {
            "id": "a" * 32, "source": {"path": path}, "language": "en",
            "steps": {"audio": {"output": {"pcm_sha256": "0" * 64}}, "transcribe": {"model": "m"}}})
    for stem in ("a\\b", "..\\x", "Q: part 1", "C:\\x\\y", "Q&A?"):
        made_of(f"/films/{stem}.mp3")
        before = state(folder)
        assert command(capsys, "name", folder, "A", "Trellum") == (1, [
            f"error: {json.dumps(stem + '.srt')}, named after the video, is not a file name in {folder} on this "
            "system: run local-transcribe transcribe on its video again on this system"])
        assert state(folder) == before
    # One Windows puts in the folder goes on, to the transcription this folder lacks
    made_of("/films/Q and A, part 1.mp3")
    assert command(capsys, "name", folder, "A", "Trellum") == (1, [
        f"error: {folder / 'whisper.json'} is not the transcription project.json names: run local-transcribe "
        "transcribe on its video again"])


def test_an_export_is_a_file_of_the_project_folder_only_when_the_system_joins_its_name_there():
    # A Linux file name may hold a backslash, a colon or a question mark
    posix, windows = PurePosixPath, PureWindowsPath
    assert all(pipeline._plain_name(n, posix) for n in ("talk.srt", "a\\b.srt", "..\\notes.txt", "Q: part 1.srt",
                                                         "what?.srt"))
    # Windows reads them as a folder, a drive or a share, or refuses them in a name
    assert not any(pipeline._plain_name(n, windows) for n in (
        "a\\b.srt", "..\\notes.txt", "Q: part 1.srt", "C:\\films\\x.srt", "\\\\nas\\s\\x.srt", "ab:c.srt", "what?.srt",
        'a"b.txt', "a|b.txt", "a\x1fb.srt"))
    assert pipeline._plain_name("Chapter 2 - talk.speakers.srt", windows)
    for system in (posix, windows):
        assert not any(pipeline._plain_name(n, system) for n in ("x/y.srt", "/x.srt", "..", "a\0b.srt"))


def test_name_refuses_a_folder_it_cannot_write_or_exports_this_system_cannot_write_there_before_writing_anything(
        made, capsys, tmp_path, monkeypatch):
    # Read-only: the voiceprint is not stored for a speaker that cannot be named
    before = state(made)
    with monkeypatch.context() as m:
        m.setattr(pipeline, "_writable", lambda folder: folder != made)
        assert command(capsys, "name", made, "A", "Zorblat", "--register") == (1, [
            f"error: {made} is not writable: A cannot be named there, so its voiceprint is not stored"])
    assert state(made) == before and not (tmp_path / "data/voices").exists()
    # A NUL put in project.json by hand: no system has it in a file name
    p = project(made)
    pipeline.write_json(made / "project.json", {**p, "source": {**p["source"], "path": "/films/a\0b.mp3"}})
    before = state(made)
    assert command(capsys, "name", made, "A", "Zorblat", "--register") == (1, [
        f'error: "a\\u0000b.srt", named after the video, is not a file name in {made} on this system: run '
        "local-transcribe transcribe on its video again on this system"])
    assert state(made) == before and not (tmp_path / "data/voices").exists()


def test_without_the_voices_extra_a_run_names_by_voice_with_the_voiceprints_an_earlier_run_made(made, prebuilt, capsys,
                                                                                                tmp_path, monkeypatch):
    # A voice library naming nobody yet: transcribe, which reuses the voiceprints, registers the project all the same
    (tmp_path / "data/voices").mkdir()
    run = Run(tmp_path / "engines", monkeypatch)
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    run(out=made, source=prebuilt / "videos/talk.mp3")
    p = project(made)
    assert library.registry() == {p["id"]: {"folder": str(made), "people": []}}
    zorblat = person_scoring("Zorblat", entry_vectors(made)["speaker_1"]["vector"], 0.9)
    (tmp_path / "data/settings.toml").write_text("[voices]\nname_min_speech_ms = 2000\n", encoding="utf-8")

    def missing():
        raise voiceprint.VoicesUnavailable(f"{NO_EXTRA} (no numpy)")
    monkeypatch.setattr(voiceprint.Embedder, "versions", staticmethod(missing))
    run.messages[:] = []
    run(out=made, source=prebuilt / "videos/talk.mp3")
    assert run.messages[-3:] == [f"warning: no new voiceprints: {NO_EXTRA} (no numpy); those an earlier run made of "
                                 "these speakers are used", "named by voice: A Zorblat (0.90)", files_line(made)]
    q = project(made)
    assert q["steps"]["embed"] == p["steps"]["embed"] and q["reused"] == ["audio", "transcribe", "diarize", "embed"]
    assert q["voiceprints"] == {**p["voiceprints"], "reused": True}
    assert json.loads(read(made / "diarization.json"))["embedding_status"] == p["voiceprints"]["status"]
    assert (q["speakers"][0]["person"], q["speakers"][0]["by"]) == (zorblat.id, "voice")
    assert library.registry() == {p["id"]: {"folder": str(made), "people": [zorblat.id]}}
    # project.json still names them, for `name`
    assert command(capsys, "name", made)[1][-2:] == ["named by voice: A Zorblat (0.90)", files_line(made)]


def test_without_the_voices_extra_the_voiceprints_an_earlier_run_made_are_used_only_for_these_turns_and_least_speech(
        tmp_path, monkeypatch):
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    segments = [{"start": 0.0, "end": 2.0, "speaker": 1}, {"start": 2.0, "end": 4.0, "speaker": 2},
                {"start": 4.0, "end": 6.0, "speaker": 1}]
    turns = diarize.turns({"segments": segments})["diarization"]
    project_id, pcm = "a" * 32, "0" * 64
    key = steps.embed(pcm, turns, {"onnxruntime": "1.0"}, 2000)
    path = pipeline._entry_path(project_id, key)
    pipeline._write_voiceprints(path, {**key, "seconds": 0.1}, {
        label: voiceprint.Voiceprint(unit({n: 1.0}), voiceprint.CACHED, [[0, 2000]], 2.0)
        for n, label in enumerate(turns)})
    stored = json.loads(read(path))["steps"]["embed"]  # as project.json holds it

    def missing():
        raise voiceprint.VoicesUnavailable(f"{NO_EXTRA} (no numpy)")
    monkeypatch.setattr(voiceprint.Embedder, "versions", staticmethod(missing))

    def run(segments: list[dict], min_speech_ms: int) -> tuple[dict | None, list[str]]:
        warned = []
        record = pipeline._voiceprints(tmp_path, project_id, pcm, {"engine_output": {"segments": segments}},
                                       min_speech_ms, False, None, print, warned.append, stored=stored)[1]
        return record, warned
    assert run(segments, 2000) == (stored, [f"no new voiceprints: {NO_EXTRA} (no numpy); those an earlier run made "
                                            "of these speakers are used"])
    # Another least speech, or the labels on each other's turns (a diarization made again): those are not of them
    swapped = [{**s, "speaker": 3 - s["speaker"]} for s in segments]
    for given, min_speech_ms in ((segments, 3000), (swapped, 2000)):
        assert run(given, min_speech_ms) == (None, [f"no voiceprints: {NO_EXTRA} (no numpy)"])


def test_a_name_run_during_a_transcription_is_neither_undone_nor_taken_for_hand_edits(made, prebuilt, tmp_path,
                                                                                      monkeypatch):
    # edits.json about an earlier diarization, where B's turns were speaker_7's: the transcription carries it
    a_turns, b_turns = [[0, 2000], [4000, 6000], [8000, 10000]], [[2000, 4000], [6000, 8000], [10000, 11000]]
    pipeline.write_json(made / "edits.json", {"format": 1, "speakers": {
        "turns_sha256": "0" * 64, "labels": {"speaker_7": {"name": "Trellum", "turns": b_turns}}, "removed": []}})
    run = Run(tmp_path / "engines", monkeypatch)
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    speakers_step, said, written = pipeline._speakers, [], []

    def meanwhile(*args, **kwargs):
        found = speakers_step(*args, **kwargs)
        # Under other settings: `name` writes subtitles the transcription will not, which are still not hand edits
        (made / settings.FILE).write_text("[subtitles]\nmin_cue_ms = 0\n", encoding="utf-8")
        pipeline.name_project(made, pipeline.Change("A", "Quibbix"), report=said.append)
        (made / settings.FILE).unlink()
        written.append(read(made / "talk.srt"))
        return found
    monkeypatch.setattr(pipeline, "_speakers", meanwhile)
    run(out=made, source=prebuilt / "videos/talk.mp3")
    assert said[-1] == files_line(made) and run.messages[-1] == files_line(made)
    assert not [m for m in run.messages if m.startswith("warning:")]
    assert json.loads(read(made / "edits.json"))["speakers"]["labels"] == {
        "speaker_1": {"name": "Quibbix", "turns": a_turns}, "speaker_2": {"name": "Trellum", "turns": b_turns}}
    assert read(made / "talk.srt") == SPEAKERS_SRT.replace("Speaker A", "Quibbix").replace("Speaker B", "Trellum")
    assert written != [read(made / "talk.srt")]
    assert [s["name"] for s in project(made)["speakers"]] == ["Quibbix", "Trellum"]
