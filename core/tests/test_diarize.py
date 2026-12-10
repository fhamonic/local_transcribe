"""Speakers: the exclusive turns, and the speakers step against fake_nemo_speech.py: alone
(pipeline._speakers) for its ladder, faults, reuse and warnings, and in whole runs through the shared stub of
test_pipeline.py for its records, its place among the steps, its logs and the run's outcome."""
import ctypes
import dataclasses
import json
import os
import random
import re
import sys
from pathlib import Path

import pytest
import requests

import fake_nemo_speech
from local_transcribe import cli, diarize, media, models, nemo, pipeline, srt, steps, supervisor, voiceprint, vulkan
from local_transcribe.speakers import attach
from local_transcribe.transcript import Word, sentences
from test_pipeline import (A, B, GPUS, M1_SENTENCES, M1_SRT, M1_TEXT, SPEAKERS_SRT, SPEAKERS_TEXT, Stopped,
                           changed_manifest, diarization_json, gpus, project, replace_with_a_tone, run,  # noqa: F401
                           stopped_at, voiceprints_entries)  # run: the fixture
from test_supervisor import gone


def running_turns_grid(turns: list, n: int) -> dict:
    """The rule as a 1 ms grid, then each label's runs, as the reference: turns laid down from the last start to the
    first, so the turn already running keeps an overlapped instant. score.py's grid_from_turns lays them down from the
    first start instead."""
    grid = [None] * n
    for start, end, label in sorted(turns, key=lambda t: -t[0]):
        for ms in range(int(round(start * 1000)), min(int(round(end * 1000)), n)):
            grid[ms] = label
    runs = {label: [] for _, _, label in sorted(turns, key=lambda t: t[0])}
    for ms, label in enumerate(grid):
        if label is None:
            continue
        if runs[label] and runs[label][-1][1] == ms:
            runs[label][-1][1] = ms + 1
        else:
            runs[label].append([ms, ms + 1])
    return {label: [[a / 1000, b / 1000] for a, b in pieces] for label, pieces in runs.items()}


def test_a_short_turn_inside_a_long_one_keeps_no_time_of_its_own():
    assert diarize.exclusive([(0.0, 10.0, "A"), (4.0, 5.5, "B")]) == {"A": [[0.0, 10.0]], "B": []}


def test_an_overlap_goes_to_the_turn_already_running():
    assert diarize.exclusive([(0.0, 3.0, "A"), (2.0, 5.0, "B")]) == {"A": [[0.0, 3.0]], "B": [[3.0, 5.0]]}
    # Whatever order NeMo gives them in; labels come in the order of their first turn
    reversed_order = diarize.exclusive([(2.0, 5.0, "B"), (0.0, 3.0, "A")])
    assert reversed_order == {"A": [[0.0, 3.0]], "B": [[3.0, 5.0]]} and list(reversed_order) == ["A", "B"]


def test_turns_that_start_together_keep_nemos_order_and_the_later_wins():
    assert diarize.exclusive([(1.0, 4.0, "A"), (1.0, 2.0, "B")]) == {"A": [[2.0, 4.0]], "B": [[1.0, 2.0]]}
    assert diarize.exclusive([(1.0, 2.0, "B"), (1.0, 4.0, "A")]) == {"B": [], "A": [[1.0, 4.0]]}


def test_identical_turns_go_to_the_later_one():
    assert diarize.exclusive([(1.0, 2.0, "A"), (1.0, 2.0, "B")]) == {"A": [], "B": [[1.0, 2.0]]}


def test_touching_and_overlapping_pieces_of_one_label_are_merged():
    assert diarize.exclusive([(0.0, 1.0, "A"), (1.0, 2.0, "A"), (1.5, 3.0, "A")]) == {"A": [[0.0, 3.0]]}
    # B, inside the first A, gets nothing; the second A's time after the first A's end touches it: one piece
    assert diarize.exclusive([(0.0, 4.0, "A"), (1.0, 3.0, "B"), (2.0, 5.0, "A")]) == {"A": [[0.0, 5.0]], "B": []}
    # A gap, however short, is kept
    assert diarize.exclusive([(0.0, 1.0, "A"), (1.001, 2.0, "A")]) == {"A": [[0.0, 1.0], [1.001, 2.0]]}


def test_a_label_fully_covered_keeps_an_empty_list():
    # B, inside A, keeps nothing; C, which outlasts A, keeps what comes after A
    assert diarize.exclusive([(0.0, 3.0, "A"), (1.0, 2.0, "B"), (2.5, 4.0, "C")]) == {
        "A": [[0.0, 3.0]], "B": [], "C": [[3.0, 4.0]]}


def test_times_are_rounded_to_the_millisecond_as_score_py_does():
    # round() goes to even on a tie: 0.0005 s is 0 ms and 0.0015 s is 2 ms; a turn under half a millisecond is gone
    assert diarize.exclusive([(0.0005, 0.0015, "A"), (0.0021, 0.0024, "B")]) == {"A": [[0.0, 0.002]], "B": []}


def test_no_turn_gives_no_label():
    assert diarize.exclusive([]) == {}


@pytest.mark.parametrize("exclusive, said", [
    ({}, "0 speakers"),
    ({"speaker_1": [[0.0, 1.0]]}, "1 speaker"),
    ({"speaker_1": [[0.0, 1.0]], "speaker_2": []}, "1 speaker, plus 1 found only while another speaks"),
    ({"speaker_1": [], "speaker_2": [[0.0, 4.0]], "speaker_3": [], "speaker_4": [[4.0, 5.0]]},
     "2 speakers, plus 2 found only while another speaks"),
])
def test_the_count_tells_apart_each_label_without_time_of_its_own(exclusive, said):
    assert diarize.counted(exclusive) == said


@pytest.mark.parametrize("seed", range(40))
def test_the_sweep_is_the_running_turns_grid(seed):
    rng = random.Random(seed)
    turns = []
    for _ in range(rng.randint(1, 14)):
        start = rng.choice([rng.randint(0, 300) / 100, rng.randint(0, 3000) / 1000])
        end = start + rng.choice([rng.randint(0, 200) / 100, rng.randint(0, 50) / 1000])
        turns.append((start, end, rng.choice("ABCD")))
    if rng.random() < 0.3:
        turns.append(turns[0])  # an identical turn
    result = diarize.exclusive(turns)
    assert result == running_turns_grid(turns, 6000) and list(result) == list(running_turns_grid(turns, 6000))


def speaker_logs(folder: Path) -> list[tuple[str, str]]:
    """(attempt folder of logs/diarize, the attempt its log is for)."""
    return [(p.parent.name, p.read_text().split(":")[0][2:])
            for p in sorted((folder / "logs/diarize").glob("*/nemo-speech.log"))]


def find_again(folder: Path) -> None:
    """Makes the next run find the speakers again, and reuse the transcription: a run with --redo would also
    transcribe again, five times slower."""
    (folder / "diarization.json").unlink()


def diarized(nemo_runs) -> list[str]:
    """Where nemo-speech diarized, in order: "gpuN" or "cpu", "+coopmat" when cooperative matrices were on."""
    return [r["device"] + ("+coopmat" if r["coopmat"] else "") for r in nemo_runs("diarize")]


class Speakers:
    """pipeline._speakers alone, as transcribe_video calls it once the transcription is done, on a project folder that
    holds 11 s of audio: the speakers step without the fake server's transcription, which costs five times as much.
    The stand-in lists the GPUs test_pipeline's do, and stands for whisper-server's list too."""

    def __init__(self, tmp_path: Path, monkeypatch):
        self.monkeypatch = monkeypatch
        self.nemo = fake_nemo_speech.executable(tmp_path / "nemo/bin")
        self.record = tmp_path / "nemo_record.jsonl"
        monkeypatch.setenv("FAKE_NEMO_RECORD", str(self.record))
        monkeypatch.setenv("FAKE_NEMO_GPUS", GPUS)
        for var in ("FAKE_NEMO_FAULTS", "FAKE_NEMO_SEGMENTS", "FAKE_NEMO_DRIVER_GPUS"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setattr(vulkan, "other_driver_envs", lambda: [])
        self.folder, self.models = tmp_path / "project", tmp_path / "models"
        self.folder.mkdir()
        (self.folder / "audio.wav").write_bytes(supervisor.silence_wav(11))
        self.pcm = media.pcm_sha256(self.folder / "audio.wav")
        self.block, self.messages, self.warnings = None, [], []

    def fetch(self, name: str) -> Path:
        path = self.models / models.manifest()[name]["file"]
        path.parent.mkdir(exist_ok=True)
        path.touch()
        return path

    def __call__(self, faults: str = "", device: str = "auto", redo: bool = False) -> tuple[dict, dict | None, bool]:
        """(project.json's diarization block, the step's record, whether this call made it). `warnings` holds this
        call's, `content` the diarization.json content it gave; the block goes to the next call as project.json would
        hold it."""
        self.monkeypatch.setenv("FAKE_NEMO_FAULTS", faults)
        self.warnings = []
        self.block, record, made, _, self.content = pipeline._speakers(
            self.nemo, self.folder, self.pcm, device, redo, self.block, self.fetch, self.messages.append,
            self.warnings.append, whisper_gpus=lambda: vulkan.candidates(self.nemo, lister=nemo.lister()))
        return self.block, record, made

    def nemo_runs(self, kind: str | None = None) -> list[dict]:
        lines = self.record.read_text().splitlines() if self.record.exists() else []
        return [r for r in map(json.loads, lines) if "run" in r and kind in (None, r["run"])]


@pytest.fixture
def speakers(tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("the stand-in is started through its shebang")
    s = Speakers(tmp_path, monkeypatch)
    yield s
    assert all(gone(r["pid"]) for r in s.nemo_runs("diarize")), "a nemo-speech was left running"


# The step in whole runs

def test_speakers_are_found_on_the_first_discrete_gpu_and_written_with_their_record(run):
    folder = run()
    assert diarized(run.nemo_runs) == ["gpu0"]
    data, p = diarization_json(folder), project(folder)
    end = round(diarize.wav_seconds(folder / "audio.wav"), 3)
    # The stand-in's turns: two speakers taking turns every 2 s, the second's first turn starting 0.5 s early
    assert data["diarization"] == {"speaker_1": [[0.0, 2.0], [4.0, 6.0], [8.0, 10.0]],
                                   "speaker_2": [[1.5, 4.0], [6.0, 8.0], [10.0, end]]}
    # The overlap from 1.5 to 2 s stays with speaker 1, whose turn was running
    assert data["exclusive_diarization"] == {"speaker_1": [[0.0, 2.0], [4.0, 6.0], [8.0, 10.0]],
                                             "speaker_2": [[2.0, 4.0], [6.0, 8.0], [10.0, end]]}
    assert data["speaker_embeddings"] == {"speaker_1": None, "speaker_2": None} and data["duration"] == end
    assert data["model"] == "nvidia/Nemotron-3-Diarization@f667ed7 q8_0, v3-offline"
    # nemo-speech names its input by its absolute path, which the project must not carry
    assert data["engine_output"]["file"] == "audio.wav" and len(data["engine_output"]["segments"]) == 6
    record = data["steps"]["diarize"]
    device = {"attempt": A, "env": {}, "flags": ["--device", "vulkan:0"],
              "log": "logs/diarize/attempt0/nemo-speech.log", "failures": [], "gpu_engine_ms": {}}
    assert record == {**steps.diarize(media.pcm_sha256(folder / "audio.wav"), steps.nemo_engine(run.nemo), nemo.MODEL,
                                      "v3-offline"),
                      "version": "nemo-speech 0.3.1", "device": device, "seconds": record["seconds"], "labels": 2,
                      "at_cap": False}
    assert p["diarization"] == {"engine": "nemo-speech 0.3.1", "model": nemo.MODEL, "preset": "v3-offline",
                                "attempt": A, "env": {}, "device": "vulkan:0", "failures": [],
                                "log": "logs/diarize/attempt0/nemo-speech.log", "gpu_engine_ms": {}, "labels": 2,
                                "at_cap": False, "reused": False}
    assert p["steps"]["diarize"] == record and p["seconds"]["diarization"] == record["seconds"]
    assert p["warnings"] == [] and p["reused"] == []
    (ran,) = run.nemo_runs("diarize")
    assert ran["cwd"] == str(folder) and not any(Path(arg).is_absolute() for arg in ran["argv"])
    assert speaker_logs(folder) == [("attempt0", A)]


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def transcript_json(folder: Path) -> dict:
    return json.loads(read(folder / "transcript.json"))


def without_speakers(folder: Path) -> bool:
    """Whether the run in `folder` gave Milestone 1's subtitles and sentences, a text with times only, and no
    speakers in transcript.json and project.json."""
    t, p = transcript_json(folder), project(folder)
    return ((read(folder / "talk.srt"), read(folder / "talk.txt")) == (M1_SRT, M1_TEXT)
            and [s[:5] for s in t["sentences"]] == M1_SENTENCES and [s[5] for s in t["sentences"]] == [None]
            and all(len(w) == 5 and w[4] is None for w in t["words"]) and (t["speakers"], t["overlaps"]) == ([], [])
            and (p["speakers"], p["attach"]) == ([], None))


def test_the_words_take_the_speaker_of_the_turn_they_are_in_and_the_exports_name_them(run):
    folder = run()
    t, p = transcript_json(folder), project(folder)
    # speaker_1 has 6 s of the 11 alone, speaker_2 5 s: A and B, indexes 0 and 1
    assert t["speakers"] == [{"label": "speaker_1", "letter": "A", "seconds": 6.0},
                             {"label": "speaker_2", "letter": "B", "seconds": 5.0}]
    # The stand-in's words start every 0.786 s, at 10 ms steps, and end where they start; Milestone 1's four items first
    starts = [0, 790, 1570, 2360, 3140, 3930, 4710, 5500, 6290, 7070, 7860, 8640, 9430, 10210]
    said = ["And", "so,", "my", "fellow", "Americans,", "ask", "not", "what", "your", "country", "can", "do", "for",
            "you."]
    assert t["words"] == [[ms, ms, f" {w}", 0.9, k] for ms, w, k in zip(starts, said, [0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1,
                                                                                         0, 0, 1])]
    # Cut at each change of speaker; "my", at 1.575 s, is in speaker_1's turn and in speaker_2's, which started later
    assert t["sentences"] == [[0, 2, 0, 1570, "And so, my", 0], [3, 5, 2360, 3930, "fellow Americans, ask", 1],
                              [6, 7, 4710, 5500, "not what", 0], [8, 10, 6290, 7860, "your country can", 1],
                              [11, 12, 8640, 9430, "do for", 0], [13, 13, 10210, 10210, "you.", 1]]
    assert t["overlaps"] == [[2, [1]]] and list(t) == ["language", "speakers", "words", "sentences", "overlaps"]
    # Without a voice library or edits.json, each named "Speaker <letter>", by no one, compared with no one
    assert p["speakers"] == [{**s, "words": 7, "name": f"Speaker {s['letter']}", "person": None, "by": None,
                              "score": None} for s in t["speakers"]]
    assert p["questions"] == []
    assert p["attach"] == {"in_turn": 14, "nearest": 0, "joined": 0, "unlabelled": 0, "unit": 0, "overlapped": 1,
                           "short_runs": 2, "short_runs_in_overlap": 0}
    assert (read(folder / "talk.srt"), read(folder / "talk.txt")) == (SPEAKERS_SRT, SPEAKERS_TEXT)
    files = re.escape(f"subtitles: {folder / 'talk.srt'}; text: {folder / 'talk.txt'}")
    assert re.fullmatch(rf"14 words, 6 sentences in \d+ s \([\d.]+x real time\); {files}", run.messages[-1])


def test_one_speaker_gets_no_names_and_words_far_from_its_turns_are_warned_by_the_word(run, monkeypatch):
    # 44 words of 0.25 s; one turn, to 2 s; from 4.5 s, 13 words that each end a sentence with a " ?" of its own
    said = " ".join(["Un"] * 18 + ["Non ?"] * 13)
    monkeypatch.setenv("FAKE_WHISPER_TEXT", said)
    monkeypatch.setenv("FAKE_NEMO_SEGMENTS", json.dumps([[0.0, 2.0, 1]]))
    folder = run()
    t, p = transcript_json(folder), project(folder)
    assert [w[4] for w in t["words"]] == [0] * 18 + [None] * 26
    # 8 words in the turn, 2 within 0.5 s of it, 8 joined to them within 2 s; 13 hosts and their 13 " ?" without
    assert p["attach"] == {"in_turn": 8, "nearest": 2, "joined": 8, "unlabelled": 13, "unit": 13, "overlapped": 0,
                           "short_runs": 0, "short_runs_in_overlap": 0}
    assert p["speakers"] == [{"label": "speaker_1", "letter": "A", "seconds": 2.0, "words": 18, "name": "Speaker A",
                              "person": None, "by": None, "score": None}]
    # Counted in words, not hosts: 13 hosts alone would be under 20
    assert p["warnings"] == ["26 words (59.1%) have no speaker: nemo-speech found none at or near them"]
    # Cut at punctuation alone, and the subtitles as without speakers: no names, and times alone in the text
    words = [Word(text, start, end, prob) for start, end, text, prob, _ in t["words"]]
    assert [s[:5] for s in t["sentences"]] == [[s.first, s.last, s.start_ms, s.end_ms, s.text]
                                               for s in sentences(words)]
    assert [s[5] for s in t["sentences"]] == [0] + [None] * 12
    assert read(folder / "talk.srt") == srt.render(srt.cues(words, sentences(words)))
    assert read(folder / "talk.txt") == f"[00:00:00]\n{said}\n"


def test_words_follow_the_turns_a_reused_diarization_json_is_given_again(run):
    folder = run()
    first, made = transcript_json(folder), diarization_json(folder)
    data = diarization_json(folder)
    # Milestone 0's rule gave the overlap from 1.5 to 2 s to speaker_2, whose turn started last
    old = data["exclusive_diarization"]
    old["speaker_1"][0], old["speaker_2"][0] = [0.0, 1.5], [1.5, 4.0]
    (folder / "diarization.json").write_text(json.dumps(data), encoding="utf-8")
    words = [Word(text, start, end, prob) for start, end, text, prob, _ in first["words"]]
    assert attach(words, old, data["diarization"]).labels[2] == "speaker_2"
    run.messages[:] = []
    run()
    p = project(folder)
    assert p["reused"] == ["audio", "transcribe", "diarize", "embed"] and p["diarization"]["reused"] is True
    assert run.messages[2].startswith("reusing diarization.json: ")
    assert diarization_json(folder) == made and transcript_json(folder) == first


def test_no_turn_at_all_warns_of_every_word_unlike_a_run_without_speakers(run, monkeypatch):
    said = " ".join(["Word"] * 24 + ["end."])
    monkeypatch.setenv("FAKE_WHISPER_TEXT", said)
    monkeypatch.setenv("FAKE_NEMO_SEGMENTS", "[]")
    folder = run()
    t, p = transcript_json(folder), project(folder)
    assert p["diarization"]["labels"] == 0 and (t["speakers"], t["overlaps"], p["speakers"]) == ([], [], [])
    assert all(w[4] is None for w in t["words"]) and [s[5] for s in t["sentences"]] == [None]
    assert p["attach"] == {"in_turn": 0, "nearest": 0, "joined": 0, "unlabelled": 25, "unit": 0, "overlapped": 0,
                           "short_runs": 0, "short_runs_in_overlap": 0}
    assert p["warnings"] == ["25 words (100.0%) have no speaker: nemo-speech found none at or near them"]
    words = [Word(text, start, end, prob) for start, end, text, prob, _ in t["words"]]
    exports = (srt.render(srt.cues(words, sentences(words))), f"[00:00:00]\n{said}\n")
    assert (read(folder / "talk.srt"), read(folder / "talk.txt")) == exports
    # Without the step, nemo-speech looked for no one: the words are not said to be without a speaker
    for options, warnings in (({"speakers": False}, []),
                              ({"nemo_bin": None}, [f"no speakers: {diarize.not_installed()}"])):
        run(**options)
        p = project(folder)
        assert (p["warnings"], p["attach"]) == (warnings, None)
        assert (read(folder / "talk.srt"), read(folder / "talk.txt")) == exports


def said_with(segments: list, words: list[Word]) -> pipeline._Said:
    """pipeline._said() of `words`, with the diarization.json turns that nemo-speech's [start s, end s, speaker]
    `segments` give."""
    return pipeline._said(words, diarize.turns({"segments": [{"start": a, "end": b, "speaker": n}
                                                             for a, b, n in segments]}))


def test_the_speakers_are_listed_and_indexed_in_letter_order_and_overlaps_by_index():
    # Alone, speaker_3 speaks 7.5 s, speaker_2 3 s, speaker_1 0.5 s: the letters' order is neither the labels' nor
    # that of their first turns, which exclusive_diarization keeps
    words = [Word(text, ms, ms, 0.9)
             for text, ms in ((" One", 200), (" two", 1200), (" three", 3200), (" four.", 5000))]
    said = said_with([[0.0, 3.0, 2], [0.5, 3.5, 1], [1.0, 11.0, 3]], words)
    assert list(said.letters.items()) == [("speaker_3", "A"), ("speaker_2", "B"), ("speaker_1", "C")]
    t = pipeline._transcript("en", words, said)
    assert t["speakers"] == [{"label": "speaker_3", "letter": "A", "seconds": 7.5},
                             {"label": "speaker_2", "letter": "B", "seconds": 3.0},
                             {"label": "speaker_1", "letter": "C", "seconds": 0.5}]
    assert [w[4] for w in t["words"]] == [1, 1, 2, 0]
    assert [s[4:] for s in t["sentences"]] == [["One two", 1], ["three", 2], ["four.", 0]]
    # "two", in speaker_2's turn, is also in speaker_1's and speaker_3's, C and A
    assert t["overlaps"] == [[1, [0, 2]], [2, [0]]]
    assert pipeline._project_speakers(said) == [
        {**s, "words": n, "name": f"Speaker {s['letter']}", "person": None, "by": None, "score": None}
        for s, n in zip(t["speakers"], [1, 2, 1])]


def test_the_letters_go_by_the_speech_each_speaker_has_alone():
    # speaker_2's first turn lies inside speaker_1's: 10 s of turns, but 5 s alone against speaker_1's 6
    words = [Word(" One", 3000, 3000, 0.9), Word(" two.", 8000, 8000, 0.9)]
    said = said_with([[0.0, 6.0, 1], [1.0, 5.0, 2], [5.0, 11.0, 2]], words)
    assert (said.letters, said.names) == ({"speaker_1": "A", "speaker_2": "B"}, ["Speaker A", "Speaker B"])


def test_with_one_speaker_a_sentence_has_the_speaker_one_of_its_words_has():
    # One turn, from 5 s: the first three words are too far from it to take it, as nearest or joined
    words = [Word(f" {text}", ms, ms, 0.9) for text, ms in (("One", 0), ("two", 500), ("three", 1000), ("four", 5500),
                                                            ("five.", 6000))]
    said = said_with([[5.0, 11.0, 1]], words)
    t = pipeline._transcript("en", words, said)
    assert [w[4] for w in t["words"]] == [None, None, None, 0, 0] and said.names is None
    assert [s[4:] for s in t["sentences"]] == [["One two three four five.", 0]]


def test_speakers_are_found_after_the_transcription_and_before_the_transcript(run, monkeypatch):
    written = []
    real = pipeline.write_text
    monkeypatch.setattr(pipeline, "write_text", lambda path, text: (written.append(path.name), real(path, text))[1])
    (entry,) = voiceprints_entries(run, run())
    # diarization.json again once the voiceprints, in their cache entry, give its labels' status
    assert [name for name in written if name != "project.json"] == ["whisper.json", "diarization.json", entry.name,
                                                                     "diarization.json", "transcript.json", "talk.srt",
                                                                     "talk.txt"]
    assert written[-1] == "project.json"
    # Fetched lazily, once the transcription is done
    assert run.fetched == ["silero-v6.2.0", "large-v3", nemo.MODEL, voiceprint.MODEL]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="a file name that is not UTF-8")
def test_a_project_folder_named_in_latin_1_gets_its_speakers(run):
    """Linux takes any bytes as a name, from an old archive say. The core writes the folder into nemo-speech's log, and
    nemo-speech writes it, in those bytes, into the output the core reads."""
    folder = run(out=run.tmp / os.fsdecode(b"caf\xe9"))
    p = project(folder)
    assert p["warnings"] == [] and p["diarization"]["labels"] == 2
    assert diarization_json(folder)["engine_output"]["file"] == "audio.wav"


def test_when_every_attempt_fails_the_command_ends_normally_with_one_warning_and_the_transcript(run, monkeypatch,
                                                                                              capsys):
    monkeypatch.setenv("FAKE_NEMO_FAULTS", "gpu0=exit1,gpu1=crash,cpu=garbage")
    code = cli.main(["transcribe", str(run.source), "--whisper-server", str(run.server), "--nemo-speech", str(run.nemo),
                     "--models-dir", str(run.tmp / "models")])
    err = capsys.readouterr().err
    assert code == 0, err
    folder = run.source.parent / "talk.mp3.transcript"
    p = project(folder)
    assert diarized(run.nemo_runs) == ["gpu0", "gpu1", "cpu"] and len(p["diarization"]["failures"]) == 3
    error = p["diarization"]["error"]
    assert error.startswith("nemo-speech failed on every attempt, the last on CPU: unreadable output: ")
    # Whole: after the CPU failed, no hint to pass --device cpu
    assert error == f"nemo-speech failed on every attempt, the last on {p['diarization']['failures'][-1]}"
    assert [line for line in err.splitlines() if "warning" in line] == [f"warning: no speakers: "
                                                                        f"{p['diarization']['error']}"]
    assert p["warnings"] == [f"no speakers: {p['diarization']['error']}"] and "diarize" not in p["steps"]
    assert without_speakers(folder)
    assert not (folder / "diarization.json").exists()


def test_gpu_n_is_whisper_servers_gpu_as_nemo_speech_numbers_it_or_the_cpu(run, monkeypatch):
    # Twin cards, which nemo-speech numbers 1 and 2 after a GPU of its own
    gpus(monkeypatch, "Fake GPU A,radv;Fake GPU A,radv;Fake GPU C,radv")
    monkeypatch.setenv("FAKE_NEMO_GPUS", "Fake GPU N,radv;Fake GPU A,radv;Fake GPU A,radv")
    folder = run(device="gpu:1")
    p = project(folder)
    assert diarized(run.nemo_runs) == ["gpu2"] and p["diarization"]["device"] == "vulkan:2" and p["warnings"] == []
    assert len(run.records("listed")) == 1  # whisper-server's GPUs listed once, for its ladder and for the mapping
    find_again(folder)
    run(device="gpu:2")
    p = project(folder)
    assert diarized(run.nemo_runs)[1:] == ["cpu"] and p["diarization"]["attempt"] == "CPU"
    assert p["warnings"] == ["nemo-speech does not list gpu:2 (Fake GPU C, radv): speakers are found on the CPU"]
    # The CPU attempt as --device cpu has it: the drivers hidden, so that no GPU is opened
    assert p["diarization"]["env"] == nemo.cpu_env()
    assert {k: v for k, v in run.nemo_runs("diarize")[-1]["env"].items() if k.startswith("VK_")} == nemo.cpu_env()


def test_a_second_run_neither_lists_nor_runs_nemo_speech_and_redo_does(run):
    folder = run()
    made, ran, fetched = diarization_json(folder), run.nemo_runs(), list(run.fetched)
    run()
    assert run.nemo_runs() == ran and run.fetched == fetched and diarization_json(folder) == made
    p = project(folder)
    assert p["reused"] == ["audio", "transcribe", "diarize", "embed"] and p["diarization"]["reused"] is True
    assert "diarization" not in p["seconds"] and p["steps"]["diarize"] == made["steps"]["diarize"]
    run(redo=True)
    assert [r["run"] for r in run.nemo_runs()[len(ran):]] == ["version", "doctor", "diarize"]
    assert project(folder)["diarization"]["reused"] is False


def test_speakers_of_other_audio_are_never_described_as_this_runs(run):
    folder = run()
    stale = diarization_json(folder)
    replace_with_a_tone(run.source)
    run(speaker_faults="gpu0=exit1,gpu1=exit1,cpu=exit1")
    p = project(folder)
    assert "diarize" not in p["steps"] and sorted(p["diarization"]) == ["error", "failures"]
    # Left on disk: nothing takes it without the key check
    assert diarization_json(folder) == stale
    run()
    p = project(folder)
    assert p["diarization"]["reused"] is False
    assert diarization_json(folder)["steps"]["diarize"] == p["steps"]["diarize"] != stale["steps"]["diarize"]


def test_speaker_logs_stay_while_named_and_go_once_a_new_result_is_named_leaving_whispers_alone(run, monkeypatch):
    folder = run(speaker_faults="gpu0=exit1")
    whisper_logs = {log: log.read_bytes() for log in (folder / "logs").glob("attempt*/*")}
    assert speaker_logs(folder) == [("attempt0", A), ("attempt1", B)]
    run()
    assert speaker_logs(folder) == [("attempt0", A), ("attempt1", B)]  # a reuse clears nothing
    # A new key, and every attempt fails: diarization.json still names the result and the failure before it
    monkeypatch.setattr(nemo, "PRESET", "v3-streaming")
    run(speaker_faults="gpu0=exit1,gpu1=exit1,cpu=exit1")
    assert speaker_logs(folder) == [("attempt0", A), ("attempt1", B), ("attempt2", A), ("attempt3", B),
                                    ("attempt4", "CPU")]
    # The next result clears the logs no file names before its first attempt, and the rest once project.json names it
    (folder / "logs/diarize/attempt9").mkdir()
    run()
    assert speaker_logs(folder) == [("attempt5", A)]
    assert sorted(p.name for p in (folder / "logs/diarize").iterdir()) == ["attempt5"]
    assert {log: log.read_bytes() for log in (folder / "logs").glob("attempt*/*")} == whisper_logs


def test_a_run_stopped_after_finding_the_speakers_then_a_failed_run_leave_the_logs_both_files_name(run, monkeypatch):
    folder = run()
    find_again(folder)
    with stopped_at("transcript.json", written=False), pytest.raises(Stopped):
        run()
    named = [folder / project(folder)["diarization"]["log"],
             folder / diarization_json(folder)["steps"]["diarize"]["device"]["log"]]
    assert named[0] != named[1]
    made = [log.read_bytes() for log in named]
    monkeypatch.setattr(nemo, "PRESET", "v3-streaming")  # a new key, which neither result has
    run(speaker_faults="gpu0=exit1,gpu1=exit1,cpu=exit1")
    assert "diarize" not in project(folder)["steps"]
    assert [log.read_bytes() for log in named] == made


def test_without_nemo_speech_the_run_warns_and_ends_without_speakers(run):
    folder = run(nemo_bin=None)
    reason = diarize.not_installed()
    assert reason.startswith(f"nemo-speech is not installed (put it in {run.tmp / 'data/engines/nemo'}, ")
    p = project(folder)
    assert p["warnings"] == [f"no speakers: {reason}"] and p["diarization"] == {"failures": [], "error": reason}
    assert "diarize" not in p["steps"] and without_speakers(folder)
    assert not (folder / "diarization.json").exists() and not (folder / "logs/diarize").exists()


def test_no_speakers_skips_the_step_and_leaves_an_earlier_result_alone(run):
    folder = run()
    made, ran = diarization_json(folder), run.nemo_runs()
    run(speakers=False)
    p = project(folder)
    assert p["diarization"] is None and "diarize" not in p["steps"] and p["reused"] == ["audio", "transcribe"]
    assert p["warnings"] == [] and run.nemo_runs() == ran and without_speakers(folder)
    assert run.messages[-1] == f"14 words, 1 sentence; subtitles: {folder / 'talk.srt'}; text: {folder / 'talk.txt'}"
    assert diarization_json(folder) == made and speaker_logs(folder) == [("attempt0", A)]
    run()
    assert project(folder)["diarization"]["reused"] is True
    assert (read(folder / "talk.srt"), read(folder / "talk.txt")) == (SPEAKERS_SRT, SPEAKERS_TEXT)


@pytest.mark.parametrize("problem", ["not executable", "a model path it cannot be given",
                                     "a ggml library in the project folder"])
def test_a_nemo_speech_that_cannot_be_used_ends_the_speakers_at_once(run, monkeypatch, problem):
    """Not a device's fault: the next attempt would fail the same way."""
    folder = run.source.parent / "talk.mp3.transcript"
    if problem == "not executable":
        run.nemo.chmod(0o644)
        expected = f"no speakers: cannot run {run.nemo}: "
    elif problem == "a model path it cannot be given":
        ensure = models.ensure  # the stub's
        monkeypatch.setattr(models, "ensure", lambda name, folder, **kwargs: ensure(
            name, folder / 'say "models"' if name == nemo.MODEL else folder, **kwargs))
        expected = f"no speakers: nemo-speech cannot be given a model in {run.tmp / 'models/say'} "
    else:
        folder.mkdir()
        (folder / "libggml-vulkan.so").write_bytes(b"")  # ggml would load it from nemo-speech's working folder
        expected = f"no speakers: nemo-speech is not started in {folder}: it holds libggml-vulkan.so, "
    run()
    p = project(folder)
    (warning,) = p["warnings"]
    assert warning.startswith(expected) and p["diarization"]["failures"] == []
    assert run.nemo_runs("diarize") == [] and (folder / "talk.srt").is_file()


STOPPED = (f"{models.manifest()[nemo.MODEL]['file']}: the download stopped at 0.0 MB of 107.0 MB (offline); run "
           "again to resume it")


def test_a_model_that_cannot_be_fetched_ends_the_speakers_not_the_run(run, monkeypatch):
    """Offline on the first run that needs it: the transcription, done by then, still gives its subtitles."""
    ensure = models.ensure  # the stub's

    def offline(name, folder, **kwargs):
        if name == nemo.MODEL:
            raise RuntimeError(STOPPED)  # as models.ensure ends a download that stopped
        return ensure(name, folder, **kwargs)
    monkeypatch.setattr(models, "ensure", offline)
    folder = run()
    p = project(folder)
    error = f"cannot fetch {nemo.MODEL}: {STOPPED}"
    assert p["diarization"] == {"failures": [], "error": error} and p["warnings"] == [f"no speakers: {error}"]
    assert "diarize" not in p["steps"] and run.nemo_runs("diarize") == []
    assert (folder / "transcript.json").is_file() and (folder / "talk.srt").is_file()


@pytest.mark.parametrize("error", [requests.ConnectionError("Max retries exceeded"),
                                   PermissionError(13, "Permission denied")], ids=["requests", "a folder"])
def test_a_fetch_that_fails_with_an_os_error_ends_the_speakers_too(speakers, monkeypatch, error):
    def fails(name):
        raise error
    monkeypatch.setattr(speakers, "fetch", fails)
    block, record, made = speakers()
    assert block == {"failures": [], "error": f"cannot fetch {nemo.MODEL}: {error}"} and record is None
    assert speakers.warnings == [f"no speakers: {block['error']}"]


def test_ctrl_c_while_diarizing_stops_nemo_speech_and_leaves_the_earlier_project(run, monkeypatch):
    folder = run()
    first = project(folder)

    def interrupted(pid, clients):
        if list((folder / "logs/diarize").glob("*/diarization.nemo.json.tmp")):  # it is busy
            raise KeyboardInterrupt
    monkeypatch.setattr(nemo, "_sample_drm", interrupted)
    find_again(folder)
    with pytest.raises(KeyboardInterrupt):
        run(speaker_faults="gpu0=hang")
    (_, ran) = run.nemo_runs("diarize")
    assert gone(ran["pid"]) and project(folder) == first
    assert not list((folder / "logs/diarize").glob("*/*.tmp"))


# The step alone

FAULTS = [("crash", "killed by SIGSEGV"), ("abort", "killed by SIGABRT"),
          ("exit1", "runtime_error: vk::Device::createComputePipeline: ErrorUnknown"),
          ("exit2", "invalid_argument: invalid value"), ("garbage", "unreadable output: "),
          ("hang", "timed out after 1 s")]


@pytest.mark.parametrize("fault, reason", FAULTS, ids=[f for f, _ in FAULTS])
def test_each_fault_of_a_gpu_gives_way_to_the_next_attempt_and_on_the_last_ends_the_speakers(
        speakers, monkeypatch, fault, reason):
    monkeypatch.setattr(nemo, "TIMEOUT_BASE_S", 0)  # 11 s / 10 on a GPU
    block, record, made = speakers(f"gpu0={fault}")
    assert made and diarized(speakers.nemo_runs) == ["gpu0", "gpu1"]
    (failure,) = block["failures"]
    assert failure.startswith(f"{A}: {reason}") and failure.endswith("; its log: logs/diarize/attempt0/nemo-speech.log")
    assert block["attempt"] == B and record["device"]["failures"] == [failure] and speakers.warnings == []
    assert f"{A} failed: {failure[len(A) + 2:]}; going on with {B}" in speakers.messages
    assert speaker_logs(speakers.folder) == [("attempt0", A), ("attempt1", B)]
    # Chosen with --device, the GPU is the only attempt: its failure ends the speakers
    find_again(speakers.folder)
    block, record, made = speakers(f"gpu1={fault}", device="gpu:1")
    (failure,) = block["failures"]
    assert failure.startswith(f"{B}: {reason}") and failure.endswith("; its log: logs/diarize/attempt2/nemo-speech.log")
    assert block == {"failures": [failure], "error": f"nemo-speech failed on {failure}; to use the CPU instead, pass "
                                                     "--device cpu"}
    assert record is None and speakers.warnings == [f"no speakers: {block['error']}"]
    assert not (speakers.folder / "diarization.json").exists()
    assert not list((speakers.folder / "logs/diarize").glob("*/*.tmp"))


M = "Fake GPU M (AMD proprietary driver)"


@pytest.mark.parametrize("windows", [False, True])
def test_amds_driver_has_matrix_cores_on_then_off_on_windows_and_off_only_elsewhere(speakers, monkeypatch, windows):
    monkeypatch.setenv("FAKE_NEMO_GPUS", "Fake GPU M,AMD proprietary driver,coopmat;Fake iGPU,radv,integrated")
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", windows)
    block, _, _ = speakers("gpu0+coopmat=abort")
    assert (block["attempt"], block["env"]) == (f"{M}, cooperative matrices off", {"GGML_VK_DISABLE_COOPMAT": "1"})
    if windows:
        assert diarized(speakers.nemo_runs) == ["gpu0+coopmat", "gpu0"]
        (failure,) = block["failures"]
        assert failure.startswith(f"{M}: killed by SIGABRT; its log: ")
    else:
        # Never tried with them on, which would abort
        assert diarized(speakers.nemo_runs) == ["gpu0"] and block["failures"] == []


def test_nemo_speech_gets_the_verified_model_none_of_its_variables_and_on_the_cpu_no_driver(speakers, monkeypatch):
    for var in [v for v in os.environ if v.startswith(("GGML_", "VK_", "NEMO_SPEECH_"))]:
        monkeypatch.delenv(var)
    for var in ("NEMO_SPEECH_DIAR_MODEL_PATH", "NEMO_SPEECH_DIAR_PRESET", "NEMO_SPEECH_MODEL_DIR"):
        monkeypatch.setenv(var, "/elsewhere")
    block, _, _ = speakers(device="cpu")
    assert speakers.nemo_runs("doctor") == []  # the CPU alone needs no listing
    (ran,) = speakers.nemo_runs("diarize")
    no_downloads = speakers.folder.parent / "data/engines/nemo/no-downloads"
    hidden = {"VK_ICD_FILENAMES": str(no_downloads / "no-vulkan-driver.json"),
              "VK_DRIVER_FILES": str(no_downloads / "no-vulkan-driver.json")}
    assert ran["env"] == {"NEMO_SPEECH_MODEL_DIR": str(no_downloads), **hidden}
    assert list(no_downloads.iterdir()) == [] and block["env"] == hidden
    model = speakers.models / models.manifest()[nemo.MODEL]["file"]
    assert (speakers.folder / "logs/diarize/attempt0/diarize.nemo.yaml").read_text(encoding="utf-8") == (
        f'diar:\n  model_path: "{model.as_posix()}"\n')


@pytest.mark.parametrize("change", ["model", "engine library", "preset"])
def test_a_changed_model_engine_library_or_preset_diarizes_again(speakers, monkeypatch, change):
    library = speakers.nemo.parent.parent / "lib/libnemo_speech_core.so.0.3.1"
    library.parent.mkdir()
    library.write_bytes(b"a")
    (library.parent / "libnemo_speech_core.so").symlink_to(library.name)
    speakers()
    if change == "model":
        changed_manifest(monkeypatch, nemo.MODEL, "sha256", "0" * 64)
    elif change == "engine library":
        library.write_bytes(b"b")
    else:
        monkeypatch.setattr(nemo, "PRESET", "v3-streaming")
    block, record, made = speakers()
    assert made and len(speakers.nemo_runs("diarize")) == 2
    assert diarization_json(speakers.folder)["steps"]["diarize"] == record
    assert [lib["file"] for lib in record["engine"]["libraries"]] == ["libnemo_speech_core.so.0.3.1"]
    if change == "preset":
        argv = speakers.nemo_runs("diarize")[1]["argv"]
        assert argv[argv.index("--preset") + 1] == "v3-streaming" and block["preset"] == "v3-streaming"


@pytest.mark.parametrize("device", ["cpu", "gpu:1"])
def test_speakers_found_on_another_device_are_reused(speakers, device):
    speakers()
    ran = speakers.nemo_runs()
    block, _, made = speakers(device=device)
    assert not made and speakers.nemo_runs() == ran and (block["attempt"], block["reused"]) == (A, True)
    assert speakers.messages[-1] == ("reusing diarization.json: same audio, nemo-speech, model and preset (2 speakers, "
                                     f"made on {A}); --redo diarizes again")


@pytest.mark.parametrize("damage", ["unreadable", "no turns", "no exclusive turns", "no engine output",
                                    "a turn past the end", "no device"])
def test_a_diarization_json_without_valid_turns_is_made_again(speakers, damage):
    speakers()
    path = speakers.folder / "diarization.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if damage == "unreadable":
        text = '{"diarization": '
    else:
        if damage == "no turns":
            del data["diarization"]
        elif damage == "no exclusive turns":
            del data["exclusive_diarization"]
        elif damage == "no engine output":
            del data["engine_output"]
        elif damage == "a turn past the end":
            data["engine_output"]["segments"][-1]["end"] = 60.0
        else:
            del data["steps"]["diarize"]["device"]
        text = json.dumps(data)
    path.write_text(text)
    assert speakers()[2] and len(speakers.nemo_runs("diarize")) == 2


@pytest.mark.parametrize("damage", ["made under the old overlap rule", "labels swapped", "a turn moved"])
def test_a_reused_diarization_json_gets_the_turns_its_engine_output_gives_and_keeps_the_rest(speakers, monkeypatch,
                                                                                              damage):
    speakers()
    path = speakers.folder / "diarization.json"
    made = json.loads(read(path))
    data = {**json.loads(read(path)), "later": {"kept": True}}  # a key of a later version
    exclusive = data["exclusive_diarization"]
    if damage == "made under the old overlap rule":
        exclusive["speaker_1"][0], exclusive["speaker_2"][0] = [0.0, 1.5], [1.5, 4.0]
    elif damage == "labels swapped":
        data["exclusive_diarization"] = {"speaker_1": exclusive["speaker_2"], "speaker_2": exclusive["speaker_1"]}
    else:
        data["diarization"]["speaker_2"][0] = [1.0, 4.0]
    path.write_text(json.dumps(data), encoding="utf-8")
    written = []
    real = pipeline.write_text
    monkeypatch.setattr(pipeline, "write_text", lambda p, text: (written.append(p.name), real(p, text))[1])
    for _ in range(2):  # rewritten, then left as it is
        block, _, made_now = speakers()
        assert not made_now and block["reused"] is True and speakers.messages[-1].startswith("reusing diarization.json")
        assert speakers.content == json.loads(read(path)) == {**made, "later": {"kept": True}}
        assert list(json.loads(read(path))) == list(data)
    assert written == ["diarization.json"] and len(speakers.nemo_runs("diarize")) == 1


@pytest.mark.parametrize("labels", [7, 8])
def test_eight_speakers_are_at_the_cap_and_warned_also_on_a_reuse(speakers, monkeypatch, labels):
    monkeypatch.setenv("FAKE_NEMO_SEGMENTS", json.dumps([[n, n + 1, n + 1] for n in range(labels)]))
    for made in (True, False):
        block, _, _ = speakers()
        assert (block["labels"], block["at_cap"], block["reused"]) == (labels, labels == 8, not made)
        assert speakers.warnings == ([diarize.AT_CAP] if labels == 8 else [])


@pytest.mark.parametrize("segments, said", [
    ([[0, 1, 1]], "1 speaker"),
    ([[0, 1, 1], [1, 2, 2]], "2 speakers"),
    # The second speaker only inside the first's turn: no time of its own, so no words
    ([[0, 4, 1], [1, 2, 2], [4, 5, 3]], "2 speakers, plus 1 found only while another speaks"),
], ids=["one", "two", "one inside another's turn"])
def test_the_speakers_are_counted_in_words_when_found_and_when_reused(speakers, monkeypatch, segments, said):
    monkeypatch.setenv("FAKE_NEMO_SEGMENTS", json.dumps(segments))
    speakers()
    assert any(m.startswith(f"{said} in ") for m in speakers.messages)
    # Turns stored under another overlap rule, each label with time of its own: the line counts this code's turns
    path = speakers.folder / "diarization.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "exclusive_diarization": data["diarization"]}), encoding="utf-8")
    speakers()
    assert any(f"model and preset ({said}, made on " in m for m in speakers.messages)


def test_a_bug_in_the_step_is_not_taken_for_a_failure_of_nemo_speech(speakers, monkeypatch):
    """Only engine failures become "no speakers": a bug ends the run with its traceback."""
    def bug(*args):
        raise KeyError("a bug")
    monkeypatch.setattr(diarize, "content", bug)
    with pytest.raises(KeyError, match="a bug"):
        speakers()
    assert speakers.warnings == [] and not (speakers.folder / "diarization.json").exists()


def test_the_duration_is_the_audios_to_the_millisecond(speakers):
    (speakers.folder / "audio.wav").write_bytes(supervisor.silence_wav(10.987))
    speakers.pcm = media.pcm_sha256(speakers.folder / "audio.wav")
    speakers()
    assert diarization_json(speakers.folder)["duration"] == 10.987


def test_too_little_memory_for_the_audio_is_warned_before_the_first_attempt(speakers, monkeypatch):
    monkeypatch.setattr(diarize, "available_ram", lambda: 300 * 2 ** 20)
    block, _, _ = speakers()
    assert speakers.warnings == ["nemo-speech may need 0.5 GiB of memory for 0 min of audio, and 0.3 GiB is "
                                 "available: if it runs out, the run ends without speakers"]
    assert block["attempt"] == A  # a warning only


def test_the_memory_needed_is_0_5_gib_and_1_1_gib_an_hour(monkeypatch):
    monkeypatch.setattr(diarize, "available_ram", lambda: 8 * diarize.GIB)
    told = []
    step = diarize.Diarization(Path("nemo-speech"), Path("project"), "", "auto", None, None, None, told.append, None,
                               None)
    step.check_memory(7 * 3600)  # 7.8 GiB measured
    step.check_memory(6 * 3600)
    assert told == ["nemo-speech may need 8.2 GiB of memory for 420 min of audio, and 8.0 GiB is available: if it runs "
                    "out, the run ends without speakers"]


def test_available_memory_is_read_from_meminfo(tmp_path, monkeypatch):
    meminfo = tmp_path / "meminfo"
    monkeypatch.setattr(diarize, "_MEMINFO", str(meminfo))
    monkeypatch.setattr(diarize.proc, "LINUX", True)
    monkeypatch.setattr(diarize.proc, "WINDOWS", False)
    meminfo.write_text("MemTotal:       32000000 kB\nMemFree:         1000000 kB\nMemAvailable:   24000000 kB\n")
    assert diarize.available_ram() == 24000000 * 1024
    meminfo.write_text("MemTotal:       32000000 kB\n")  # a kernel before 3.14
    assert diarize.available_ram() is None
    meminfo.unlink()
    assert diarize.available_ram() is None
    # MEMORYSTATUSEX, which GlobalMemoryStatusEx fills on Windows
    assert ctypes.sizeof(diarize._MemoryStatus) == 64 and diarize._MemoryStatus.ullAvailPhys.offset == 16


def test_long_audio_diarized_slowly_on_a_discrete_gpu_is_warned(speakers, monkeypatch):
    monkeypatch.setattr(diarize, "SLOW_AUDIO_S", 10)  # the 11 s audio counts as long
    speakers()
    assert speakers.warnings == []
    find_again(speakers.folder)
    speakers("gpu0=slow")  # 10x real time
    (warning,) = speakers.warnings
    assert re.fullmatch(rf"nemo-speech ran at \d+x real time on {re.escape(A)}: probably not on the GPU", warning)
    # Expected on the CPU and on an integrated GPU, however slow: never warned
    monkeypatch.setattr(diarize, "SLOW_BELOW_X", 10 ** 9)
    for device in ("cpu", "gpu:2"):
        find_again(speakers.folder)
        speakers(device=device)
        assert speakers.warnings == [], device


@pytest.mark.parametrize("seconds, x, warned", [(600, 99, True), (599, 99, False), (600, 101, False)])
def test_ten_minutes_or_more_under_100x_real_time_on_a_discrete_gpu_is_warned(speakers, monkeypatch, seconds, x,
                                                                              warned):
    # The 11 s audio taken for `seconds` of it, diarized at `x` times real time
    monkeypatch.setattr(diarize, "wav_seconds", lambda path: seconds)
    monkeypatch.setattr(diarize, "available_ram", lambda: None)
    real = nemo.run
    monkeypatch.setattr(nemo, "run", lambda *args, **kwargs: dataclasses.replace(real(*args, **kwargs),
                                                                                 seconds=seconds / x))
    block, _, _ = speakers()
    assert block["attempt"] == A
    slow = f"nemo-speech ran at {x}x real time on {A}: probably not on the GPU"
    assert speakers.warnings == ([slow] if warned else [])
