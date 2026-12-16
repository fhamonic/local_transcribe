"""The pipeline end to end against fake_whisper_server.py and fake_nemo_speech.py: the device ladder at start and
during the requests, the language warnings, the project folder rules and the files it writes. Every run here also
finds the speakers; test_diarize.py tests that step."""
import contextlib
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

import fake_nemo_speech
import fake_whisper_server
from local_transcribe import (fileio, media, models, nemo, pipeline, proc, settings, supervisor, text, voiceprint,
                              vulkan, whisper, whisper_prompt)
from local_transcribe.pipeline import layout, protected_exports, render, transcription_step, wording
from conftest import ffmpeg_or_skip
from test_media import chunks, riff
from test_supervisor import gone

FIXTURES = Path(__file__).parent / "fixtures"
GPUS = "Fake GPU A,radv;Fake GPU B,radv;Fake iGPU,radv,integrated"
A, B = "Fake GPU A (radv)", "Fake GPU B (radv)"

# What a run gives without speakers: the subtitles and the sentences (transcript.json's first five items) as efc895f,
# before speakers, wrote them for the same run, and the text with times only
M1_SRT = ("1\n00:00:00,000 --> 00:00:03,140\nAnd so, my fellow Americans,\n\n"
          "2\n00:00:03,930 --> 00:00:10,210\nask not what your country can do for you.\n\n")
M1_SENTENCES = [[0, 13, 0, 10210, "And so, my fellow Americans, ask not what your country can do for you."]]
M1_TEXT = "[00:00:00]\nAnd so, my fellow Americans, ask not what your country can do for you.\n"
# With the stand-in's speakers: speaker_1, with 6 s of the 11, is A
SPEAKERS_SRT = ("1\n00:00:00,000 --> 00:00:01,570\nSpeaker A: And so, my\n\n"
                "2\n00:00:02,360 --> 00:00:03,930\nSpeaker B: fellow Americans, ask\n\n"
                "3\n00:00:04,710 --> 00:00:05,710\nSpeaker A: not what\n\n"
                "4\n00:00:06,290 --> 00:00:07,860\nSpeaker B: your country can\n\n"
                "5\n00:00:08,640 --> 00:00:09,640\nSpeaker A: do for\n\n"
                "6\n00:00:10,210 --> 00:00:11,210\nSpeaker B: you.\n\n")
SPEAKERS_TEXT = ("[00:00:00] Speaker A\nAnd so, my\n\n[00:00:02] Speaker B\nfellow Americans, ask\n\n"
                 "[00:00:04] Speaker A\nnot what\n\n[00:00:06] Speaker B\nyour country can\n\n"
                 "[00:00:08] Speaker A\ndo for\n\n[00:00:10] Speaker B\nyou.\n")


# One version each: what is told or keyed by one package's version cannot be another's
STAND_IN_VERSIONS = {"onnxruntime": "1-stand-in", "kaldi-native-fbank": "2-stand-in", "numpy": "3-stand-in"}


def stand_in_row(pcm: bytes) -> list[float]:
    """The stand-in's embedding of a piece of samples: DIM numbers from -1 to 1 drawn from its bytes."""
    raw = hashlib.shake_256(pcm).digest(2 * voiceprint.DIM)
    return [int.from_bytes(raw[i:i + 2], "little") / 32768 - 1 for i in range(0, len(raw), 2)]


class StandInEmbedder:
    """voiceprint.Embedder without the voices extra or a model: each piece's row is drawn from its samples. `calls`,
    set by stand_in_embedder(), gets the pieces of each embed()."""
    calls: list

    @staticmethod
    def versions() -> dict:
        return dict(STAND_IN_VERSIONS)

    def __init__(self, model: Path):
        self.model = model

    def embed(self, pieces: list[bytes]) -> list[list[float]]:
        self.calls.append(pieces)
        return [stand_in_row(pcm) for pcm in pieces]


def stand_in_embedder(calls: list) -> type:
    """StandInEmbedder, its calls going to `calls`."""
    return type("Embedder", (StandInEmbedder,), {"calls": calls})


class Run:
    """transcribe_video with the fake server and the fake nemo-speech, both seeing two discrete GPUs and an integrated
    one, models.ensure recording what it is asked for instead of downloading, and voiceprints made by
    StandInEmbedder."""

    def __init__(self, tmp_path: Path, monkeypatch):
        self.tmp, self.monkeypatch = tmp_path, monkeypatch
        self.server = fake_whisper_server.executable(tmp_path / "engine")
        # In a folder of its own: a library put beside whisper-server must not change nemo-speech's key
        self.nemo = fake_nemo_speech.executable(tmp_path / "nemo/bin")
        self.record, self.nemo_record = tmp_path / "record.jsonl", tmp_path / "nemo_record.jsonl"
        monkeypatch.setenv("FAKE_WHISPER_RECORD", str(self.record))
        monkeypatch.setenv("FAKE_NEMO_RECORD", str(self.nemo_record))
        gpus(monkeypatch, GPUS)
        for var in ("FAKE_WHISPER_FAULTS", "FAKE_WHISPER_LANGUAGES", "FAKE_WHISPER_TEXT", "FAKE_WHISPER_DRIVER_GPUS",
                    "FAKE_WHISPER_VAD", "FAKE_WHISPER_TOKENS", "FAKE_NEMO_FAULTS", "FAKE_NEMO_SEGMENTS",
                    "FAKE_NEMO_DRIVER_GPUS", "LT_NEMO_SPEECH", "LT_VOICES_DIR"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setattr(vulkan, "other_driver_envs", lambda: [])  # the fake shows every driver the same GPUs
        monkeypatch.setattr(whisper, "STALL_S", 0.5)
        monkeypatch.setattr(whisper, "_POLL_S", 0.05)
        monkeypatch.setattr(models, "ensure", self.ensure)
        self.fetched, self.messages, self.progress, self.extracted, self.embedded = [], [], [], [], []
        monkeypatch.setattr(voiceprint, "Embedder", stand_in_embedder(self.embedded))
        extract_wav = media.extract_wav
        monkeypatch.setattr(media, "extract_wav", lambda source, target, on_line=None: (
            self.extracted.append(source), extract_wav(source, target, on_line))[1])
        self.source = self.video("videos/talk.mp3")

    def video(self, relative: str) -> Path:
        path = self.tmp / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(FIXTURES / "jfk.mp3", path)
        return path

    def ensure(self, name, folder, on_progress=None, entry=None, on_wait=None):
        self.fetched.append(name)
        path = folder / models.manifest()[name]["file"]
        folder.mkdir(parents=True, exist_ok=True)
        path.touch()
        if on_progress:
            on_progress(1, 2)
            on_progress(2, 2)
        return path

    def __call__(self, faults: str = "", out: Path | None = None, source: Path | None = None,
                 speaker_faults: str = "", **options) -> Path:
        """The project folder. `faults` go to the fake server, `speaker_faults` to the fake nemo-speech."""
        self.monkeypatch.setenv("FAKE_WHISPER_FAULTS", faults)
        self.monkeypatch.setenv("FAKE_NEMO_FAULTS", speaker_faults)
        options.setdefault("nemo_bin", self.nemo)
        srt = pipeline.transcribe_video(source or self.source, out, self.server, self.tmp / "models",
                                        report=self.messages.append, **options)
        return srt.parent

    def records(self, key: str) -> list[dict]:
        lines = self.record.read_text().splitlines() if self.record.exists() else []
        return [r for r in map(json.loads, lines) if key in r]

    def nemo_runs(self, kind: str | None = None) -> list[dict]:
        """What the fake nemo-speech was run for: {"run": "version" | "doctor" | "diarize", ...}, of `kind` if given."""
        lines = self.nemo_record.read_text().splitlines() if self.nemo_record.exists() else []
        return [r for r in map(json.loads, lines) if "run" in r and kind in (None, r["run"])]

    def started(self) -> list[tuple[str, str]]:
        """(device, model file) of each server started; "+coopmat" ends the device when cooperative matrices were on."""
        return [(r["started"] + ("+coopmat" if r["coopmat"] else ""), r["argv"][r["argv"].index("--model") + 1])
                for r in self.records("started")]

    def text(self) -> str:
        return "\n".join(self.messages)

    def work(self) -> tuple[int, int, int, int]:
        """Extractions, servers started, requests and models fetched so far."""
        return len(self.extracted), len(self.records("started")), len(self.records("request")), len(self.fetched)


@pytest.fixture
def run(tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("the fake server is started through its shebang")
    ffmpeg_or_skip()
    r = Run(tmp_path, monkeypatch)
    yield r
    assert all(gone(s["pid"]) for s in r.records("started")), "a server was left running"
    assert all(gone(s["pid"]) for s in r.nemo_runs("diarize")), "a nemo-speech was left running"


def gpus(monkeypatch, listed: str, by_driver: dict | None = None) -> None:
    """The GPUs both fake engines list, as FAKE_WHISPER_GPUS and FAKE_WHISPER_DRIVER_GPUS give them: both engines see
    the same GPUs, as on the machines measured."""
    for engine in ("WHISPER", "NEMO"):
        monkeypatch.setenv(f"FAKE_{engine}_GPUS", listed)
        if by_driver is not None:
            monkeypatch.setenv(f"FAKE_{engine}_DRIVER_GPUS", json.dumps(by_driver))


def project(folder: Path) -> dict:
    return json.loads((folder / "project.json").read_text(encoding="utf-8"))


def logs(folder: Path) -> list[tuple[str, str]]:
    """(attempt folder, the attempt its log is for)."""
    return [(p.parent.name, p.read_text().split(":")[0][2:]) for p in sorted((folder / "logs").glob("*/*.log"))]


def test_a_working_gpu_transcribes_with_the_gpu_model(run):
    folder = run()
    assert folder == run.source.parent / "talk.mp3.transcript"
    assert run.started() == [("gpu0", "ggml-large-v3.bin")]
    p = project(folder)
    assert (p["engine"]["attempt"], p["engine"]["backend"], p["model"]) == (A, "Vulkan0", "large-v3")
    assert p["language"] == "en" and p["language_clear"] is True and p["warnings"] == []
    assert p["engine"]["failures"] == [] and p["engine"]["log"] == "logs/attempt0/whisper-server.log"


def test_a_gpu_that_crashes_on_its_first_request_gives_way_to_the_next(run):
    folder = run("gpu0=crash")
    assert run.started() == [("gpu0", "ggml-large-v3.bin"), ("gpu1", "ggml-large-v3.bin")]
    p = project(folder)
    assert p["engine"]["attempt"] == B and p["engine"]["log"] == "logs/attempt1/whisper-server.log"
    (failure,) = p["engine"]["failures"]
    assert failure.startswith(f"{A}: the first request failed")
    assert logs(folder) == [("attempt0", A), ("attempt1", B)]


def test_when_no_gpu_works_the_cpu_runs_the_cpu_model_and_every_attempt_keeps_its_log(run):
    folder = run("gpu0=crash,gpu1=cpu")
    # The integrated GPU is not tried by default
    assert run.started() == [("gpu0", "ggml-large-v3.bin"), ("gpu1", "ggml-large-v3.bin"),
                             ("cpu", "ggml-large-v3-turbo-q8_0.bin")]
    assert run.fetched == ["silero-v6.2.0", "large-v3", "large-v3-turbo-q8_0", "nemotron-3-diarization-q8_0"]
    assert logs(folder) == [("attempt0", A), ("attempt1", B), ("attempt2", "CPU")]
    p = project(folder)
    assert (p["engine"]["attempt"], p["model"]) == ("CPU", "large-v3-turbo-q8_0")
    switch = next(m for m in run.messages if m.startswith("no GPU works"))
    assert "first request failed" in switch and "went to CPU" in switch and str(folder / "logs") in switch
    assert len(p["engine"]["failures"]) == 2


@pytest.mark.parametrize("fault, step", [("die", "transcription"), ("stall", "transcription"),
                                         ("error", "transcription"), ("detect", "language detection")])
def test_a_gpu_that_fails_during_a_request_gives_way_to_the_next_attempts(run, fault, step):
    folder = run(f"gpu0={fault},gpu1={fault}")
    assert run.started() == [("gpu0", "ggml-large-v3.bin"), ("gpu1", "ggml-large-v3.bin"),
                             ("cpu", "ggml-large-v3-turbo-q8_0.bin")]
    for n, (name, then) in enumerate(((A, B), (B, "CPU"))):
        log = folder / f"logs/attempt{n}/whisper-server.log"
        assert any(m.startswith(f"{name} failed during {step}: ")
                   and m.endswith(f"its log: {log}; going on with {then}") for m in run.messages), run.messages
    p = project(folder)
    assert (p["engine"]["attempt"], p["model"], p["language"]) == ("CPU", "large-v3-turbo-q8_0", "en")
    assert len(p["engine"]["failures"]) == 2 and (folder / "talk.srt").is_file()


def test_a_gpu_chosen_by_hand_that_fails_names_its_log_and_the_cpu(run):
    with pytest.raises(supervisor.EngineError) as e:
        run("gpu0=die", device="gpu:0")
    folder = run.source.parent / "talk.mp3.transcript"
    assert str(folder / "logs/attempt0/whisper-server.log") in str(e.value) and "--device cpu" in str(e.value)
    assert run.started() == [("gpu0", "ggml-large-v3.bin")]
    assert not (folder / "whisper.json").exists()


def test_a_model_chosen_by_hand_is_used_on_every_device(run):
    folder = run("gpu0=crash,gpu1=crash", model="large-v3-turbo")
    assert [m for _, m in run.started()] == ["ggml-large-v3-turbo.bin"] * 3
    assert project(folder)["model"] == "large-v3-turbo"
    run(device="cpu", model="large-v3-turbo")
    assert run.work()[1] == 3
    assert ("reusing whisper.json: same audio, whisper-server, model and settings (large-v3-turbo, language en, made "
            "on CPU); --redo transcribes again") in run.messages


M = "Fake GPU M (AMD proprietary driver)"
M_OFF = f"{M}, cooperative matrices off"


def amd_gpu(monkeypatch, try_on: bool = True):
    """A discrete GPU with matrix cores on AMD's packaged driver; `try_on` as on Windows."""
    gpus(monkeypatch, "Fake GPU M,AMD proprietary driver,coopmat;Fake iGPU,radv,integrated")
    monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", try_on)


def test_an_amd_driver_gpu_keeps_cooperative_matrices_on_when_they_work(run, monkeypatch):
    amd_gpu(monkeypatch)
    p = project(run())
    assert run.started() == [("gpu0+coopmat", "ggml-large-v3.bin")]
    assert (p["engine"]["attempt"], p["engine"]["env"], p["engine"]["failures"]) == (M, {}, [])


@pytest.mark.parametrize("fault, failure", [("crash", f"{M}: the first request failed (ConnectionError); server exited "
                                                     "(killed by SIGKILL)"),
                                            ("detect", f"{M} failed during language detection: "),
                                            ("die", f"{M} failed during transcription: ")])
def test_an_amd_driver_gpu_that_fails_with_cooperative_matrices_on_goes_on_with_them_off(run, monkeypatch, fault,
                                                                                        failure):
    amd_gpu(monkeypatch)
    folder = run(f"gpu0+coopmat={fault}")
    assert run.started() == [("gpu0+coopmat", "ggml-large-v3.bin"), ("gpu0", "ggml-large-v3.bin")]
    # The language found before a failure during transcription is kept
    assert [r["request"] for r in run.records("request")].count("detect") == (2 if fault == "detect" else 1)
    p = project(folder)
    assert (p["engine"]["attempt"], p["engine"]["env"]) == (M_OFF, {"GGML_VK_DISABLE_COOPMAT": "1"})
    assert p["model"] == "large-v3" and p["language"] == "en" and (folder / "talk.srt").is_file()
    (recorded,) = p["engine"]["failures"]
    assert recorded.startswith(failure)
    assert logs(folder) == [("attempt0", M), ("attempt1", M_OFF)]
    if fault != "crash":  # failed after its warm-up: told by the pipeline, not the supervisor
        assert any(m.startswith(failure) and m.endswith(f"; going on with {M_OFF}") for m in run.messages)


def test_gpu_n_on_an_amd_driver_gpu_tries_both_attempts_and_nothing_else(run, monkeypatch):
    amd_gpu(monkeypatch)
    folder = run("gpu0+coopmat=crash", device="gpu:0")
    assert project(folder)["engine"]["attempt"] == M_OFF
    with pytest.raises(supervisor.EngineError) as e:
        run("gpu0=die", device="gpu:0", redo=True)
    assert run.started() == [("gpu0+coopmat", "ggml-large-v3.bin"), ("gpu0", "ggml-large-v3.bin")] * 2
    # attempt1 still holds the log of the result whisper.json keeps
    assert str(folder / "logs/attempt2/whisper-server.log") in str(e.value) and "--device cpu" in str(e.value)
    assert logs(folder) == [("attempt0", M), ("attempt1", M_OFF), ("attempt2", M_OFF)]


def test_outside_windows_an_amd_driver_gpu_runs_with_cooperative_matrices_off_only(run, monkeypatch):
    amd_gpu(monkeypatch, try_on=False)
    p = project(run())
    assert run.started() == [("gpu0", "ggml-large-v3.bin")]
    assert (p["engine"]["attempt"], p["engine"]["env"], p["engine"]["failures"]) == (
        M_OFF, {"GGML_VK_DISABLE_COOPMAT": "1"}, [])


def command(model: str, dtw: str, *flags: str) -> list[str]:
    """whisper-server's arguments, without its path, and with "<port>" for the port."""
    return ["--host", "127.0.0.1", "--port", "<port>", "--model", model, "--no-flash-attn", "--dtw", dtw,
            "--vad-model", "ggml-silero-v6.2.0.bin", "--print-progress", *flags]


ON_GPU, ON_CPU = ("ggml-large-v3.bin", "large.v3"), ("ggml-large-v3-turbo-q8_0.bin", "large.v3.turbo")
TURBO = ("ggml-large-v3-turbo.bin", "large.v3.turbo")
COOPMAT_OFF = {"GGML_VK_DISABLE_COOPMAT": "1"}
ICD = {"VK_ICD_FILENAMES": "radv.json", "VK_DRIVER_FILES": "radv.json"}
# By default AMD's packaged driver, which hides RADV; through RADV's manifest, a GPU at -dev 1 that only RADV lists
RADV_HIDDEN = ("Fake GPU M,AMD proprietary driver,coopmat", "Fake iGPU,radv,integrated;Fake GPU R,radv")


@pytest.mark.parametrize("options, servers", [
    pytest.param({"faults": "gpu0=crash,gpu1=cpu"}, [
        (command(*ON_GPU, "-dev", "0"), {}), (command(*ON_GPU, "-dev", "1"), {}),
        (command(*ON_CPU, "-ng", "-t", "6"), {})], id="down to the cpu"),
    pytest.param({"amd": True, "faults": "gpu0+coopmat=crash"},
                 [(command(*ON_GPU, "-dev", "0"), {}), (command(*ON_GPU, "-dev", "0"), COOPMAT_OFF)],
                 id="matrix cores on then off"),
    pytest.param({"amd": False}, [(command(*ON_GPU, "-dev", "0"), COOPMAT_OFF)], id="matrix cores off only"),
    pytest.param({"device": "gpu:2"}, [(command(*ON_GPU, "-dev", "2"), {})], id="gpu:N"),
    pytest.param({"device": "cpu"}, [(command(*ON_CPU, "-ng", "-t", "6"), {})], id="cpu"),
    pytest.param({"faults": "gpu0=crash,gpu1=crash", "model": "large-v3-turbo"}, [
        (command(*TURBO, "-dev", "0"), {}), (command(*TURBO, "-dev", "1"), {}),
        (command(*TURBO, "-ng", "-t", "6"), {})], id="model chosen by hand"),
    pytest.param({"drivers": RADV_HIDDEN}, [(command(*ON_GPU, "-dev", "1"), ICD)], id="gpu seen through its driver"),
    pytest.param({"drivers": RADV_HIDDEN, "faults": "gpu1=crash"},
                 [(command(*ON_GPU, "-dev", "1"), ICD), (command(*ON_GPU, "-dev", "0"), COOPMAT_OFF)],
                 id="then the default driver"),
])
def test_each_attempt_starts_the_server_with_its_command_line_and_environment(run, monkeypatch, options, servers):
    for var in [v for v in os.environ if v.startswith(("GGML_", "VK_", "MESA_VK_", "DISABLE_LAYER_"))]:
        monkeypatch.delenv(var)
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    monkeypatch.setattr(vulkan, "other_driver_envs", lambda: [dict(ICD)])
    options = dict(options)
    if "amd" in options:
        amd_gpu(monkeypatch, options.pop("amd"))
    if "drivers" in options:
        default, radv = options.pop("drivers")
        gpus(monkeypatch, default, {ICD["VK_ICD_FILENAMES"]: radv})
        monkeypatch.setattr(supervisor, "TRY_COOPMAT_ON", False)
    folder = run(**options)
    started = []
    for r in run.records("started"):
        argv = list(r["argv"])
        argv[argv.index("--port") + 1] = "<port>"
        started.append((argv, r["cwd"], r["env"]))
    assert started == [(argv, str(run.tmp / "models"), env) for argv, env in servers]
    listings = [] if options.get("device") == "cpu" else [{}, ICD]
    listed = [(r["listed"], r["cwd"]) for r in run.records("listed")]
    assert listed == [(env, str(run.server.parent)) for env in listings]
    argv, env = servers[-1]
    p = project(folder)
    assert (p["engine"]["flags"], p["engine"]["env"]) == (argv[argv.index("--print-progress") + 1:], env)


def test_bad_options_are_refused_before_anything_is_written(run):
    for options, error in (({"device": "gpu:7"}, "no GPU number 7"), ({"device": "gpu0"}, "unknown device"),
                           ({"model": "silero-v6.2.0"}, 'this run\'s options: transcribe.model = "silero-v6.2.0": '),
                           ({"language": "de"}, 'this run\'s options: transcribe.language = "de": '),
                           ({"prompt": "Zorblat\0"}, "no control character may be in it"),
                           ({"profile": "podcast"}, "no profile podcast in .*: there is none yet")):
        with pytest.raises((ValueError, RuntimeError), match=error):
            run(**options)
    with pytest.raises(FileNotFoundError):
        run(source=run.source.with_name("missing.mp3"))
    assert sorted(p.name for p in run.source.parent.iterdir()) == ["talk.mp3"]


def test_unclear_speech_warns_and_goes_on_with_the_most_probable_language(run, monkeypatch):
    monkeypatch.setenv("FAKE_WHISPER_LANGUAGES", '{"en": 0.31, "ru": 0.13, "fr": 0.06}')
    p = project(run())
    assert p["language"] == "en" and p["language_clear"] is False
    (warning,) = p["warnings"]
    assert "no clear French or English speech" in warning and "--language fr or --language en" in warning
    assert f"warning: {warning}" in run.messages


def test_no_speech_warns_and_is_not_mistaken_for_the_warm_up(run, monkeypatch):
    # With no speech the server answers with its warm-up's probabilities (en 0.31): its log tells them apart
    monkeypatch.setenv("FAKE_WHISPER_LANGUAGES", "{}")
    monkeypatch.setenv("FAKE_WHISPER_TEXT", "")
    folder = run()
    p = project(folder)
    assert p["language"] == "fr" and p["language_probabilities"] == {} and p["language_clear"] is False
    assert len(p["warnings"]) == 1 and "transcribing in french" in p["warnings"][0]
    assert (folder / "talk.srt").read_text(encoding="utf-8") == ""


def test_a_transcription_that_hears_another_language_warns(run, monkeypatch):
    folder = run(language="fr")
    assert [r["request"] for r in run.records("request")] == ["warm-up", "transcribe"]
    p = project(folder)
    assert p["language"] == "fr" and p["language_clear"] is None
    (warning,) = p["warnings"]
    assert warning.startswith("Whisper hears english (0.95) in the audio it transcribed in french")


@pytest.mark.parametrize("name", ["audio.wav", "whisper.json", "diarization.json", "transcript.json", "project.json",
                                  "talk.srt", "talk.txt", "talk.speakers.srt"])
def test_a_source_that_is_one_of_the_outputs_is_refused_before_anything_is_written(run, name):
    folder = run.tmp / "project"
    source = run.video(f"project/{name}")
    before = source.read_bytes()
    with pytest.raises(ValueError, match="would be overwritten"):
        run(source=source, out=folder)
    assert [p.name for p in folder.iterdir()] == [name] and source.read_bytes() == before


def test_a_link_to_the_source_among_the_outputs_is_refused(run):
    folder = run.tmp / "project"
    folder.mkdir()
    os.link(run.source, folder / "audio.wav")
    with pytest.raises(ValueError, match="would be overwritten"):
        run(out=folder)
    assert (folder / "audio.wav").read_bytes() == (FIXTURES / "jfk.mp3").read_bytes()


def test_the_default_folder_is_named_after_the_whole_file_name(run):
    mp3, wav = run(), run(source=run.video("videos/talk.wav"))
    assert (mp3.name, wav.name) == ("talk.mp3.transcript", "talk.wav.transcript")
    assert project(mp3)["source"]["path"] == str(run.source)
    assert project(wav)["source"]["path"] == str(run.source.with_name("talk.wav"))


def test_a_default_folder_holding_another_sources_project_is_replaced_only_when_given(run):
    folder = run.source.parent / "talk.mp3.transcript"
    folder.mkdir()
    other = '{"source": {"path": "/elsewhere/talk.mp3"}}'
    (folder / "project.json").write_text(other)
    with pytest.raises(ValueError, match="holds the project of /elsewhere/talk.mp3: pass -o"):
        run()
    assert [p.name for p in folder.iterdir()] == ["project.json"] and (folder / "project.json").read_text() == other
    notes = folder / "talk.txt"
    notes.write_text("Notes on the talk\n", encoding="utf-8")  # the user's own, which a text export would replace
    assert run(out=folder) == folder and project(folder)["source"]["path"] == str(run.source)
    p = project(folder)
    assert notes.read_text(encoding="utf-8") == "Notes on the talk\n" and sorted(p["exports"]) == ["talk.srt"]
    assert p["warnings"] == ["talk.txt is in the project folder but local-transcribe did not write it: kept as it is; "
                             "to have it written, delete or rename it and run again"]


def test_a_project_of_the_same_source_is_redone_and_only_this_runs_logs_stay(run):
    folder = run("gpu0=crash")
    assert run(out=None, redo=True) == folder
    assert logs(folder) == [("attempt0", A)]


def test_a_project_moved_with_its_video_is_still_its_own(run):
    """A renamed folder, or a drive back under another letter: the recorded path is gone, the name and size match."""
    run()
    moved = run.tmp / "videos 2026"
    run.source.parent.rename(moved)
    folder = run(source=moved / "talk.mp3")
    assert folder == moved / "talk.mp3.transcript"
    assert project(folder)["source"]["path"] == str(moved / "talk.mp3")


def test_a_project_recorded_under_another_name_of_the_same_file_is_its_own(run):
    folder = run()
    link = run.tmp / "link.mp3"
    link.symlink_to(run.source)
    (folder / "project.json").write_text(json.dumps({"source": {"path": str(link)}}))
    assert run() == folder


def test_a_gone_source_of_another_size_keeps_its_project(run):
    folder = run.source.parent / "talk.mp3.transcript"
    folder.mkdir()
    gone_one = {"source": {"path": str(run.tmp / "old/talk.mp3"), "bytes": 1}}
    (folder / "project.json").write_text(json.dumps(gone_one))
    with pytest.raises(ValueError, match="holds the project of"):
        run()


@pytest.fixture
def read_only(run):
    """Two folders the user cannot write to, each holding a talk.mp3."""
    if os.geteuid() == 0:
        pytest.skip("root writes anywhere")
    sources = [run.video("videos/talk.mp3"), run.video("dvd/talk.mp3")]
    for s in sources:
        s.parent.chmod(0o555)
    yield sources
    for s in sources:
        s.parent.chmod(0o755)


def test_a_read_only_source_folder_puts_the_project_in_the_data_folder(run, read_only):
    folder = run(source=read_only[0])
    assert folder == run.tmp / "data/projects/talk.mp3.transcript"
    assert f"{read_only[0].parent} is not writable: the project goes to {folder}" in run.messages
    assert (folder / "talk.srt").is_file()


def test_a_read_only_project_folder_is_left_for_the_data_folder(run):
    if os.geteuid() == 0:
        pytest.skip("root writes anywhere")
    folder = run.source.parent / "talk.mp3.transcript"
    folder.mkdir()
    folder.chmod(0o555)
    try:
        assert run() == run.tmp / "data/projects/talk.mp3.transcript"
    finally:
        folder.chmod(0o755)
    assert list(folder.iterdir()) == []


def length(path: Path) -> int:
    return len(str(path))


def test_subtitles_whose_path_is_too_long_for_windows_are_refused_before_anything_runs(run, monkeypatch):
    source = run.source.rename(run.source.with_name("\u65e5" * 60 + "\U0001f600.mp3"))  # an emoji counts as two there
    folder = source.parent / f"{source.name}.transcript"
    needed = length(folder / f"{source.stem}.srt.part") + 2
    monkeypatch.setattr(layout, "path_limit", lambda: needed - 1)
    with pytest.raises(ValueError, match=f"^the path of the subtitles would have {needed} characters, and Windows "
                                         f"allows {needed - 1}: give the video a shorter name"):
        run(source=source)
    assert not folder.exists() and not (run.tmp / "data/projects").exists()
    monkeypatch.setattr(layout, "path_limit", lambda: needed)
    assert run(source=source) == folder


@pytest.mark.parametrize("speakers, deepest", [(True, layout.NEMO_DEEPEST), (False, layout.WHISPER_DEEPEST)])
def test_a_project_folder_too_deep_for_the_engines_files_is_refused(run, monkeypatch, speakers, deepest):
    out = run.tmp / "o"
    monkeypatch.setattr(layout, "path_limit", lambda: length(out / deepest) - 1)
    with pytest.raises(ValueError, match=f"^the project folder .*/o is too deep: the path of a file in it would have "
                                         f"{length(out / deepest)} characters"):
        run(out=out, speakers=speakers)
    assert not out.exists()
    monkeypatch.setattr(layout, "path_limit", lambda: length(out / deepest))
    assert run(out=out, speakers=speakers) == out


def test_a_video_that_nothing_can_be_written_next_to_may_have_any_length(run, read_only, monkeypatch):
    source = read_only[0].parent / ("x" * 200 + ".mp3")
    source.parent.chmod(0o755)
    read_only[0].rename(source)
    folder = run.tmp / "data/projects" / f"{source.name}.transcript"
    monkeypatch.setattr(layout, "too_long", lambda path: "is too long" if source.parent in path.parents else None)
    writable = layout.writable

    def as_on_windows(path):
        if source.parent in path.parents:  # a folder whose path is too long
            raise FileNotFoundError(2, "No such file or directory")
        return writable(path)
    monkeypatch.setattr(layout, "writable", as_on_windows)
    with pytest.raises(ValueError, match="^the path of the subtitles is too long: "):
        run(source=source)  # writable: the project would go there
    source.parent.chmod(0o555)
    assert run(source=source) == folder


def test_a_disk_full_while_the_speakers_are_looked_for_costs_the_speakers_not_the_subtitles(run, monkeypatch):
    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(nemo, "run", full)
    folder = run()
    assert project(folder)["warnings"] == ["no speakers: [Errno 28] No space left on device"]
    assert (folder / "talk.srt").read_text(encoding="utf-8") == M1_SRT


def test_windows_limit_is_its_own_unless_it_allows_more_or_the_path_has_the_form_without_one(monkeypatch):
    assert layout.path_limit() in ((None, 259) if sys.platform == "win32" else (None,))
    assert layout.NEMO_DEEPEST.endswith(f"/{nemo.OUTPUT}.tmp")
    monkeypatch.setattr(layout, "path_limit", lambda: 5)
    assert layout.too_long(Path("123456")) == "would have 6 characters, and Windows allows 5"
    assert layout.too_long(Path("12345")) is None and layout.too_long("\\\\?\\C:\\123456") is None


def test_whether_a_folder_can_be_written_is_tried_once_and_leaves_no_trace(tmp_path, monkeypatch):
    assert layout.writable(tmp_path) and not list(tmp_path.iterdir())
    tried = []

    def refused(*args, **kwargs):
        tried.append(args[0])
        assert len(tried) < 5  # Windows' tempfile goes on for days
        raise PermissionError(13, "Permission denied")
    with monkeypatch.context() as m:
        m.setattr(os, "open", refused)
        assert not layout.writable(tmp_path)
    assert len(tried) == 1


def test_an_unfinished_run_still_claims_its_folder(run, read_only):
    with pytest.raises(supervisor.EngineError):
        run("cpu=die", source=read_only[0], device="cpu")
    folder = run.tmp / "data/projects/talk.mp3.transcript"
    assert project(folder)["source"]["path"] == str(read_only[0])
    with pytest.raises(ValueError, match="holds the project of"):
        run(source=read_only[1])


def windows_text_mode(monkeypatch):
    """Path.write_text as on Windows, where a text file opened without newline= gets "\\r\\n" line ends."""
    real = Path.write_text

    def write_text(self, data, encoding=None, errors=None, newline=None):
        return real(self, data.replace("\n", "\r\n") if newline is None else data, encoding, errors, newline)
    monkeypatch.setattr(Path, "write_text", write_text)


def test_outputs_are_written_whole_with_the_same_bytes_on_every_system(run, monkeypatch):
    windows_text_mode(monkeypatch)
    replaced = []
    real = proc.replace
    monkeypatch.setattr(proc, "replace", lambda src, dst: (replaced.append(Path(dst).name), real(src, dst))[1])
    folder = run()
    assert sorted(set(replaced)) == sorted(["audio.wav", "diarization.json", "project.json", "talk.srt", "talk.txt",
                                            "transcript.json", "whisper.json"])
    assert not list(folder.glob("*.part*"))
    for name in ("project.json", "talk.srt", "talk.txt", "transcript.json", "whisper.json", "diarization.json"):
        assert b"\r\n" not in (folder / name).read_bytes(), name
    assert (folder / "talk.srt").read_text(encoding="utf-8").startswith("1\n00:00:00,000 --> ")


def test_a_write_that_fails_keeps_the_old_file_and_no_partial(tmp_path, monkeypatch):
    path = tmp_path / "whisper.json"
    path.write_text("old")

    def locked(src, dst):
        raise PermissionError(13, "in use by another program", str(dst))
    monkeypatch.setattr(proc, "replace", locked)
    with pytest.raises(PermissionError):
        fileio.write_json(path, {"new": 1})
    assert [p.name for p in tmp_path.iterdir()] == ["whisper.json"] and path.read_text() == "old"


def test_progress_and_steps_go_to_separate_callbacks(run):
    progress = []
    run(progress=lambda what, percent: progress.append((what, round(percent))))
    assert ("downloading large-v3", 100) in progress
    # The speakers' model is fetched after the transcription; without a voice library, no voiceprint is made
    assert progress[progress.index(("transcribing", 100)):] == [
        ("transcribing", 100), ("downloading nemotron-3-diarization-q8_0", 50),
        ("downloading nemotron-3-diarization-q8_0", 100)]
    assert all(isinstance(m, str) for m in run.messages)


def whisper_json(folder: Path) -> dict:
    return json.loads((folder / "whisper.json").read_text(encoding="utf-8"))


def diarization_json(folder: Path) -> dict:
    return json.loads((folder / "diarization.json").read_text(encoding="utf-8"))


def but_this_run(p: dict) -> dict:
    """project.json without what tells this run from another: its times, and what it reused."""
    return {k: ({**v, "reused": None} if k == "diarization" else v) for k, v in p.items()
            if k not in ("seconds", "reused")}


def test_a_second_run_of_the_same_video_reuses_the_audio_and_the_transcription(run):
    folder = run()
    first, made = project(folder), whisper_json(folder)
    exports = {name: (folder / name).read_bytes() for name in ("transcript.json", "talk.srt", "talk.txt")}
    for name in exports:
        (folder / name).unlink()
    before, run.messages[:] = run.work(), []
    assert run() == folder
    assert run.work() == before
    p = project(folder)
    assert (first["reused"], p["reused"]) == ([], ["audio", "transcribe", "diarize"])
    assert sorted(first["seconds"]) == ["audio", "diarization", "total", "transcription"]
    assert sorted(p["seconds"]) == ["total"]
    assert but_this_run(p) == but_this_run(first) and whisper_json(folder) == made
    assert (first["diarization"]["reused"], p["diarization"]["reused"]) == (False, True)
    assert {name: (folder / name).read_bytes() for name in exports} == exports
    assert logs(folder) == [("attempt0", A)]
    assert run.messages[0] == "reusing audio.wav: same source, ffmpeg and options"
    assert run.messages[1].startswith(f"reusing whisper.json: same audio, whisper-server, model and settings "
                                      f"(large-v3, language en, made on {A}); --redo transcribes again")
    assert run.messages[2] == ("reusing diarization.json: same audio, nemo-speech, model and preset (2 speakers, made "
                               f"on {A}); --redo diarizes again")
    assert run.messages[-1] == f"14 words, 6 sentences; subtitles: {folder / 'talk.srt'}; text: {folder / 'talk.txt'}"


def test_each_output_holds_its_step_record(run):
    folder = run()
    p, made = project(folder), whisper_json(folder)
    record = made["steps"]["transcribe"]
    assert p["steps"] == {"audio": p["steps"]["audio"], "transcribe": record,
                          "diarize": diarization_json(folder)["steps"]["diarize"]}
    assert p["steps"]["audio"]["output"] == record["input"] == {"pcm_sha256": media.pcm_sha256(folder / "audio.wav")}
    assert p["steps"]["audio"]["input"] == {"file": "talk.mp3", "bytes": p["source"]["bytes"],
                                            "mtime": p["source"]["mtime"]}
    assert p["steps"]["audio"]["engine"] == media.version()
    assert record["engine"] == {"file": run.server.name, "bytes": run.server.stat().st_size,
                                "sha256": models.sha256(run.server), "libraries": []}
    assert record["model"]["name"] == "large-v3" and record["parameters"]["language"] == "auto"
    assert record["device"] == p["engine"] and record["device"]["attempt"] == A
    assert re.fullmatch(r"[0-9a-f]{32}", p["id"])


@pytest.mark.parametrize("change", ["model", "language", "whisper parameters", "engine binary"])
def test_a_changed_model_language_parameter_or_engine_transcribes_again(run, monkeypatch, change):
    folder = run()
    first = project(folder)
    options = {}
    if change == "model":
        options["model"] = "large-v3-turbo"
    elif change == "language":
        options["language"] = "en"  # what the first run detected: the key holds the language asked
    elif change == "whisper parameters":
        monkeypatch.setitem(whisper.TRANSCRIBE, "beam_size", "4")
    else:  # other bytes, the same size
        run.server.write_text(run.server.read_text().replace("'__main__'", '"__main__"'))
    run(**options)
    assert run.work()[:2] == (1, 2)
    p = project(folder)
    assert p["reused"] == ["audio", "diarize"] and p["id"] == first["id"]
    assert whisper_json(folder)["steps"]["transcribe"] == p["steps"]["transcribe"] != first["steps"]["transcribe"]


def test_the_prompt_is_sent_whole_and_alone_and_only_to_the_transcription(run):
    folder = run(prompt=" Zorblat,\n l'été ", speakers=False)
    warm_up, detection, transcription = (r["fields"] for r in run.records("request"))
    assert not {"prompt", "carry_initial_prompt"} & {*warm_up, *detection}
    record = whisper_json(folder)["steps"]["transcribe"]
    count = record["prompt_tokens"]
    assert count == whisper_prompt.tokens("Zorblat, l'été")
    assert transcription == {**whisper.TRANSCRIBE, "language": "en", "prompt": " Zorblat, l'été",
                             "carry_initial_prompt": "true", "max_context": str(count + 1)}
    assert record["parameters"]["request"]["prompt"] == "Zorblat, l'été"
    run(prompt="Zorblat, l'été", speakers=False)  # the same prompt, in its one form
    assert len(run.records("started")) == 1 and "transcribe" in project(folder)["reused"]
    run(speakers=False)
    assert run.records("request")[-1]["fields"] == {**whisper.TRANSCRIBE, "language": "en"}


def test_speech_far_from_every_word_is_counted_once_and_warned_of_from_10_s():
    def found(speech: list, starts: list) -> list:
        return transcription_step.speech_without_words([(1000 * a, 1000 * b) for a, b in speech],
                                                       [round(1000 * s) for s in starts])

    def told(*stretches: list) -> list[str]:
        return transcription_step.prompt_warnings({"speech_without_words": [*stretches]})
    # Each second between two words is in one stretch alone, less 3 s after the one and before the other. Word times
    # can go back
    assert found([(0, 20), (30, 60)], [0, 19, 5, 31, 59]) == [[5000, 19_000, 8000], [31_000, 59_000, 22_000]]
    assert found([(0, 4), (6, 20)], [10, 16.5]) == [[0, 10_000, 5000]]  # 0.5 s between the words, and 0.5 s at the end
    assert found([(2, 12)], []) == [[0, 12_000, 10_000]] and found([], [1]) == []
    assert told() == told([0, 20_000, 9999]) == transcription_step.prompt_warnings({}) == []
    assert told([15_400, 30_000, 4000], [160_000, 180_000, 6000]) == [
        "10 s of speech have no words near them, after 0:15, 2:40: with a prompt, Whisper can skip speech; listen "
        "there, or compare with a run without it: --prompt= -o ANOTHER_FOLDER"]
    # The five longest, in the order of time
    many = [[minute * 60_000, minute * 60_000 + 20_000, 2000 + ms]
            for minute, ms in ((1, 5), (2, 0), (3, 4), (59, 1), (60, 2), (61, 3))]
    assert " after 1:00, 3:00, 59:00, 1:00:00, 1:01:00: " in told(*many)[0]


def test_skipped_speech_is_warned_of_by_the_run_and_by_the_one_that_reuses_it(run, monkeypatch):
    """And so is a prompt the server cut. The last word is at 10.21 s."""
    monkeypatch.setenv("FAKE_WHISPER_VAD", json.dumps({"detect": [[0, 11], [100, 200]],
                                                       "transcribe": [[0, 11], [20, 45]]}))
    monkeypatch.setenv("FAKE_WHISPER_TOKENS", "5")
    warnings = ["25 s of speech have no words near them, after 0:10: with a prompt, Whisper can skip speech; listen "
                "there, or compare with a run without it: --prompt= -o ANOTHER_FOLDER",
                "whisper-server dropped the beginning of the prompt: it counts more tokens in it than "
                "local-transcribe does; put the important words last"]
    for reused in (False, True):
        run.messages.clear()
        folder = run(prompt="Zorblat", speakers=False)  # 4 tokens
        p = project(folder)
        assert p["warnings"] == warnings and ("transcribe" in p["reused"]) is reused
        assert [m for m in run.messages if m.startswith("warning: ")] == [f"warning: {w}" for w in warnings]
    made = whisper_json(folder)
    record = made["steps"]["transcribe"]
    assert (record["speech_without_words"], record["prompt_cut"]) == ([[10_210, 45_000, 25_000]], True)

    def stored(found) -> tuple | None:
        damaged = {**made, "steps": {"transcribe": {**record, "speech_without_words": found}}}
        return transcription_step.stored_transcription(damaged, record)
    assert stored([]) is not None and stored([[0, 1, 2], [3, 4, 5]]) is not None
    # A record that could not be warned from is no result to reuse: the transcription is made again
    assert [stored(found) for found in (None, 5, [5], [[0, 1]], [[0, 1, "2"]], [[0, 1, True]])] == [None] * 6
    folder = run(speakers=False)
    assert project(folder)["warnings"] == []
    assert not {"prompt_tokens", "speech_without_words", "prompt_cut"} & {*whisper_json(folder)["steps"]["transcribe"]}


def replace_with_a_tone(path: Path) -> None:
    subprocess.run([media.tool("ffmpeg"), "-v", "error", "-y", "-filter_complex", "sine=frequency=440:duration=3",
                    str(path)], check=True)


def test_a_run_that_transcribes_again_says_what_changed_for_the_same_audio_only(run):
    data = run.tmp / "data/settings.toml"
    data.parent.mkdir()
    names = "Zorblat, Quibbix, Trellum, Vexilo, Zorblatine, Quibbixette, Trellumine"  # 70 characters
    data.write_text(f'[transcribe]\nprompt = "{names}"\nlanguage = "fr"\nmodel = "large-v3-turbo"\nspeakers = false\n',
                    encoding="utf-8")

    def told(**options) -> list[str]:
        """What a run says of its settings, and why it transcribes again."""
        run.messages.clear()
        run(**options)
        return [m for m in run.messages if m.startswith(("setting ", "transcribing again"))]
    cut = f'"{names[:57]}..."'
    from_file = [f'setting transcribe.language = "fr", from {data}',
                 f'setting transcribe.model = "large-v3-turbo", from {data}',
                 f"setting transcribe.prompt = {cut}, from {data}", f"setting transcribe.speakers = false, from {data}"]
    assert told() == from_file
    fields = run.records("request")[-1]["fields"]
    assert (fields["prompt"], fields["language"]) == (f" {names}", "fr")
    # This run's options win, the default "auto" too, and are not repeated to the user
    assert told(language="auto", prompt=names + ", Grumblax") == [
        from_file[1], from_file[3],
        'transcribing again with language = "auto" (it was "fr") and prompt = "...atine, Quibbixette, Trellumine, '
        'Grumblax" (it was "...atine, Quibbixette, Trellumine"); Ctrl+C keeps the transcription there is']
    assert told(language="auto", prompt="", redo=True) == [from_file[1], from_file[3]]
    replace_with_a_tone(run.source)
    assert told() == from_file
    assert run.started() == [("gpu0", "ggml-large-v3-turbo.bin")] * 4


def test_ctrl_c_during_a_new_transcription_keeps_the_one_there_is(run):
    folder = run(prompt="Zorblat", speakers=False)
    before = (folder / "whisper.json").read_bytes()

    def ctrl_c(what: str, percent: float) -> None:
        if what == "transcribing" and percent:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        run(speakers=False, progress=ctrl_c)
    assert (folder / "whisper.json").read_bytes() == before
    run(prompt="Zorblat", speakers=False)
    assert project(folder)["reused"] == ["audio", "transcribe"] and len(run.records("started")) == 2


def test_speakers_false_in_a_settings_file_finds_none_and_the_option_wins(run):
    folder = run.source.parent / "talk.mp3.transcript"
    folder.mkdir()
    (folder / "settings.toml").write_text("[transcribe]\nspeakers = false\n", encoding="utf-8")
    run()
    assert project(folder)["diarization"] is None and run.nemo_runs() == []
    run(speakers=True)
    p = project(folder)
    assert [s["letter"] for s in p["speakers"]] == ["A", "B"] and p["reused"] == ["audio", "transcribe"]


def test_a_changed_source_is_extracted_and_transcribed_again(run):
    folder = run()
    replace_with_a_tone(run.source)
    run()
    assert run.work()[:2] == (2, 2) and project(folder)["reused"] == []


@pytest.mark.parametrize("end", ["failed", "stopped at the subtitles"])
def test_a_run_on_a_changed_source_that_fails_or_stops_records_the_new_sources_probe_and_audio(run, monkeypatch, end):
    folder = run()
    replace_with_a_tone(run.source)
    if end == "failed":
        with pytest.raises(supervisor.EngineError):
            run("gpu0=die,gpu1=die,cpu=die")
    else:
        monkeypatch.setenv("FAKE_WHISPER_TEXT", "Something else entirely")
        with stopped_at("talk.srt", written=True), pytest.raises(Stopped):
            run()
    assert project(folder)["media"] == asdict(media.probe(run.source))
    run()
    assert run.work()[0] == 2 and "audio" in project(folder)["reused"]


def test_a_touched_source_is_extracted_again_and_keeps_its_transcription(run):
    folder = run()
    os.utime(run.source, (run.source.stat().st_atime, run.source.stat().st_mtime + 60))
    run()
    assert run.work()[:2] == (2, 1) and project(folder)["reused"] == ["transcribe", "diarize"]


def test_a_replaced_audio_wav_is_extracted_again(run):
    folder = run()
    content = (folder / "audio.wav").read_bytes()
    (folder / "audio.wav").write_bytes(content[:-2] + bytes([content[-2] ^ 1, content[-1]]))
    run()
    assert run.work()[:2] == (2, 1) and project(folder)["reused"] == ["transcribe", "diarize"]
    assert (folder / "audio.wav").read_bytes() == content


def test_a_wav_that_differs_only_in_its_list_chunk_keeps_the_transcription(run, monkeypatch):
    """Another ffmpeg writes another version into the WAV's LIST chunk, and the same samples."""
    folder = run()
    first = (folder / "audio.wav").read_bytes()
    extract_wav = media.extract_wav

    def newer_ffmpeg(source, target, on_line=None):
        extract_wav(source, target, on_line)
        target.write_bytes(riff(*[(cid, b"INFOISFT\x0e\x00\x00\x00Lavf62.3.100\x00") if cid == b"LIST" else (cid, data)
                                  for cid, data in chunks(target.read_bytes())]))
    monkeypatch.setattr(media, "extract_wav", newer_ffmpeg)
    monkeypatch.setattr(media, "version", lambda: "ffmpeg version 8.0 (another build)")
    run()
    assert (folder / "audio.wav").read_bytes() != first
    assert run.work()[:2] == (2, 1) and project(folder)["reused"] == ["transcribe", "diarize"]


def as_m1(folder: Path) -> dict:
    """Makes the project in `folder` one of Milestone 1, without an id, any record, speakers, settings or text; returns
    its project.json."""
    m1 = {k: v for k, v in project(folder).items()
          if k not in ("id", "steps", "reused", "exports", "diarization", "speakers", "attach", "settings")}
    (folder / "project.json").write_text(json.dumps(m1))
    (folder / "whisper.json").write_text(json.dumps({k: v for k, v in whisper_json(folder).items() if k != "steps"}))
    (folder / "diarization.json").unlink()
    (folder / "talk.txt").unlink()
    shutil.rmtree(folder / "logs/diarize")
    return m1


def test_an_m1_project_is_done_again_gets_an_id_and_has_its_subtitles_written_over(run):
    folder = run()
    txt = folder / "talk.txt"
    text = txt.read_text(encoding="utf-8")
    as_m1(folder)
    srt = folder / "talk.srt"
    written = srt.read_text(encoding="utf-8")
    srt.write_text(written.replace("Americans", "Americans (sic)"), encoding="utf-8")
    # Not written by the core, and what this run writes: taken as written by it
    txt.write_text(text, encoding="utf-8")
    run()
    assert run.work()[:2] == (2, 2)
    p = project(folder)
    assert p["reused"] == [] and re.fullmatch(r"[0-9a-f]{32}", p["id"])
    assert sorted(p["steps"]) == ["audio", "diarize", "transcribe"]
    assert srt.read_text(encoding="utf-8") == written and p["warnings"] == []
    assert p["exports"] == {"talk.srt": models.sha256(srt), "talk.txt": models.sha256(txt)}


def test_a_whisper_json_that_cannot_be_read_is_made_again(run):
    folder = run()
    (folder / "whisper.json").write_text('{"segments": [')
    run()
    assert run.work()[:2] == (1, 2) and project(folder)["reused"] == ["audio", "diarize"]


def failure_logs(record: dict) -> list[Path]:
    """The logs named by a transcription record's failures: those of attempts that failed during a request."""
    return [Path(f.rpartition("; its log: ")[2]) for f in record["device"]["failures"] if "; its log: " in f]


def test_the_device_is_recorded_and_not_part_of_the_key_and_a_reuse_leaves_the_logs(run):
    # A failure at the warm-up names no log for `keep` to spare: only a reuse that clears no log leaves it
    folder = run("gpu0=crash")
    made = {log: log.read_bytes() for log in (folder / "logs").glob("*/*.log")}
    run()
    assert run.work()[1] == 2 and project(folder)["reused"] == ["audio", "transcribe", "diarize"]
    assert project(folder)["engine"]["attempt"] == B
    assert logs(folder) == [("attempt0", A), ("attempt1", B)]
    assert {log: log.read_bytes() for log in (folder / "logs").glob("*/*.log")} == made


def test_a_result_of_the_cpu_model_is_reused_on_the_cpu_and_redone_when_a_gpu_works(run):
    folder = run("gpu0=crash,gpu1=cpu")
    # The record is the one of the model that ran, not the one expected before the run
    assert whisper_json(folder)["steps"]["transcribe"]["model"]["name"] == "large-v3-turbo-q8_0"
    run(device="cpu")
    assert run.work()[1] == 3 and project(folder)["reused"] == ["audio", "transcribe", "diarize"]
    assert ("reusing whisper.json: same audio, whisper-server, model and settings (large-v3-turbo-q8_0, language en, "
            "made on CPU); --redo transcribes again") in run.messages
    run()
    assert run.started()[3:] == [("gpu0", "ggml-large-v3.bin")]
    assert project(folder)["model"] == "large-v3" and project(folder)["reused"] == ["audio", "diarize"]


@pytest.mark.parametrize("without", ["--device cpu", "only an integrated GPU"])
def test_a_run_without_a_gpu_keeps_the_gpu_models_result_and_redo_makes_the_cpu_models(run, monkeypatch, without):
    # A failure at the warm-up names no log for `keep` to spare: only a reuse that clears no log leaves it
    folder = run("gpu0=crash")
    made, contents = whisper_json(folder), {log: log.read_bytes() for log in (folder / "logs").glob("*/*.log")}
    options = {"device": "cpu"} if without == "--device cpu" else {}
    if without == "only an integrated GPU":
        gpus(monkeypatch, "Fake iGPU,radv,integrated")
    before, told = run.work(), len(run.messages)
    run(**options)
    assert run.work() == before
    p = project(folder)
    assert (p["reused"], p["model"], p["engine"]["attempt"]) == (["audio", "transcribe", "diarize"],
                                                                 "large-v3", B)
    assert whisper_json(folder) == made and logs(folder) == [("attempt0", A), ("attempt1", B)]
    assert {log: log.read_bytes() for log in (folder / "logs").glob("*/*.log")} == contents
    assert (f"reusing whisper.json: same audio, whisper-server and settings (large-v3, language en, made on {B}), kept "
            "over large-v3-turbo-q8_0 on the CPU; --redo transcribes again with large-v3-turbo-q8_0"
            ) in run.messages[told:]
    run(redo=True, **options)
    assert run.started()[2:] == [("cpu", "ggml-large-v3-turbo-q8_0.bin")]
    assert (project(folder)["model"], project(folder)["reused"]) == ("large-v3-turbo-q8_0", [])


@pytest.mark.parametrize("first, then", [({}, {"model": "large-v3-turbo-q8_0"}), ({"model": "large-v3-turbo"}, {})],
                         ids=["a model chosen by hand", "a result of another model"])
def test_a_run_on_the_cpu_keeps_no_other_result_than_the_gpu_models_with_auto(run, first, then):
    folder = run(**first)
    run(device="cpu", **then)
    assert run.started()[1:] == [("cpu", "ggml-large-v3-turbo-q8_0.bin")]
    assert project(folder)["reused"] == ["audio", "diarize"]


def test_redo_extracts_and_transcribes_again_and_keeps_the_id(run):
    folder = run()
    first = project(folder)
    run(redo=True)
    assert run.work()[:2] == (2, 2)
    p = project(folder)
    assert p["reused"] == [] and p["id"] == first["id"]


def test_a_folder_given_for_another_source_gets_a_new_id_unless_it_holds_decisions_on_that_sources_speakers(run):
    folder = run(out=run.tmp / "project")
    first = project(folder)
    sha = render.turns_sha256(json.loads((folder / "diarization.json").read_text(encoding="utf-8")))
    (folder / "edits.json").write_text(json.dumps({"format": 1, "speakers": {"turns_sha256": sha, "labels": {
        "speaker_1": {"name": "Zorblat", "turns": [[0, 1000]]}}, "removed": []}}))
    files = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()}
    # Carried to another video's speakers, they would name its speakers after this one's
    other = run.video("videos/other.mp3")  # the same samples
    with pytest.raises(ValueError, match=re.escape(
            f"{folder / 'edits.json'} holds decisions on the speakers of {run.source}, whose project the folder "
            "holds: to replace that project with other.mp3's, delete edits.json; or choose another output folder")):
        run(source=other, out=folder)
    # Its video gone, and another of another length: refused as well
    renamed = run.source.rename(run.source.with_name("renamed.mp3"))
    shorter = run.tmp / "videos/shorter.mp3"
    subprocess.run([media.tool("ffmpeg"), "-v", "error", "-i", str(other), "-t", "5", "-c", "copy", str(shorter)],
                   check=True)
    with pytest.raises(ValueError, match=re.escape("holds decisions on the speakers of")):
        run(source=shorter, out=folder)
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()} == files
    # Renamed since, the same recording: its decisions follow it
    run(source=renamed, out=folder)
    assert "Zorblat: " in (folder / "renamed.srt").read_text(encoding="utf-8")
    (folder / "edits.json").write_text('{"format": 1}')  # no decision: nothing to carry
    run(source=other, out=folder)
    p = project(folder)
    assert p["id"] != first["id"] and p["source"]["path"] == str(other)
    assert p["reused"] == ["transcribe", "diarize"]


def test_a_failed_transcription_keeps_the_audio_and_the_earlier_result(run):
    folder = run()
    first = project(folder)
    with pytest.raises(supervisor.EngineError):
        run("gpu0=die,gpu1=die,cpu=die", model="large-v3-turbo")
    assert project(folder) == first
    assert project(folder)["steps"]["audio"]["output"] == whisper_json(folder)["steps"]["transcribe"]["input"]
    run()
    assert run.work()[:2] == (1, 4) and project(folder)["reused"] == ["audio", "transcribe", "diarize"]


@pytest.mark.parametrize("fault", ["exit", "die"])
def test_a_cpu_result_is_reused_when_the_gpus_fail_again_and_redone_once_one_works(run, fault):
    faults = f"gpu0={fault},gpu1={fault}"
    folder = run(faults)
    assert run.fetched == ["silero-v6.2.0", "large-v3", "large-v3-turbo-q8_0", "nemotron-3-diarization-q8_0"]
    made = whisper_json(folder)
    record = made["steps"]["transcribe"]
    assert record["model"]["name"] == "large-v3-turbo-q8_0"
    # Only a failure during a request has a log to name
    named = [folder / record["device"]["log"], *failure_logs(record)]
    assert len(named) == (3 if fault == "die" else 1)
    contents = [log.read_bytes() for log in named]
    run(faults)
    assert run.started()[3:] == [("gpu0", "ggml-large-v3.bin"), ("gpu1", "ggml-large-v3.bin")]
    assert run.fetched[4:] == ["silero-v6.2.0", "large-v3"]
    p = project(folder)
    assert p["reused"] == ["audio", "transcribe", "diarize"] and p["engine"] == record["device"]
    assert whisper_json(folder) == made
    assert [log.read_bytes() for log in named] == contents
    assert any(m.startswith("reusing whisper.json") and "made on CPU" in m for m in run.messages)
    run()
    assert run.started()[5:] == [("gpu0", "ggml-large-v3.bin")]
    # Numbered around the logs the reused result named (attempt0 to 2 after "die"), which stayed until now
    assert project(folder)["model"] == "large-v3"
    assert logs(folder) == [("attempt3" if fault == "die" else "attempt0", A)]


def test_a_failed_redo_leaves_the_earlier_result_described_with_its_log(run):
    folder = run()
    first = project(folder)
    log = folder / first["engine"]["log"]
    made = log.read_bytes()
    with pytest.raises(supervisor.EngineError):
        run("gpu0=die,gpu1=die,cpu=die", redo=True)
    assert whisper_json(folder)["steps"]["transcribe"]["device"]["log"] == first["engine"]["log"]
    assert log.read_bytes() == made
    assert project(folder) == first


@pytest.mark.parametrize("without", ["records", "whisper.json"])
def test_a_failed_run_keeps_the_log_project_json_names_when_whisper_json_has_no_record(run, without):
    """A project of Milestone 1, or one whose whisper.json was deleted."""
    folder = run()
    if without == "records":
        first = as_m1(folder)
    else:
        first = project(folder)
        (folder / "whisper.json").unlink()
    log = folder / first["engine"]["log"]
    made = log.read_bytes()
    with pytest.raises(supervisor.EngineError):
        run("gpu0=die,gpu1=die,cpu=die")
    assert project(folder)["engine"] == first["engine"] and log.read_bytes() == made


class Stopped(Exception):
    """Ctrl+C, a crash or a power cut."""


@contextlib.contextmanager
def stopped_at(name: str, written: bool, after: str | None = None):
    """The run stops just before, or just after, it replaces the file `name` of the project folder; with `after`, the
    first time it does once it has replaced the file `after`."""
    real = fileio.write_text
    armed = [after is None]

    def write_text(path, text):
        if path.name == name and armed[0] and not written:
            raise Stopped
        real(path, text)
        if path.name == name and armed[0]:
            raise Stopped
        armed[0] = armed[0] or path.name == after
    with pytest.MonkeyPatch.context() as m:
        m.setattr(fileio, "write_text", write_text)
        yield


@pytest.mark.parametrize("name, after", [("transcript.json", None), ("project.json", "talk.txt")],
                         ids=["before the transcript", "at the last write of project.json"])
def test_a_run_stopped_after_writing_its_result_then_a_failed_run_leave_the_logs_both_files_name(
        run, monkeypatch, name, after):
    folder = run()
    monkeypatch.setenv("FAKE_WHISPER_TEXT", "Something else entirely")  # subtitles to replace before that last write
    with stopped_at(name, written=False, after=after), pytest.raises(Stopped):
        run(redo=True)
    named = [folder / project(folder)["engine"]["log"],
             folder / whisper_json(folder)["steps"]["transcribe"]["device"]["log"]]
    assert named[0] != named[1]
    made = [log.read_bytes() for log in named]
    with pytest.raises(supervisor.EngineError):
        run("gpu0=die,gpu1=die,cpu=die", redo=True)
    assert folder / project(folder)["engine"]["log"] == named[0]
    assert [log.read_bytes() for log in named] == made


def test_an_earlier_log_that_cannot_be_removed_is_left_without_failing_this_run_or_the_next(run, monkeypatch):
    folder = run()
    held = folder / project(folder)["engine"]["log"]
    unlink = Path.unlink

    def held_open(self, missing_ok=False):
        if self == held:
            raise PermissionError(13, "in use by another program", str(self))
        unlink(self, missing_ok=missing_ok)
    monkeypatch.setattr(Path, "unlink", held_open)
    run(redo=True)
    p = project(folder)
    assert p["reused"] == [] and p["engine"]["log"] == "logs/attempt1/whisper-server.log" and held.is_file()
    run(redo=True)
    p = project(folder)
    assert p["reused"] == [] and p["engine"]["log"] == "logs/attempt2/whisper-server.log" and held.is_file()


def test_a_new_result_after_the_logs_were_deleted_keeps_its_log(run):
    folder = run()
    shutil.rmtree(folder / "logs")
    run(language="fr")
    p = project(folder)
    assert p["reused"] == ["audio", "diarize"] and (folder / p["engine"]["log"]).is_file()


def test_subtitles_and_text_edited_by_hand_are_kept_until_deleted(run):
    folder = run()
    files = [folder / "talk.srt", folder / "talk.txt"]
    written, recorded = [f.read_text(encoding="utf-8") for f in files], project(folder)["exports"]
    assert recorded == {f.name: models.sha256(f) for f in files}
    edited = [text.replace("Americans", "Americans (sic)") for text in written]
    for f, text in zip(files, edited):
        f.write_text(text, encoding="utf-8")
    with pytest.raises(supervisor.EngineError):
        run("gpu0=die,gpu1=die,cpu=die", redo=True)
    run()
    assert [f.read_text(encoding="utf-8") for f in files] == edited
    warnings = project(folder)["warnings"]
    assert warnings == [f"{f.name} was edited since it was written: kept as it is, without this run's changes; to have "
                        "it written again, delete it and run again" for f in files]
    assert all(f"warning: {warning}" in run.messages for warning in warnings)
    assert run.messages[-1].endswith(f"; subtitles: none written ({files[0]} kept); text: none written ({files[1]} "
                                     "kept)")
    assert project(folder)["exports"] == recorded
    for f in files:
        f.unlink()
    run()
    assert [f.read_text(encoding="utf-8") for f in files] == written and project(folder)["warnings"] == []


def test_subtitles_not_edited_follow_a_new_transcription(run, monkeypatch):
    folder = run()
    monkeypatch.setenv("FAKE_WHISPER_TEXT", "Something else entirely")
    run(redo=True)
    assert (folder / "talk.srt").read_text(encoding="utf-8") == (
        "1\n00:00:00,000 --> 00:00:01,000\nSpeaker A: Something\n\n"
        "2\n00:00:03,670 --> 00:00:07,330\nSpeaker B: else entirely\n\n")
    assert (folder / "talk.txt").read_text(encoding="utf-8") == (
        "[00:00:00] Speaker A\nSomething\n\n[00:00:03] Speaker B\nelse entirely\n")
    assert project(folder)["warnings"] == []


@pytest.mark.parametrize("stops", [[True], [False], [True, False]],
                         ids=["after the subtitles", "before the subtitles", "after, then before"])
def test_subtitles_a_stopped_run_wrote_or_was_replacing_are_still_the_cores(run, monkeypatch, stops):
    folder = run()
    text = project(folder)["exports"]["talk.txt"]

    def described() -> dict:
        return {k: v for k, v in project(folder).items() if k != "exports"}
    for n, written in enumerate(stops):
        monkeypatch.setenv("FAKE_WHISPER_TEXT", f"Stopped run number {n}")
        before = described()
        with stopped_at("talk.srt", written), pytest.raises(Stopped):
            run(redo=True)
        assert described() == before
        assert project(folder)["exports"]["talk.txt"] == text  # the text's entry, until the text is exported
    monkeypatch.setenv("FAKE_WHISPER_TEXT", "The run that ends")
    run(model="large-v3-turbo")
    srt = folder / "talk.srt"
    assert srt.read_text(encoding="utf-8") == (
        "1\n00:00:00,000 --> 00:00:01,000\nSpeaker A: The\n\n2\n00:00:02,750 --> 00:00:03,750\nSpeaker B: run\n\n"
        "3\n00:00:05,500 --> 00:00:08,250\nSpeaker A: that ends\n\n")
    assert project(folder)["warnings"] == []
    assert project(folder)["exports"] == {"talk.srt": models.sha256(srt),
                                          "talk.txt": models.sha256(folder / "talk.txt")}


def test_subtitles_edited_after_a_stopped_run_are_kept(run, monkeypatch):
    folder = run()
    srt = folder / "talk.srt"
    monkeypatch.setenv("FAKE_WHISPER_TEXT", "Something else entirely")
    with stopped_at("talk.srt", written=True), pytest.raises(Stopped):
        run(redo=True)
    edited = srt.read_text(encoding="utf-8").replace("else", "else (sic)")
    srt.write_text(edited, encoding="utf-8")
    run(model="large-v3-turbo")
    assert srt.read_text(encoding="utf-8") == edited
    # This run's subtitles, speakers and all, are among those recorded: the edited ones miss nothing
    assert project(folder)["warnings"] == ["talk.srt was edited since it was written: kept as it is, without this "
                                           "run's changes; to have it written again, delete it and run again"]
    assert not (folder / "talk.speakers.srt").exists()


ASIDE_WARNING = ("talk.srt was edited since it was written: kept as it is; this run's subtitles, with the speakers, "
                 "are in talk.speakers.srt; to have talk.srt written again, delete it and run again")


def test_subtitles_edited_before_the_speakers_get_them_beside_until_written_again(run):
    folder = run(speakers=False)
    assert project(folder)["settings"] == settings.recorded(settings.DEFAULTS)  # without speakers too
    srt, aside, txt = folder / "talk.srt", folder / "talk.speakers.srt", folder / "talk.txt"
    recorded = project(folder)["exports"]["talk.srt"]
    edited = M1_SRT.replace("Americans", "Americans (sic)")
    srt.write_text(edited, encoding="utf-8")
    for _ in range(2):  # the speakers found, then reused
        run()
        assert srt.read_text(encoding="utf-8") == edited and aside.read_text(encoding="utf-8") == SPEAKERS_SRT
        p = project(folder)
        assert p["warnings"] == [ASIDE_WARNING] and f"warning: {ASIDE_WARNING}" in run.messages
        assert run.messages[-1].endswith(f"; subtitles: {aside}; text: {txt}")
        assert p["exports"] == {"talk.srt": recorded, "talk.speakers.srt": models.sha256(aside),
                                "talk.txt": models.sha256(txt)}
    srt.unlink()
    unlink = Path.unlink

    def held_open(self, missing_ok=False):
        if self == aside:
            raise PermissionError(13, "in use by another program", str(self))
        unlink(self, missing_ok=missing_ok)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(Path, "unlink", held_open)
        run()
    # Written again with the speakers: the copy goes, but not while a player holds it open on Windows
    assert srt.read_text(encoding="utf-8") == SPEAKERS_SRT and aside.is_file()
    p = project(folder)
    assert p["warnings"] == [] and p["exports"]["talk.speakers.srt"] == models.sha256(aside)
    run()
    assert not aside.exists() and sorted(project(folder)["exports"]) == ["talk.srt", "talk.txt"]


def test_a_run_stopped_between_the_subtitles_and_the_text_keeps_both_entries(run):
    folder = run()
    srt, txt = folder / "talk.srt", folder / "talk.txt"
    earlier = project(folder)["exports"]["talk.txt"]
    with stopped_at("talk.txt", written=True), pytest.raises(Stopped):
        run(speakers=False)
    assert (srt.read_text(encoding="utf-8"), txt.read_text(encoding="utf-8")) == (M1_SRT, M1_TEXT)
    assert project(folder)["exports"] == {"talk.srt": models.sha256(srt), "talk.txt": [earlier, models.sha256(txt)]}
    run()
    assert (srt.read_text(encoding="utf-8"), txt.read_text(encoding="utf-8")) == (SPEAKERS_SRT, SPEAKERS_TEXT)
    assert project(folder)["warnings"] == []


def test_edited_subtitles_get_no_copy_when_this_runs_name_no_speaker(run, monkeypatch):
    """With one speaker, or without speakers, this run's subtitles have no names for the edited ones to miss."""
    monkeypatch.setenv("FAKE_NEMO_SEGMENTS", json.dumps([[0.0, 11.0, 1]]))
    folder = run()
    srt = folder / "talk.srt"
    recorded = project(folder)["exports"]["talk.srt"]
    edited = M1_SRT.replace("Americans", "Americans (sic)")
    srt.write_text(edited, encoding="utf-8")
    # Each a new transcription, whose subtitles are none of those recorded
    for said, options in (("Something else entirely", {"model": "large-v3-turbo"}),
                          ("The run that ends", {"speakers": False})):
        monkeypatch.setenv("FAKE_WHISPER_TEXT", said)
        run(**options)
        p = project(folder)
        assert srt.read_text(encoding="utf-8") == edited and not (folder / "talk.speakers.srt").exists()
        assert p["warnings"] == ["talk.srt was edited since it was written: kept as it is, without this run's changes; "
                                 "to have it written again, delete it and run again"]
        assert p["exports"] == {"talk.srt": recorded, "talk.txt": models.sha256(folder / "talk.txt")}
        assert (folder / "talk.txt").read_text(encoding="utf-8") == f"[00:00:00]\n{said}\n"
        assert run.messages[-1].endswith(f"; subtitles: none written ({srt} kept); text: {folder / 'talk.txt'}")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def exported(folder: Path, earlier: dict, named: bool = True) -> tuple[dict, list[str], list[dict], tuple]:
    """protected_exports.write_exports of the subtitles "subtitles" and the text "text" in `folder`: (the exports, the
    warnings, the entries recorded before each file was replaced, the names of the files that hold the subtitles and
    the text, None for none)."""
    warnings, recorded = [], []
    done = protected_exports.write_exports(folder / "talk.srt", folder / "talk.speakers.srt", folder / "talk.txt",
                                           "subtitles", named, "text", earlier, warnings.append, recorded.append)
    return done.entries, warnings, recorded, tuple(p and p.name for p in (done.subtitles, done.text))


def test_the_entries_recorded_before_each_file_is_replaced_hold_every_entry_known_then(tmp_path):
    for name, content in (("talk.srt", "old subtitles"), ("talk.speakers.srt", "aside"), ("talk.txt", "old text")):
        (tmp_path / name).write_text(content)
    earlier = {"talk.srt": sha256("old subtitles"), "talk.speakers.srt": [sha256("x"), sha256("aside")],
               "talk.txt": sha256("old text")}
    exports, warnings, recorded, holds = exported(tmp_path, earlier)
    assert recorded == [{**earlier, "talk.srt": [sha256("old subtitles"), sha256("subtitles")]},
                        {"talk.srt": sha256("subtitles"), "talk.txt": [sha256("old text"), sha256("text")]}]
    # The subtitles written again, their unedited copy with the speakers is gone, with its entry
    assert exports == {"talk.srt": sha256("subtitles"), "talk.txt": sha256("text")} and warnings == []
    assert holds == ("talk.srt", "talk.txt")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["talk.srt", "talk.txt"]


@pytest.mark.parametrize("subtitles", ["written", "kept"])
@pytest.mark.parametrize("entry", [sha256("written"), None], ids=["edited", "not the core's"])
def test_a_copy_with_the_speakers_that_is_edited_or_not_the_cores_is_never_removed(tmp_path, entry, subtitles):
    aside = tmp_path / "talk.speakers.srt"
    aside.write_text("subtitles")
    earlier = {"talk.speakers.srt": entry} if entry else {}
    if subtitles == "kept":
        (tmp_path / "talk.srt").write_text("edited")
        earlier["talk.srt"] = sha256("old")
    exports, warnings, _, _ = exported(tmp_path, earlier, named=subtitles == "written")
    assert aside.read_text() == "subtitles"
    assert warnings == ([] if subtitles == "written" else [
        "talk.srt was edited since it was written: kept as it is, without this run's changes; to have it written "
        "again, delete it and run again"])
    assert exports == {"talk.srt": sha256("subtitles" if subtitles == "written" else "old"), **earlier,
                       "talk.txt": sha256("text")}


@pytest.mark.parametrize("recorded, named", [(sha256("subtitles"), True),
                                             ([sha256("subtitles"), sha256("other")], True), (sha256("old"), False)],
                         ids=["the same subtitles", "the first of those a stopped run recorded", "no speakers"])
def test_edited_subtitles_without_a_change_to_show_lose_their_unedited_copy_and_its_entry(tmp_path, recorded, named):
    """This run's subtitles are among those recorded, or have no speakers: the edited ones miss nothing, and the copy
    with the speakers holds an earlier run's, out of date. A setting changed then changed back gives the first case."""
    (tmp_path / "talk.srt").write_text("edited")
    (tmp_path / "talk.speakers.srt").write_text("aside")
    earlier = {"talk.srt": recorded, "talk.speakers.srt": sha256("aside")}
    exports, warnings, _, holds = exported(tmp_path, earlier, named)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["talk.srt", "talk.txt"]
    assert exports == {"talk.srt": recorded, "talk.txt": sha256("text")} and holds == (None, "talk.txt")
    assert warnings == ["talk.srt was edited since it was written: kept as it is, without this run's changes; to have "
                        "it written again, delete it and run again; talk.speakers.srt, an earlier run's subtitles "
                        "with the speakers, was removed"]


@pytest.mark.parametrize("entry, why", [(sha256("written"), "edited as well"),
                                        (None, "which local-transcribe did not write")],
                         ids=["edited", "not the core's"])
def test_a_copy_with_the_speakers_that_cannot_be_written_leaves_one_warning_for_both(tmp_path, entry, why):
    (tmp_path / "talk.srt").write_text("edited")
    (tmp_path / "talk.speakers.srt").write_text("aside")
    earlier = {"talk.srt": sha256("old"), **({"talk.speakers.srt": entry} if entry else {})}
    exports, warnings, _, holds = exported(tmp_path, earlier)
    assert (tmp_path / "talk.speakers.srt").read_text() == "aside"
    assert exports == {**earlier, "talk.txt": sha256("text")} and holds == (None, "talk.txt")
    assert warnings == ["talk.srt was edited since it was written: kept as it is; this run's subtitles, with the "
                        f"speakers, would go to talk.speakers.srt, {why}: kept as it is too; to have this run's "
                        "subtitles written, delete one of the two and run again"]


def test_a_removed_copy_is_told_before_the_text_is_exported(tmp_path):
    """The text's export may stop the run (Ctrl+C, a text file held open on Windows): the copy is gone by then, and no
    later run could tell of it."""
    (tmp_path / "talk.srt").write_text("edited")
    (tmp_path / "talk.speakers.srt").write_text("aside")
    earlier = {"talk.srt": sha256("old"), "talk.speakers.srt": sha256("aside")}
    warnings = []
    with stopped_at("talk.txt", written=False), pytest.raises(Stopped):
        protected_exports.write_exports(tmp_path / "talk.srt", tmp_path / "talk.speakers.srt", tmp_path / "talk.txt",
                                        "subtitles", False, "text", earlier, warnings.append, lambda known: None)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["talk.srt"]
    assert warnings == ["talk.srt was edited since it was written: kept as it is, without this run's changes; to have "
                        "it written again, delete it and run again; talk.speakers.srt, an earlier run's subtitles "
                        "with the speakers, was removed"]


@pytest.mark.parametrize("subtitles", ["old subtitles", "edited"], ids=["subtitles written again", "subtitles kept"])
@pytest.mark.parametrize("fails", ["unlink", "sha256"], ids=["held open", "held open and not readable"])
def test_a_copy_with_the_speakers_that_cannot_be_removed_or_read_stays_with_its_entry(tmp_path, monkeypatch, fails,
                                                                                    subtitles):
    """A program holds it open on Windows, letting others read it or not: the copy keeps its entry for a later run to
    remove, and no warning says it went."""
    (tmp_path / "talk.srt").write_text(subtitles)
    aside = tmp_path / "talk.speakers.srt"
    aside.write_text("aside")
    real = Path.unlink if fails == "unlink" else models.sha256

    def denied(path, *args, **kwargs):
        if path == aside:
            raise PermissionError(13, "in use by another program", str(path))
        return real(path, *args, **kwargs)
    if fails == "unlink":
        monkeypatch.setattr(Path, "unlink", denied)
    else:
        monkeypatch.setattr(models, "sha256", denied)
    earlier = {"talk.srt": sha256("old subtitles"), "talk.speakers.srt": sha256("aside")}
    written = subtitles == "old subtitles"
    exports, warnings, _, _ = exported(tmp_path, earlier, named=written)
    assert aside.read_text() == "aside"
    assert warnings == ([] if written else ["talk.srt was edited since it was written: kept as it is, without this "
                                            "run's changes; to have it written again, delete it and run again"])
    assert exports == {"talk.srt": sha256("subtitles" if written else "old subtitles"),
                       "talk.speakers.srt": sha256("aside"), "talk.txt": sha256("text")}


@pytest.mark.parametrize("subtitles, srt_entry, told", [
    ("old subtitles", sha256("subtitles"), []),
    ("edited", sha256("old subtitles"), ["talk.srt was edited since it was written: kept as it is, without this run's "
                                         "changes; to have it written again, delete it and run again"]),
], ids=["subtitles written again", "subtitles kept"])
def test_a_copy_with_the_speakers_the_user_deleted_loses_its_entry(tmp_path, subtitles, srt_entry, told):
    (tmp_path / "talk.srt").write_text(subtitles)
    earlier = {"talk.srt": sha256("old subtitles"), "talk.speakers.srt": sha256("aside")}
    exports, warnings, _, _ = exported(tmp_path, earlier, named=False)
    assert exports == {"talk.srt": srt_entry, "talk.txt": sha256("text")} and warnings == told
    assert sorted(p.name for p in tmp_path.iterdir()) == ["talk.srt", "talk.txt"]


@pytest.mark.parametrize("there, earlier, named, holds", [
    ({}, {}, True, ("talk.srt", "talk.txt")),
    ({"talk.srt": "subtitles", "talk.txt": "text"}, {}, True, ("talk.srt", "talk.txt")),
    ({"talk.srt": "edited"}, {"talk.srt": sha256("old")}, True, ("talk.speakers.srt", "talk.txt")),
    ({"talk.srt": "edited"}, {"talk.srt": sha256("old")}, False, (None, "talk.txt")),
    ({"talk.txt": "mine"}, {}, True, ("talk.srt", None)),
    ({"talk.txt": "edited"}, {"talk.txt": sha256("old")}, True, ("talk.srt", None)),
], ids=["new", "already there", "copy", "subtitles kept", "text not the core's", "text kept"])
def test_the_files_named_at_the_end_are_those_that_hold_this_runs_output(tmp_path, there, earlier, named, holds):
    for name, content in there.items():
        (tmp_path / name).write_text(content)
    assert exported(tmp_path, earlier, named)[3] == holds


def test_exports_recorded_in_another_case_count_and_are_recorded_in_this_runs_case(tmp_path):
    """A source typed in another case on a disk that ignores case (NTFS, exFAT) names its exports that way too: their
    entries protect the same files, and project.json keeps them under this run's names alone."""
    for name, content in (("Talk.srt", "edited"), ("Talk.txt", "old text")):
        named, path = tmp_path / name, tmp_path / name.lower()
        named.write_text(content)
        if not path.exists():
            os.link(named, path)  # stands for the other spelling of the same file
    earlier = {"Talk.srt": sha256("old subtitles"), "Talk.txt": sha256("old text")}
    exports, warnings, _, _ = exported(tmp_path, earlier, named=False)
    assert ((tmp_path / "talk.srt").read_text(), (tmp_path / "talk.txt").read_text()) == ("edited", "text")
    assert exports == {"talk.srt": sha256("old subtitles"), "talk.txt": sha256("text")}
    assert warnings == ["talk.srt was edited since it was written: kept as it is, without this run's changes; to have "
                        "it written again, delete it and run again"]


@pytest.mark.parametrize("unlabelled, words, warning", [
    (20, 1000, "20 words (2.0%) have no speaker: nemo-speech found none at or near them"),
    (20, 1001, None),
    (19, 950, None),
    (25, 25, "25 words (100.0%) have no speaker: nemo-speech found none at or near them"),
    (0, 0, None),
])
def test_words_without_a_speaker_are_warned_from_2_percent_of_the_words_and_20_words(unlabelled, words, warning):
    assert wording.unlabelled_warning([None] * unlabelled + ["speaker_1"] * (words - unlabelled)) == warning


def test_one_word_and_one_sentence_are_said_in_the_singular():
    assert wording.how_many(1, 1) == "1 word, 1 sentence"
    assert wording.how_many(14, 6) == "14 words, 6 sentences" and wording.how_many(0, 0) == "0 words, 0 sentences"


def test_a_changed_engine_library_transcribes_again(run):
    engine = run.server.parent
    (engine / "libwhisper.so.1.9.5").write_bytes(b"a" * 64)
    (engine / "libwhisper.so.1").symlink_to("libwhisper.so.1.9.5")
    (engine / "whisper-cli").write_bytes(b"a")
    folder = run()
    (engine / "whisper-cli").write_bytes(b"b")
    run()
    assert project(folder)["reused"] == ["audio", "transcribe", "diarize"]
    (engine / "libwhisper.so.1.9.5").write_bytes(b"b" * 64)
    run()
    assert run.work()[1] == 2 and project(folder)["reused"] == ["audio", "diarize"]
    assert whisper_json(folder)["steps"]["transcribe"]["engine"]["libraries"] == [
        {"file": "libwhisper.so.1.9.5", "bytes": 64, "sha256": models.sha256(engine / "libwhisper.so.1.9.5")}]


def changed_manifest(monkeypatch, name: str, field: str, value: str) -> None:
    manifest = models.manifest

    def changed():
        m = manifest()
        m[name][field] = value
        return m
    monkeypatch.setattr(models, "manifest", changed)


@pytest.mark.parametrize("name, field, value", [("large-v3", "sha256", "0" * 64), ("large-v3", "dtw", "large.v3.turbo"),
                                                (transcription_step.VAD_MODEL, "sha256", "0" * 64)])
def test_a_model_changed_under_the_same_name_transcribes_again(run, monkeypatch, name, field, value):
    folder = run()
    changed_manifest(monkeypatch, name, field, value)
    run()
    assert run.work()[:2] == (1, 2) and project(folder)["reused"] == ["audio", "diarize"]


@pytest.mark.parametrize("options, added", [("INPUT_OPTIONS", ["-probesize", "5000000"]),
                                            ("WAV_OPTIONS", ["-bitexact"])])
def test_changed_extraction_options_extract_again(run, monkeypatch, options, added):
    folder = run()
    monkeypatch.setattr(media, options, [*getattr(media, options), *added])
    run()
    assert run.work()[0] == 2 and "audio" not in project(folder)["reused"]


@pytest.mark.parametrize("damage", ["no device", "language de", "no segments"])
def test_a_whisper_json_without_what_project_json_takes_is_made_again(run, damage):
    folder = run()
    data = whisper_json(folder)
    record = data["steps"]["transcribe"]
    if damage == "no device":
        del record["device"]
    elif damage == "language de":
        record["language"] = "de"
    else:
        del data["segments"]
    (folder / "whisper.json").write_text(json.dumps(data))
    run()
    assert run.work()[:2] == (1, 2) and project(folder)["reused"] == ["audio", "diarize"]


@pytest.mark.parametrize("kept, stays", [("../x", False), ("AB" * 16, False), ("ab" * 7 + "a", False), (42, False),
                                         ("ab" * 8 + "/../../x", False), ("ab" * 33, False), ("ab" * 32, True)])
def test_only_a_lower_case_hex_id_of_16_to_64_characters_is_kept(run, kept, stays):
    folder = run()
    p = project(folder)
    (folder / "project.json").write_text(json.dumps({**p, "id": kept}))
    run()
    new = project(folder)["id"]
    assert new == kept if stays else (new != kept and re.fullmatch(r"[0-9a-f]{32}", new))


@pytest.mark.parametrize("faults", ["", "gpu0=die,gpu1=die"])
def test_an_unclear_language_is_warned_once_again_on_a_reuse(run, monkeypatch, faults):
    monkeypatch.setenv("FAKE_WHISPER_LANGUAGES", '{"en": 0.31, "ru": 0.13, "fr": 0.06}')
    folder = run(faults)
    (warning,) = project(folder)["warnings"]
    assert warning.startswith("no clear French or English speech")
    told = len(run.messages)
    run(faults)
    assert project(folder)["reused"] == ["audio", "transcribe", "diarize"]
    assert project(folder)["warnings"] == [warning]
    # Printed once, also when the GPUs detected the same language before they failed
    assert [m for m in run.messages[told:] if m.startswith("warning:")] == [f"warning: {warning}"]


@pytest.mark.parametrize("stored", ['{"fr": 0.30, "en": 0.20}', '{"fr": 0.90, "en": 0.05}'],
                         ids=["unclear french", "clear french"])
def test_a_reused_result_keeps_its_own_language_warning_not_the_one_of_a_gpu_that_failed_after_detecting(
        run, monkeypatch, stored):
    monkeypatch.setenv("FAKE_WHISPER_LANGUAGES", stored)
    folder = run(device="cpu")
    first = project(folder)
    monkeypatch.setenv("FAKE_WHISPER_LANGUAGES", '{"en": 0.30, "fr": 0.20}')
    run("gpu0=die,gpu1=die")
    p = project(folder)
    assert p["reused"] == ["audio", "transcribe", "diarize"] and (p["language"], p["language_clear"]) == (
        "fr", first["language_clear"])
    assert p["warnings"] == first["warnings"]
    # Told while it was this run's language
    assert any(m.startswith("warning: no clear French or English speech") and m.endswith(
        "transcribing in english; if that is wrong, run again with --language fr or --language en")
               for m in run.messages)


def test_a_project_moved_with_its_video_or_reached_through_a_link_keeps_its_audio(run):
    run()
    moved = run.tmp / "moved"
    shutil.move(run.source.parent, moved)
    folder = run(source=moved / "talk.mp3")
    assert folder == moved / "talk.mp3.transcript"
    assert run.work()[:2] == (1, 1) and project(folder)["reused"] == ["audio", "transcribe", "diarize"]
    link = run.tmp / "link"
    link.symlink_to(moved)
    run(source=link / "talk.mp3")
    assert run.work()[:2] == (1, 1) and project(folder)["reused"] == ["audio", "transcribe", "diarize"]


def test_the_libraries_of_a_linked_engine_are_those_beside_the_file_it_names(run):
    build = run.tmp / "build"
    fake_whisper_server.executable(build)
    (build / "libwhisper.so.1.9.5").write_bytes(b"a" * 64)
    (run.tmp / "bin").mkdir()
    run.server = run.tmp / "bin/whisper-server"
    run.server.symlink_to(build / "whisper-server")
    folder = run()
    assert [lib["file"] for lib in whisper_json(folder)["steps"]["transcribe"]["engine"]["libraries"]] == [
        "libwhisper.so.1.9.5"]


@pytest.mark.parametrize("log", ["x/whisper-server.log", "logs/../x/whisper-server.log", "logs/x/whisper-server.log",
                                 "attempt0/whisper-server.log", "../attempt0/whisper-server.log"])
def test_only_an_attempt_folder_of_logs_is_kept_and_removed_as_the_results_log(run, log):
    folder = run()
    data, p = whisper_json(folder), project(folder)
    data["steps"]["transcribe"]["device"]["log"] = p["engine"]["log"] = log
    (folder / "whisper.json").write_text(json.dumps(data))
    (folder / "project.json").write_text(json.dumps(p))
    named = folder / "logs/../x/whisper-server.log" if log.startswith("x/") else folder / log
    named.parent.mkdir(parents=True, exist_ok=True)
    named.write_text("not the core's")
    run(redo=True)
    assert named.read_text() == "not the core's"
    assert [entry for entry in logs(folder) if entry[0].startswith("attempt")] == [("attempt0", A)]


def test_the_settings_files_shape_the_subtitles_and_the_text_and_project_json_records_them(run, monkeypatch):
    # 22 words, 0.5 s apart; speaker_1's turn to 3 s, speaker_2's from 6 s: the words from 3.5 to 5 s are more than
    # 0.5 s from a turn, and 0.5 s or more after the last word with one
    monkeypatch.setenv("FAKE_WHISPER_TEXT", "Nous partirons demain matin vers huit heures. Euh oui bon voilà. Très "
                                            "bien. Je viendrai aussi. Avec toute la grande famille complète.")
    monkeypatch.setenv("FAKE_NEMO_SEGMENTS", json.dumps([[0.0, 3.0, 1], [6.0, 11.0, 2]]))
    data = run.tmp / "data/settings.toml"
    data.parent.mkdir()
    data.write_text('[speakers]\njoin_gap_ms = 400\nname = "Voix {letter}"\nunlabelled_warn_share = 0.18\n',
                    encoding="utf-8")
    folder = run.source.parent / "talk.mp3.transcript"
    folder.mkdir()
    own = folder / "settings.toml"
    own.write_text('[speakers]\nname = "Intervenant {letter}"\nunlabelled_warn_min_words = 4\n[subtitles]\n'
                   'max_line = 34\n[text]\nparagraph_pause_ms = 1500\nparagraph_max_ms = 2000\n', encoding="utf-8")
    written, write_json = [], fileio.write_json
    monkeypatch.setattr(fileio, "write_json", lambda path, data: (
        written.append(data) if path.name == "project.json" else None, write_json(path, data))[1])
    # The warning's share and the paragraphs' pause change nothing below: what they are given shows they reach them
    given = {}
    for module, name in ((wording, "unlabelled_warning"), (text, "render")):
        def spy(*args, real=getattr(module, name), **kwargs):
            bound = inspect.signature(real).bind(*args, **kwargs)
            bound.apply_defaults()
            given[real.__name__] = bound.arguments
            return real(*args, **kwargs)
        monkeypatch.setattr(module, name, spy)
    run()
    assert (given["unlabelled_warning"]["share"], given["unlabelled_warning"]["minimum"]) == (0.18, 4)
    assert (given["render"]["pause_ms"], given["render"]["max_ms"]) == (1500, 2000)
    # The settings are this run's result's: written with it, never on a project.json that still describes another
    assert ["settings" in data for data in written] == [False] * (len(written) - 1) + [True] and len(written) > 2
    # In the order of the sections and keys; the project folder's name wins over the data folder's
    assert run.messages[:7] == [f'setting speakers.name = "Intervenant {{letter}}", from {own}',
                                f"setting speakers.join_gap_ms = 400, from {data}",
                                f"setting speakers.unlabelled_warn_share = 0.18, from {data}",
                                f"setting speakers.unlabelled_warn_min_words = 4, from {own}",
                                f"setting subtitles.max_line = 34, from {own}",
                                f"setting text.paragraph_pause_ms = 1500, from {own}",
                                f"setting text.paragraph_max_ms = 2000, from {own}"]
    assert run.messages[7] == "extracting the audio (0.2 min)"
    # speaker_2, with 5 s, is A; the words 0.5 s and more after speaker_1's last are left without a speaker; the last
    # sentence, 38 characters, takes two lines
    assert (folder / "talk.srt").read_text(encoding="utf-8") == (
        "1\n00:00:00,000 --> 00:00:03,000\nIntervenant B: Nous partirons\ndemain matin vers huit heures.\n\n"
        "2\n00:00:03,500 --> 00:00:05,000\nEuh oui bon voilà.\n\n"
        "3\n00:00:05,500 --> 00:00:06,500\nIntervenant A: Très bien.\n\n"
        "4\n00:00:06,500 --> 00:00:07,500\nJe viendrai aussi.\n\n"
        "5\n00:00:08,000 --> 00:00:10,500\nAvec toute la grande\nfamille complète.\n\n")
    # A paragraph from 2 s after its start
    assert (folder / "talk.txt").read_text(encoding="utf-8") == (
        "[00:00:00] Intervenant B\nNous partirons demain matin vers huit heures.\n\n[00:00:03]\nEuh oui bon voilà.\n\n"
        "[00:00:05] Intervenant A\nTrès bien. Je viendrai aussi.\n\n[00:00:08]\nAvec toute la grande famille "
        "complète.\n")
    p = project(folder)
    assert p == written[-1]
    assert p["warnings"] == ["4 words (18.2%) have no speaker: nemo-speech found none at or near them"]
    assert (p["attach"]["joined"], p["attach"]["unlabelled"]) == (0, 4)
    assert p["settings"] == {
        "speakers": {"name": "Intervenant {letter}", "nearest_ms": 500, "join_gap_ms": 400,
                     "unlabelled_warn_share": 0.18, "unlabelled_warn_min_words": 4},
        "subtitles": {"max_line": 34, "min_cue_ms": 1000, "max_cue_ms": 7000},
        "text": {"paragraph_pause_ms": 1500, "paragraph_max_ms": 2000}, "voices": asdict(settings.DEFAULTS.voices)}
    assert list(p).index("settings") == list(p).index("attach") + 1
