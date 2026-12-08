"""The pipeline end to end against fake_whisper_server.py: the device ladder at start and during the requests, the
language warnings, the project folder rules and the files it writes."""
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

import fake_whisper_server
from local_transcribe import models, pipeline, proc, supervisor, vulkan, whisper
from conftest import ffmpeg_or_skip
from test_supervisor import gone

FIXTURES = Path(__file__).parent / "fixtures"
GPUS = "Fake GPU A,radv;Fake GPU B,radv;Fake iGPU,radv,integrated"
A, B = "Fake GPU A (radv)", "Fake GPU B (radv)"


class Run:
    """transcribe_video with the fake server on two discrete GPUs and an integrated one, and models.ensure recording
    what it is asked for instead of downloading."""

    def __init__(self, tmp_path: Path, monkeypatch):
        self.tmp, self.monkeypatch = tmp_path, monkeypatch
        self.server = fake_whisper_server.executable(tmp_path / "engine")
        self.record = tmp_path / "record.jsonl"
        monkeypatch.setenv("FAKE_WHISPER_RECORD", str(self.record))
        monkeypatch.setenv("FAKE_WHISPER_GPUS", GPUS)
        for var in ("FAKE_WHISPER_FAULTS", "FAKE_WHISPER_LANGUAGES", "FAKE_WHISPER_TEXT"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setattr(vulkan, "other_driver_envs", lambda: [])  # the fake shows every driver the same GPUs
        monkeypatch.setattr(whisper, "STALL_S", 0.5)
        monkeypatch.setattr(whisper, "_POLL_S", 0.05)
        monkeypatch.setattr(models, "ensure", self.ensure)
        self.fetched, self.messages, self.progress = [], [], []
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

    def __call__(self, faults: str = "", out: Path | None = None, source: Path | None = None, **options) -> Path:
        """The project folder."""
        self.monkeypatch.setenv("FAKE_WHISPER_FAULTS", faults)
        srt = pipeline.transcribe_video(source or self.source, out, self.server, self.tmp / "models",
                                        report=self.messages.append, **options)
        return srt.parent

    def records(self, key: str) -> list[dict]:
        lines = self.record.read_text().splitlines() if self.record.exists() else []
        return [r for r in map(json.loads, lines) if key in r]

    def started(self) -> list[tuple[str, str]]:
        """(device, model file) of each server started; "+coopmat" ends the device when cooperative matrices were on."""
        return [(r["started"] + ("+coopmat" if r["coopmat"] else ""), r["argv"][r["argv"].index("--model") + 1])
                for r in self.records("started")]

    def text(self) -> str:
        return "\n".join(self.messages)


@pytest.fixture
def run(tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("the fake server is started through its shebang")
    ffmpeg_or_skip()
    r = Run(tmp_path, monkeypatch)
    yield r
    assert all(gone(s["pid"]) for s in r.records("started")), "a server was left running"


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
    assert run.fetched == ["silero-v6.2.0", "large-v3", "large-v3-turbo-q8_0"]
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


M = "Fake GPU M (AMD proprietary driver)"
M_OFF = f"{M}, cooperative matrices off"


def amd_gpu(monkeypatch, try_on: bool = True):
    """A discrete GPU with matrix cores on AMD's packaged driver; `try_on` as on Windows."""
    monkeypatch.setenv("FAKE_WHISPER_GPUS", "Fake GPU M,AMD proprietary driver,coopmat;Fake iGPU,radv,integrated")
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
        run("gpu0=die", device="gpu:0")
    assert run.started() == [("gpu0+coopmat", "ggml-large-v3.bin"), ("gpu0", "ggml-large-v3.bin")] * 2
    assert str(folder / "logs/attempt1/whisper-server.log") in str(e.value) and "--device cpu" in str(e.value)


def test_outside_windows_an_amd_driver_gpu_runs_with_cooperative_matrices_off_only(run, monkeypatch):
    amd_gpu(monkeypatch, try_on=False)
    p = project(run())
    assert run.started() == [("gpu0", "ggml-large-v3.bin")]
    assert (p["engine"]["attempt"], p["engine"]["env"], p["engine"]["failures"]) == (
        M_OFF, {"GGML_VK_DISABLE_COOPMAT": "1"}, [])


def test_bad_options_are_refused_before_anything_is_written(run):
    for options, error in (({"device": "gpu:7"}, "no GPU number 7"), ({"device": "gpu0"}, "unknown device"),
                           ({"model": "silero-v6.2.0"}, "unknown model"), ({"language": "de"}, "unknown language")):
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


@pytest.mark.parametrize("name", ["audio.wav", "whisper.json", "transcript.json", "project.json", "talk.srt"])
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
    assert run(out=folder) == folder and project(folder)["source"]["path"] == str(run.source)


def test_a_project_of_the_same_source_is_redone_and_only_this_runs_logs_stay(run):
    folder = run("gpu0=crash")
    assert run(out=None) == folder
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
    assert sorted(set(replaced)) == ["audio.wav", "project.json", "talk.srt", "transcript.json", "whisper.json"]
    assert not list(folder.glob("*.part*"))
    for name in ("project.json", "talk.srt", "transcript.json", "whisper.json"):
        assert b"\r\n" not in (folder / name).read_bytes(), name
    assert (folder / "talk.srt").read_text(encoding="utf-8").startswith("1\n00:00:00,000 --> ")


def test_a_write_that_fails_keeps_the_old_file_and_no_partial(tmp_path, monkeypatch):
    path = tmp_path / "whisper.json"
    path.write_text("old")

    def locked(src, dst):
        raise PermissionError(13, "in use by another program", str(dst))
    monkeypatch.setattr(proc, "replace", locked)
    with pytest.raises(PermissionError):
        pipeline.write_json(path, {"new": 1})
    assert [p.name for p in tmp_path.iterdir()] == ["whisper.json"] and path.read_text() == "old"


def test_progress_and_steps_go_to_separate_callbacks(run):
    progress = []
    run(progress=lambda what, percent: progress.append((what, round(percent))))
    assert ("downloading large-v3", 100) in progress and progress[-1] == ("transcribing", 100)
    assert all(isinstance(m, str) for m in run.messages)
