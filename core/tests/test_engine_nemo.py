"""With a real nemo-speech: two_voices.mp3 diarized on each attempt of this machine's ladder, a device that does not
exist, a models folder named with accents and kanji, and the command line end to end with both real engines, down to
the speakers' names in the subtitles and the text. Skipped without LT_NEMO_SPEECH and LT_MODELS_DIR (see conftest.py);
the end to end test also needs whisper-server's, and makes voiceprints with the voices extra and WeSpeaker's model in
LT_MODELS_DIR, or goes on without them."""
import json
import os
import re
import shutil
import sys
from pathlib import Path

import pytest

from local_transcribe import cli, diarize, media, nemo, supervisor, voiceprint, vulkan
from conftest import NEMO_MODEL, NO_EXTRA, ffmpeg_or_skip, required, voices_missing

pytestmark = pytest.mark.engine
FIXTURES = Path(__file__).parent / "fixtures"
CHANGES = (4.85, 30.75)  # where two_voices.mp3 changes voice, by construction (fixtures/README.md)
SLACK_S = 0.5


@pytest.fixture(autouse=True)
def no_downloads(tmp_path, monkeypatch):
    """The data folder in tmp_path; afterwards nemo-speech's download folder must still be empty: the core always
    gives it a verified model, so a download would be a bug."""
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    yield
    folder = tmp_path / "data/engines/nemo/no-downloads"
    assert not folder.exists() or list(folder.iterdir()) == []


def two_voices(folder: Path) -> Path:
    ffmpeg_or_skip()
    folder.mkdir(parents=True)
    media.extract_wav(FIXTURES / "two_voices.mp3", folder / "audio.wav")
    return folder


@pytest.fixture
def project(nemo_engine, tmp_path) -> Path:
    return two_voices(tmp_path / "project")


def run(binary: Path, attempt: supervisor.Attempt, model: Path, folder: Path) -> nemo.Result:
    return nemo.run(binary, attempt, model, folder, "audio.wav", supervisor._new_log_dir(folder / "logs/diarize"),
                    diarize.wav_seconds(folder / "audio.wav"), report=lambda message: None)


def check_two_voices(segments: list[dict], where: str) -> None:
    """Voice X, then Y, then X again, changing near where the fixture changes voice."""
    turns = sorted(((s["start"], s["end"], s["speaker"]) for s in segments), key=lambda t: t[0])
    labels = {label for _, _, label in turns}
    assert len(labels) == 2, (where, turns)
    first, second = CHANGES
    x = turns[0][2]
    for start, end, label in turns:
        if end < first + SLACK_S:
            assert label == x, (where, turns)
        if start > first - SLACK_S and end < second + SLACK_S:
            assert label != x, (where, turns)
        if start > second - SLACK_S:
            assert label == x, (where, turns)
    # Each change of label, at the middle of the gap between the last turn before it and the first after
    changes = [(turns[n - 1][1] + turns[n][0]) / 2 for n in range(1, len(turns)) if turns[n][2] != turns[n - 1][2]]
    assert len(changes) == 2 and all(abs(c - expected) <= SLACK_S for c, expected in zip(changes, CHANGES)), (
        where, changes)


def test_two_voices_on_each_attempt_of_the_ladder(nemo_engine, project):
    """The auto ladder's GPU attempts as they are (the first, then every other discrete GPU), and the CPU."""
    binary, models_dir = nemo_engine
    told = []
    attempts = supervisor.ladder(binary, "auto", lister=nemo.lister(told.append), cpu_env=nemo.cpu_env())
    assert told == [] and attempts[-1].device is None
    for attempt in attempts:
        result = run(binary, attempt, models_dir / NEMO_MODEL, project)
        check_two_voices(result.output["segments"], attempt.description)
        # Its input's absolute path, however the system spells it (separators, and case on Windows)
        assert os.path.normcase(os.path.normpath(result.output["file"])) == os.path.normcase(str(project / "audio.wav"))


def test_a_device_index_past_the_end_fails_that_attempt_and_the_ladder_goes_on(nemo_engine, project, monkeypatch):
    binary, models_dir = nemo_engine
    ghost = supervisor.Attempt("index past the end", {}, vulkan.Device(99, "Ghost GPU", "radv", False, "none"))
    monkeypatch.setattr(diarize.Diarization, "ladder", lambda self: [ghost, supervisor.Attempt("CPU", nemo.cpu_env())])
    messages = []
    step = diarize.Diarization(binary, project, media.pcm_sha256(project / "audio.wav"), "auto", None,
                               lambda name: models_dir / NEMO_MODEL, messages.append, messages.append,
                               clear_logs=lambda: None, whisper_gpus=None)
    data, record, made = step.run()
    assert made and record["device"]["attempt"] == "CPU" and record["labels"] == 2
    (failure,) = record["device"]["failures"]
    assert failure == ("index past the end: runtime_error: use_gpu=true but no matching GPU device found "
                       "(gpu_device_idx=99); its log: logs/diarize/attempt0/nemo-speech.log")
    log = (project / "logs/diarize/attempt0/nemo-speech.log").read_text(encoding="utf-8")
    error = json.loads(log.splitlines()[-1])["error"]
    assert error["exit_code"] == 1
    check_two_voices(data["engine_output"]["segments"], "CPU after the ghost")


def test_a_models_folder_and_a_project_folder_named_with_accents_and_kanji(nemo_engine, tmp_path):
    binary, models_dir = nemo_engine
    folder = two_voices(tmp_path / "projet é 日本")
    model = tmp_path / "modèles é 日本" / NEMO_MODEL
    model.parent.mkdir()
    try:
        os.link(models_dir / NEMO_MODEL, model)
    except OSError:
        shutil.copyfile(models_dir / NEMO_MODEL, model)
    result = run(binary, supervisor.Attempt("CPU", nemo.cpu_env()), model, folder)
    check_two_voices(result.output["segments"], "CPU")
    attempt_dir = folder / "logs/diarize/attempt0"
    config = (attempt_dir / nemo.CONFIG).read_text(encoding="utf-8")
    # nemo-speech.exe reads paths in the ANSI code page: there it gets the model's short path, or a link removed after
    # the run; elsewhere the path as it is
    assert config.isascii() if sys.platform == "win32" else "modèles é 日本" in config
    assert not list(attempt_dir.glob("nemotron.*.gguf"))


def test_command_line_end_to_end_with_both_engines_then_reused(engine, nemo_engine, tmp_path, monkeypatch, capsys):
    ffmpeg_or_skip()
    server, models_dir = engine
    binary, _ = nemo_engine
    # Without the voices extra or WeSpeaker's model, the run goes on without voiceprints, as a user's would, and
    # downloads nothing; unless LT_REQUIRE_ENGINE asks for voices
    missing = voices_missing()
    if missing is not None:
        if required("voices"):
            pytest.fail(missing)
        for module, _ in voiceprint.PACKAGES:
            monkeypatch.setitem(sys.modules, module, None)
    out = tmp_path / "project"
    args = ["transcribe", str(FIXTURES / "two_voices.mp3"), "-o", str(out), "--model", "large-v3-turbo-q8_0",
            "--whisper-server", str(server), "--nemo-speech", str(binary), "--models-dir", str(models_dir)]
    assert cli.main(args) == 0, capsys.readouterr().err
    data = json.loads((out / "diarization.json").read_text(encoding="utf-8"))
    assert sorted(data["diarization"]) == ["speaker_1", "speaker_2"]
    check_two_voices(data["engine_output"]["segments"], "the command line")
    p = json.loads((out / "project.json").read_text(encoding="utf-8"))
    assert (p["diarization"]["labels"], p["diarization"]["reused"]) == (2, False)
    assert [w for w in p["warnings"] if "speakers" in w or "nemo-speech" in w] == []
    if missing is None:
        assert "error" not in p["voiceprints"]
    else:
        assert p["voiceprints"]["error"].startswith(NO_EXTRA)
        assert f"no voiceprints: {p['voiceprints']['error']}" in p["warnings"]
    # Voice X, then Y, then X again, X and Y the two letters, whichever voice speaks more and gets A: in the text's
    # named headers, and in the subtitles' prefixes
    exports = {name: (out / name).read_text(encoding="utf-8") for name in ("two_voices.srt", "two_voices.txt")}
    named = [line[len("[00:00:00] "):] for line in exports["two_voices.txt"].splitlines()
             if re.fullmatch(r"\[\d\d:\d\d:\d\d\] .+", line)]
    assert len(named) == 3 and named[0] == named[2] != named[1] and set(named) == {"Speaker A", "Speaker B"}, named
    prefixes = re.findall(r"^(Speaker [A-Z]): ", exports["two_voices.srt"], re.MULTILINE)
    assert prefixes == named
    capsys.readouterr()
    assert cli.main(args) == 0
    assert ("reusing diarization.json: same audio, nemo-speech, model and preset (2 speakers, made on "
            f"{p['diarization']['attempt']}); --redo diarizes again") in capsys.readouterr().err
    p = json.loads((out / "project.json").read_text(encoding="utf-8"))
    assert p["reused"] == ["audio", "transcribe", "diarize"] + (["embed"] if missing is None else [])
    assert p["diarization"]["reused"] is True
    assert {name: (out / name).read_text(encoding="utf-8") for name in exports} == exports
