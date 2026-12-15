import json
import os
import urllib.parse
from pathlib import Path

import pytest
import requests

from local_transcribe import media, paths, voiceprint

ENGINE_MODEL = "ggml-large-v3-turbo-q8_0.bin"  # the smallest model the app uses: keeps the engine tests short
VAD_MODEL = "ggml-silero-v6.2.0.bin"
NEMO_MODEL = "Nemotron-3-Diarization.q8_0.gguf"
WESPEAKER_MODEL = "voxceleb_resnet34_LM.onnx"
ENGINES = ("whisper", "nemo", "voices")  # the names LT_REQUIRE_ENGINE takes
NO_EXTRA = "the voices extra is not installed"


@pytest.fixture(autouse=True)
def no_voices_dir(monkeypatch):
    # paths.voices_dir() takes LT_VOICES_DIR over LT_DATA_DIR: one exported in the shell would lead a test that sets
    # only LT_DATA_DIR to write in that library. A test of LT_VOICES_DIR sets it itself.
    monkeypatch.delenv("LT_VOICES_DIR", raising=False)


@pytest.fixture(scope="session", autouse=True)
def no_bundle():
    """The suite also runs on a bundle's own Python, whose engines a test that expects none installed must not find. A
    test of a bundle makes its own, with make_bundle()."""
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("LT_APP_DIR", raising=False)
        mp.setattr(paths, "_PREFIX", Path("no bundle"))
        yield


def make_bundle(folder: Path, monkeypatch, **content) -> Path:
    """`folder` as an unpacked bundle that the core runs from, its bundle.json holding `content`."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "bundle.json").write_text(json.dumps(content), encoding="utf-8")
    monkeypatch.setattr(paths, "_PREFIX", folder / "runtime/python")
    return folder


LOOPBACK = "127.0.0.1"  # the only host the engines listen on, and the tests' servers too


class Network:
    """Whether a request may leave the machine (in an engine test only), and the URLs refused in the current phase of
    a test."""
    open = False
    refused: list[str] = []


@pytest.fixture(scope="session", autouse=True)
def loopback_only():
    """A request through requests to any host but 127.0.0.1 fails, unless an engine test makes it: a download
    (models.ensure) that a test no longer stands in for then fails at once and fetches nothing. For the whole session,
    so that a session fixture's run (test_name's prebuilt) is held to it too."""
    send = requests.adapters.HTTPAdapter.send

    def local_only(self, request, *args, **kwargs):
        if not Network.open and urllib.parse.urlsplit(request.url).hostname != LOOPBACK:
            Network.refused.append(request.url)
            # Not an Exception: models.ensure retries those, and a voiceprint's fetch turns them into a warning
            pytest.fail(f"no request may leave the machine outside the engine tests: {request.url}", pytrace=False)
        return send(self, request, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(requests.adapters.HTTPAdapter, "send", local_only)
        yield


def _held(item):
    """One phase of `item` under loopback_only(), open to an engine test: a request refused during the phase fails
    it even when the code caught the failure, or a thread died of it."""
    engine = item.get_closest_marker("engine") is not None
    Network.open, Network.refused = engine, []
    try:
        result = yield
    finally:
        refused, Network.open, Network.refused = Network.refused, False, []
    if refused and not engine:
        pytest.fail(f"requests that may not leave the machine were made: {', '.join(refused)}", pytrace=False)
    return result


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    return (yield from _held(item))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    return (yield from _held(item))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item, nextitem):
    return (yield from _held(item))


def _required_names() -> set[str]:
    value = os.environ.get("LT_REQUIRE_ENGINE", "").strip()
    if value in ("", "0"):
        return set()
    if value == "1":
        return set(ENGINES)
    return {name.strip() for name in value.split(",") if name.strip()}


def pytest_configure(config):
    # A misspelt name would require nothing, and CI would pass by skipping what it meant to run
    unknown = _required_names() - set(ENGINES)
    if unknown:
        raise pytest.UsageError(f"LT_REQUIRE_ENGINE names {', '.join(sorted(unknown))}: use 1, or a comma list of "
                                f"{', '.join(ENGINES)}")


def required(engine: str) -> bool:
    """Whether LT_REQUIRE_ENGINE asks for `engine`: "1" for every engine, or a comma list such as "whisper,nemo" for
    those it names ("voices": WeSpeaker on the voices extra). A test of an engine asked for fails where it would skip:
    CI that means to run it must not pass by skipping it."""
    return engine in _required_names()


def skip_or_fail(message: str, *engines: str) -> None:
    # pytest.fail in a fixture is an error of the test, which fails the run; a skip would pass it
    if any(required(e) for e in engines):
        pytest.fail(message)
    pytest.skip(message)


@pytest.fixture
def engine():
    """(whisper-server, models folder) from LT_WHISPER_SERVER and LT_MODELS_DIR. Without them the test is skipped,
    unless LT_REQUIRE_ENGINE asks for whisper (see required())."""
    server, folder = os.environ.get("LT_WHISPER_SERVER"), os.environ.get("LT_MODELS_DIR")
    problems = []
    if not server or not Path(server).is_file():
        problems.append("LT_WHISPER_SERVER (a whisper-server binary)")
    if not folder or not all((Path(folder) / m).is_file() for m in (ENGINE_MODEL, VAD_MODEL)):
        problems.append(f"LT_MODELS_DIR (a folder holding {ENGINE_MODEL} and {VAD_MODEL})")
    if problems:
        skip_or_fail("engine test needs " + " and ".join(problems), "whisper")
    return Path(server), Path(folder)


@pytest.fixture
def nemo_engine():
    """(nemo-speech, models folder) from LT_NEMO_SPEECH and LT_MODELS_DIR. Without them the test is skipped, unless
    LT_REQUIRE_ENGINE asks for nemo."""
    binary, folder = os.environ.get("LT_NEMO_SPEECH"), os.environ.get("LT_MODELS_DIR")
    problems = []
    if not binary or not Path(binary).is_file():
        problems.append("LT_NEMO_SPEECH (a nemo-speech binary)")
    if not folder or not (Path(folder) / NEMO_MODEL).is_file():
        problems.append(f"LT_MODELS_DIR (a folder holding {NEMO_MODEL})")
    if problems:
        skip_or_fail("engine test needs " + " and ".join(problems), "nemo")
    return Path(binary), Path(folder)


def voices_extra_or_skip() -> None:
    """Skips the test without the voices extra (numpy, onnxruntime and kaldi-native-fbank, importable and loading),
    unless LT_REQUIRE_ENGINE asks for voices. Asks the packages themselves: a test may stand in for the Embedder."""
    try:
        voiceprint._packages()
    except voiceprint.VoicesUnavailable:
        skip_or_fail(NO_EXTRA, "voices")


def voices_missing() -> str | None:
    """Why WeSpeaker cannot run here: the voices extra, or its model in LT_MODELS_DIR, missing; None when it can."""
    try:
        voiceprint._packages()
    except voiceprint.VoicesUnavailable:
        return NO_EXTRA
    folder = os.environ.get("LT_MODELS_DIR")
    if not folder or not (Path(folder) / WESPEAKER_MODEL).is_file():
        return f"engine test needs LT_MODELS_DIR (a folder holding {WESPEAKER_MODEL})"
    return None


@pytest.fixture
def voices() -> Path:
    """WeSpeaker's model in LT_MODELS_DIR, with the voices extra. Without them the test is skipped, unless
    LT_REQUIRE_ENGINE asks for voices."""
    missing = voices_missing()
    if missing is not None:
        skip_or_fail(missing, "voices")
    return Path(os.environ["LT_MODELS_DIR"]) / WESPEAKER_MODEL


def ffmpeg_or_skip() -> str:
    """ffmpeg as the app finds it (LT_FFMPEG_DIR, else the PATH), with ffprobe beside it. Without them the test is
    skipped, unless LT_REQUIRE_ENGINE asks for any engine: CI that means to run these must not pass by skipping
    them."""
    try:
        media.tool("ffprobe")
        return media.tool("ffmpeg")
    except FileNotFoundError as e:
        skip_or_fail(str(e), *ENGINES)


@pytest.fixture
def ffmpeg() -> str:
    return ffmpeg_or_skip()
