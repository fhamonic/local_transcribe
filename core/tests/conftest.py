import os
from pathlib import Path

import pytest

from local_transcribe import media

ENGINE_MODEL = "ggml-large-v3-turbo-q8_0.bin"  # the smallest model the app uses: keeps the engine tests short
VAD_MODEL = "ggml-silero-v6.2.0.bin"
NEMO_MODEL = "Nemotron-3-Diarization.q8_0.gguf"
ENGINES = ("whisper", "nemo")  # the names LT_REQUIRE_ENGINE takes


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
    those it names. A test of an engine asked for fails where it would skip: CI that means to run it must not pass by
    skipping it."""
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
