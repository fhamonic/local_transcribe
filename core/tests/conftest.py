import os
from pathlib import Path

import pytest

from local_transcribe import media

ENGINE_MODEL = "ggml-large-v3-turbo-q8_0.bin"  # the smallest model the app uses: keeps the engine tests short
VAD_MODEL = "ggml-silero-v6.2.0.bin"


@pytest.fixture
def engine():
    """(whisper-server, models folder) from LT_WHISPER_SERVER and LT_MODELS_DIR. Without them the test is skipped,
    unless LT_REQUIRE_ENGINE=1, where a missing engine is a failure: CI that means to run these must not pass by
    skipping them."""
    server, folder = os.environ.get("LT_WHISPER_SERVER"), os.environ.get("LT_MODELS_DIR")
    problems = []
    if not server or not Path(server).is_file():
        problems.append("LT_WHISPER_SERVER (a whisper-server binary)")
    if not folder or not all((Path(folder) / m).is_file() for m in (ENGINE_MODEL, VAD_MODEL)):
        problems.append(f"LT_MODELS_DIR (a folder holding {ENGINE_MODEL} and {VAD_MODEL})")
    if problems:
        message = "engine test needs " + " and ".join(problems)
        if os.environ.get("LT_REQUIRE_ENGINE") == "1":
            pytest.fail(message)
        pytest.skip(message)
    return Path(server), Path(folder)


def ffmpeg_or_skip() -> str:
    """ffmpeg as the app finds it (LT_FFMPEG_DIR, else the PATH), with ffprobe beside it. Without them the test is
    skipped, unless LT_REQUIRE_ENGINE=1: CI that means to run these must not pass by skipping them."""
    try:
        media.tool("ffprobe")
        return media.tool("ffmpeg")
    except FileNotFoundError as e:
        if os.environ.get("LT_REQUIRE_ENGINE") == "1":
            pytest.fail(str(e))
        pytest.skip(str(e))


@pytest.fixture
def ffmpeg() -> str:
    return ffmpeg_or_skip()
