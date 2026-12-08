"""Where the app keeps its engines and models."""
import os
import sys
from pathlib import Path


def data_dir() -> Path:
    """LT_DATA_DIR, else the platform's per-user data folder."""
    if os.environ.get("LT_DATA_DIR"):
        return Path(os.environ["LT_DATA_DIR"])
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local") / "local-transcribe"
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/local-transcribe"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "local-transcribe"


def models_dir() -> Path:
    return Path(os.environ["LT_MODELS_DIR"]) if os.environ.get("LT_MODELS_DIR") else data_dir() / "models"


def whisper_server(explicit: str | None = None) -> Path:
    """The whisper-server binary: `explicit`, else LT_WHISPER_SERVER, else the one installed in the data folder."""
    name = "whisper-server.exe" if sys.platform == "win32" else "whisper-server"
    for candidate in (explicit, os.environ.get("LT_WHISPER_SERVER"), data_dir() / "engines/whisper" / name):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    raise FileNotFoundError(
        f"whisper-server not found: pass --whisper-server, set LT_WHISPER_SERVER, or put the build in "
        f"{data_dir() / 'engines/whisper'}")
