"""Where the app keeps its engines, models and voice library."""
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


def voices_dir() -> Path:
    """The voice library: LT_VOICES_DIR, else the data folder's voices/."""
    return Path(os.environ["LT_VOICES_DIR"]) if os.environ.get("LT_VOICES_DIR") else data_dir() / "voices"


def whisper_server(explicit: str | None = None) -> Path:
    """The whisper-server binary, as an absolute path: `explicit`, else LT_WHISPER_SERVER, else the one installed in the
    data folder. A path that is given and not found is an error, not a reason to run another engine."""
    found = _given("whisper-server", explicit, "LT_WHISPER_SERVER")
    if found:
        return found
    folder = data_dir() / "engines/whisper"
    found = _file(folder / "whisper-server")
    if not found:
        raise FileNotFoundError(f"whisper-server not found: pass --whisper-server, set LT_WHISPER_SERVER, or put the "
                                f"build in {folder}")
    return found


def nemo_dir() -> Path:
    """Where nemo-speech is installed: its archive's bin/ and lib/ (on Windows, the exe and its DLLs in bin/)."""
    return data_dir() / "engines/nemo"


def nemo_speech(explicit: str | None = None) -> Path | None:
    """The nemo-speech binary, as an absolute path: `explicit`, else LT_NEMO_SPEECH, else the one installed in
    nemo_dir(); None when none is installed there, since speakers are optional. As for whisper_server(), a path that is
    given and not found is an error."""
    return _given("nemo-speech", explicit, "LT_NEMO_SPEECH") or _file(nemo_dir() / "bin/nemo-speech")


def _given(name: str, explicit: str | None, variable: str) -> Path | None:
    for given, source in ((explicit, f"--{name}"), (os.environ.get(variable), variable)):
        if given:
            found = _file(Path(given))
            if not found:
                raise FileNotFoundError(f"{name} not found: {given} (from {source}) is not a file")
            return found
    return None


def _file(path: Path) -> Path | None:
    tries = [path]
    if sys.platform == "win32" and path.suffix.lower() != ".exe":
        tries.append(path.with_name(path.name + ".exe"))  # CreateProcess would accept the name without it
    for candidate in tries:
        if candidate.is_file():
            # pathlib turns './whisper-server' into 'whisper-server', which subprocess looks up on the PATH; and the
            # engine runs in another folder than the user's
            return Path(os.path.abspath(candidate))
    return None
