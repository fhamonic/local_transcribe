"""Where the app finds its engines, and where it keeps its models and voice library."""
import os
import sys
from pathlib import Path

_PREFIX = Path(sys.prefix)  # in a bundle: <the bundle>/runtime/python


def app_dir() -> Path | None:
    """The bundle this core runs from: LT_APP_DIR, else the folder whose runtime/python this Python is, if it holds
    bundle.json; None for a core run from source. Looked for nowhere else: a stray bundle.json must not choose the
    engines."""
    given = os.environ.get("LT_APP_DIR")
    if not given and _PREFIX.parts[-2:] != ("runtime", "python"):
        return None
    folder = Path(given) if given else _PREFIX.parent.parent
    if (folder / "bundle.json").is_file():
        return folder
    if given:
        raise FileNotFoundError(f"no bundle.json in {folder} (from LT_APP_DIR)")
    return None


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
    """The whisper-server binary, as an absolute path: `explicit`, else LT_WHISPER_SERVER, else the bundle's or, for a
    core run from source, the one installed in the data folder. A path that is given and not found is an error, not a
    reason to run another engine."""
    found = _given("whisper-server", explicit, "LT_WHISPER_SERVER") or bundled("engines/whisper/whisper-server")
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
    """The nemo-speech binary, as an absolute path: `explicit`, else LT_NEMO_SPEECH, else the bundle's or, for a core
    run from source, the one installed in nemo_dir(); None when none is installed there, since speakers are optional. As
    for whisper_server(), a path that is given and not found is an error."""
    return (_given("nemo-speech", explicit, "LT_NEMO_SPEECH") or bundled("engines/nemo/bin/nemo-speech")
            or _file(nemo_dir() / "bin/nemo-speech"))


def bundled(name: str) -> Path | None:
    """The program `name` of the bundle; None for a core run from source. One that is gone (an antivirus took it, the
    archive was not extracted whole) is an error: another build must not run in its place unseen."""
    app = app_dir()
    if app is None:
        return None
    found = _file(app / name)
    if not found:
        raise FileNotFoundError(f"{app / name} is missing: extract the archive of local-transcribe again")
    return found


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
