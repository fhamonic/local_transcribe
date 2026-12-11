"""The engines' logs in a project folder: each attempt of a step leaves a folder under logs/ (attempt0, attempt1...),
which the step's next run clears, but for those its records still name: they stay until project.json names a new
result."""
import contextlib
from pathlib import Path

from local_transcribe import nemo, supervisor

# What an attempt folder can hold: whisper-server's log, or nemo-speech's log, settings file and output, the .tmp a
# run that ended early leaves, and on Windows the model's link that a killed core could not remove
_ATTEMPT_FILES = ("whisper-server.log", nemo.LOG, nemo.CONFIG, nemo.OUTPUT, nemo.OUTPUT + ".tmp")


def _remove_log(folder: Path) -> None:
    # A log a viewer holds open on Windows cannot be removed: it stays, and attempt folders are numbered around it
    for path in [*(folder / name for name in _ATTEMPT_FILES), *folder.glob("nemotron.*.gguf")]:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
    with contextlib.suppress(OSError):
        folder.rmdir()


def _clear_logs(logs: Path, keep: list[Path]) -> None:
    # The supervisor numbers attempt folders after those present: without this, logs of earlier runs pile up. `keep`,
    # the logs the step's output file and project.json name, stays until project.json names a new result. `logs` is
    # one step's: whisper's logs/attempt*, or the speakers' logs/diarize/attempt*
    for folder in logs.glob("attempt*"):
        if folder not in keep:
            _remove_log(folder)


_ITS_LOG = supervisor.ITS_LOG  # ends a failure that has a log, before the log's path


def _result_logs(device, logs: Path, folder: Path) -> list[Path]:
    """The attempt folders of `logs` that hold the logs a device record names, and are there: a result's own, and
    those of the attempts that failed with a log before it. Paths in a record are relative to the project `folder`."""
    if not isinstance(device, dict):
        return []
    failures = device.get("failures") if isinstance(device.get("failures"), list) else []
    named = [device.get("log"), *(f.rpartition(_ITS_LOG)[2] for f in failures if isinstance(f, str) and _ITS_LOG in f)]
    folders = [(folder / log).parent for log in named if isinstance(log, str)]
    return [f for f in folders if f.parent == logs and f.name.startswith("attempt") and f.is_dir()]
