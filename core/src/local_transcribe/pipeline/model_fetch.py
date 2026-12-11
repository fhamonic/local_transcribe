"""The models a command needs, each fetched once per command: from the models folder, downloaded and verified when
missing, with the download's progress and the wait for another copy of local-transcribe told."""
from pathlib import Path

from local_transcribe import models


def _fetcher(models_dir: Path, report, progress=None):
    """`fetch(name)`: the path of the model `name` in `models_dir`, downloaded and verified when needed, once per
    command."""
    fetched = {}

    def fetch(name: str) -> Path:
        if name not in fetched:
            on_progress = progress and (lambda have, total: progress(f"downloading {name}", 100 * have / total))
            fetched[name] = models.ensure(name, models_dir, on_progress=on_progress, on_wait=lambda: report(
                f"waiting for another copy of local-transcribe to finish fetching {name}"))
        return fetched[name]
    return fetch
