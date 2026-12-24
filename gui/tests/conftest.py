import os
from types import SimpleNamespace

import pytest

# Before Qt is imported: no test opens a window on the screen
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def in_english():
    """The tests read the window's words in English, whatever the language of the test before."""
    from local_transcribe_gui import texts
    texts.use("en")
    yield
    texts.use("en")


@pytest.fixture(autouse=True)
def own_data_folder(tmp_path, monkeypatch):
    """No test reads or writes the user's data folder, profiles or voice library."""
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("LT_VOICES_DIR", raising=False)


@pytest.fixture
def projects(monkeypatch, tmp_path):
    """The core's readers stood in for: `projects.of[name]` is the project of the video of that name, or the error
    that opening it raises; `projects.kept[name]` the profile its project keeps; `projects.refused[name]` why its
    settings cannot be read. The settings files of the test's data folder and of the project folders are read as the
    core reads them, and so is a project.json written in one, for the profile it keeps."""
    from local_transcribe import fileio, pipeline, profiles
    found = SimpleNamespace(of={}, kept={}, refused={})

    def video_settings(source, out_dir=None, report=print, profile=None, options=None):
        if source.name in found.refused:
            raise ValueError(found.refused[source.name])
        kept, folder = found.kept.get(source.name), tmp_path / f"{source.name}.transcript"
        project = {"profile": {"name": kept, "settings": {}}} if kept else fileio.read_json(folder / "project.json")
        return folder, profiles.in_effect(folder, project)

    def open_project(folder):
        project = found.of.get(folder.name[:-len(".transcript")])
        if project is None:
            raise ValueError(f"{folder} holds no project of local-transcribe: transcribe a video first")
        if isinstance(project, Exception):
            raise project
        return project
    monkeypatch.setattr(pipeline, "video_settings", video_settings)
    monkeypatch.setattr(pipeline, "open_project", open_project)
    return found
