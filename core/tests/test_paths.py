from pathlib import Path
from types import SimpleNamespace

import pytest

from local_transcribe import paths


@pytest.fixture
def no_engine_env(monkeypatch, tmp_path):
    monkeypatch.delenv("LT_WHISPER_SERVER", raising=False)
    monkeypatch.setenv("LT_DATA_DIR", str(tmp_path / "data"))


def test_a_relative_server_path_becomes_absolute(tmp_path, monkeypatch, no_engine_env):
    (tmp_path / "whisper-server").write_text("")
    monkeypatch.chdir(tmp_path)
    # pathlib makes './whisper-server' a bare name, which subprocess would look up on the PATH
    assert paths.whisper_server("./whisper-server") == tmp_path / "whisper-server"


def test_a_given_path_that_is_not_found_is_named_not_replaced(tmp_path, monkeypatch, no_engine_env):
    installed = tmp_path / "data/engines/whisper/whisper-server"
    installed.parent.mkdir(parents=True)
    installed.write_text("")
    assert paths.whisper_server() == installed
    with pytest.raises(FileNotFoundError, match="/nowhere/whisper-sever .from --whisper-server"):
        paths.whisper_server("/nowhere/whisper-sever")
    monkeypatch.setenv("LT_WHISPER_SERVER", "/nowhere/else")
    with pytest.raises(FileNotFoundError, match="/nowhere/else .from LT_WHISPER_SERVER"):
        paths.whisper_server()


def test_nothing_installed_names_the_folder(tmp_path, no_engine_env):
    with pytest.raises(FileNotFoundError, match="engines.whisper"):
        paths.whisper_server()


def test_on_windows_the_exe_suffix_may_be_left_out(tmp_path, monkeypatch, no_engine_env):
    monkeypatch.setattr(paths, "sys", SimpleNamespace(platform="win32"))
    (tmp_path / "whisper-server.exe").write_text("")
    assert paths.whisper_server(str(tmp_path / "whisper-server")) == tmp_path / "whisper-server.exe"
    assert paths.whisper_server(str(tmp_path / "whisper-server.exe")) == tmp_path / "whisper-server.exe"
    assert Path(paths.whisper_server(str(tmp_path / "whisper-server"))).is_absolute()
