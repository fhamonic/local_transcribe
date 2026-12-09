from pathlib import Path
from types import SimpleNamespace

import pytest

from local_transcribe import paths


@pytest.fixture
def no_engine_env(monkeypatch, tmp_path):
    monkeypatch.delenv("LT_WHISPER_SERVER", raising=False)
    monkeypatch.delenv("LT_NEMO_SPEECH", raising=False)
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


def test_nemo_speech_is_found_where_it_is_given_then_where_it_is_installed(tmp_path, monkeypatch, no_engine_env):
    # Speakers are optional: nothing installed is not an error
    assert paths.nemo_speech() is None
    installed = tmp_path / "data/engines/nemo/bin/nemo-speech"
    installed.parent.mkdir(parents=True)
    installed.write_text("")
    assert paths.nemo_speech() == installed
    elsewhere = tmp_path / "elsewhere/nemo-speech"
    elsewhere.parent.mkdir()
    elsewhere.write_text("")
    monkeypatch.setenv("LT_NEMO_SPEECH", str(elsewhere))
    assert paths.nemo_speech() == elsewhere
    monkeypatch.chdir(tmp_path)
    assert paths.nemo_speech("./data/engines/nemo/bin/nemo-speech") == installed  # the flag before the variable


def test_a_nemo_speech_that_is_given_and_not_found_is_named_not_replaced(tmp_path, monkeypatch, no_engine_env):
    installed = tmp_path / "data/engines/nemo/bin/nemo-speech"
    installed.parent.mkdir(parents=True)
    installed.write_text("")
    with pytest.raises(FileNotFoundError, match="/nowhere/nemo-speech .from --nemo-speech"):
        paths.nemo_speech("/nowhere/nemo-speech")
    monkeypatch.setenv("LT_NEMO_SPEECH", "/nowhere/else")
    with pytest.raises(FileNotFoundError, match="/nowhere/else .from LT_NEMO_SPEECH"):
        paths.nemo_speech()
    # A folder is not the binary
    with pytest.raises(FileNotFoundError, match="from --nemo-speech"):
        paths.nemo_speech(str(installed.parent))


def test_on_windows_nemo_speech_is_found_without_its_exe_suffix(tmp_path, monkeypatch, no_engine_env):
    monkeypatch.setattr(paths, "sys", SimpleNamespace(platform="win32"))
    installed = tmp_path / "data/engines/nemo/bin/nemo-speech.exe"
    installed.parent.mkdir(parents=True)
    installed.write_text("")
    assert paths.nemo_speech() == installed
    assert paths.nemo_speech(str(installed.with_suffix(""))) == installed
