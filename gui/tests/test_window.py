"""The window, with no screen: the list and its ticks, the runs one after the other and what they block, Stop, naming
a voice, the agreement asked before a voice is kept, the profile of the ticked videos, the profiles' form and the
text to read again. The core's readers and its runs are stood in for; test_runs.py starts real processes."""
import re
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QCoreApplication, QLocale, QMimeData, QPoint, QPointF, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QGuiApplication, QShortcut, QTextCursor, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QLineEdit, QPushButton, QTableWidget, QWidget,
)

from local_transcribe import library, pipeline, profiles, settings
from local_transcribe_gui import dialogs, main_window, runs, texts, theme, window_settings
from local_transcribe_gui.app import speak
from local_transcribe_gui.main_window import MainWindow
from local_transcribe_gui.player import Player
from local_transcribe_gui.review import Review, page, paragraphs
from local_transcribe_gui.texts import t
from local_transcribe_gui.timeline import GAP, HEADER, LANE, RULER, Lane, Timeline
from local_transcribe_gui.voices_panel import KEEP, NAME, VoicesPanel, question
from local_transcribe_gui.window_settings import WindowSettings


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def started(monkeypatch):
    """The runs the window started, none of them a process: a test sends their events and ends them itself."""
    made = []

    class Run:
        def __init__(self, command, on_event, on_end, stop_wait_s=None):
            self.command, self.on_event, self.on_end, self.stopped = command, on_event, on_end, False
            self.stop_wait_s = stop_wait_s

        def start(self):
            made.append(self)

        def stop(self):
            self.stopped = True
    monkeypatch.setattr(runs, "Run", Run)
    return made


@pytest.fixture
def opened(app, projects, started):
    """Makes a window, with settings of its own when some are given, and closes it when the test ends."""
    made = []

    def open_one(*settings) -> MainWindow:
        made.append(MainWindow(*settings))
        made[-1].show()
        return made[-1]
    yield open_one
    for one in made:
        one.queue, one.running, one.run = [], None, None  # closing asks before it stops a run
        one.close()
        one.deleteLater()


@pytest.fixture
def window(opened):
    return opened()


def touch(folder: Path, *names: str) -> list[Path]:
    for name in names:
        (folder / name).write_bytes(b"x")
    return [folder / name for name in names]


def voice(letter: str, name: str | None = None, by=None, ask=None, sample_of=None):
    return SimpleNamespace(label=f"speaker_{ord(letter) - 65}", letter=letter, name=name or f"Speaker {letter}", by=by,
                           person=None, seconds=12.0, words=30, turns=[(0, 4000), (6000, 14000)], sample_of=sample_of,
                           ask=ask)


def project(folder: Path, *speakers, text: Path | None = None):
    said = [SimpleNamespace(start_ms=0, end_ms=4000, text="Hello there.", speaker=0)] if speakers else []
    return SimpleNamespace(folder=folder, seconds=20.0, speakers=list(speakers), sentences=said, warnings=[],
                           text=text, spellings={})


def rows(window: MainWindow) -> list[tuple[str, str, bool]]:
    items = [window.tree.topLevelItem(k) for k in range(window.tree.topLevelItemCount())]
    return [(item.text(0), item.text(1), item.checkState(0) == Qt.Checked) for item in items]


def spin(app, until, seconds: float = 10.0) -> bool:
    end = time.monotonic() + seconds
    while not until() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    return until()


def answered(app, act) -> None:
    """Calls `act(box)` on the dialog that the next lines of the test open."""
    QTimer.singleShot(0, lambda: act(app.activeModalWidget()))


def button(box, text: str) -> QPushButton:
    return next(b for b in box.findChildren(QPushButton) if b.text() == text)


def test_the_window_waits_for_videos_then_lists_them_and_shows_the_one_clicked(window, projects, tmp_path):
    assert window.pages.currentWidget() is window.empty
    projects.of["b.mp4"] = project(tmp_path / "b.mp4.transcript", voice("A", "Zorblat", by="you"), voice("B"))
    window.add(touch(tmp_path, "a.mp4", "b.mp4", "c.mp3"))
    assert window.pages.currentWidget() is window.work
    # One already transcribed is not ticked: a run of it is asked for on purpose
    assert rows(window) == [("a.mp4", "not transcribed", True), ("b.mp4", "1 voice to name", False),
                            ("c.mp3", "not transcribed", True)]
    assert (window.current.name, window.start.text(), window.start.isEnabled()) == ("a.mp4", "Transcribe 2 videos",
                                                                                   True)
    assert not window.voices.table.isVisible() and "Not transcribed yet" in window.voices.hint.text()
    assert not window.read.isEnabled() and window.timeline.lanes == []

    window.tree.setCurrentItem(window.tree.topLevelItem(1))
    assert window.current.name == "b.mp4" and window.player.path == tmp_path / "b.mp4"
    assert [window.voices.table.item(row, NAME).text() for row in range(2)] == ["Zorblat", "Speaker B"]
    assert [(lane.name, lane.colour.name().upper(), lane.turns) for lane in window.timeline.lanes] == [
        ("Zorblat", theme.VOICES[0], [(0, 4000), (6000, 14000)]),
        ("Speaker B", theme.VOICES[1], [(0, 4000), (6000, 14000)])]
    assert window.read.isEnabled()

    window.tree.topLevelItem(0).setCheckState(0, Qt.Unchecked)
    window.tree.topLevelItem(2).setCheckState(0, Qt.Unchecked)
    assert (window.start.text(), window.start.isEnabled(), window.profile.isEnabled()) == ("Transcribe", False, False)


def shown_words(top) -> list[str]:
    """What `top` and the widgets in it show in words: their texts, tips, titles, choices and headers."""
    found = []
    for widget in (top, *top.findChildren(QWidget)):
        found += [widget.toolTip(), widget.windowTitle()]
        for words in ("text", "placeholderText", "title"):
            if callable(getattr(widget, words, None)):
                found.append(getattr(widget, words)())
        if isinstance(widget, QComboBox):
            found += [widget.itemText(place) for place in range(widget.count())]
        if isinstance(widget, QTableWidget):
            found += [widget.horizontalHeaderItem(place).text() for place in range(widget.columnCount())]
    return [words for words in found if isinstance(words, str) and words]


@pytest.mark.parametrize("language", sorted(texts.available()))
def test_the_window_and_its_dialogs_show_words_in_each_language_and_no_key(opened, projects, tmp_path, language):
    texts.use(language)
    window = opened()
    projects.of["b.mp4"] = project(tmp_path / "b.mp4.transcript", voice("A", "Zorblat", by="you"), voice("B"))
    projects.refused["c.mp4"] = "the folder holds the project of another file"
    window.add(touch(tmp_path, "a.mp4", "b.mp4", "c.mp4"))
    window.tree.setCurrentItem(window.tree.topLevelItem(1))
    shown = shown_words(window) + [state for _, state, _ in rows(window)]
    for dialog in (dialogs.Voices(window), dialogs.Profiles(window), Review(window)):
        shown += shown_words(dialog)
        dialog.deleteLater()
    assert len(shown) > 60
    assert [words for words in shown if re.fullmatch(r"[a-z_]+(\.[a-z_]+)+", words)] == []
    if language == "fr":
        assert window.start.text() == "Transcrire 2 vidéos" and window.stop.text() == "Arrêter"
        assert rows(window) == [("a.mp4", "à transcrire", True), ("b.mp4", "1 voix à nommer", False),
                                ("c.mp4", "illisible", True)]
        assert [window.voices.table.item(row, NAME).text() for row in range(2)] == ["Zorblat", "Speaker B"]
        texts.use("en")
        english = {words for words in shown_words(opened()) if re.search(r"[a-z]{3} ", words)}
        assert len(english) > 20 and sorted(english & set(shown)) == []  # no sentence is left in English


def test_the_language_asked_for_is_taken_with_qt_s_own_words_and_numbers_and_english_comes_back(app):
    before = QLocale()
    try:
        assert speak(app, "fr") == "fr" and t("run.stop") == "Arrêter"
        assert QCoreApplication.translate("QPlatformTheme", "Cancel") == "Annuler"
        assert QLocale().toString(1.5) == "1,5"
        assert speak(app, "zz") == speak(app, "auto")  # a language that has no file: the system's, as "auto"
        assert speak(app, "en") == "en" and t("run.stop") == "Stop"
        assert QCoreApplication.translate("QPlatformTheme", "Cancel") == "Cancel"
    finally:
        speak(app, "en")
        QLocale.setDefault(before)


def test_the_settings_set_the_step_of_the_arrows_the_length_heard_and_the_wait_of_a_stop(app, opened, projects,
                                                                                       started, tmp_path):
    window = opened(WindowSettings(language="auto", stop_wait_s=3, hear_s=7, step_s=2.5))
    projects.of["a.mp4"] = project(tmp_path / "a.mp4.transcript", voice("A"))
    window.add(touch(tmp_path, "a.mp4"))
    window.activateWindow()
    assert spin(app, window.isActiveWindow)
    asked = []
    window.player.step = lambda ms: asked.append(("step", ms))
    window.player.listen = lambda start, end: asked.append(("listen", start, end))
    window.tree.setFocus()
    QTest.keyClick(window.tree, Qt.Key_Left)
    QTest.keyClick(window.tree, Qt.Key_Right)
    window.voices.heard.emit(0)  # its longest turn lasts 8 s
    assert asked == [("step", -2500), ("step", 2500), ("listen", 6000, 13000)]
    window.tree.topLevelItem(0).setCheckState(0, Qt.Checked)
    window.transcribe()
    assert started[-1].stop_wait_s == 3


def test_a_settings_file_that_is_not_used_is_told_on_both_pages_and_the_button_opens_the_file_to_edit(
        opened, monkeypatch, tmp_path):
    window = opened(None, "The window's settings file is not used: step_s = 0: a number from 1 to 120 is wanted")
    assert window.pages.currentWidget() is window.empty and window.problem.isVisible()
    assert window.problem.text() == window.status.text() and "step_s = 0" in window.status.text()
    assert opened().problem.text() == ""

    asked, works = [], [True]
    monkeypatch.setattr(main_window, "QDesktopServices", SimpleNamespace(
        openUrl=lambda url: asked.append(Path(url.toLocalFile())) or works[0]))
    file = window_settings.path()
    assert not file.exists()
    for one in window.findChildren(QPushButton):
        if one.text() == "Settings...":
            one.click()
    assert asked == [file, file] and '# language = "auto"' in file.read_text(encoding="utf-8")  # a button a page

    # A system that opens no program for the file: the window tells where it is
    works[0] = False
    window.open_settings()
    assert window.problem.text() == window.status.text() == (
        f"No program opened the settings file. Open it in a text editor: {file}")
    # A data folder that cannot be written
    file.unlink()
    file.parent.rmdir()
    file.parent.write_text("a file where the folder would be", encoding="utf-8")
    window.open_settings()
    assert window.status.text().startswith("The settings file could not be written: ") and len(asked) == 3


def test_videos_and_folders_dropped_on_the_window_are_added_and_what_is_no_file_is_left(app, window, tmp_path):
    show = tmp_path / "show"
    show.mkdir()
    touch(show, "episode-2.mp4", "episode-10.mp4", "notes.txt")
    (alone,) = touch(tmp_path, "talk.mkv")
    dragged = QMimeData()
    dragged.setUrls([QUrl.fromLocalFile(str(show)), QUrl("https://videos.example/talk.mp4"),
                     QUrl.fromLocalFile(str(alone))])
    enter = QDragEnterEvent(QPointF(40, 40), Qt.CopyAction, dragged, Qt.LeftButton, Qt.NoModifier)
    app.sendEvent(window, enter)
    assert enter.isAccepted() and window.pages.currentWidget() is window.empty
    app.sendEvent(window, QDropEvent(QPointF(40, 40), Qt.CopyAction, dragged, Qt.LeftButton, Qt.NoModifier))
    assert [name for name, _, _ in rows(window)] == ["episode-2.mp4", "episode-10.mp4", "talk.mkv"]
    assert window.pages.currentWidget() is window.work and window.current.name == "episode-2.mp4"

    words = QMimeData()
    words.setText("episode-2.mp4")
    refused = QDragEnterEvent(QPointF(40, 40), Qt.CopyAction, words, Qt.LeftButton, Qt.NoModifier)
    refused.ignore()
    app.sendEvent(window, refused)
    assert not refused.isAccepted()


def test_the_ticked_videos_run_one_after_the_other_and_what_a_run_conflicts_with_is_blocked(window, projects, started,
                                                                                         tmp_path):
    a, b, c = touch(tmp_path, "a.mp4", "b.mp4", "c.mp4")
    window.add([a, b, c])
    window.tree.topLevelItem(1).setCheckState(0, Qt.Unchecked)
    window.transcribe()
    (first,) = started
    assert first.command == [*runs.CORE, "transcribe", str(a), "--events", "jsonl"]
    assert rows(window) == [("a.mp4", "running", True), ("b.mp4", "not transcribed", False), ("c.mp4", "waiting", True)]
    assert window.status.text() == "a.mp4 (1 of 2): Starting"
    for blocked in (window.start, window.profile, window.edit, window.library, *window.ticks):
        assert not blocked.isEnabled()
    assert window.stop.isVisible() and window.stop.isEnabled() and window.bar.isVisible()
    assert not window.tree.topLevelItem(1).flags() & Qt.ItemIsUserCheckable
    assert not window.take_out.isEnabled()  # the video shown is the one that runs

    first.on_event({"event": "message", "text": "extracting the audio (12.0 min)"})
    assert window.status.text() == "a.mp4 (1 of 2): Extracting the sound" and window.bar.maximum() == 0
    first.on_event({"event": "progress", "what": "transcribing", "percent": 41.5})
    assert window.status.text() == "a.mp4 (1 of 2): Transcribing 42%"
    assert (window.bar.value(), window.bar.maximum()) == (415, 1000)
    first.on_event({"event": "warning", "text": "the prompt made Whisper skip speech"})
    assert "warning: the prompt made Whisper skip speech" in window.log.toPlainText()

    projects.of["a.mp4"] = project(tmp_path / "a.mp4.transcript", voice("A"))
    first.on_end(0, None)
    second = started[1]
    assert second.command == [*runs.CORE, "transcribe", str(c), "--events", "jsonl"]
    assert window.status.text() == "c.mp4 (2 of 2): Starting"
    assert rows(window) == [("a.mp4", "done", False), ("b.mp4", "not transcribed", False), ("c.mp4", "running", True)]
    # The voices of the video shown come as soon as its run ends, while the next one runs
    assert window.voices.table.isVisible() and window.voices.table.item(0, NAME).text() == "Speaker A"

    second.on_end(1, "no GPU works, and the CPU model is missing")
    assert len(started) == 2 and window.running is None
    assert window.status.text() == "Done: 1 of 2 transcribed, 1 failed: c.mp4"
    assert rows(window) == [("a.mp4", "done", False), ("b.mp4", "not transcribed", False), ("c.mp4", "failed", True)]
    assert not window.stop.isVisible() and not window.bar.isVisible()
    assert window.start.isEnabled() and window.start.text() == "Transcribe"
    window.tree.setCurrentItem(window.tree.topLevelItem(2))
    assert window.voices.hint.text() == "Its last run failed: no GPU works, and the CPU model is missing"


def test_stop_ends_the_run_and_the_queue_and_works_again_in_the_next_run(window, started, tmp_path):
    window.add(touch(tmp_path, "a.mp4", "b.mp4"))
    window.transcribe()
    window.stop_run()
    assert started[0].stopped and not window.stop.isEnabled() and window.status.text() == "a.mp4: stopping"
    started[0].on_end(130, None)
    assert len(started) == 1 and window.running is None and window.queue == []
    assert window.status.text() == "Stopped. What was transcribed before stays as it was."
    assert rows(window) == [("a.mp4", "not transcribed", True), ("b.mp4", "not transcribed", True)]
    window.transcribe()
    assert len(started) == 2 and window.stop.isVisible() and window.stop.isEnabled()


def test_a_name_typed_an_answer_and_a_name_taken_back_each_run_name_on_the_project(window, projects, started,
                                                                                  tmp_path):
    folder = tmp_path / "a.mp4.transcript"
    projects.of["a.mp4"] = project(folder, voice("A"), voice("B", ask={"names": ["Quibbix"], "too": False}),
                                   voice("C", "Trellum", by="you"))
    window.add(touch(tmp_path, "a.mp4"))
    name = [*runs.CORE, "name"]
    asked = window.voices.questions.itemAt(0).widget()
    assert [b.text() for b in asked.findChildren(QPushButton)] == ["Yes", "No"]

    window.voices.table.item(0, NAME).setText("  -Zorblat  the First ")
    assert started[-1].command == [*name, "--events", "jsonl", "--", str(folder), "A", "-Zorblat the First"]
    # One change at a time: the table waits for the run that names
    assert not window.voices.table.item(1, NAME).flags() & Qt.ItemIsEditable and window.bar.isVisible()
    projects.of["a.mp4"].speakers[0] = voice("A", "-Zorblat the First", by="you")
    started[-1].on_end(0, None)
    assert window.voices.table.item(0, NAME).text() == "-Zorblat the First" and window.naming is None
    assert rows(window) == [("a.mp4", "1 voice to name", False)] and not window.bar.isVisible()

    button(window.voices.questions.itemAt(0).widget(), "No").click()
    assert started[-1].command == [*name, "--not=Quibbix", "--events", "jsonl", "--", str(folder), "B"]
    started[-1].on_end(0, None)
    button(window.voices.questions.itemAt(0).widget(), "Yes").click()
    assert started[-1].command == [*name, "--events", "jsonl", "--", str(folder), "B", "Quibbix"]
    started[-1].on_end(0, None)

    window.voices.table.item(2, NAME).setText("")
    assert started[-1].command == [*name, "--auto", "--events", "jsonl", "--", str(folder), "C"]
    started[-1].on_end(0, None)
    assert len(started) == 4


def test_a_name_is_typed_whole_in_the_table_though_space_and_the_arrows_drive_the_player(app, window, projects,
                                                                                       started, tmp_path):
    folder = tmp_path / "a.mp4.transcript"
    projects.of["a.mp4"] = project(folder, voice("A"), voice("B"))
    window.add(touch(tmp_path, "a.mp4"))
    window.activateWindow()
    assert spin(app, window.isActiveWindow)
    driven = []
    for shortcut in window.work.findChildren(QShortcut):
        shortcut.activated.connect(lambda keys=shortcut.key().toString(): driven.append(keys))

    table = window.voices.table
    table.setFocus()
    table.setCurrentItem(table.item(0, NAME))
    table.editItem(table.item(0, NAME))
    editor = app.focusWidget()
    assert isinstance(editor, QLineEdit)
    editor.clear()
    QTest.keyClicks(editor, "Zorblat he First")
    for _ in range(8):
        QTest.keyClick(editor, Qt.Key_Left)
    QTest.keyClicks(editor, "t")
    QTest.keyClick(editor, Qt.Key_Right)
    QTest.keyClick(editor, Qt.Key_Return)
    assert spin(app, lambda: bool(started))  # the table takes what was typed at the next turn of the events
    assert driven == [] and started[-1].command[-3:] == [str(folder), "A", "Zorblat the First"]

    # Out of a field, the same keys are the player's
    window.tree.setFocus()
    for key in (Qt.Key_Space, Qt.Key_Left, Qt.Key_Right):
        QTest.keyClick(window.tree, key)
    assert driven == ["Space", "Left", "Right"]


def test_no_run_is_started_on_a_project_that_another_run_writes(window, projects, started, tmp_path):
    for name in ("a.mp4", "b.mp4"):
        projects.of[name] = project(tmp_path / f"{name}.transcript", voice("A"), voice("B"))
    window.add(touch(tmp_path, "a.mp4", "b.mp4"))
    window._tick_all(True)
    # While a voice is named, nothing is transcribed
    window.voices.table.item(0, NAME).setText("Zorblat")
    assert len(started) == 1 and not window.start.isEnabled()
    window.transcribe()
    assert len(started) == 1 and window.queue == []
    started[0].on_end(0, None)
    assert window.start.isEnabled()

    # While a video runs or waits for its run, its voices are not named; those of another video are
    window.transcribe()
    assert window.running.name == "a.mp4" and [v.name for v in window.queue] == ["b.mp4"]
    for place in (0, 1):
        window.tree.setCurrentItem(window.tree.topLevelItem(place))
        assert not window.voices.table.item(0, NAME).flags() & Qt.ItemIsEditable
        window._name(0, "Quibbix")
    assert len(started) == 2
    started[1].on_end(0, None)
    window.tree.setCurrentItem(window.tree.topLevelItem(0))
    assert window.running.name == "b.mp4" and window.voices.table.item(0, NAME).flags() & Qt.ItemIsEditable
    window.voices.table.item(0, NAME).setText("Quibbix")
    assert started[-1].command[:len(runs.CORE) + 1] == [*runs.CORE, "name"] and len(started) == 4


def test_keeping_a_voice_asks_for_the_agreement_first_and_a_voice_unlike_the_others_asks_again(
        app, window, projects, started, tmp_path):
    folder = tmp_path / "a.mp4.transcript"
    projects.of["a.mp4"] = project(folder, voice("A", "Zorblat", by="you"), voice("B"))
    window.add(touch(tmp_path, "a.mp4"))
    table = window.voices.table
    # A voice with no name cannot be kept
    assert not table.item(1, KEEP).flags() & Qt.ItemIsUserCheckable

    answered(app, lambda box: box.reject())
    table.item(0, KEEP).setCheckState(Qt.Checked)
    assert started == [] and table.item(0, KEEP).checkState() == Qt.Unchecked

    seen = {}

    def agree(box):
        seen["text"] = " ".join(label.text() for label in box.findChildren(dialogs.QLabel))
        seen["before"] = button(box, "Keep this voice").isEnabled()
        box.findChild(QCheckBox).setChecked(True)
        button(box, "Keep this voice").click()
    answered(app, agree)
    table.item(0, KEEP).setCheckState(Qt.Checked)
    assert seen["before"] is False and "Zorblat" in seen["text"] and "GDPR" in seen["text"]
    command = [*runs.CORE, "name", "--register", "--events", "jsonl", "--", str(folder), "A", "Zorblat"]
    assert [run.command for run in started] == [command]

    # The core refuses a voice that does not sound like the person's other samples: the window asks, then insists
    answered(app, lambda box: button(box, "Keep it anyway").click())
    started[-1].on_end(1, "this voice scores 0.32 against Zorblat's, under voices.same_person_min_score = 0.6: it may "
                          "be another person's. If it is Zorblat's, add --same-person; if it is someone else's, give "
                          "another name")
    assert started[-1].command == [*runs.CORE, "name", "--register", "--same-person", "--events", "jsonl", "--",
                                   str(folder), "A", "Zorblat"]
    projects.of["a.mp4"].speakers[0] = voice("A", "Zorblat", by="you", sample_of="Zorblat")
    started[-1].on_end(0, None)
    assert table.item(0, KEEP).checkState() == Qt.Checked and not table.item(0, KEEP).flags() & Qt.ItemIsEnabled
    assert len(started) == 2


def test_the_profile_chosen_is_that_of_the_ticked_videos_and_a_run_names_it_only_when_it_changes(
        window, projects, started, tmp_path):
    profiles.write("podcast", {})
    profiles.write("interview", {"transcribe": {"language": "fr"}})
    projects.kept["b.mp4"] = "podcast"  # as its file is now
    projects.of["b.mp4"] = project(tmp_path / "b.mp4.transcript")
    window.add(touch(tmp_path, "a.mp4", "b.mp4"))
    box = window.profile
    assert [box.itemText(k) for k in range(box.count())] == ["No profile", "interview", "podcast"]
    assert box.currentText() == "No profile"  # that of a.mp4, the only one ticked

    window.tree.topLevelItem(1).setCheckState(0, Qt.Checked)
    assert box.currentIndex() == -1 and box.placeholderText() == "Several"
    window.tree.topLevelItem(0).setCheckState(0, Qt.Unchecked)
    assert box.currentText() == "podcast"

    window._tick_all(True)
    window._profile_chosen(box.findData("podcast"))
    window._refresh()
    assert box.currentText() == "podcast" and [v.profile for v in window.videos] == ["podcast", "podcast"]
    window.transcribe()
    assert started[0].command == [*runs.CORE, "transcribe", str(tmp_path / "a.mp4"), "--profile", "podcast",
                                  "--events", "jsonl"]
    projects.kept["a.mp4"], projects.of["a.mp4"] = "podcast", project(tmp_path / "a.mp4.transcript")
    started[0].on_end(0, None)
    # The one that keeps this profile already is run without naming it, which would read its file again
    assert started[1].command == [*runs.CORE, "transcribe", str(tmp_path / "b.mp4"), "--events", "jsonl"]


def test_the_form_of_a_profile_writes_what_differs_from_the_defaults_and_keeps_the_other_settings(app):
    profiles.write("podcast", {"transcribe": {"language": "fr"}, "voices": {"name_min_score": 0.65}})
    box = dialogs.Profiles(None, "podcast")
    assert (box.title.text(), box.language.currentData(), box.speakers.isChecked()) == ("podcast", "fr", True)
    assert box.others.text() == "Its file also sets voices.name_min_score: it stays as it is."
    box.language.setCurrentIndex(box.language.findData("auto"))
    box.prompt.setPlainText("Zorblat,  Quibbix,\nTrellum")
    box.speakers.setChecked(False)
    box.width.setValue(settings.DEFAULTS.subtitles.max_line - 4)
    assert box._save() and box.error.text() == ""
    (kept,) = profiles.listing()
    assert kept.values == {"transcribe": {"prompt": "Zorblat, Quibbix, Trellum", "speakers": False},
                           "subtitles": {"max_line": settings.DEFAULTS.subtitles.max_line - 4},
                           "voices": {"name_min_score": 0.65}}
    box.deleteLater()


def test_the_form_of_a_profile_counts_the_corrections_of_its_file_and_saving_keeps_them(app):
    profiles.write("podcast", {"voices": {"name_min_score": 0.65},
                               "spellings": {"Trellem": "Trellum", "le van": "levain"}})
    box = dialogs.Profiles(None, "podcast")
    assert box.others.text() == ("Its file also sets voices.name_min_score and 2 corrections of words or names: they "
                                 "stay as they are.")
    box.width.setValue(40)
    assert box._save() and box.error.text() == ""
    (kept,) = profiles.listing()
    assert kept.values == {"subtitles": {"max_line": 40}, "voices": {"name_min_score": 0.65},
                           "spellings": {"Trellem": "Trellum", "le van": "levain"}}
    box.deleteLater()
    profiles.write("guest", {"spellings": {"Quibix": "Quibbix"}})
    box = dialogs.Profiles(None, "guest")
    assert box.others.text() == "Its file also sets 1 correction of a word or a name: it stays as it is."
    box.deleteLater()


def test_profiles_are_added_and_removed_in_their_window_and_the_list_of_the_main_one_follows(app, window, tmp_path):
    window.add(touch(tmp_path, "a.mp4"))
    seen = {}

    def typed(name: str):
        return lambda ask: (ask.setTextValue(name), ask.accept())

    def use(box):
        seen["empty"] = (box.title.text(), box.save.isEnabled(), box.delete.isEnabled())
        for name in ("podcast", "interview", "Podcast"):  # the last one is the first again, for a file system
            answered(app, typed(name))
            button(box, "New...").click()
        seen["refused"] = box.error.text()
        box.names.setCurrentRow(0)
        seen["shown"] = box.title.text()
        answered(app, lambda ask: button(ask, "Cancel").click())
        button(box, "Remove...").click()
        answered(app, lambda ask: button(ask, "Remove").click())
        button(box, "Remove...").click()
        seen["left"] = [box.names.item(k).text() for k in range(box.names.count())]
        box.accept()
    answered(app, use)
    window.open_profiles()
    assert seen == {"empty": ("No profile yet", False, False), "refused": "There is a profile Podcast already.",
                    "shown": "interview", "left": ["podcast"]}
    assert [p.name for p in profiles.listing()] == ["podcast"]
    assert [window.profile.itemText(k) for k in range(window.profile.count())] == ["No profile", "podcast"]


def test_a_voice_kept_is_renamed_and_removed_in_the_window_of_the_voices(app, monkeypatch):
    people = [SimpleNamespace(name="Zorblat", samples=2, recordings=1, speech=75.0),
              SimpleNamespace(name="Quibbix", samples=1, recordings=1, speech=12.0)]
    asked = []
    monkeypatch.setattr(library, "read", lambda: SimpleNamespace(unreadable=[]))
    monkeypatch.setattr(library, "summary", lambda found, limit: list(people))

    def rename(old, new, report):
        if new == "Quibbix":
            raise ValueError("Quibbix is in the voice library already")
        asked.append(("rename", old, new))
        people[0].name = new

    def remove(name, report):
        asked.append(("remove", name))
        del people[0]
    monkeypatch.setattr(pipeline, "rename_person", rename)
    monkeypatch.setattr(pipeline, "remove_person", remove)

    box = dialogs.Voices()
    table = box.table
    assert [[table.item(row, column).text() for column in range(4)] for row in range(2)] == [
        ["Zorblat", "2", "1", "1:15"], ["Quibbix", "1", "1", "0:12"]]
    assert not box.rename.isEnabled() and not box.remove.isEnabled()
    table.selectRow(0)
    assert box.rename.isEnabled() and box.remove.isEnabled()

    answered(app, lambda ask: (ask.setTextValue("Quibbix"), ask.accept()))
    box.rename.click()
    assert box.error.text() == "Quibbix is in the voice library already" and not box.changed
    table.selectRow(0)
    answered(app, lambda ask: (ask.setTextValue(" Trellum "), ask.accept()))
    box.rename.click()
    assert asked == [("rename", "Zorblat", "Trellum")] and box.changed and table.item(0, 0).text() == "Trellum"

    table.selectRow(0)
    answered(app, lambda ask: button(ask, "Cancel").click())
    box.remove.click()
    assert len(asked) == 1
    answered(app, lambda ask: button(ask, "Remove").click())
    box.remove.click()
    assert asked[1:] == [("remove", "Trellum")] and table.rowCount() == 1 and table.item(0, 0).text() == "Quibbix"
    box.deleteLater()


def test_a_video_is_taken_out_of_the_list_unless_it_runs_or_waits(window, started, tmp_path):
    window.add(touch(tmp_path, "a.mp4", "b.mp4", "c.mp4"))
    window.tree.setCurrentItem(window.tree.topLevelItem(1))
    window.take_out.click()
    assert [name for name, _, _ in rows(window)] == ["a.mp4", "c.mp4"] and window.current.name == "c.mp4"
    assert (tmp_path / "b.mp4").is_file()

    window.transcribe()
    for place in (0, 1):  # one runs, the other waits
        window.tree.setCurrentItem(window.tree.topLevelItem(place))
        assert not window.take_out.isEnabled()
        window._take_out()
    assert len(window.videos) == 2
    started[0].on_end(0, None)
    started[1].on_end(0, None)
    for _ in range(2):
        window.take_out.click()
    assert window.videos == [] and window.pages.currentWidget() is window.empty and window.current is None


def test_the_timeline_takes_a_click_a_drag_a_double_click_on_a_turn_a_click_on_a_name_and_the_wheel(app):
    timeline = Timeline()
    timeline.resize(HEADER + 400, 140)
    timeline.show()
    app.processEvents()
    timeline.set_duration(40_000)
    timeline.set_lanes([Lane("Zorblat", theme.voice(0), [(5000, 10_000)]),
                        Lane("Quibbix", theme.voice(1), [(20_000, 30_000)])], [(5000, 10_000, "Hello there.", 0)])
    asked, heard, picked = [], [], []
    timeline.seek.connect(asked.append)
    timeline.listen.connect(lambda start, end: heard.append((start, end)))
    timeline.picked.connect(picked.append)
    canvas, width = timeline.canvas, timeline.scale.width
    assert width == canvas.width() - HEADER and timeline.scale.fits and not timeline.bar.isVisible()

    def at(ms: int, lane: int | None = None) -> QPoint:
        """The point of a time, in the ruler or in a voice's lane."""
        y = RULER // 2 if lane is None else RULER + GAP + lane * (LANE + GAP) + LANE // 2
        return QPoint(HEADER + round(timeline.scale.x(ms)), y)

    def near(ms: int, wanted: int) -> bool:
        return abs(ms - wanted) <= 1000 * 2 / timeline.scale.px_per_s  # two pixels

    QTest.mouseClick(canvas, Qt.LeftButton, Qt.NoModifier, at(20_000))
    assert len(asked) == 1 and near(asked[0], 20_000)
    QTest.mousePress(canvas, Qt.LeftButton, Qt.NoModifier, at(8000, 1))
    QTest.mouseMove(canvas, at(31_000, 1))
    QTest.mouseRelease(canvas, Qt.LeftButton, Qt.NoModifier, at(31_000, 1))
    assert near(asked[1], 8000) and near(asked[-1], 31_000) and not timeline.dragging

    QTest.mouseDClick(canvas, Qt.LeftButton, Qt.NoModifier, at(25_000, 1))
    QTest.mouseDClick(canvas, Qt.LeftButton, Qt.NoModifier, at(25_000, 0))  # no turn of the first voice there
    assert heard == [(20_000, 30_000)]
    seeks = len(asked)
    QTest.mouseClick(canvas, Qt.LeftButton, Qt.NoModifier, QPoint(30, at(0, 1).y()))
    assert picked == [1] and len(asked) == seeks
    assert timeline.said(0, 7000) == "Hello there." and timeline.said(1, 7000) == ""

    def wheel(point: QPoint, turned: int, keys) -> None:
        app.sendEvent(canvas, QWheelEvent(QPointF(point), QPointF(canvas.mapToGlobal(point)), QPoint(0, 0),
                                          QPoint(0, turned), Qt.NoButton, keys, Qt.NoScrollPhase, False))
    under = at(20_000)
    before = timeline.scale.px_per_s
    for _ in range(4):
        wheel(under, 120, Qt.ControlModifier)
    assert timeline.scale.px_per_s > 2 * before and not timeline.scale.fits and timeline.bar.isVisible()
    assert near(timeline.scale.ms(under.x() - HEADER), 20_000)  # the time under the pointer stays there
    start = timeline.scale.start_ms
    wheel(under, -120, Qt.NoModifier)
    assert timeline.scale.start_ms > start
    timeline.show_all()
    assert timeline.scale.fits and timeline.scale.start_ms == 0
    timeline.deleteLater()


def test_the_box_that_keeps_a_voice_is_in_the_middle_of_its_column_and_is_ticked_there(app):
    theme.apply(app)
    panel = VoicesPanel()
    panel.resize(460, 300)
    panel.show_speakers([voice("A", "Zorblat", by="you"), voice("B", "Quibbix", by="voice", sample_of="Quibbix"),
                         voice("C")], "")
    kept = []
    panel.kept.connect(kept.append)
    panel.show()
    table = panel.table
    cells = [table.visualItemRect(table.item(row, KEEP)) for row in range(3)]

    def drawn(row: int) -> tuple[int, int]:
        """How far the box of this row is from the left and from the right of its cell, on the picture."""
        image, cell = table.viewport().grab().toImage(), cells[row]
        ground = image.pixelColor(cell.left() + 1, cell.center().y())
        box = [x for x in range(cell.left(), cell.right() + 1) if image.pixelColor(x, cell.center().y()) != ground]
        return box[0] - cell.left(), cell.right() - box[-1]

    for row in range(3):
        left, right = drawn(row)
        assert abs(left - right) <= 1 and left > 10
    # A click counts on the box, where it is drawn, and not where Qt would have put it
    QTest.mouseClick(table.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(cells[0].left() + 9, cells[0].center().y()))
    assert table.item(0, KEEP).checkState() == Qt.Unchecked and kept == []
    QTest.mouseClick(table.viewport(), Qt.LeftButton, Qt.NoModifier, cells[0].center())
    assert table.item(0, KEEP).checkState() == Qt.Checked and kept == [0]
    QTest.mouseClick(table.viewport(), Qt.LeftButton, Qt.NoModifier, cells[0].center())
    assert table.item(0, KEEP).checkState() == Qt.Unchecked and kept == [0]
    table.setCurrentCell(0, KEEP)
    QTest.keyClick(table, Qt.Key_Space)
    assert table.item(0, KEEP).checkState() == Qt.Checked and kept == [0, 0]
    # A voice kept already, and one with no name, are not changed by a click
    for row, state in ((1, Qt.Checked), (2, Qt.Unchecked)):
        QTest.mouseClick(table.viewport(), Qt.LeftButton, Qt.NoModifier, cells[row].center())
        assert table.item(row, KEEP).checkState() == state and kept == [0, 0]
    # Such a cell is not selected with its row: it has the ground of the row all the same, not a hole in its band
    for row in range(3):
        table.selectRow(row)
        image = table.viewport().grab().toImage()
        beside = table.visualItemRect(table.item(row, KEEP - 1))
        assert (image.pixelColor(cells[row].left() + 2, cells[row].top() + 3)
                == image.pixelColor(beside.left() + 2, beside.top() + 3) == QColor(theme.RAISED))
    panel.deleteLater()


def test_what_naming_asks_is_put_in_words():
    assert question({"names": ["Quibbix"], "too": False}, "B") == "Is voice B Quibbix?"
    assert question({"names": ["Quibbix"], "too": True}, "B") == "Is voice B Quibbix too?"
    assert question({"names": ["Quibbix", "Trellum"], "twin": True}, "C") == "Is voice C Quibbix or Trellum?"
    assert question({}, "A") == ""


def test_the_table_of_voices_tells_a_name_typed_and_two_names_asked_about_give_a_button_each(app):
    panel = VoicesPanel()
    told = []
    panel.named.connect(lambda place, name: told.append((place, name)))
    panel.show_speakers([voice("A", "Zorblat", by="voice"), voice("B", ask={"names": ["Quibbix", "Trellum"]})], "")
    asked = panel.questions.itemAt(0).widget()
    assert [b.text() for b in asked.findChildren(QPushButton)] == ["Quibbix", "Trellum"]
    button(asked, "Trellum").click()
    panel.table.item(0, NAME).setText(" Zorblat ")  # the same name: nothing to run
    panel.table.item(0, NAME).setText("Quibbix")
    assert told == [(1, "Trellum"), (0, "Quibbix")]
    assert panel.table.item(0, 1).text() == "0:12  50%" and panel.table.item(0, 2).text() == "30"
    panel.deleteLater()


TEXT = """[00:00:00] Trellum
And so, ask not.

[00:00:05] Zorblat <b>
This day has brought
terrible news.

A line a hand wrote.

[01:02:03]
No name here.
"""


def test_the_text_is_read_as_its_paragraphs_and_copied_as_it_is_written(app, tmp_path):
    found = paragraphs(TEXT)
    assert found == [(0, "Trellum", "And so, ask not."), (5000, "Zorblat <b>", "This day has brought\nterrible news."),
                     (None, "", "A line a hand wrote."), (3_723_000, "", "No name here.")]
    made = page(found, {"Trellum": "#FF9B5E"})
    assert '<a href="#5000"' in made and "Zorblat &lt;b&gt;" in made and "color:#FF9B5E" in made
    assert "brought<br>terrible" in made

    file = tmp_path / "talk.txt"
    file.write_text(TEXT, encoding="utf-8")
    review = Review()
    asked = []
    review.seek.connect(asked.append)
    review.show_text("talk.mp4", file, {"Trellum": "#FF9B5E"})
    assert [ms for ms, _ in review.starts] == [0, 5000, 3_723_000]
    review.set_position(4999)
    assert review.current == 1  # a paragraph is marked from the second its header names
    review.set_position(4000)
    assert review.current == 0
    marked = [review.view.document().findBlock(at).blockFormat().background().color().name().upper()
              for _, at in review.starts]
    assert marked[0] == theme.RAISED and theme.RAISED not in marked[1:]
    review.view.anchorClicked.emit("#5000")
    assert asked == [5000]
    review.copy.click()
    assert QGuiApplication.clipboard().text() == TEXT and review.done.text() == "Copied."

    review.show_text("new.mp4", None, {})
    assert not review.copy.isEnabled() and review.about.text() == "This video has no text file yet."
    review.deleteLater()


def pick(review: Review, first: str, last: str | None = None) -> None:
    """Selects the text from `first` to the end of `last` in the text's window, as a drag of the mouse does."""
    document = review.view.document()
    cursor, end = document.find(first), document.find(last or first)
    cursor.setPosition(cursor.selectionStart())
    cursor.setPosition(end.selectionEnd(), QTextCursor.KeepAnchor)
    review.view.setTextCursor(cursor)


def corrections(review: Review) -> list[str]:
    return [entry.text() for entry in review.listed.menu().actions()]


@pytest.fixture
def reading(window, projects, tmp_path):
    """The window with the text of a.mp4 open: (the window, its text's window, the project folder, the text file)."""
    folder = tmp_path / "a.mp4.transcript"
    folder.mkdir()
    file = folder / "a.txt"
    file.write_text(TEXT, encoding="utf-8")
    projects.of["a.mp4"] = project(folder, voice("A", "Trellum", by="you"), voice("B"), text=file)
    window.add(touch(tmp_path, "a.mp4"))
    window.open_review()
    return window, window.review, folder, file


def test_words_picked_in_the_text_are_corrected_by_a_run_of_name_that_writes_it_again(reading, projects, started):
    window, review, folder, file = reading
    own = folder / "settings.toml"
    assert review.listed.text() == "Corrections (0)" and not review.listed.isEnabled()
    assert review.heard.isEnabled() and not review.apply.isEnabled() and not review.back.isEnabled()
    # A selection over two paragraphs is a passage to copy, not a form; one over two lines is
    pick(review, "ask not", "This day")
    assert review.heard.text() == ""
    pick(review, "brought", "terrible news")
    assert review.heard.text() == "brought terrible news"
    pick(review, "terrible news")
    assert review.heard.text() == "terrible news" and not review.apply.isEnabled()
    review.written.setText("  terrible   news ")  # the same form: nothing to correct
    assert not review.apply.isEnabled()
    review.written.setText("  good   news ")
    assert review.apply.isEnabled()

    QTest.keyClick(review.written, Qt.Key_Return)
    assert started[-1].command == [*runs.CORE, "name", "--events", "jsonl", "--", str(folder)] and len(started) == 1
    assert '\n"terrible news" = "good news"\n' in own.read_text(encoding="utf-8")
    assert not (folder.parent / "data/settings.toml").exists()
    # While the run writes the project, nothing else may: no second correction, no name for a voice
    assert review.done.text() == "Writing the text again..." and window.status.text() == "a.mp4: writing the text again"
    assert not [w for w in (review.heard, review.written, review.every, review.apply, review.back) if w.isEnabled()]
    assert not window.voices.table.item(1, NAME).flags() & Qt.ItemIsEditable and window.bar.isVisible()
    review.correct.emit("news", "views", False)
    assert len(started) == 1 and "views" not in own.read_text(encoding="utf-8")

    file.write_text(TEXT.replace("terrible news", "good news"), encoding="utf-8")
    projects.of["a.mp4"].spellings = {"terrible news": 1}
    started[-1].on_end(0, None)
    assert review.done.text() == '"terrible news" is now "good news", in 1 place.' and window.naming is None
    assert "good news." in review.view.toPlainText() and not window.bar.isVisible() and window.status.text() == ""
    assert review.listed.text() == "Corrections (1)" and corrections(review) == [
        "terrible news  \u2192  good news   (1 time)"]
    # The fields keep the correction: it can be taken back at once
    assert (review.heard.text(), review.written.text()) == ("terrible news", "good news")
    assert review.back.isEnabled() and review.apply.isEnabled()

    review.back.click()
    assert len(started) == 2 and "terrible news" not in own.read_text(encoding="utf-8")
    file.write_text(TEXT, encoding="utf-8")
    projects.of["a.mp4"].spellings = {}
    started[-1].on_end(0, None)
    assert review.done.text() == '"terrible news" is written as it was heard again.'
    assert "terrible news." in review.view.toPlainText() and corrections(review) == []
    assert review.listed.text() == "Corrections (0)" and not review.back.isEnabled()


def test_a_correction_for_every_video_goes_to_the_data_folders_file_and_one_of_the_list_comes_back_to_the_fields(
        reading, projects, started, tmp_path):
    window, review, folder, file = reading
    every = tmp_path / "data/settings.toml"
    review.heard.setText("Trelum")
    review.written.setText("Trellum")
    review.every.setChecked(True)
    review.apply.click()
    assert '\n"Trelum" = "Trellum"\n' in every.read_text(encoding="utf-8") and not (folder / "settings.toml").exists()
    started[-1].on_event({"event": "warning", "text": "a.txt was edited by hand: it is kept as it is"})
    started[-1].on_end(0, None)
    # Nowhere in this text: said, with what the run warned of
    assert review.done.text() == (
        'No "Trelum" was heard in this video, written just so: its text stays as it was. Capitals and accents count; '
        "a part of a word, or the name of a voice, is not corrected here. The correction is kept: take it back if it "
        "is a mistake. Warning: a.txt was edited by hand: it is kept as it is")
    assert "warning: a.txt was edited by hand: it is kept as it is" in window.log.toPlainText()
    review.heard.setText("news")
    review.written.setText("views")
    review.every.setChecked(False)
    review.apply.click()
    projects.of["a.mp4"].spellings = {"news": 2}
    started[-1].on_end(0, None)
    assert review.done.text() == '"news" is now "views", in 2 places.'
    assert corrections(review) == ["Trelum  \u2192  Trellum   (0 times)", "news  \u2192  views   (2 times)"]
    # Chosen in the list, a correction is in the fields again, with where it is written
    review.listed.menu().actions()[0].trigger()
    assert (review.heard.text(), review.written.text(), review.every.isChecked()) == ("Trelum", "Trellum", True)
    assert review.back.isEnabled()
    review.listed.menu().actions()[1].trigger()
    assert (review.heard.text(), review.written.text(), review.every.isChecked()) == ("news", "views", False)
    # Taken back with the box ticked, the first is gone for every video
    review.listed.menu().actions()[0].trigger()
    review.back.click()
    assert '"Trelum"' not in every.read_text(encoding="utf-8") and len(started) == 3
    started[-1].on_end(0, None)
    assert corrections(review) == ["news  \u2192  views   (2 times)"]
    # Another video shown: the fields are empty again
    (other,) = touch(tmp_path, "b.txt")
    projects.of["b.mp4"] = project(tmp_path / "b.mp4.transcript", voice("A"), text=other)
    window.add(touch(tmp_path, "b.mp4"))
    window.tree.setCurrentItem(window.tree.topLevelItem(1))
    assert (review.heard.text(), review.written.text(), corrections(review)) == ("", "", [])
    # A correction made for every video is in the list of the others at once: their text takes it at their next run
    window.tree.setCurrentItem(window.tree.topLevelItem(0))
    review.heard.setText("Trelum")
    review.written.setText("Trellum")
    review.every.setChecked(True)
    review.apply.click()
    started[-1].on_end(0, None)
    window.tree.setCurrentItem(window.tree.topLevelItem(1))
    assert corrections(review) == ["Trelum  \u2192  Trellum   (0 times)"]


def test_a_form_picked_that_a_correction_wrote_is_corrected_where_it_was_heard(reading, projects, started):
    window, review, folder, file = reading
    own = folder / "settings.toml"
    pick(review, "terrible news")
    review.written.setText("good news")
    review.apply.click()
    file.write_text(TEXT.replace("terrible news", "good news"), encoding="utf-8")
    projects.of["a.mp4"].spellings = {"terrible news": 1}
    started[-1].on_end(0, None)
    # The text now shows what the list wrote, and the list holds what was heard: the form picked stands for both
    pick(review, "good news")
    assert review.heard.text() == "good news" and review.back.isEnabled()
    review.written.setText("great news")
    review.apply.click()
    assert len(started) == 2
    assert [line for line in own.read_text(encoding="utf-8").splitlines() if line.endswith('= "great news"')] == [
        '"terrible news" = "great news"', '"good news" = "great news"']
    file.write_text(TEXT.replace("terrible news", "great news"), encoding="utf-8")
    started[-1].on_end(0, None)
    assert review.done.text() == '"good news" is now "great news", in 1 place.'
    assert "great news." in review.view.toPlainText()
    assert corrections(review) == ["terrible news  \u2192  great news   (1 time)",
                                   "good news  \u2192  great news   (0 times)"]
    # Two entries were written: the fields, which would name one of them, are empty
    assert (review.heard.text(), review.written.text()) == ("", "") and not review.back.isEnabled()
    # Taken back by the form the text shows: both entries go, and the text is as it was heard
    pick(review, "great news")
    assert review.back.isEnabled() and not review.apply.isEnabled()
    review.back.click()
    assert len(started) == 3 and "news" not in own.read_text(encoding="utf-8")
    file.write_text(TEXT, encoding="utf-8")
    projects.of["a.mp4"].spellings = {}
    started[-1].on_end(0, None)
    assert review.done.text() == '"great news" is written as it was heard again.'
    assert corrections(review) == [] and review.heard.text() == ""


def test_a_correction_refused_or_a_run_that_fails_is_told_under_the_text(reading, projects, started):
    window, review, folder, file = reading
    review.heard.setText("Dr")
    review.written.setText("Dr.")
    review.apply.click()
    assert started == [] and not (folder / "settings.toml").exists()
    assert review.done.text() == ('This correction cannot be kept: [spellings] "Dr" = "Dr.": the form to write may '
                                  "not end with . ? ! or \u2026: the mark after the form heard is kept as it is")
    review.written.setText("Doctor")
    review.apply.click()
    started[-1].on_end(1, "the project folder cannot be written")
    assert review.done.text() == "the project folder cannot be written"
    assert window.status.text() == "a.mp4: the text was not written again" and window.naming is None
    assert review.apply.isEnabled()


def test_no_correction_is_made_in_a_video_that_runs_or_has_no_text(window, projects, started, tmp_path):
    folder = tmp_path / "a.mp4.transcript"
    projects.of["a.mp4"] = project(folder, voice("A"), text=None)
    window.add(touch(tmp_path, "a.mp4", "b.mp4"))
    window.open_review()
    review = window.review
    assert not review.heard.isEnabled() and review.about.text() == "This video has no text file yet."
    file = tmp_path / "a.txt"
    file.write_text(TEXT, encoding="utf-8")
    projects.of["a.mp4"] = project(folder, voice("A"), text=file)
    window.tree.topLevelItem(0).setCheckState(0, Qt.Checked)
    window.transcribe()  # a.mp4 runs, b.mp4 waits
    window._show(window.videos[0])
    assert not review.heard.isEnabled()
    review.correct.emit("news", "views", False)
    assert len(started) == 1 and not (folder / "settings.toml").exists()
    # Once its own run has ended, it is corrected while the next video is transcribed: the bottom line stays that run's
    started[-1].on_end(0, None)
    assert window.running is window.videos[1] and review.heard.isEnabled() and len(started) == 2
    review.correct.emit("news", "views", False)
    assert started[-1].command == [*runs.CORE, "name", "--events", "jsonl", "--", str(folder)]
    assert window.status.text().startswith("b.mp4") and window.stop.isEnabled()
    started[-1].on_end(0, None)
    assert window.naming is None and window.running is window.videos[1] and window.bar.isVisible()
    assert review.done.text().startswith('No "news" was heard in this video')


@pytest.fixture(scope="session")
def clips(tmp_path_factory):
    """Two short videos with a picture and one recording without, made with ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg, to make the clips, is not installed")
    folder = tmp_path_factory.mktemp("clips")
    tone = ["-f", "lavfi", "-i", "sine=frequency=440:duration=1"]
    for name, picture in (("one.mp4", "testsrc"), ("two.mp4", "smptebars"), ("sound.wav", None)):
        source = ["-f", "lavfi", "-i", f"{picture}=size=160x120:rate=10:duration=1"] if picture else []
        coded = ["-c:v", "mpeg4", "-c:a", "aac", "-shortest"] if picture else []
        subprocess.run([ffmpeg, "-v", "error", "-y", *source, *tone, *coded, str(folder / name)], check=True)
    return folder


def test_the_player_shows_the_picture_of_each_video_and_a_word_for_a_recording(app, clips):
    player = Player()
    shown = []
    for name in ("one.mp4", "two.mp4", "sound.wav", "two.mp4"):
        player.load(clips / name)
        # A file is read in another thread: the page is set once it is
        assert spin(app, lambda: player.media.mediaStatus() in (player.media.MediaStatus.BufferedMedia,
                                                               player.media.MediaStatus.LoadedMedia,
                                                               player.media.MediaStatus.InvalidMedia))
        shown.append((player.pages.currentWidget() is player.picture, player.note.text()))
    # Qt tells that a file has a picture only when the one before had none: the second video says nothing
    assert [picture for picture, _ in shown] == [True, True, False, True] and shown[2][1] == "Sound only"
    assert spin(app, lambda: player.media.duration() > 0) and 900 <= player.media.duration() <= 1200
    player.load(None)
    assert player.note.text() == "" and not player.button.isEnabled()
    player.deleteLater()
