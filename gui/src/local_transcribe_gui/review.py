"""The window to read the text of a video again: the text file as the core wrote it, its times to click, the
paragraph being played marked, a button that copies all of it, and a line that corrects a word or a name everywhere
in it."""
import html
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QGuiApplication, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox, QHBoxLayout, QLabel, QLineEdit, QMenu, QPushButton, QTextBrowser, QVBoxLayout, QWidget,
)

from local_transcribe import spelling
from local_transcribe_gui import theme, videos
from local_transcribe_gui.runs import clock_ms
from local_transcribe_gui.texts import counted, t


def paragraphs(text: str) -> list[tuple[int | None, str, str]]:
    """(the time of its header in ms, or None; what follows the time on the header's line, a name or nothing; its
    text) for each paragraph of a text export: the blocks that blank lines part. A block a hand wrote without a
    header keeps its lines."""
    found = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        lines = block.strip("\n").split("\n")
        if not block.strip():
            continue
        head, _, name = lines[0].partition("] ")
        ms = clock_ms(head + "]" if name or lines[0].endswith("] ") else lines[0])
        if ms is None:
            found.append((None, "", "\n".join(lines)))
        else:
            found.append((ms, name.strip(), "\n".join(lines[1:])))
    return found


def page(found: list[tuple[int | None, str, str]], colours: dict[str, str]) -> str:
    """The paragraphs as a page: each time is a link to itself, each name in its voice's colour."""
    parts = []
    for ms, name, text in found:
        body = html.escape(text).replace("\n", "<br>")
        if ms is None:
            parts.append(f"<p>{body}</p>")
            continue
        stamp = f"{ms // 3_600_000:02d}:{ms // 60_000 % 60:02d}:{ms // 1000 % 60:02d}"
        said = (f' &nbsp;<span style="color:{colours.get(name, theme.TEXT)}; font-weight:600">{html.escape(name)}'
                "</span>" if name else "")
        parts.append(f'<p><a href="#{ms}" style="color:{theme.DIM}; text-decoration:none">{stamp}</a>{said}<br>'
                     f"{body}</p>")
    return "".join(parts)


class Review(QWidget):
    seek = Signal(int)  # a time clicked, in ms
    correct = Signal(str, str, bool)  # a form of the text, how to write it, and whether in every video
    take_back = Signal(str, bool)  # a form to leave as it was heard, and whether in every video

    def __init__(self, parent=None):
        super().__init__(parent, Qt.Window)
        self.setObjectName("ground")
        self.resize(720, 760)
        self.file, self.text, self.starts, self.current = None, "", [], None
        self.corrections, self.ready = [], False  # the video's, and whether one can be made now
        self.heading = QLabel("", self, objectName="big")
        self.about = QLabel("", self, objectName="dim")
        self.view = QTextBrowser(self)
        self.view.setOpenLinks(False)
        self.view.setUndoRedoEnabled(False)
        self.view.anchorClicked.connect(lambda url: self.seek.emit(int(url.fragment() or 0)))
        self.view.document().setDocumentMargin(14)
        self.copy = QPushButton(t("review.copy"), self, objectName="main")
        self.copy.setToolTip(t("review.copy_tip"))
        self.copy.clicked.connect(self._copy)
        self.folder = QPushButton(t("review.folder"), self)
        self.folder.setToolTip(t("review.folder_tip"))
        self.folder.clicked.connect(self._open_folder)
        self.done = QLabel("", self, objectName="dim")
        self.done.setWordWrap(True)
        self.done.setTextInteractionFlags(Qt.TextSelectableByMouse)
        # Correcting a form: as the text has it, as it should be written
        self.heard = QLineEdit(self)
        self.heard.setPlaceholderText(t("spelling.heard"))
        self.heard.setToolTip(t("spelling.heard_tip"))
        self.written = QLineEdit(self)
        self.written.setPlaceholderText(t("spelling.written"))
        self.every = QCheckBox(t("spelling.every"), self)
        self.every.setToolTip(t("spelling.every_tip"))
        self.apply = QPushButton(t("spelling.apply"), self)
        self.apply.setToolTip(t("spelling.apply_tip"))
        self.back = QPushButton(t("spelling.back"), self)
        self.back.setToolTip(t("spelling.back_tip"))
        self.listed = QPushButton("", self)
        self.listed.setToolTip(t("spelling.listed_tip"))
        self.listed.setMenu(QMenu(self.listed))
        self.view.selectionChanged.connect(self._picked)
        self.heard.textChanged.connect(self._allow)
        self.written.textChanged.connect(self._allow)
        self.written.returnPressed.connect(self._apply)
        self.apply.clicked.connect(self._apply)
        self.back.clicked.connect(lambda: self.take_back.emit(spelling.form(self.heard.text()), self.every.isChecked()))
        forms = QHBoxLayout()
        forms.addWidget(QLabel(t("spelling.label"), self))
        forms.addWidget(self.heard, 1)
        forms.addWidget(QLabel("\u2192", self))
        forms.addWidget(self.written, 1)
        forms.addWidget(self.apply)
        choices = QHBoxLayout()
        choices.addWidget(self.every)
        choices.addStretch(1)
        choices.addWidget(self.back)
        choices.addWidget(self.listed)
        buttons = QHBoxLayout()
        buttons.addWidget(self.done, 1)
        buttons.addWidget(self.folder)
        buttons.addWidget(self.copy)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        layout.addWidget(self.heading)
        layout.addWidget(self.about)
        layout.addWidget(self.view, 1)
        layout.addLayout(forms)
        layout.addLayout(choices)
        layout.addLayout(buttons)
        self.show_corrections([], {}, False)

    def show_text(self, title: str, file: Path | None, colours: dict[str, str]) -> None:
        """The text `file` of the video `title`, each name in `colours` shown in its colour; None when the project
        has no text file."""
        same, at = file is not None and file == self.file, self.view.verticalScrollBar().value()
        self.file, self.current = file, None
        self.setWindowTitle(t("review.window", video=title))
        self.heading.setText(title)
        self.done.setText("")
        try:
            self.text = file.read_text(encoding="utf-8-sig") if file is not None else ""
        except (OSError, UnicodeDecodeError) as e:
            self.text = ""
            self.about.setText(t("review.unreadable", error=e))
        else:
            self.about.setText(t("review.click") if self.text else t("review.none"))
        found = paragraphs(self.text)
        self.view.setHtml(page(found, colours))
        self.copy.setEnabled(bool(self.text))
        self.folder.setEnabled(file is not None)
        # Where each paragraph with a time starts in the document, to mark the one being played
        self.starts, block = [], self.view.document().begin()
        for ms, _, _ in found:
            if ms is not None:
                self.starts.append((ms, block.position()))
            block = block.next()
        if same:  # written again after a correction: the reader stays where they were
            self.view.verticalScrollBar().setValue(at)
        else:
            self.forget()

    def forget(self) -> None:
        """Empties the fields of a correction: they name nothing of the text shown now."""
        self.heard.clear()
        self.written.clear()
        self.every.setChecked(False)

    def show_corrections(self, corrections: list[videos.Correction], times: dict[str, int], ready: bool) -> None:
        """The corrections in effect for the video, each with how many times the last run wrote it, in the menu that
        lists them; `ready` says whether one can be made now: the video has a text, and no run writes its project."""
        self.corrections, self.ready = list(corrections), ready
        menu = self.listed.menu()
        menu.clear()
        for found in corrections:
            entry = menu.addAction(counted("spelling.entry", times.get(found.heard, 0), heard=found.heard,
                                           written=found.written))
            entry.triggered.connect(lambda _=False, found=found: self._choose(found))
        self.listed.setText(t("spelling.listed", count=len(corrections)))
        self.listed.setEnabled(bool(corrections))
        self._allow()

    def say(self, text: str, failed: bool = False) -> None:
        """What became of a correction, in the line beside the buttons."""
        self.done.setText(text)
        self.done.setStyleSheet(f"color: {theme.DANGER};" if failed else "")

    def _allow(self) -> None:
        heard, written = spelling.form(self.heard.text()), spelling.form(self.written.text())
        for field in (self.heard, self.written, self.every):
            field.setEnabled(self.ready)
        self.apply.setEnabled(self.ready and bool(heard) and bool(written) and heard != written)
        # A form of the text may be one that corrections wrote: taking it back takes those back
        named = videos.heard_as(self.corrections, heard)
        self.back.setEnabled(self.ready and any(found.heard in named for found in self.corrections))

    def _picked(self) -> None:
        """Words selected in the text go to the first field: a selection within one paragraph, and no longer than a
        form of the spelling list may be, which is a passage to copy."""
        picked = self.view.textCursor().selectedText()
        if self.ready and spelling.form(picked) and len(picked) <= spelling.MAX_HEARD and "\u2029" not in picked:
            self.heard.setText(spelling.form(picked))

    def _choose(self, found: videos.Correction) -> None:
        """A correction of the list, put back in the fields to change it or to take it back where it is written."""
        self.heard.setText(found.heard)
        self.written.setText(found.written)
        self.every.setChecked(found.where == videos.EVERY)
        self.written.setFocus()

    def _apply(self) -> None:
        if self.apply.isEnabled():
            heard, written = spelling.form(self.heard.text()), spelling.form(self.written.text())
            self.heard.setText(heard)  # as the list holds them
            self.written.setText(written)
            self.correct.emit(heard, written, self.every.isChecked())

    def set_position(self, ms: int) -> None:
        """Marks the paragraph that holds the time `ms`: the last that starts at or before it."""
        place = next((k for k in range(len(self.starts) - 1, -1, -1) if self.starts[k][0] <= ms + 999), None)
        if place == self.current:
            return
        for at, marked in ((self.current, False), (place, True)):
            if at is None:
                continue
            cursor = QTextCursor(self.view.document())
            cursor.setPosition(self.starts[at][1])
            ground = cursor.blockFormat()
            ground.setBackground(QColor(theme.RAISED)) if marked else ground.clearBackground()
            cursor.setBlockFormat(ground)
        self.current = place

    def _copy(self) -> None:
        QGuiApplication.clipboard().setText(self.text)
        self.done.setText(t("review.copied"))

    def _open_folder(self) -> None:
        if self.file is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.file.parent)))
