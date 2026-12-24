"""The window to read the text of a video again: the text file as the core wrote it, its times to click, the
paragraph being played marked, and a button that copies all of it."""
import html
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QGuiApplication, QTextCursor
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QTextBrowser, QVBoxLayout, QWidget

from local_transcribe_gui import theme
from local_transcribe_gui.runs import clock_ms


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

    def __init__(self, parent=None):
        super().__init__(parent, Qt.Window)
        self.setObjectName("ground")
        self.resize(720, 760)
        self.file, self.text, self.starts, self.current = None, "", [], None
        self.heading = QLabel("", self, objectName="big")
        self.about = QLabel("", self, objectName="dim")
        self.view = QTextBrowser(self)
        self.view.setOpenLinks(False)
        self.view.setUndoRedoEnabled(False)
        self.view.anchorClicked.connect(lambda url: self.seek.emit(int(url.fragment() or 0)))
        self.view.document().setDocumentMargin(14)
        self.copy = QPushButton("Copy the text", self, objectName="main")
        self.copy.setToolTip("Copies all of it, to paste it elsewhere")
        self.copy.clicked.connect(self._copy)
        self.folder = QPushButton("Open the folder", self)
        self.folder.setToolTip("The folder with the subtitles and the text files")
        self.folder.clicked.connect(self._open_folder)
        self.done = QLabel("", self, objectName="dim")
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
        layout.addLayout(buttons)

    def show_text(self, title: str, file: Path | None, colours: dict[str, str]) -> None:
        """The text `file` of the video `title`, each name in `colours` shown in its colour; None when the project
        has no text file."""
        self.file, self.current = file, None
        self.setWindowTitle(f"{title} - text")
        self.heading.setText(title)
        self.done.setText("")
        try:
            self.text = file.read_text(encoding="utf-8-sig") if file is not None else ""
        except (OSError, UnicodeDecodeError) as e:
            self.text = ""
            self.about.setText(f"The text file cannot be read: {e}")
        else:
            self.about.setText("Click a time to hear the video from there." if self.text else
                               "This video has no text file yet.")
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
        self.done.setText("Copied.")

    def _open_folder(self) -> None:
        if self.file is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.file.parent)))
