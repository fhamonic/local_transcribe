"""The window's dialogs: the agreement asked before a voice is kept, the voice library, and the profiles."""
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout, QHeaderView,
                               QInputDialog, QLabel, QListWidget, QMessageBox, QPlainTextEdit, QPushButton, QSpinBox,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from local_transcribe import library, paths, pipeline, profiles, settings
from local_transcribe_gui.timescale import clock

LANGUAGES = {"auto": "Found by listening", "fr": "French", "en": "English"}  # one the core adds shows as its code


def keep_voice(parent: QWidget, name: str) -> bool:
    """Asks before the voice of `name` is kept: the button that keeps it works once the box of the person's
    agreement is ticked."""
    box = QDialog(parent)
    box.setWindowTitle("Keep this voice?")
    box.setModal(True)
    layout = QVBoxLayout(box)
    layout.setContentsMargins(20, 18, 20, 16)
    layout.setSpacing(12)
    layout.addWidget(QLabel(f"Keep the voice of {name}?", box, objectName="big"))
    told = QLabel(
        f"A voiceprint of this voice will be kept on this computer under the name {name}. With it, the next videos "
        "name this voice by themselves.\n\n"
        "A voiceprint is biometric data: the law protects it, in the European Union the GDPR. Keep someone's voice "
        "only with their agreement.\n\n"
        "It stays on this computer. Voices... removes it at any time.", box)
    told.setWordWrap(True)
    told.setMinimumWidth(420)
    layout.addWidget(told)
    agreed = QCheckBox(f"{name} agrees, or this is my own voice", box)
    layout.addWidget(agreed)
    keep, cancel = QPushButton("Keep this voice", box, objectName="main"), QPushButton("Cancel", box)
    keep.setEnabled(False)
    agreed.toggled.connect(keep.setEnabled)
    keep.clicked.connect(box.accept)
    cancel.clicked.connect(box.reject)
    buttons = QHBoxLayout()
    buttons.addStretch(1)
    buttons.addWidget(cancel)
    buttons.addWidget(keep)
    layout.addLayout(buttons)
    cancel.setFocus()
    return box.exec() == QDialog.Accepted


class Voices(QDialog):
    """The voice library: the people whose voices are kept. Renaming and removing are quick, and run here."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Voices")
        self.resize(560, 420)
        self.changed = False  # a person was renamed or removed: the projects shown are to be read again
        self.table = QTableWidget(0, 4, self)
        self.table.setHorizontalHeaderLabels(["Name", "Samples", "Recordings", "Speech"])
        self.table.horizontalHeaderItem(0).setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        for column in (1, 2, 3):
            self.table.horizontalHeaderItem(column).setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self._selected)
        self.about = QLabel("", self, objectName="dim")
        self.about.setWordWrap(True)
        self.error = QLabel("", self, objectName="error")
        self.error.setWordWrap(True)
        self.rename = QPushButton("Rename...", self)
        self.remove = QPushButton("Remove...", self)
        close = QPushButton("Close", self)
        self.rename.clicked.connect(self._rename)
        self.remove.clicked.connect(self._remove)
        close.clicked.connect(self.accept)
        buttons = QHBoxLayout()
        buttons.addWidget(self.rename)
        buttons.addWidget(self.remove)
        buttons.addStretch(1)
        buttons.addWidget(close)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        layout.addWidget(QLabel("VOICES KEPT ON THIS COMPUTER", self, objectName="title"))
        layout.addWidget(self.about)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.error)
        layout.addLayout(buttons)
        self.fill()

    def fill(self) -> None:
        self.error.setText("")
        try:
            limit = settings.load(paths.data_dir() / settings.FILE).settings.voices.same_person_min_score
            found = library.read()
            people = library.summary(found, limit)
        except (OSError, ValueError) as e:
            people, found = [], None
            self.error.setText(str(e))
        left_out = len(found.unreadable) if found is not None else 0
        self.about.setText(
            ("The next videos name these voices by themselves. Only numbers that describe each voice are kept: no "
             "sound." if people else "No voice is kept yet. In a video's table of voices, name a voice, then tick "
             "Keep.") + (f" {left_out} file{'s' if left_out > 1 else ''} of the library cannot be read."
                         if left_out else ""))
        self.table.setRowCount(len(people))
        for row, person in enumerate(people):
            for column, text in enumerate((person.name, str(person.samples), str(person.recordings),
                                           clock(1000 * person.speech))):
                item = QTableWidgetItem(text)
                if column:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(row, column, item)
        self.table.setVisible(bool(people))
        self._selected()

    def _name(self) -> str | None:
        rows = self.table.selectionModel().selectedRows()
        return self.table.item(rows[0].row(), 0).text() if rows else None

    def _selected(self) -> None:
        self.rename.setEnabled(self._name() is not None)
        self.remove.setEnabled(self._name() is not None)

    def _run(self, change, *args) -> None:
        said = []
        try:
            change(*args, said.append)
        except (OSError, ValueError) as e:
            self.fill()
            self.error.setText(str(e))
            return
        self.changed = True
        self.fill()

    def _rename(self) -> None:
        old = self._name()
        new, ok = QInputDialog.getText(self, "Rename a voice", f"The new name of {old}:", text=old)
        if ok and new.strip() and new.strip() != old:
            self._run(pipeline.rename_person, old, new.strip())

    def _remove(self) -> None:
        name = self._name()
        asked = QMessageBox(QMessageBox.Warning, "Remove a voice", f"Remove {name} and every sample of their voice?",
                            QMessageBox.Cancel, self)
        asked.setInformativeText("There is no undoing it. The videos that name this voice keep its name in their "
                                 "files until they are named or transcribed again.")
        gone = asked.addButton("Remove", QMessageBox.DestructiveRole)
        asked.exec()
        if asked.clickedButton() is gone:
            self._run(pipeline.remove_person, name)


PROMPT_NOTE = ("Names and terms of these videos, spelt right, with commas between them. Whisper copies them. A "
               "prompt can also make Whisper skip speech: a run warns when it sees that it did.")


class Profiles(QDialog):
    """The profiles: settings for a kind of video. The form holds what is set most; a profile's file holds every
    setting, with what each does."""

    def __init__(self, parent=None, select: str | None = None):
        super().__init__(parent)
        self.setWindowTitle("Profiles")
        self.resize(760, 520)
        self.shown = None  # the profile in the form
        self.names = QListWidget(self)
        self.names.setFixedWidth(200)
        self.names.currentTextChanged.connect(self._show)
        add, self.delete = QPushButton("New...", self), QPushButton("Remove...", self)
        add.clicked.connect(self._add)
        self.delete.clicked.connect(self._delete)
        left = QVBoxLayout()
        left.addWidget(QLabel("PROFILES", self, objectName="title"))
        left.addWidget(self.names, 1)
        side = QHBoxLayout()
        side.addWidget(add)
        side.addWidget(self.delete)
        left.addLayout(side)

        self.form = QWidget(self)
        self.language, self.model = QComboBox(self.form), QComboBox(self.form)
        for value in settings.SECTIONS["transcribe"]["language"].metadata["choices"]:
            self.language.addItem(LANGUAGES.get(value, value), value)
        self.model.addItem("Chosen for this computer", "auto")
        for name in pipeline.whisper_models():
            self.model.addItem(name, name)
        self.prompt = QPlainTextEdit(self.form)
        self.prompt.setPlaceholderText("Zorblat, Quibbix, Trellum")
        self.prompt.setFixedHeight(90)
        note = QLabel(PROMPT_NOTE, self.form, objectName="dim")
        note.setWordWrap(True)
        self.speakers = QCheckBox("Find who speaks, and put the names in the subtitles and the text", self.form)
        low, high = settings.SECTIONS["subtitles"]["max_line"].metadata["range"]
        self.width = QSpinBox(self.form)
        self.width.setRange(low, high)
        self.width.setSuffix(" characters")
        self.others = QLabel("", self.form, objectName="dim")
        self.others.setWordWrap(True)
        self.file = QPushButton("Open its file", self.form)
        self.file.setToolTip("Every setting is in the file, with what it does. Save first.")
        self.file.clicked.connect(self._open_file)
        fields = QFormLayout(self.form)
        fields.setContentsMargins(0, 0, 0, 0)
        fields.setVerticalSpacing(10)
        fields.addRow("Language", self.language)
        fields.addRow("Model", self.model)
        fields.addRow("Names and terms", self.prompt)
        fields.addRow("", note)
        fields.addRow("Speakers", self.speakers)
        fields.addRow("A subtitle line", self.width)
        fields.addRow("Other settings", self.others)
        fields.addRow("", self.file)
        self.title = QLabel("", self, objectName="big")
        self.error = QLabel("", self, objectName="error")
        self.error.setWordWrap(True)
        self.error.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.save, close = QPushButton("Save", self, objectName="main"), QPushButton("Close", self)
        self.save.clicked.connect(self._save)
        close.clicked.connect(self.accept)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(close)
        buttons.addWidget(self.save)
        right = QVBoxLayout()
        right.setSpacing(12)
        right.addWidget(self.title)
        right.addWidget(self.form)
        right.addStretch(1)
        right.addWidget(self.error)
        right.addLayout(buttons)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(18)
        layout.addLayout(left)
        layout.addLayout(right, 1)
        self.fill(select)

    def fill(self, select: str | None = None) -> None:
        found = profiles.listing()
        self.names.blockSignals(True)
        self.names.clear()
        self.names.addItems([p.name for p in found])
        self.names.blockSignals(False)
        names = [p.name for p in found]
        if names:
            self.names.setCurrentRow(names.index(select) if select in names else 0)
        self._show(self.names.currentItem().text() if names else "")

    def _show(self, name: str) -> None:
        self.error.setText("")
        self.shown = next((p for p in profiles.listing() if p.name == name), None)
        usable = self.shown is not None and self.shown.error is None
        self.form.setVisible(usable)
        self.save.setEnabled(usable)
        self.delete.setEnabled(self.shown is not None)
        if self.shown is None:
            self.title.setText("No profile yet")
            self.error.setText("")
            return
        self.title.setText(self.shown.name)
        if not usable:
            self.error.setText(f"This profile's file cannot be used: {self.shown.error}")
            return
        defaults, values = settings.DEFAULTS, self.shown.values
        asked, subtitles = values.get("transcribe", {}), values.get("subtitles", {})
        self.language.setCurrentIndex(self.language.findData(asked.get("language", defaults.transcribe.language)))
        self.model.setCurrentIndex(self.model.findData(asked.get("model", defaults.transcribe.model)))
        self.prompt.setPlainText(asked.get("prompt", defaults.transcribe.prompt))
        self.speakers.setChecked(asked.get("speakers", defaults.transcribe.speakers))
        self.width.setValue(subtitles.get("max_line", defaults.subtitles.max_line))
        others = [f"{section}.{key}" for section, table in values.items() for key in table
                  if (section, key) not in self._in_form()]
        self.others.setText(f"Its file also sets {settings.listed(others)}: they stay as they are." if others else
                            "None set. The file explains each of them.")

    @staticmethod
    def _in_form() -> set[tuple[str, str]]:
        return {("transcribe", "language"), ("transcribe", "model"), ("transcribe", "prompt"),
                ("transcribe", "speakers"), ("subtitles", "max_line")}

    def values(self) -> dict[str, dict]:
        """What the form sets, over what the profile's file sets beside it. A field at its default sets nothing."""
        values = {section: dict(table) for section, table in self.shown.values.items()}
        defaults = settings.DEFAULTS
        for section, key, value, default in (
                ("transcribe", "language", self.language.currentData(), defaults.transcribe.language),
                ("transcribe", "model", self.model.currentData(), defaults.transcribe.model),
                ("transcribe", "prompt", " ".join(self.prompt.toPlainText().split()), defaults.transcribe.prompt),
                ("transcribe", "speakers", self.speakers.isChecked(), defaults.transcribe.speakers),
                ("subtitles", "max_line", self.width.value(), defaults.subtitles.max_line)):
            if value != default:
                values.setdefault(section, {})[key] = value
            else:
                values.get(section, {}).pop(key, None)
        return {section: table for section, table in values.items() if table}

    def _save(self) -> bool:
        try:
            profiles.write(self.shown.name, self.values())
        except (OSError, ValueError) as e:
            self.error.setText(str(e))
            return False
        self.fill(self.shown.name)
        self.error.setText("")
        return True

    def _add(self) -> None:
        name, ok = QInputDialog.getText(self, "New profile", "Its name, in letters, digits, - and _:")
        if not ok or not name.strip():
            return
        try:
            if any(library.key(p.name) == library.key(name.strip()) for p in profiles.listing()):
                raise ValueError(f"There is a profile {name.strip()} already.")
            path = profiles.write(name.strip(), {})
        except (OSError, ValueError) as e:
            self.error.setText(str(e))
            return
        self.fill(path.stem)

    def _delete(self) -> None:
        name = self.shown.name
        asked = QMessageBox(QMessageBox.Warning, "Remove a profile", f"Remove the profile {name}?",
                            QMessageBox.Cancel, self)
        asked.setInformativeText("Its file is deleted. The videos made with it keep their copy of its settings.")
        gone = asked.addButton("Remove", QMessageBox.DestructiveRole)
        asked.exec()
        if asked.clickedButton() is not gone:
            return
        try:
            profiles.remove(name)
        except (OSError, ValueError) as e:
            self.error.setText(str(e))
            return
        self.fill()

    def _open_file(self) -> None:
        if self.shown is not None and self.shown.path is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.shown.path)))
