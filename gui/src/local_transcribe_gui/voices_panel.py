"""The voices of the video shown: a table that gives each colour of the timeline its name, with what naming asks
about them above it. A name typed, a question answered or a tick to keep a voice is a change the window runs."""
from PySide6.QtCore import QEvent, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QPushButton, QStyle,
                               QStyledItemDelegate, QStyleOptionViewItem, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from local_transcribe_gui import theme
from local_transcribe_gui.texts import t
from local_transcribe_gui.timescale import clock

NAME, SPEECH, WORDS, KEEP, HEAR = range(5)


def chip(colour: QColor, size: int = 12) -> QPixmap:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(colour)
    p.drawRoundedRect(0, 0, size, size, 3, 3)
    p.end()
    return pixmap


def chip_icon(colour: QColor) -> QIcon:
    """The chip as an item's icon, the same in a selected row: Qt tints an icon that has no picture of its own for
    one."""
    icon, pixmap = QIcon(), chip(colour)
    for mode in (QIcon.Normal, QIcon.Selected, QIcon.Active, QIcon.Disabled):
        icon.addPixmap(pixmap, mode)
    return icon


class CentredBox(QStyledItemDelegate):
    """Draws the box to tick of a cell that holds nothing else in the middle of the cell, under its column's name:
    Qt puts it at the left. A click counts on the box where it is drawn."""

    def box(self, option: QStyleOptionViewItem) -> QRect:
        """Where the box is drawn in the cell that `option` describes."""
        cell = QStyleOptionViewItem(option)
        cell.features |= QStyleOptionViewItem.HasCheckIndicator  # the style gives no size to a box that is not there
        size = cell.widget.style().subElementRect(QStyle.SE_ItemViewItemCheckIndicator, cell, cell.widget).size()
        return QStyle.alignedRect(option.direction, Qt.AlignCenter, size, option.rect)

    def paint(self, painter, option, index):
        cell = QStyleOptionViewItem(option)
        self.initStyleOption(cell, index)
        style = cell.widget.style()
        ticked = cell.checkState == Qt.Checked
        # The cell's ground, without the box. A cell that cannot be ticked is not selected with its row, which
        # would leave a hole in the row's band: it takes the ground of the row
        ground = QStyleOptionViewItem(cell)
        ground.features &= ~QStyleOptionViewItem.HasCheckIndicator
        if cell.widget.selectionModel().isRowSelected(index.row(), index.parent()):
            ground.state |= QStyle.State_Selected | QStyle.State_Enabled
        style.drawControl(QStyle.CE_ItemViewItem, ground, painter, cell.widget)
        cell.rect = self.box(option)
        cell.state &= ~(QStyle.State_HasFocus | QStyle.State_On | QStyle.State_Off)
        cell.state |= QStyle.State_On if ticked else QStyle.State_Off
        style.drawPrimitive(QStyle.PE_IndicatorItemViewItemCheck, cell, painter, cell.widget)

    def editorEvent(self, event, model, option, index):
        flags = index.flags()
        if not (flags & Qt.ItemIsUserCheckable and flags & Qt.ItemIsEnabled):
            return False
        if event.type() in (QEvent.MouseButtonRelease, QEvent.MouseButtonDblClick):
            if event.button() != Qt.LeftButton or not self.box(option).contains(event.position().toPoint()):
                return False
            if event.type() == QEvent.MouseButtonDblClick:
                return True  # its two clicks have each ticked or unticked the box
        elif event.type() != QEvent.KeyPress or event.key() not in (Qt.Key_Space, Qt.Key_Select):
            return False
        ticked = Qt.CheckState(index.data(Qt.CheckStateRole)) == Qt.Checked
        return model.setData(index, Qt.Unchecked if ticked else Qt.Checked, Qt.CheckStateRole)


def question(ask: dict, letter: str) -> str:
    """What naming asks about the voice `letter`, in words."""
    names = [str(n) for n in ask.get("names") or []]
    if len(names) == 2:
        return t("voices.ask_two", letter=letter, first=names[0], second=names[1])
    return t("voices.ask_too" if ask.get("too") else "voices.ask_one", letter=letter, name=names[0]) if names else ""


class VoicesPanel(QWidget):
    named = Signal(int, str)  # the voice at this place gets this name; an empty one gives it back to naming by voice
    refused = Signal(int, str)  # the voice at this place is not this person
    kept = Signal(int)  # the voice at this place is to be kept in the voice library
    heard = Signal(int)  # the voice at this place is to be heard
    chosen = Signal(object)  # the place of the row selected, or None

    def __init__(self, parent=None):
        super().__init__(parent)
        self.speakers, self.filling = [], False
        self.title = QLabel(t("voices.title"), self, objectName="title")
        self.hint = QLabel("", self, objectName="dim")
        self.hint.setWordWrap(True)
        self.questions = QVBoxLayout()
        self.questions.setSpacing(4)
        self.table = QTableWidget(0, 5, self)
        self.table.setHorizontalHeaderLabels([t("voices.name"), t("voices.speech"), t("voices.words"),
                                              t("voices.keep"), ""])
        self.table.horizontalHeaderItem(KEEP).setToolTip(t("voices.keep_header_tip"))
        self.table.horizontalHeaderItem(NAME).setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        for column in (SPEECH, WORDS):
            self.table.horizontalHeaderItem(column).setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
                                   | QAbstractItemView.SelectedClicked)
        self.table.setIconSize(QSize(12, 12))
        self.table.setItemDelegateForColumn(KEEP, CentredBox(self.table))
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(NAME, QHeaderView.Stretch)
        for column in (SPEECH, WORDS, KEEP, HEAR):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        header.setHighlightSections(False)
        self.table.itemChanged.connect(self._changed)
        self.table.itemSelectionChanged.connect(self._selected)
        self.warnings = QLabel("", self, objectName="warning")
        self.warnings.setWordWrap(True)
        self.warnings.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)
        layout.addWidget(self.title)
        layout.addWidget(self.hint)
        layout.addLayout(self.questions)
        layout.addWidget(self.table, 100)
        layout.addWidget(self.warnings)
        layout.addStretch(1)  # takes the room of a table that is not shown
        self.show_speakers([], "")

    def show_speakers(self, speakers: list, hint: str, warnings: list[str] = (), busy: bool = False) -> None:
        """The voices of a project (pipeline.open_project()'s speakers), or none, with `hint` saying why; while
        `busy`, nothing can be changed."""
        self.speakers, self.filling = list(speakers), True
        while self.questions.count():
            self.questions.takeAt(0).widget().deleteLater()
        self.hint.setText(hint)
        self.hint.setVisible(bool(hint))
        self.table.setVisible(bool(speakers))
        self.table.setRowCount(len(speakers))
        total = sum(s.seconds for s in speakers) or 1
        for row, s in enumerate(speakers):
            name = QTableWidgetItem(chip_icon(theme.voice(row)), s.name)
            name.setToolTip(t("voices.by_voice") if s.by == "voice" else
                            t("voices.unnamed_tip") if s.by is None else t("voices.by_you"))
            if s.by is None:
                name.setForeground(QColor(theme.DIM))
            speech = QTableWidgetItem(t("voices.speech_cell", time=clock(1000 * s.seconds),
                                        share=f"{100 * s.seconds / total:.0f}"))
            speech.setToolTip(t("voices.speech_tip"))
            words = QTableWidgetItem(str(s.words))
            keep = QTableWidgetItem()
            if s.sample_of is not None:
                keep.setCheckState(Qt.Checked)
                keep.setToolTip(t("voices.kept_tip", name=s.sample_of))
                keep.setFlags(Qt.ItemIsSelectable)
            else:
                keep.setCheckState(Qt.Unchecked)
                keep.setToolTip(t("voices.keep_tip") if s.by is not None else t("voices.needs_name"))
                keep.setFlags((Qt.ItemIsSelectable | Qt.ItemIsEnabled | Qt.ItemIsUserCheckable) if s.by is not None
                              and not busy else Qt.ItemIsSelectable)
            for column, item in ((NAME, name), (SPEECH, speech), (WORDS, words), (KEEP, keep)):
                if column != KEEP:
                    editable = Qt.ItemIsEditable if column == NAME and not busy else Qt.NoItemFlags
                    item.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled | editable)
                if column in (SPEECH, WORDS):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    item.setForeground(QColor(theme.DIM))
                self.table.setItem(row, column, item)
            hear = QPushButton(self.table)
            hear.setObjectName("flat")
            hear.setIcon(theme.play_icon(theme.DIM, 14))
            hear.setToolTip(t("voices.hear_tip"))
            hear.setEnabled(bool(s.turns))
            hear.clicked.connect(lambda _=False, place=row: self.heard.emit(place))
            self.table.setCellWidget(row, HEAR, hear)
            if s.ask is not None and (asked := question(s.ask, s.letter)):
                self.questions.addWidget(self._question(row, s, asked, busy))
        self.table.resizeRowsToContents()
        self.warnings.setText("\n".join(t("voices.warning", text=w) for w in warnings))
        self.warnings.setVisible(bool(warnings))
        self.filling = False

    def _question(self, place: int, speaker, asked: str, busy: bool) -> QWidget:
        box = QWidget(self)
        box.setObjectName("panel")
        row = QHBoxLayout(box)
        row.setContentsMargins(8, 6, 8, 6)
        label = QLabel(asked, box)
        mark = QLabel(box)
        mark.setPixmap(chip(theme.voice(place)))
        row.addWidget(mark)
        row.addWidget(label, 1)
        names = [str(n) for n in speaker.ask.get("names") or []]
        for name in (names if len(names) == 2 else []):
            button = QPushButton(name, box)
            button.clicked.connect(lambda _=False, n=name: self.named.emit(place, n))
            row.addWidget(button)
        if len(names) != 2:
            yes, no = QPushButton(t("voices.yes"), box), QPushButton(t("voices.no"), box)
            yes.clicked.connect(lambda: self.named.emit(place, names[0]))
            no.clicked.connect(lambda: self.refused.emit(place, names[0]))
            row.addWidget(yes)
            row.addWidget(no)
        for button in box.findChildren(QPushButton):
            button.setEnabled(not busy)
        return box

    def _changed(self, item: QTableWidgetItem) -> None:
        if self.filling:
            return
        place = item.row()
        speaker = self.speakers[place]
        if item.column() == NAME:
            text = " ".join(item.text().split())
            if text != speaker.name:
                self.named.emit(place, text)
            else:  # the spaces typed around it, or nothing: as it was
                self.filling = True
                item.setText(speaker.name)
                self.filling = False
        elif item.column() == KEEP and item.checkState() == Qt.Checked and speaker.sample_of is None:
            self.kept.emit(place)

    def untick(self, place: int) -> None:
        """Takes back a tick the user gave up, or that was refused."""
        self.filling = True
        self.table.item(place, KEEP).setCheckState(Qt.Unchecked)
        self.filling = False

    def _selected(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        self.chosen.emit(rows[0].row() if rows else None)

    def select(self, place: int) -> None:
        self.table.selectRow(place)
