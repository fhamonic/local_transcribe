"""The window's look: one dark ground, one accent, a colour for each voice, and the few icons, painted."""
from PySide6.QtCore import QPointF, QRectF, Qt, QTemporaryDir
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QApplication

GROUND, PANEL, RAISED, LINE = "#0F1115", "#171A20", "#20242D", "#2C323D"
TEXT, DIM, FAINT = "#E6E8EC", "#9AA3B2", "#5E6675"
ACCENT, ON_ACCENT = "#FFD84A", "#15171C"
WARNING, DANGER = "#FFB454", "#FF7A7A"
# One for each voice, in the order of their letters; nemo-speech finds eight at most. None is near the accent
VOICES = ("#7CBCFF", "#FF9B5E", "#B9A2FF", "#6FD39A", "#FF8FB8", "#5FD4D0", "#C9B458", "#FF7A7A")


def voice(index: int) -> QColor:
    return QColor(VOICES[index % len(VOICES)])


STYLE = f"""
QWidget {{ color: {TEXT}; font-size: 13px; }}
QMainWindow, QDialog, #ground {{ background: {GROUND}; }}
#panel {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px; }}
QLabel#title {{ font-size: 12px; font-weight: 600; color: {DIM}; letter-spacing: 1px; }}
QLabel#dim {{ color: {DIM}; }}
QLabel#big {{ font-size: 20px; font-weight: 600; }}
QLabel#warning {{ color: {WARNING}; }}
QLabel#error {{ color: {DANGER}; }}
QPushButton {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 6px; padding: 6px 12px; }}
QPushButton:hover {{ border-color: {FAINT}; }}
QPushButton:pressed {{ background: {LINE}; }}
QPushButton:disabled {{ color: {FAINT}; }}
QPushButton:focus {{ border-color: {DIM}; }}
QPushButton#main {{ background: {ACCENT}; color: {ON_ACCENT}; border-color: {ACCENT}; font-weight: 600;
                    padding: 6px 18px; }}
QPushButton#main:disabled {{ background: {RAISED}; color: {FAINT}; border-color: {LINE}; }}
QPushButton#flat {{ background: transparent; border-color: transparent; padding: 4px 8px; }}
QPushButton#flat:hover {{ background: {RAISED}; }}
QComboBox, QLineEdit, QSpinBox, QPlainTextEdit, QTextBrowser, QListWidget, QTableWidget {{
    background: {GROUND}; border: 1px solid {LINE}; border-radius: 6px; padding: 4px 6px;
    selection-background-color: {LINE}; selection-color: {TEXT}; }}
QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QPlainTextEdit:focus {{ border-color: {DIM}; }}
QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled {{ color: {FAINT}; }}
QComboBox QAbstractItemView {{ background: {PANEL}; border: 1px solid {LINE}; selection-background-color: {LINE}; }}
QListWidget, QTableWidget {{ padding: 2px; outline: none; }}
QListWidget::item {{ padding: 5px 4px; border-radius: 4px; }}
QListWidget::item:selected, QTableWidget::item:selected {{ background: {RAISED}; color: {TEXT}; }}
QTableWidget {{ gridline-color: transparent; }}
QHeaderView::section {{ background: {GROUND}; color: {DIM}; border: none; border-bottom: 1px solid {LINE};
                        padding: 4px 6px; font-size: 12px; }}
QTableCornerButton::section {{ background: {GROUND}; border: none; }}
QProgressBar {{ background: {GROUND}; border: 1px solid {LINE}; border-radius: 5px; height: 10px; text-align: center;
                color: transparent; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QSplitter::handle {{ background: {GROUND}; }}
QScrollBar:horizontal {{ background: {GROUND}; height: 10px; }}
QScrollBar:vertical {{ background: {GROUND}; width: 10px; }}
QScrollBar::handle {{ background: {LINE}; border-radius: 4px; min-width: 24px; min-height: 24px; }}
QScrollBar::handle:hover {{ background: {FAINT}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
    background: none; border: none; width: 0; height: 0; }}
QSlider::groove:horizontal {{ background: {LINE}; height: 4px; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {TEXT}; width: 12px; margin: -4px 0; border-radius: 6px; }}
QSlider::sub-page:horizontal {{ background: {DIM}; border-radius: 2px; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; padding: 4px 6px; }}
QTreeWidget {{ background: {PANEL}; border: none; outline: none; }}
QTreeWidget::item {{ padding: 5px 2px; }}
QTreeWidget::item:selected {{ background: {RAISED}; color: {TEXT}; }}
QCheckBox::indicator, QTreeWidget::indicator, QTableWidget::indicator {{
    width: 14px; height: 14px; border: 1px solid {FAINT}; border-radius: 3px; background: {GROUND}; }}
QCheckBox::indicator:checked, QTreeWidget::indicator:checked, QTableWidget::indicator:checked {{
    background: {ACCENT}; border-color: {ACCENT}; image: url(%TICK%); }}
QCheckBox::indicator:disabled, QTreeWidget::indicator:disabled, QTableWidget::indicator:disabled {{
    border-color: {LINE}; }}
QCheckBox::indicator:checked:disabled, QTreeWidget::indicator:checked:disabled,
QTableWidget::indicator:checked:disabled {{ background: {FAINT}; border-color: {FAINT}; }}
QSpinBox::up-button, QSpinBox::down-button {{ background: transparent; border: none; width: 18px; }}
QSpinBox::up-arrow {{ image: url(%UP%); width: 8px; height: 8px; }}
QSpinBox::down-arrow {{ image: url(%DOWN%); width: 8px; height: 8px; }}
QMessageBox {{ background: {PANEL}; }}
"""


def _pictures() -> dict[str, str]:
    """The tick of a ticked box and the arrows of a spin box, painted into files of the session: a style sheet takes
    a picture by its path. The path of each, by the mark that stands for it in STYLE."""
    folder = QTemporaryDir()
    folder.setAutoRemove(False)  # removed when the app ends: the style reads them as long as it runs
    _kept.append(folder)

    def painted(name: str, size: int, colour: str, width: float, points: list[tuple[float, float]]) -> str:
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        stroke = QPen(QColor(colour), width)
        stroke.setCapStyle(Qt.RoundCap)
        stroke.setJoinStyle(Qt.RoundJoin)
        painter.setPen(stroke)
        painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in points]))
        painter.end()
        path = f"{folder.path()}/{name}.png"
        pixmap.save(path)
        return path.replace("\\", "/")

    return {"%TICK%": painted("tick", 28, ON_ACCENT, 4.2, [(6.5, 14.5), (12, 20), (21.5, 8.5)]),
            "%UP%": painted("up", 16, DIM, 2.4, [(3, 10.5), (8, 5.5), (13, 10.5)]),
            "%DOWN%": painted("down", 16, DIM, 2.4, [(3, 5.5), (8, 10.5), (13, 5.5)])}


_kept = []


def apply(app: QApplication) -> None:
    app.setStyle("Fusion")
    app.aboutToQuit.connect(lambda: [folder.remove() for folder in _kept])
    palette = QPalette()
    for role, colour in ((QPalette.Window, GROUND), (QPalette.WindowText, TEXT), (QPalette.Base, GROUND),
                         (QPalette.AlternateBase, PANEL), (QPalette.Text, TEXT), (QPalette.Button, RAISED),
                         (QPalette.ButtonText, TEXT), (QPalette.ToolTipBase, RAISED), (QPalette.ToolTipText, TEXT),
                         (QPalette.Highlight, LINE), (QPalette.HighlightedText, TEXT),
                         (QPalette.PlaceholderText, FAINT), (QPalette.Link, ACCENT)):
        palette.setColor(role, QColor(colour))
    for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
        palette.setColor(QPalette.Disabled, role, QColor(FAINT))
    app.setPalette(palette)
    style = STYLE
    for mark, path in _pictures().items():
        style = style.replace(mark, path)
    app.setStyleSheet(style)


def _painted(size: int, colour: str, draw) -> QIcon:
    icon = QIcon()
    for scale in (1, 2):  # the second for a screen of twice the points
        pixmap = QPixmap(size * scale, size * scale)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.scale(scale, scale)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(colour))
        draw(painter, size)
        painter.end()
        pixmap.setDevicePixelRatio(scale)
        icon.addPixmap(pixmap)
    return icon


def play_icon(colour: str = TEXT, size: int = 16) -> QIcon:
    return _painted(size, colour, lambda p, s: p.drawPolygon(QPolygonF(
        [QPointF(0.26 * s, 0.14 * s), QPointF(0.86 * s, 0.5 * s), QPointF(0.26 * s, 0.86 * s)])))


def pause_icon(colour: str = TEXT, size: int = 16) -> QIcon:
    def bars(p: QPainter, s: int) -> None:
        for x in (0.22, 0.58):
            p.drawRoundedRect(QRectF(x * s, 0.16 * s, 0.2 * s, 0.68 * s), 1.5, 1.5)
    return _painted(size, colour, bars)
