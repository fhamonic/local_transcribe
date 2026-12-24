"""The timeline under the player: a ruler, a lane for each voice with its turns in its colour, and the playhead. A
click or a drag asks for a time; the wheel moves it, and with Ctrl zooms it."""
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QScrollBar, QToolTip, QVBoxLayout, QWidget

from local_transcribe_gui import theme
from local_transcribe_gui.texts import t
from local_transcribe_gui.timescale import Scale, clock, turn_at

HEADER, RULER, LANE, GAP = 148, 26, 24, 5  # the names' column, the ruler's height, a lane's, and between two lanes


class _Canvas(QWidget):
    def __init__(self, view: "Timeline"):
        super().__init__(view)
        self.view = view
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)

    @property
    def scale(self) -> Scale:
        return self.view.scale

    def lane_at(self, y: float) -> int | None:
        k, inside = divmod(y - RULER - GAP, LANE + GAP)
        return int(k) if 0 <= k < len(self.view.lanes) and inside < LANE else None

    def paintEvent(self, event) -> None:
        view, scale = self.view, self.scale
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(theme.PANEL))
        metrics = QFontMetrics(self.font())
        p.save()
        p.setClipRect(QRectF(HEADER, 0, scale.width, self.height()))
        p.translate(HEADER, 0)
        p.fillRect(QRectF(0, 0, scale.width, RULER), QColor(theme.GROUND))
        for ms, labelled in scale.ticks():
            x = round(scale.x(ms)) + 0.5
            p.setPen(QPen(QColor(theme.FAINT if labelled else theme.LINE), 1))
            p.drawLine(QPointF(x, RULER - (9 if labelled else 4)), QPointF(x, RULER))
            if labelled:
                p.setPen(QColor(theme.DIM))
                p.drawText(QPointF(x + 4, RULER - 10), clock(ms, tenths=scale.px_per_s > 200))
        for k, lane in enumerate(view.lanes):
            top = RULER + GAP + k * (LANE + GAP)
            dimmed = view.selected is not None and view.selected != k
            p.fillRect(QRectF(0, top, scale.width, LANE), QColor(theme.GROUND))
            colour = QColor(lane.colour)
            colour.setAlphaF(0.35 if dimmed else 1.0)
            p.setPen(Qt.NoPen)
            p.setBrush(colour)
            first, last = scale.start_ms, scale.start_ms + scale.visible_ms
            for start, end in lane.turns:
                if end < first or start > last:
                    continue
                x = scale.x(start)
                p.drawRoundedRect(QRectF(x, top + 3, max(scale.x(end) - x, 2), LANE - 6), 2.5, 2.5)
        if not view.lanes:
            p.setPen(QColor(theme.FAINT))
            p.drawText(QRectF(0, RULER, scale.width, self.height() - RULER), Qt.AlignCenter, view.hint)
        x = round(scale.x(view.position)) + 0.5
        if -8 <= x <= scale.width + 8 and scale.duration_ms > 0:
            p.setPen(QPen(QColor(theme.ACCENT), 1.5))
            p.drawLine(QPointF(x, 6), QPointF(x, self.height()))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.ACCENT))
            p.drawPolygon(QPolygonF([QPointF(x - 6, 0), QPointF(x + 6, 0), QPointF(x + 6, 6), QPointF(x, 13),
                                     QPointF(x - 6, 6)]))
        p.restore()
        # The names' column, over whatever a turn would draw under it
        p.fillRect(QRectF(0, 0, HEADER, self.height()), QColor(theme.PANEL))
        p.setPen(QColor(theme.DIM))
        p.drawText(QRectF(12, 0, HEADER - 16, RULER), Qt.AlignVCenter | Qt.AlignLeft,
                   f"{clock(view.position)} / {clock(scale.duration_ms)}" if scale.duration_ms > 0 else "")
        for k, lane in enumerate(view.lanes):
            top = RULER + GAP + k * (LANE + GAP)
            chosen = view.selected == k
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(lane.colour))
            p.drawRoundedRect(QRectF(12, top + (LANE - 10) / 2, 10, 10), 2, 2)
            p.setPen(QColor(theme.TEXT if chosen or view.selected is None else theme.DIM))
            p.drawText(QRectF(30, top, HEADER - 36, LANE), Qt.AlignVCenter | Qt.AlignLeft,
                       metrics.elidedText(lane.name, Qt.ElideRight, HEADER - 36))
        p.setPen(QPen(QColor(theme.LINE), 1))
        p.drawLine(QPointF(HEADER - 0.5, 0), QPointF(HEADER - 0.5, self.height()))
        p.end()

    def _ask(self, event) -> None:
        if self.scale.duration_ms > 0:
            self.view.seek.emit(self.scale.ms(event.position().x() - HEADER))

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton:
            return
        if event.position().x() < HEADER:
            lane = self.lane_at(event.position().y())
            if lane is not None:
                self.view.picked.emit(lane)
            return
        self.view.dragging = True
        self._ask(event)

    def mouseMoveEvent(self, event) -> None:
        if self.view.dragging:
            self._ask(event)
            return
        lane, x = self.lane_at(event.position().y()), event.position().x() - HEADER
        if lane is None or x < 0:
            QToolTip.hideText()
            return
        ms = self.scale.ms(x)
        turn = turn_at(self.view.lanes[lane].turns, ms)
        if turn is None:
            QToolTip.hideText()
            return
        start, end = self.view.lanes[lane].turns[turn]
        said = self.view.said(lane, ms)
        told = t("timeline.turn", name=self.view.lanes[lane].name, start=clock(start), end=clock(end))
        QToolTip.showText(event.globalPosition().toPoint(), told + (f"\n{said}" if said else ""), self)

    def mouseReleaseEvent(self, event) -> None:
        self.view.dragging = False

    def mouseDoubleClickEvent(self, event) -> None:
        lane, x = self.lane_at(event.position().y()), event.position().x() - HEADER
        if lane is not None and x >= 0:
            turn = turn_at(self.view.lanes[lane].turns, self.scale.ms(x))
            if turn is not None:
                self.view.listen.emit(*self.view.lanes[lane].turns[turn])

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta()
        if event.modifiers() & Qt.ControlModifier:
            self.view.set_scale(self.scale.zoomed(1.25 ** (delta.y() / 120), event.position().x() - HEADER))
        else:
            self.view.set_scale(self.scale.moved(-(delta.x() or delta.y()) * 0.6))

    def resizeEvent(self, event) -> None:
        self.view.set_scale(self.scale.resized(max(self.width() - HEADER, 1)))


class Lane:
    def __init__(self, name: str, colour: QColor, turns: list[tuple[int, int]]):
        self.name, self.colour, self.turns = name, colour, turns


class Timeline(QWidget):
    seek = Signal(int)  # a click or a drag in the ruler or the lanes asks for this time, in ms
    listen = Signal(int, int)  # a double click on a turn asks to hear it, from its start to its end
    picked = Signal(int)  # a click on a voice's name, by its place

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scale = Scale.whole(0, 1)
        self.lanes, self.sentences, self.position, self.selected, self.dragging = [], [], 0, None, False
        self.hint = t("timeline.empty")
        self.canvas = _Canvas(self)
        self.bar = QScrollBar(Qt.Horizontal, self)
        self.bar.valueChanged.connect(self._scrolled)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.bar)
        self.bar.hide()
        self._fit_height()

    def _fit_height(self) -> None:
        lanes = max(len(self.lanes), 2)
        self.canvas.setMinimumHeight(RULER + GAP + lanes * (LANE + GAP) + 4)

    def set_duration(self, ms: int) -> None:
        """A new recording: all of it in view."""
        self.position = 0
        self.set_scale(Scale.whole(max(int(ms), 0), max(self.canvas.width() - HEADER, 1)))

    def set_lanes(self, lanes: list[Lane], sentences=(), hint: str | None = None) -> None:
        """The voices, in the order of their letters, and the sentences a turn's tooltip quotes: (start, end, text,
        the voice's place or None) each. `hint` is said in place of the voices when there are none."""
        self.lanes, self.sentences = list(lanes), list(sentences)
        self.hint = t("timeline.empty") if hint is None else hint
        self.selected = None
        self._fit_height()
        self.canvas.update()

    def set_selected(self, lane: int | None) -> None:
        self.selected = lane
        self.canvas.update()

    def set_position(self, ms: int, follow: bool = False) -> None:
        """Where the player is; with `follow`, the view moves to keep it in sight, unless a drag is on."""
        self.position = ms
        if follow and not self.dragging and not self.scale.fits:
            self.set_scale(self.scale.showing(ms))
        self.canvas.update()

    def set_scale(self, scale: Scale) -> None:
        self.scale = scale
        self.bar.blockSignals(True)
        self.bar.setVisible(not scale.fits and scale.duration_ms > 0)
        self.bar.setRange(0, max(round(scale.duration_ms - scale.visible_ms), 0))
        self.bar.setPageStep(max(round(scale.visible_ms), 1))
        self.bar.setSingleStep(max(round(scale.visible_ms / 20), 1))
        self.bar.setValue(round(scale.start_ms))
        self.bar.blockSignals(False)
        self.canvas.update()

    def _scrolled(self, value: int) -> None:
        self.scale = self.scale.moved((value - self.scale.start_ms) * self.scale.px_per_s / 1000)
        self.canvas.update()

    def show_all(self) -> None:
        self.set_scale(Scale.whole(self.scale.duration_ms, self.scale.width))

    def zoom(self, factor: float) -> None:
        """Closer or further around the playhead when it is in view, else around the middle."""
        x = self.scale.x(self.position)
        self.set_scale(self.scale.zoomed(factor, x if 0 <= x <= self.scale.width else self.scale.width / 2))

    def said(self, lane: int, ms: float) -> str:
        """What the voice of `lane` says at `ms`, cut to a few words; empty when no sentence of it is there."""
        text = next((t for start, end, t, who in self.sentences if who == lane and start <= ms <= end), "")
        return text if len(text) <= 140 else text[:137].rstrip() + "..."
