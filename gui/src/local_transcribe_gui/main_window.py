"""The window: the videos opened on the left, each with a tick; the player, the voices and the timeline of the one
shown; the profile and the button that transcribes the ticked ones; and at the bottom, what runs."""
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QBrush, QColor, QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel, QMainWindow,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSplitter, QStackedWidget,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from local_transcribe import profiles
from local_transcribe_gui import dialogs, runs, theme, videos, window_settings
from local_transcribe_gui.player import Player
from local_transcribe_gui.review import Review
from local_transcribe_gui.texts import counted, t
from local_transcribe_gui.timeline import Lane, Timeline
from local_transcribe_gui.timescale import longest
from local_transcribe_gui.voices_panel import VoicesPanel

APP = "local-transcribe"  # the program's name, the same in every language
RUNNING, WAITING = "running", "waiting"  # two states of a video that the window adds to those of videos.status()


class _Bridge(QObject):
    """Carries a run's events from the thread that reads them to the window's."""
    event = Signal(object)
    ended = Signal(int, object)


def panel(*widgets, margins=(0, 0, 0, 0)) -> QFrame:
    frame = QFrame(objectName="panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(*margins)
    layout.setSpacing(0)
    for widget in widgets:
        layout.addWidget(widget, 1 if widget is widgets[0] else 0)
    return frame


class MainWindow(QMainWindow):
    def __init__(self, settings: window_settings.WindowSettings | None = None, problem: str = ""):
        """`settings` are window.toml's (the package's by default); `problem` says why the user's file is not used,
        when it is not."""
        super().__init__()
        self.settings = settings or window_settings.defaults()
        self.setWindowTitle(APP)
        self.resize(1360, 860)
        self.setAcceptDrops(True)
        self.videos, self.current = [], None
        self.queue, self.running, self.run, self.count, self.failures = [], None, None, (0, 0), []
        self.naming = None  # (the video, its run, what was asked) while a voice is being named
        self.review = None
        self.filling = False

        # Nothing opened yet
        self.empty = QWidget(objectName="ground")
        hello = QVBoxLayout()
        hello.setSpacing(14)
        big = QLabel(t("start.drop"), objectName="big")
        small = QLabel(t("start.about"), objectName="dim")
        for label in (big, small):
            label.setAlignment(Qt.AlignCenter)
            hello.addWidget(label)
        buttons = QHBoxLayout()
        buttons.setAlignment(Qt.AlignCenter)
        for text, slot, main in ((t("start.open_videos"), self.open_files, True),
                                 (t("start.open_folder"), self.open_folder, False)):
            button = QPushButton(text, objectName="main" if main else "")
            button.clicked.connect(slot)
            buttons.addWidget(button)
        hello.addLayout(buttons)
        self.problem = QLabel(problem, objectName="error")
        self.problem.setWordWrap(True)
        self.problem.setTextInteractionFlags(Qt.TextSelectableByMouse)
        foot = QHBoxLayout()
        foot.addWidget(self.problem, 1)
        foot.addWidget(self._settings_button())
        first = QVBoxLayout(self.empty)
        first.setContentsMargins(16, 10, 12, 8)
        first.addStretch(1)
        first.addLayout(hello)
        first.addStretch(1)
        first.addLayout(foot)

        # The videos
        self.tree = QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderHidden(True)
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tree.header().setStretchLastSection(False)
        self.tree.currentItemChanged.connect(lambda item, _: self._shown(item))
        self.tree.itemChanged.connect(self._ticked)
        add_files, add_folder = QPushButton(t("videos.add_videos")), QPushButton(t("videos.add_folder"))
        add_files.setToolTip(t("videos.add_videos_tip"))
        add_folder.setToolTip(t("videos.add_folder_tip"))
        add_files.clicked.connect(self.open_files)
        add_folder.clicked.connect(self.open_folder)
        self.take_out = QPushButton(t("videos.take_out"), objectName="flat")
        self.take_out.setToolTip(t("videos.take_out_tip"))
        self.take_out.clicked.connect(self._take_out)
        every, none = QPushButton(t("videos.all"), objectName="flat"), QPushButton(t("videos.none"), objectName="flat")
        every.setToolTip(t("videos.all_tip"))
        none.setToolTip(t("videos.none_tip"))
        every.clicked.connect(lambda: self._tick_all(True))
        none.clicked.connect(lambda: self._tick_all(False))
        self.ticks = (every, none)
        head = QHBoxLayout()
        head.setContentsMargins(12, 8, 6, 4)
        head.setSpacing(2)
        head.addWidget(QLabel(t("videos.title"), objectName="title"), 1)
        head.addWidget(every)
        head.addWidget(none)
        below = QHBoxLayout()
        below.setContentsMargins(8, 6, 8, 8)
        below.setSpacing(8)
        below.addWidget(add_files)
        below.addWidget(add_folder)
        below.addStretch(1)
        below.addWidget(self.take_out)
        left = QFrame(objectName="panel")
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addLayout(head)
        column.addWidget(self.tree, 1)
        column.addLayout(below)

        # The video shown
        self.player = Player()
        self.voices = VoicesPanel()
        self.read = QPushButton(t("shown.read"))
        self.read.setToolTip(t("shown.read_tip"))
        self.read.clicked.connect(self.open_review)
        self.folder = QPushButton(t("shown.folder"))
        self.folder.setToolTip(t("shown.folder_tip"))
        self.folder.clicked.connect(self._open_folder)
        self.library = QPushButton(t("shown.library"))
        self.library.setToolTip(t("shown.library_tip"))
        self.library.clicked.connect(self.open_voices)
        actions = QHBoxLayout()
        actions.setContentsMargins(12, 0, 12, 12)
        actions.setSpacing(8)
        actions.addWidget(self.read)
        actions.addWidget(self.folder)
        actions.addStretch(1)
        actions.addWidget(self.library)
        right = QFrame(objectName="panel")
        side = QVBoxLayout(right)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(0)
        side.addWidget(self.voices, 1)
        side.addLayout(actions)
        right.setMinimumWidth(380)
        self.timeline = Timeline()
        closer, further, whole = (QPushButton(text, objectName="flat") for text in ("+", "-", t("timeline.all")))
        closer.setToolTip(t("timeline.closer_tip"))
        further.setToolTip(t("timeline.further_tip"))
        whole.setToolTip(t("timeline.all_tip"))
        closer.clicked.connect(lambda: self.timeline.zoom(1.6))
        further.clicked.connect(lambda: self.timeline.zoom(1 / 1.6))
        whole.clicked.connect(self.timeline.show_all)
        strip = QHBoxLayout()
        strip.setContentsMargins(12, 6, 6, 2)
        strip.setSpacing(2)
        strip.addWidget(QLabel(t("timeline.title"), objectName="title"), 1)
        for button in (further, closer, whole):
            strip.addWidget(button)
        lower = QFrame(objectName="panel")
        rows = QVBoxLayout(lower)
        rows.setContentsMargins(1, 0, 1, 1)
        rows.setSpacing(0)
        rows.addLayout(strip)
        rows.addWidget(self.timeline, 1)
        upper = QSplitter(Qt.Horizontal)
        upper.addWidget(panel(self.player, margins=(1, 1, 1, 1)))
        upper.addWidget(right)
        upper.setStretchFactor(0, 3)
        upper.setStretchFactor(1, 2)
        middle = QSplitter(Qt.Vertical)
        middle.addWidget(upper)
        middle.addWidget(lower)
        middle.setStretchFactor(0, 1)
        middle.setStretchFactor(1, 0)
        across = QSplitter(Qt.Horizontal)
        across.addWidget(left)
        across.addWidget(middle)
        across.setStretchFactor(0, 0)
        across.setStretchFactor(1, 1)
        across.setSizes([300, 1060])
        for splitter in (upper, middle, across):
            splitter.setHandleWidth(8)
            splitter.setChildrenCollapsible(False)

        # What to run, and with which settings
        self.profile = QComboBox()
        self.profile.setMinimumWidth(190)
        self.profile.setPlaceholderText(t("profile.several"))
        self.profile.setToolTip(t("profile.tip"))
        self.profile.activated.connect(self._profile_chosen)
        self.edit = QPushButton(t("profile.edit"))
        self.edit.setToolTip(t("profile.edit_tip"))
        self.edit.clicked.connect(self.open_profiles)
        self.start = QPushButton(t("transcribe.button"), objectName="main")
        self.start.clicked.connect(self.transcribe)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(QLabel(APP, objectName="big"))
        top.addStretch(1)
        top.addWidget(QLabel(t("profile.label"), objectName="dim"))
        top.addWidget(self.profile)
        top.addWidget(self.edit)
        top.addSpacing(12)
        top.addWidget(self.start)

        # What runs
        self.status = QLabel("")
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.bar = QProgressBar()
        self.bar.setFixedWidth(260)
        self.bar.setTextVisible(False)
        self.stop = QPushButton(t("run.stop"))
        self.stop.setToolTip(t("run.stop_tip"))
        self.stop.clicked.connect(self.stop_run)
        self.details = QPushButton(t("run.details"), objectName="flat")
        self.details.setCheckable(True)
        self.details.setToolTip(t("run.details_tip"))
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setFixedHeight(150)
        self.log.hide()
        self.details.toggled.connect(self.log.setVisible)
        bottom = QHBoxLayout()
        bottom.setContentsMargins(4, 0, 0, 0)
        bottom.addWidget(self.status, 1)
        bottom.addWidget(self.bar)
        bottom.addWidget(self.stop)
        bottom.addWidget(self._settings_button())
        bottom.addWidget(self.details)

        self.work = QWidget(objectName="ground")
        page = QVBoxLayout(self.work)
        page.setContentsMargins(12, 10, 12, 8)
        page.setSpacing(10)
        page.addLayout(top)
        page.addWidget(across, 1)
        page.addWidget(self.log)
        page.addLayout(bottom)
        self.pages = QStackedWidget()
        self.pages.addWidget(self.empty)
        self.pages.addWidget(self.work)
        self.setCentralWidget(self.pages)

        self.player.moved.connect(self._moved)
        self.player.length.connect(self._length)
        self.timeline.seek.connect(self.player.seek)
        self.timeline.listen.connect(self.player.listen)
        self.timeline.picked.connect(self.voices.select)
        self.voices.chosen.connect(self.timeline.set_selected)
        self.voices.heard.connect(self._hear)
        self.voices.named.connect(self._name)
        self.voices.refused.connect(self._refuse)
        self.voices.kept.connect(self._keep)
        step = round(1000 * self.settings.step_s)
        for keys, slot in ((Qt.Key_Space, self.player.toggle), (Qt.Key_Left, lambda: self.player.step(-step)),
                           (Qt.Key_Right, lambda: self.player.step(step))):
            QShortcut(QKeySequence(keys), self.work, slot)
        self._fill_profiles()
        self._refresh()
        if problem:
            self._say(problem, True)

    def _complain(self, text: str) -> None:
        """Says what went wrong where it is read on either page: under the first one, and in the bar of the other."""
        self.problem.setText(text)
        self._say(text, True)

    def _settings_button(self) -> QPushButton:
        button = QPushButton(t("settings.button"), objectName="flat")
        button.setToolTip(t("settings.tip"))
        button.clicked.connect(self.open_settings)
        return button

    def open_settings(self) -> None:
        """Opens the window's settings file in the program the system has for it, written first when there is none.
        A system that has no program for it is told where the file is."""
        try:
            file = window_settings.create()
        except OSError as e:
            self._complain(t("settings.not_created", error=e))
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(file))):
            self._complain(t("settings.not_opened", file=file))

    # Opening videos

    def open_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, t("videos.choose_videos"))
        self.add([Path(p) for p in paths])

    def open_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, t("videos.choose_folder"))
        if folder:
            self.add([Path(folder)])

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls() and any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        self.add([Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()])
        event.acceptProposedAction()

    def add(self, paths: list[Path]) -> None:
        """Adds the videos of `paths`, files or folders, and shows the first of them."""
        found = videos.found(paths)
        new = videos.added(self.videos, found)
        self.videos += new
        if not self.videos:
            if paths:
                QMessageBox.information(self, t("videos.nothing_title"), t("videos.nothing"))
            return
        self.pages.setCurrentWidget(self.work)
        self._list()
        shown = new[0] if new else next((v for v in self.videos if v.path in found), None)
        if shown is not None:
            self.tree.setCurrentItem(self.tree.topLevelItem(self.videos.index(shown)))
        self._refresh()

    def _take_out(self) -> None:
        video = self.current
        if video is None or video is self.running or video in self.queue:
            return
        place = self.videos.index(video)
        self.videos.remove(video)
        self._list()
        if self.videos:
            self.tree.setCurrentItem(self.tree.topLevelItem(min(place, len(self.videos) - 1)))
        else:
            self._show(None)
            self.pages.setCurrentWidget(self.empty)
        self._refresh()

    # The list

    def _row(self, item: QTreeWidgetItem, video: videos.Video) -> None:
        state, waiting = ((RUNNING, 0) if video is self.running else (WAITING, 0) if video in self.queue
                          else videos.status(video))
        colour = {RUNNING: theme.ACCENT, videos.FAILED: theme.DANGER, videos.UNREADABLE: theme.DANGER,
                  videos.TO_NAME: theme.WARNING}.get(state, theme.DIM)
        item.setText(0, video.name)
        item.setText(1, counted("state.to_name", waiting) if state == videos.TO_NAME else t(f"state.{state}"))
        item.setForeground(1, QBrush(QColor(colour)))
        item.setTextAlignment(1, Qt.AlignRight | Qt.AlignVCenter)
        item.setCheckState(0, Qt.Checked if video.ticked else Qt.Unchecked)
        flags = Qt.ItemIsSelectable | Qt.ItemIsEnabled
        item.setFlags(flags if self.busy else flags | Qt.ItemIsUserCheckable)
        with_profile = "\n" + t("videos.tip_profile", profile=video.profile) if video.profile else ""
        why = video.failed or video.unreadable
        item.setToolTip(0, f"{video.path}{with_profile}" + (f"\n{why}" if why else ""))
        item.setToolTip(1, item.toolTip(0))

    def _list(self) -> None:
        """Fills the list again, the video shown staying shown."""
        self.filling = True
        shown = self.current
        self.tree.clear()
        for video in self.videos:
            self._row(QTreeWidgetItem(self.tree), video)
        if shown in self.videos:
            self.tree.setCurrentItem(self.tree.topLevelItem(self.videos.index(shown)))
        self.filling = False

    def _rows(self) -> None:
        self.filling = True
        for place, video in enumerate(self.videos):
            self._row(self.tree.topLevelItem(place), video)
        self.filling = False

    def _ticked(self, item: QTreeWidgetItem, column: int) -> None:
        if self.filling or column != 0:
            return
        self.videos[self.tree.indexOfTopLevelItem(item)].ticked = item.checkState(0) == Qt.Checked
        self._refresh()

    def _tick_all(self, on: bool) -> None:
        for video in self.videos:
            video.ticked = on
        self._rows()
        self._refresh()

    def _shown(self, item: QTreeWidgetItem | None) -> None:
        if not self.filling:
            self._show(self.videos[self.tree.indexOfTopLevelItem(item)] if item is not None else None)

    # The video shown

    def _show(self, video: videos.Video | None) -> None:
        if video is not self.current:
            self.current = video
            self.player.load(video.path if video is not None else None)
        self._project()
        self._refresh()

    def _project(self) -> None:
        """Shows what is known of the video shown: its voices, their turns, and why there are none."""
        video = self.current
        project = video.project if video is not None else None
        speakers = project.speakers if project is not None else []
        if video is None:
            hint = ""
        elif video.failed is not None:
            hint = t("shown.failed", why=video.failed)
        elif video.unreadable is not None:
            hint = t("shown.unreadable", why=video.unreadable)
        elif project is None:
            hint = t("shown.new")
        elif not speakers:
            hint = t("shown.no_speakers")
        else:
            hint = t("shown.voices")
        busy = video is not None and (video is self.running or video in self.queue or self.naming is not None)
        self.voices.show_speakers(speakers, hint, project.warnings if project is not None else [], busy)
        length = self.player.media.duration() or (round(1000 * project.seconds) if project is not None else 0)
        if length != self.timeline.scale.duration_ms:
            self.timeline.set_duration(length)
        self.timeline.set_lanes(
            [Lane(s.name, theme.voice(k), s.turns) for k, s in enumerate(speakers)],
            [(s.start_ms, s.end_ms, s.text, s.speaker) for s in project.sentences] if project is not None else [],
            t("timeline.empty") if project is None else t("timeline.no_speakers"))
        self.timeline.set_position(self.player.media.position())
        self.read.setEnabled(project is not None)
        self.folder.setEnabled(project is not None)
        if self.review is not None and self.review.isVisible():
            self._fill_review()

    def _length(self, ms: int) -> None:
        if ms > 0 and ms != self.timeline.scale.duration_ms:
            self.timeline.set_duration(ms)
            self.timeline.set_position(self.player.media.position())

    def _moved(self, ms: int) -> None:
        self.timeline.set_position(ms, follow=self.player.is_playing)
        if self.review is not None and self.review.isVisible():
            self.review.set_position(ms)

    def _hear(self, place: int) -> None:
        turn = longest(self.current.project.speakers[place].turns)
        if turn is not None:
            self.voices.select(place)
            self.player.listen(turn[0], min(turn[1], turn[0] + round(1000 * self.settings.hear_s)))

    def _open_folder(self) -> None:
        if self.current is not None and self.current.project is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.current.project.folder)))

    def open_review(self) -> None:
        if self.review is None:
            self.review = Review(self)
            self.review.seek.connect(self._from_review)
            self.review.correct.connect(self._respell)
            self.review.take_back.connect(lambda heard, every: self._respell(heard, None, every))
        self._fill_review()
        self.review.show()
        self.review.raise_()
        self.review.activateWindow()

    def _fill_review(self) -> None:
        video = self.current
        if video is None or video.project is None:
            self.review.show_text("" if video is None else video.name, None, {})
            self.review.show_corrections([], {}, False)
            return
        colours = {s.name: theme.VOICES[k % len(theme.VOICES)] for k, s in enumerate(video.project.speakers)}
        self.review.show_text(video.name, video.project.text, colours)
        # Not while a run writes this project: the two could write its files at once
        free = self.naming is None and video is not self.running and video not in self.queue
        self.review.show_corrections(video.corrections, video.project.spellings,
                                     free and video.project.text is not None)
        self.review.set_position(self.player.media.position())

    def _from_review(self, ms: int) -> None:
        self.player.seek(ms)
        self.player.media.play()

    # The profile of the ticked videos

    def _fill_profiles(self) -> None:
        """The profiles there are, and those the ticked videos keep whose file is gone; then the one they share."""
        ticked = [v for v in self.videos if v.ticked]
        names = [p.name for p in profiles.listing() if p.error is None]
        kept = sorted({v.profile for v in ticked if v.profile and v.profile not in names})
        self.profile.blockSignals(True)
        self.profile.clear()
        self.profile.addItem(t("profile.none"), profiles.NONE)
        for name in names:
            self.profile.addItem(name, name)
        for name in kept:
            self.profile.addItem(t("profile.kept", name=name), name)
        shared = {v.profile for v in ticked}
        self.profile.setCurrentIndex(self.profile.findData(shared.pop()) if len(shared) == 1 else
                                     0 if not ticked else -1)
        self.profile.blockSignals(False)

    def _profile_chosen(self, index: int) -> None:
        for video in self.videos:
            if video.ticked:
                video.choice = self.profile.itemData(index)
        self._rows()

    def open_profiles(self) -> None:
        shown = self.profile.currentData()
        dialogs.Profiles(self, shown or None).exec()
        self._read_all()

    def open_voices(self) -> None:
        box = dialogs.Voices(self)
        box.exec()
        if box.changed:
            self._read_all()

    def _read_all(self) -> None:
        """After the profiles or the voice library changed: what each video's project folder tells, read again."""
        for video in self.videos:
            if video is not self.running:
                videos.read(video)
        self._rows()
        self._project()
        self._refresh()

    # What can be done now

    @property
    def busy(self) -> bool:
        return self.running is not None

    def _refresh(self) -> None:
        ticked = sum(v.ticked for v in self.videos)
        self.start.setText(t("transcribe.button") if ticked < 2 else t("transcribe.several", count=ticked))
        # Not while a voice is being named: the two runs could write in one project folder
        self.start.setEnabled(ticked > 0 and not self.busy and self.naming is None)
        self.start.setToolTip("" if ticked else t("transcribe.tip_none"))
        for widget in (self.profile, self.edit, self.library, *self.ticks):
            widget.setEnabled(not self.busy and (widget is not self.profile or ticked > 0))
        self.take_out.setEnabled(self.current is not None and self.current is not self.running
                                 and self.current not in self.queue)
        self.stop.setVisible(self.busy)
        self.stop.setEnabled(self.busy and not self.run.stopped)
        self.bar.setVisible(self.busy or self.naming is not None)
        if not self.busy:
            self._fill_profiles()

    # Transcribing

    def transcribe(self) -> None:
        """Runs the ticked videos one after the other, in the order of the list."""
        if self.busy or self.naming is not None:
            return
        self.queue = [v for v in self.videos if v.ticked]
        if not self.queue:
            return
        self.count, self.failures = (0, len(self.queue)), []
        self._next()

    def _next(self) -> None:
        if not self.queue:
            self.running = self.run = None
            done, total = self.count
            failed = len(self.failures)
            if total == 1:
                said = t("run.one_failed", video=self.failures[0]) if failed else t("run.done")
            elif failed:
                said = t("run.done_of_failed", done=total - failed, total=total, failed=failed,
                         names=", ".join(self.failures))
            else:
                said = t("run.done_of", done=total, total=total)
            self._say(said, failed > 0)
            self._rows()
            self._project()
            self._refresh()
            return
        video = self.queue.pop(0)
        self.running, video.failed = video, None
        self.count = (self.count[0] + 1, self.count[1])
        self.log.appendPlainText(f"--- {video.name}")
        self._step(t("run.starting"), None)
        bridge = _Bridge(self)
        bridge.event.connect(self._event)
        bridge.ended.connect(self._ended)
        self.run = runs.Run(runs.transcribe(video.path, videos.profile_option(video)), bridge.event.emit,
                            bridge.ended.emit, self.settings.stop_wait_s)
        self.run.start()
        self._rows()
        self._project()
        self._refresh()

    def _step(self, words: str, percent: float | None) -> None:
        done, total = self.count
        step = words if percent is None else t("run.percent", step=words, percent=f"{percent:.0f}")
        self._say(t("run.status_of", video=self.running.name, done=done, total=total, step=step) if total > 1 else
                  t("run.status", video=self.running.name, step=step))
        self.bar.setRange(0, 0 if percent is None else 1000)
        if percent is not None:
            self.bar.setValue(round(10 * percent))

    def _say(self, text: str, failed: bool = False) -> None:
        self.status.setText(text)
        self.status.setStyleSheet(f"color: {theme.DANGER};" if failed else "")

    def _event(self, event: dict) -> None:
        shown = runs.step(event)
        if shown is not None and self.running is not None:
            self._step(*shown)
        kind, text = event.get("event"), event.get("text")
        if kind in ("message", "output") and text:
            self.log.appendPlainText(str(text))
        elif kind in ("warning", "error"):
            self.log.appendPlainText(f"{kind}: {text}")

    def _ended(self, code: int, error: str | None) -> None:
        video, stopped = self.running, self.run.stopped
        if stopped:
            self.queue = []
            videos.read(video)
            self.log.appendPlainText(t("run.log_stopped"))
        else:
            videos.finished(video, error)
            if error is not None:
                self.failures.append(video.name)
        if stopped:
            self.running = self.run = None
            self._say(t("run.stopped"))
            self._rows()
            self._project()
            self._refresh()
        else:
            self._next()

    def stop_run(self) -> None:
        if self.run is not None:
            self._say(t("run.stopping", video=self.running.name))
            self.run.stop()
            self._refresh()

    # Naming a voice

    def _change(self, place: int, person: str | None, *options: str) -> None:
        """Runs `name` on the project shown, for the voice at `place`."""
        video = self.current
        if (video is None or video.project is None or self.naming is not None or video is self.running
                or video in self.queue):
            return
        speaker = video.project.speakers[place]
        bridge = _Bridge(self)
        bridge.event.connect(self._name_event)
        bridge.ended.connect(self._named)
        run = runs.Run(runs.name(video.project.folder, speaker.letter, person, *options), bridge.event.emit,
                       bridge.ended.emit, self.settings.stop_wait_s)
        self.naming = (video, run, (place, person, options))
        if not self.busy:
            self._say(t("naming.status", video=video.name, letter=speaker.letter))
            self.bar.setRange(0, 0)
        self._project()
        self._refresh()
        run.start()

    def _name_event(self, event: dict) -> None:
        kind, text = event.get("event"), event.get("text")
        if kind in ("message", "output", "warning", "error") and text:
            self.log.appendPlainText(str(text) if kind in ("message", "output") else f"{kind}: {text}")

    def _named(self, code: int, error: str | None) -> None:
        video, _, (place, person, options) = self.naming
        self.naming = None
        videos.read(video)
        if not self.busy:
            self._say("" if error is None else t("naming.not_changed", video=video.name), error is not None)
        self._rows()
        self._project()
        self._refresh()
        if error is None:
            return
        if "--register" in options and "--same-person" not in options and "--same-person" in error:
            asked = QMessageBox(QMessageBox.Question, t("naming.another_title"), t("naming.another", name=person),
                                QMessageBox.Cancel, self)
            asked.setInformativeText(t("naming.another_info", name=person))
            asked.setDetailedText(error)
            anyway = asked.addButton(t("naming.keep_anyway"), QMessageBox.AcceptRole)
            asked.exec()
            if asked.clickedButton() is anyway and self.current is video:
                self._change(place, person, *options, "--same-person")
            return
        QMessageBox.warning(self, t("naming.not_changed_title"), error)

    # Correcting a form in the text

    def _respell(self, shown: str, written: str | None, every: bool) -> None:
        """Makes the spelling list write the form `shown` of the text as `written` (None: as it was heard) in the
        video shown, or with `every` in every video, then runs `name` on its project, which writes its text and its
        subtitles again without transcribing anything."""
        video = self.current
        if (video is None or video.project is None or self.naming is not None or video is self.running
                or video in self.queue):
            return
        try:
            if written is None:
                heard = videos.take_back(video, shown, every)
            else:
                heard = videos.correct(video, shown, written, every)
        except (OSError, ValueError) as e:  # a form the list cannot hold, a settings file that cannot be used
            self.review.say(t("spelling.refused", error=e), failed=True)
            return
        bridge, warned = _Bridge(self), []
        bridge.event.connect(self._respell_event)
        bridge.ended.connect(self._respelt)
        run = runs.Run(runs.name(video.project.folder), bridge.event.emit, bridge.ended.emit,
                       self.settings.stop_wait_s)
        self.naming = (video, run, (shown, heard, written, warned, every))
        if not self.busy:
            self._say(t("spelling.status", video=video.name))
            self.bar.setRange(0, 0)
        self._project()
        self._refresh()
        self.review.say(t("spelling.writing"))
        run.start()

    def _respell_event(self, event: dict) -> None:
        self._name_event(event)
        if event.get("event") == "warning" and self.naming is not None:
            self.naming[2][3].append(str(event.get("text", "")))

    def _respelt(self, code: int, error: str | None) -> None:
        video, _, (shown, heard, written, warned, every) = self.naming
        self.naming = None
        # What is written for every video is in the list of each from now on, though its text waits for its next run
        for held in self.videos if every else [video]:
            if held is video or (held is not self.running and held not in self.queue):
                videos.read(held)
        if not self.busy:
            self._say("" if error is None else t("spelling.not_written", video=video.name), error is not None)
        self._rows()
        self._project()
        self._refresh()
        if self.review is None or self.current is not video:
            return
        if error is not None:
            self.review.say(error, failed=True)
            return
        found = sum(videos.times(video, form) for form in heard)
        if written is None:
            said = t("spelling.taken_back", heard=shown)
        elif found:
            said = counted("spelling.done", found, heard=shown, written=written)
        else:
            said = t("spelling.nowhere", heard=shown)
        if heard != [shown]:
            # Corrections that wrote the form were changed with it: the fields would name one entry of several
            self.review.forget()
        # What the run warned of: a text edited by hand is kept as it is, and shows no correction
        self.review.say(" ".join([said, *(t("spelling.warning", text=text) for text in warned[:1])]))

    def _name(self, place: int, text: str) -> None:
        """The name typed for a voice; none typed gives the voice back to naming by voice."""
        if text:
            self._change(place, text)
        else:
            self._change(place, None, "--auto")

    def _refuse(self, place: int, name: str) -> None:
        self._change(place, None, f"--not={name}")

    def _keep(self, place: int) -> None:
        speaker = self.current.project.speakers[place]
        if dialogs.keep_voice(self, speaker.name):
            self._change(place, speaker.name, "--register")
        else:
            self.voices.untick(place)

    def closeEvent(self, event) -> None:
        if self.busy:
            asked = QMessageBox.question(self, t("close.title"), t("close.ask"), QMessageBox.Yes | QMessageBox.No,
                                         QMessageBox.No)
            if asked != QMessageBox.Yes:
                event.ignore()
                return
            self.queue = []
            self.run.stop()
        self.player.load(None)
        event.accept()
