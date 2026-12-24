"""The player: the video, a play button, the time, the volume. Qt decodes the file itself, with the FFmpeg that comes
in its own package; the timeline below is its scrub bar."""
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSlider, QStackedWidget, QVBoxLayout, QWidget

from local_transcribe_gui import theme
from local_transcribe_gui.timescale import clock

STEP_MS = 5000  # what the arrow keys move by


class Player(QWidget):
    moved = Signal(int)  # the position, in ms
    length = Signal(int)  # the recording's, in ms, once it is known
    playing = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.media = QMediaPlayer(self)
        self.sound = QAudioOutput(self)
        self.media.setAudioOutput(self.sound)
        self.picture = QVideoWidget(self)
        self.media.setVideoOutput(self.picture)
        self.note = QLabel("", self)
        self.note.setObjectName("dim")
        self.note.setAlignment(Qt.AlignCenter)
        self.note.setWordWrap(True)
        self.pages = QStackedWidget(self)
        self.pages.addWidget(self.note)
        self.pages.addWidget(self.picture)
        self.pages.setMinimumSize(QSize(320, 180))
        self.button = QPushButton(self)
        self.button.setObjectName("flat")
        self.button.setIcon(theme.play_icon())
        self.button.setIconSize(QSize(18, 18))
        self.button.setToolTip("Play or pause (Space)")
        self.button.clicked.connect(self.toggle)
        self.time = QLabel("0:00 / 0:00", self)
        self.time.setObjectName("dim")
        self.volume = QSlider(Qt.Horizontal, self)
        self.volume.setRange(0, 100)
        self.volume.setValue(80)
        self.volume.setFixedWidth(96)
        self.volume.setToolTip("Volume")
        self.volume.valueChanged.connect(lambda v: self.sound.setVolume(v / 100))
        self.sound.setVolume(0.8)
        controls = QHBoxLayout()
        controls.setContentsMargins(8, 4, 12, 4)
        controls.addWidget(self.button)
        controls.addWidget(self.time)
        controls.addStretch(1)
        controls.addWidget(QLabel("Volume", self, objectName="dim"))
        controls.addSpacing(6)
        controls.addWidget(self.volume)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.pages, 1)
        layout.addLayout(controls)
        self.until = None  # where a stretch asked for with listen() ends
        self.path, self.problem = None, None
        self.media.positionChanged.connect(self._moved)
        self.media.durationChanged.connect(self._length)
        self.media.playbackStateChanged.connect(self._state)
        self.media.hasVideoChanged.connect(self._pictured)
        self.media.mediaStatusChanged.connect(self._pictured)
        self.media.errorOccurred.connect(self._failed)
        self.load(None)

    def load(self, path: Path | None) -> None:
        """Shows `path`, paused at its start; None empties the player."""
        self.until, self.path, self.problem = None, path, None
        self.media.stop()
        self.media.setSource(QUrl.fromLocalFile(str(path)) if path is not None else QUrl())
        if path is not None:
            self.media.pause()  # shows its first picture
        self.button.setEnabled(path is not None)
        self._pictured()
        self._moved(0)

    def _pictured(self, *_) -> None:
        """The picture when the file has one, else a word in its place. Asked for at each change of the file's
        status: Qt says that a file has a picture only when the one before it had none."""
        status = self.media.mediaStatus()
        read = self.path is not None and status not in (QMediaPlayer.NoMedia, QMediaPlayer.LoadingMedia,
                                                        QMediaPlayer.InvalidMedia)
        if read and self.problem is None and self.media.hasVideo():
            self.pages.setCurrentWidget(self.picture)
            return
        self.note.setText(self.problem or ("Sound only" if read else ""))
        self.pages.setCurrentWidget(self.note)

    def _failed(self, error, text: str) -> None:
        if error != QMediaPlayer.NoError:
            # Qt decodes with its own FFmpeg, the core with another: what one cannot read, the other may
            self.problem = f"This file cannot be played here: {text}\nTranscribing it may still work."
            self._pictured()

    def _length(self, ms: int) -> None:
        self._moved(self.media.position())
        self.length.emit(ms)

    def _moved(self, ms: int) -> None:
        if self.until is not None and ms >= self.until:
            self.until = None
            self.media.pause()
        self.time.setText(f"{clock(ms)} / {clock(self.media.duration())}")
        self.moved.emit(ms)

    def _state(self, state) -> None:
        on = state == QMediaPlayer.PlayingState
        self.button.setIcon(theme.pause_icon() if on else theme.play_icon())
        self.playing.emit(on)

    @property
    def is_playing(self) -> bool:
        return self.media.playbackState() == QMediaPlayer.PlayingState

    def seek(self, ms: int) -> None:
        self.until = None
        self.media.setPosition(max(int(ms), 0))

    def toggle(self) -> None:
        if self.path is None:
            return
        self.until = None
        self.media.pause() if self.is_playing else self.media.play()

    def pause(self) -> None:
        self.media.pause()

    def step(self, ms: int) -> None:
        self.seek(min(max(self.media.position() + ms, 0), self.media.duration()))

    def listen(self, start_ms: int, end_ms: int) -> None:
        """Plays from `start_ms` and pauses at `end_ms`."""
        if self.path is None:
            return
        self.media.setPosition(start_ms)
        self.until = end_ms
        self.media.play()
