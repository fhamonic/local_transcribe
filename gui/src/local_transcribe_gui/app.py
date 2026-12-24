"""Starts the window: `local-transcribe-gui [VIDEO or FOLDER ...]`."""
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from local_transcribe import startup
from local_transcribe_gui import theme
from local_transcribe_gui.main_window import MainWindow


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    startup.prepare()  # before any run starts: a child's missing DLL then opens no box that it waits on
    app = QApplication(argv[:1])
    app.setApplicationName("local-transcribe")
    theme.apply(app)
    window = MainWindow()
    window.show()
    if argv[1:]:
        window.add([Path(arg) for arg in argv[1:]])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
