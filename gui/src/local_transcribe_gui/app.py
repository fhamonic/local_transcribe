"""Starts the window: `local-transcribe-gui [VIDEO or FOLDER ...]`."""
import sys
from pathlib import Path

from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator
from PySide6.QtWidgets import QApplication

from local_transcribe import startup
from local_transcribe_gui import texts, theme, window_settings
from local_transcribe_gui.main_window import APP, MainWindow
from local_transcribe_gui.texts import t


_qt_words = None  # Qt's own words in the window's language, while it is not English


def speak(app: QApplication, asked: str) -> str:
    """Sets the window's language, and gives its code: `asked`, window.toml's, or the system's when it says "auto".
    Qt's own words (Cancel, Yes, those of a file dialog) come from the files of Qt's package, and its numbers are
    written as the language writes them."""
    global _qt_words
    system = QLocale.system()
    language = texts.use(texts.chosen(asked, system.uiLanguages()))
    # The system's own way of writing a number when it speaks the window's language: Canada's French, not France's
    QLocale.setDefault(system if system.name().split("_")[0] == language else QLocale(language))
    if _qt_words is not None:
        app.removeTranslator(_qt_words)
        _qt_words = None
    if language != texts.DEFAULT:
        words = QTranslator(app)
        if words.load(f"qtbase_{language}", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
            app.installTranslator(words)
            _qt_words = words
    return language


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    startup.prepare()  # before any run starts: a child's missing DLL then opens no box that it waits on
    app = QApplication(argv[:1])
    app.setApplicationName(APP)
    settings, unusable = window_settings.read()
    speak(app, settings.language)
    problem = "" if unusable is None else t("settings.unusable", error=t(unusable.key, **unusable.values))
    theme.apply(app)
    window = MainWindow(settings, problem)
    window.show()
    if argv[1:]:
        window.add([Path(arg) for arg in argv[1:]])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
