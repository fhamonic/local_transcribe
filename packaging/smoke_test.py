"""Tries a bundle on this machine as its user would, from the archive itself:

    python3 packaging/smoke_test.py ARCHIVE --models DIR --work DIR

It checks the archive against its bundle.json, unpacks it in a folder with a difficult name and moves it, runs the
commands, the unit tests with the bundle's own Python, a transcription on the CPU, twice, and a voiceprint. Then the
window, without a screen: its tests with the bundle's own Qt, a video played, a voice named through the core it starts,
and its launcher. On Windows, it says which copies of Microsoft's Visual C++ runtime the bundle's programs loaded, which
must be the bundle's. Last, it checks that no file of the bundle changed. The first check that fails ends it, with exit
code 1. The tests come from the repository this script is in, which must be at the bundle's commit. It needs git, and
Python 3.10.12, 3.11.4 or newer, with pip and the standard library only; pytest is downloaded, unless --pytest gives a
folder that holds it. The system must have what README.txt asks for, on Linux a Vulkan driver too, if only
mesa-vulkan-drivers without a graphics card.

With --on-screen, the window is shown on the screen that is there, as a user's is: on Linux this tries Qt's plugin for
X11 or for Wayland, and the system's libraries that it asks for. It is for a screen that nobody looks at, such as
xvfb-run's: the window comes and goes on it. The window's own tests never use a screen.

With --without-vc-runtime, on Windows and as an administrator, all of it runs as on a computer where nobody installed
Microsoft's runtime: it renames the runtime's DLLs in System32, and puts them back at the end. Only for a machine made
to be thrown away: cut short, it leaves a Windows where most programs do not start. It runs only where the variable CI
is set."""
import argparse
import contextlib
import ctypes
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path

if not hasattr(tarfile, "data_filter"):
    sys.exit(f"error: smoke_test.py needs Python 3.10.12, 3.11.4 or newer, not {sys.version.split()[0]}")

REPOSITORY = Path(__file__).resolve().parent.parent
WINDOWS = sys.platform == "win32"
DIFFICULT = "essai é 日本 & 100%"
MODEL = "large-v3-turbo-q8_0"  # the smallest Whisper model of models.json
HEARD = ("Americans", "Houston")  # in two_voices.mp3; single words, which no line or subtitle breaks
RUNTIME = ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll", "vcomp140.dll")
RUNTIME_NAME = re.compile(r"(msvcp|vcruntime|vcomp|concrt)\d", re.IGNORECASE)  # numpy's renamed copy too
SYSTEM32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
LOADER = not WINDOWS or (SYSTEM32 / "vulkan-1.dll").is_file()  # nemo-speech does not start without it, even for the CPU
# Qt's player asks for Windows' Media Foundation, which not every Windows has: the N editions lack it until the Media
# Feature Pack is installed
PLAYER = not WINDOWS or (SYSTEM32 / "mfplat.dll").is_file()
PERSON = "Quibbix"
# Why a test of the window may be skipped on Windows, and nowhere else: what a stop is there, and an ffmpeg on the PATH
WINDOW_SKIPS = ("a stop is Ctrl+C's signal there", "a stop ends the run at once there",
                "ffmpeg, to make the clips, is not installed")
WHERE = """import json
from local_transcribe import __file__ as core, media, paths
print(json.dumps({"core": core, "whisper-server": str(paths.whisper_server()), "nemo-speech": str(paths.nemo_speech()),
                  "ffmpeg": media.tool("ffmpeg"), "ffprobe": media.tool("ffprobe")}))"""


# The window, built as its launcher builds it, on Qt's platform without a screen: it plays the video of the first
# argument and, when the second is a transcribed file, gives its first voice the name of the third, as a user who
# types it in the table. It prints what it saw. A box that waits for a click would wait for ever: a timer ends it.
WINDOW = """import json, os, sys, time
from pathlib import Path
from PySide6.QtCore import QCoreApplication, QTimer
from PySide6.QtWidgets import QApplication
from local_transcribe_gui import app as starter, runs, theme, window_settings
from local_transcribe_gui.main_window import MainWindow
from local_transcribe_gui.voices_panel import NAME

seen = {"core": runs.CORE}

def end(code):
    print("SEEN " + json.dumps(seen), flush=True)
    os._exit(code)

def wait(seconds, done):
    limit = time.monotonic() + seconds
    while time.monotonic() < limit and not done():
        app.processEvents()
        time.sleep(0.01)
    return bool(done())

app = QApplication([])
QTimer.singleShot(240000, lambda: end(3))
seen["language"] = starter.speak(app, "fr")
seen["cancel"] = QCoreApplication.translate("QPlatformTheme", "Cancel")
theme.apply(app)
window = MainWindow(window_settings.read()[0])
window.resize(1280, 800)
window.show()
window.add([Path(sys.argv[1])])
media = window.player.media
wait(30, lambda: media.duration() > 0)
window.player.toggle()
wait(30, lambda: media.position() >= 1000)
frame = window.player.picture.videoSink().videoFrame()
seen.update(duration=media.duration(), position=media.position(), error=media.errorString(),
            picture=[frame.width(), frame.height()] if frame.isValid() else None)
window.player.toggle()
if sys.argv[2]:
    window.add([Path(sys.argv[2])])
    seen["voices"] = window.voices.table.rowCount()
    if seen["voices"]:
        window.voices.table.item(0, NAME).setText(sys.argv[3])
        seen["started"] = wait(10, lambda: window.naming is not None)
        seen["ended"] = wait(120, lambda: window.naming is None)
        seen["named"] = window.voices.table.item(0, NAME).text()
        seen["status"] = window.status.text()
end(0)
"""


class Failed(Exception):
    pass


def check(holds, what: str, seen: str = "") -> None:
    if not holds:
        raise Failed(f"{what}\n{seen}".rstrip())
    print(f"ok: {what}", flush=True)


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def differences(files: dict, links: dict, bundle: dict) -> str:
    """How files and links found, {path: sha256} and {path: target}, differ from those bundle.json lists."""
    found, listed = {**files, **links}, {**bundle["files"], **bundle["links"]}
    return "\n".join([f"missing: {p}" for p in sorted(listed.keys() - found.keys())]
                     + [f"not in bundle.json: {p}" for p in sorted(found.keys() - listed.keys())]
                     + [f"changed: {p}" for p in sorted(found.keys() & listed.keys()) if found[p] != listed[p]])


def read_archive(archive: Path) -> tuple[str, dict]:
    """The archive's one folder, and its bundle.json, once every file of the archive is the one it lists."""
    contents, links = {}, {}
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            contents = {i.filename: z.read(i) for i in z.infolist() if not i.is_dir()}
    else:
        with tarfile.open(archive) as t:
            for m in t:
                if m.issym():
                    links[m.name] = m.linkname
                elif not m.isdir():
                    contents[m.name] = t.extractfile(m).read()
    top = archive.name.removesuffix(".zip").removesuffix(".tar.gz")
    outside = [p for p in {**contents, **links} if not p.startswith(f"{top}/")]
    check(not outside, f"{archive.name} holds the folder {top} and nothing else", "\n".join(outside[:10]))
    check(f"{top}/bundle.json" in contents, "it has a bundle.json")
    bundle = json.loads(contents.pop(f"{top}/bundle.json"))
    wrong = differences({p[len(top) + 1:]: sha256(c) for p, c in contents.items()},
                        {p[len(top) + 1:]: target for p, target in links.items()}, bundle)
    check(not wrong, f"its {len(contents)} files and {len(links)} links are those of bundle.json", wrong)
    check("README.txt" in bundle["files"] and any(p.startswith("licences/") for p in bundle["files"]),
          "it has a README.txt and licences")
    check(top == f"{bundle['name']}-{bundle['version']}-{bundle['target']}", "bundle.json has the version and the "
                                                                             "system of the archive's name")
    return top, bundle


def heed_hangup() -> None:
    signal.signal(signal.SIGHUP, signal.SIG_DFL)  # ignored under nohup, which fails the test that sends it


class Bundle:
    """The bundle unpacked in `work`, and the environment of a user who has set nothing but where data and models go."""

    def __init__(self, archive: Path, top: str, description: dict, work: Path, models: Path, on_screen: bool = False):
        self.description, self.work, self.on_screen = description, work, on_screen
        first = work / "unpacked"
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as z:
                z.extractall(first)
        else:
            with tarfile.open(archive) as t:
                t.extractall(first, filter="data")
        (work / DIFFICULT).mkdir()
        self.root = work / DIFFICULT / top
        for wait in (1, 2, 4, 8, 0):  # on Windows, a folder cannot move while an antivirus reads a file in it
            try:
                (first / top).rename(self.root)
                break
            except PermissionError:
                if not wait:
                    raise
                time.sleep(wait)
        self.launcher = self.root / ("local-transcribe.exe" if WINDOWS else "local-transcribe")
        self.window = self.root / ("local-transcribe-gui.exe" if WINDOWS else "local-transcribe-gui")
        self.python = self.root / ("runtime/python/python.exe" if WINDOWS else "runtime/python/bin/python3.12")
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("LT_", "PYTHON", "LD_"))}
        self.env.update(LT_DATA_DIR=str(work / "data"), LT_MODELS_DIR=str(models))

    def run(self, program: Path, *arguments: str, code: int = 0, minutes: float = 5, env=None, cwd=None) -> str:
        """What `program` prints, stdout then stderr; another exit code than `code` fails the test."""
        shown = " ".join([program.name, *arguments])[:100].split("\n")[0]
        start = time.monotonic()
        try:
            done = subprocess.run([str(program), *arguments], capture_output=True, text=True, errors="replace",
                                  stdin=subprocess.DEVNULL, env=env or self.env, cwd=cwd or self.work,
                                  timeout=60 * minutes, preexec_fn=None if WINDOWS else heed_hangup)
        except subprocess.TimeoutExpired as e:
            raise Failed(f"{shown} took more than {minutes} minutes") from e
        except OSError as e:
            raise Failed(f"cannot run {program}: {e}") from e
        said = done.stdout + done.stderr
        check(done.returncode == code, f"{shown}: exit code {code} after {time.monotonic() - start:.0f} s",
              f"exit code {done.returncode}:\n{said[-5000:]}")
        return said

    def check_unchanged(self) -> None:
        paths = [p for p in self.root.rglob("*") if p.is_symlink() or not p.is_dir()]
        names = {p: p.relative_to(self.root).as_posix() for p in paths}
        listed = json.loads((self.root / "bundle.json").read_text(encoding="utf-8"))
        wrong = differences({n: sha256(p.read_bytes()) for p, n in names.items()
                             if not p.is_symlink() and n != "bundle.json"},
                            {n: os.readlink(p) for p, n in names.items() if p.is_symlink()}, self.description)
        check(not wrong and listed == self.description, "no file of the bundle was added, changed or removed", wrong)

    def writable(self, allowed: bool) -> None:
        for p in [self.root, *self.root.rglob("*")]:
            if not p.is_symlink():
                mode = p.stat().st_mode
                p.chmod(mode | stat.S_IWUSR if allowed else mode & ~0o222)


def check_engines(b: Bundle) -> None:
    """The engines are those that bundle.json names, by what they say of themselves, and whisper-server has Vulkan."""
    version = {c["name"]: c["version"] for c in b.description["components"]}
    info = b.root / "engines/whisper/BUILD_INFO.txt"
    built = info.read_text(encoding="utf-8-sig") if info.is_file() else "it has no BUILD_INFO.txt"
    check(f"whisper.cpp {version['whisper-server']}" in built, "whisper-server's version is bundle.json's", built)
    if LOADER:
        said = b.run(b.root / f"engines/nemo/bin/nemo-speech{'.exe' if WINDOWS else ''}", "--version")
        check(f"nemo-speech {version['nemo-speech']}" in said, "nemo-speech's version is bundle.json's", said)
    if WINDOWS:  # Linux's is the system's
        said = b.run(b.root / "engines/ffmpeg/ffmpeg.exe", "-version")
        check(f"ffmpeg version {version['ffmpeg']} " in said, "ffmpeg's version is bundle.json's", said)
    else:  # a Windows without a graphics driver has no Vulkan to load
        said = b.run(b.root / "engines/whisper/whisper-server", "--help")
        check("loaded Vulkan backend" in said, "whisper-server can use a GPU: it loads its Vulkan backend",
              "\n".join(line for line in said.splitlines() if "backend" in line or "vulkan" in line))


def check_commands(b: Bundle) -> None:
    said = b.run(b.launcher, "--version")
    parts = [f"{c['name']} {c['version']}" for c in b.description["components"]]
    check(f"local-transcribe {b.description['version']}" in said and b.description["commit"] in said
          and all(p in said for p in parts), "--version gives the bundle's version, commit and components", said)
    if not WINDOWS:
        link = b.work / "link to it"
        link.symlink_to(b.launcher)
        check(b.run(link, "--version") == said, "through a link, the same")
    check("transcribe" in b.run(b.launcher, "--help"), "--help names the commands")
    b.run(b.launcher, "no-such-command", code=2)
    found = json.loads(b.run(b.python, "-I", "-B", "-c", WHERE))
    for name, path in found.items():
        if WINDOWS or not name.startswith("ff"):  # Linux's ffmpeg is the system's
            check(Path(path).is_relative_to(b.root), f"the {name} that runs is the bundle's", path)
    said = b.run(b.launcher, "devices")
    print(said.rstrip())
    check("voiceprints: on the CPU, with onnxruntime" in said, "devices finds the voiceprints' packages", said)


def downloaded_pytest(b: Bundle) -> Path:
    pytest = b.work / "pytest"
    b.run(Path(sys.executable), "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--no-deps",
          "--require-hashes", "--target", str(pytest), "-r", str(REPOSITORY / "packaging/requirements-tests.lock"),
          env=dict(os.environ))
    return pytest


def check_unit_tests(b: Bundle, pytest: Path) -> None:
    """The suite, with the bundle's Python and core: no other local_transcribe is within its reach."""
    core = b.work / "core"
    shutil.copytree(REPOSITORY / "core/tests", core / "tests", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(REPOSITORY / "core/pyproject.toml", core)
    python = b.python
    if not WINDOWS:
        # The tests' stand-in engines start with a #! line that names this Python, and such a line cannot hold a space
        if " " in str(b.work):
            raise Failed(f"give a --work folder without a space in its path: {b.work}")
        (b.work / "bundle").symlink_to(b.root)
        python = b.work / "bundle" / b.python.relative_to(b.root)
    env = {k: v for k, v in b.env.items() if k != "LT_MODELS_DIR"}
    env.update(PYTHONPATH=str(pytest), PYTHONDONTWRITEBYTECODE="1", LT_DATA_DIR=str(b.work / "unit tests' data"))
    if WINDOWS:
        env["LT_FFMPEG_DIR"] = str(b.root / "engines/ffmpeg")  # the suite looks for no bundle
    said = b.run(python, "-m", "pytest", "-q", "-rs", "-m", "not engine", "-p", "no:cacheprovider", cwd=core,
                 env=env, minutes=30)
    last = said.rstrip().splitlines()[-1]
    script = (REPOSITORY / "tests/windows/run_windows_tests.ps1").read_text(encoding="ascii")
    expected = re.search(r"\$ExpectUnit = '((\d+) passed, (\d+) skipped, (\d+) deselected)'", script)
    if WINDOWS:
        holds = re.match(rf"{expected[1]}( in |, \d+ warning)", last)
    else:  # what Windows skips runs too, and tests that it does not even collect
        found = re.match(r"(\d+) passed, (\d+) deselected( in |, \d+ warning)", last)
        holds = found and int(found[1]) >= int(expected[2]) + int(expected[3]) and found[2] == expected[4]
    check(holds, f"the unit tests: {last}", f"expected on Windows: {expected[1]}\n{said[-3000:]}")


def engines_of(project: dict, step: str, folder: str, bundle: dict) -> bool:
    """Whether the engine that a project's `step` records, its libraries included, is made of files of the bundle."""
    engine = project["steps"][step]["engine"]
    hashes = {h for p, h in bundle["files"].items() if p.startswith(f"engines/{folder}/")}
    return all(f["sha256"] in hashes for f in (engine, *engine["libraries"]))


def check_transcription(b: Bundle) -> None:
    folder = b.work / "vidéo & 日本"
    folder.mkdir()
    video = folder / "two_voices.mp3"
    shutil.copy(REPOSITORY / "core/tests/fixtures/two_voices.mp3", video)
    command = ("transcribe", str(video), "--device", "cpu", "--model", MODEL)
    said = b.run(b.launcher, *command, minutes=20)  # a first run downloads the models
    made = folder / "two_voices.mp3.transcript"
    project = json.loads((made / "project.json").read_text(encoding="utf-8"))
    words = json.loads((made / "transcript.json").read_text(encoding="utf-8"))["words"]
    subtitles = (made / "two_voices.srt").read_text(encoding="utf-8")
    cues = subtitles.count("-->")
    check(len(words) > 20 and cues > 2, f"{len(words)} words, {cues} subtitles", said)
    check(all(word in subtitles for word in HEARD), "the subtitles say what the voices say", subtitles)
    check(engines_of(project, "transcribe", "whisper", b.description), "whisper-server and its libraries are the "
                                                                       "bundle's")
    steps = ["audio", "transcribe", "diarize"]
    if not LOADER:
        check("vulkan-1.dll" in str(project["diarization"].get("error")), "without vulkan-1.dll, the run says why it "
              "has no speakers", said)
        print("NOT TRIED: nemo-speech, which needs vulkan-1.dll", flush=True)
        steps.remove("diarize")
    else:
        check(project["diarization"].get("labels") == 2, "2 speakers", said)
        check(engines_of(project, "diarize", "nemo", b.description), "nemo-speech and its libraries are the bundle's")
    b.check_unchanged()
    if not WINDOWS:
        b.writable(False)
    try:
        said = b.run(b.launcher, *command)
    finally:
        b.writable(True)
    project = json.loads((made / "project.json").read_text(encoding="utf-8"))
    check(project["reused"] == steps, f"a second run, {'' if WINDOWS else 'the bundle read-only, '}reuses "
                                      f"{', '.join(steps)}", said)


def check_voiceprint(b: Bundle) -> None:
    """A voiceprint of the transcription's first speaker, made in the core's own process by onnxruntime."""
    if LOADER:  # without it, no speaker
        said = b.run(b.launcher, "voices", "add", "Zorblat", "--project",
                     str(b.work / "vidéo & 日本/two_voices.mp3.transcript"), "--speaker", "A")
        check("Zorblat" in b.run(b.launcher, "voices", "list"), "a voiceprint is made and kept", said)


def window_env(b: Bundle, data: str, on_screen: bool = False) -> dict:
    """The user's environment for the window, its data apart. Unless it goes on the screen, nobody sees it: Qt's own
    platform without a screen."""
    platform = {} if on_screen else {"QT_QPA_PLATFORM": "offscreen"}
    return {**b.env, **platform, "LT_DATA_DIR": str(b.work / data)}


def check_window_tests(b: Bundle, pytest: Path) -> None:
    """The window's tests, with the bundle's Python and Qt: what they use of Qt, the bundle holds."""
    gui = b.work / "gui"
    shutil.copytree(REPOSITORY / "gui/tests", gui / "tests", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(REPOSITORY / "gui/pyproject.toml", gui)
    env = window_env(b, "window tests' data")
    env.update(PYTHONPATH=str(pytest), PYTHONDONTWRITEBYTECODE="1")
    said = b.run(b.python, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", cwd=gui, env=env, minutes=10)
    last = said.rstrip().splitlines()[-1]
    skipped = re.findall(r"^SKIPPED \[\d+\] \S+: (.*)$", said, re.M)
    unexpected = [why for why in skipped if not (WINDOWS and why in WINDOW_SKIPS)]
    check(re.match(r"\d+ passed(, \d+ skipped)?( in |, \d+ warning)", last) and not unexpected,
          f"the window's tests: {last}", said[-3000:])


def a_video(b: Bundle) -> Path:
    """Four seconds of grey that grows lighter, with the fixture's sound, made by the ffmpeg the core uses: MPEG-4
    video and AAC, which any ffmpeg writes."""
    folder = b.work / "fenêtre & 窓"
    folder.mkdir()
    frames, video = folder / "frames.raw", folder / "four seconds.mp4"
    frames.write_bytes(b"".join(bytes([40 + 2 * n]) * (320 * 240) + bytes([128]) * (320 * 240 // 2)
                                for n in range(100)))
    ffmpeg = b.root / "engines/ffmpeg/ffmpeg.exe" if WINDOWS else Path(shutil.which("ffmpeg") or "ffmpeg")
    b.run(ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "320x240", "-r", "25", "-i",
          str(frames), "-i", str(REPOSITORY / "core/tests/fixtures/two_voices.mp3"), "-map", "0:v", "-map", "1:a",
          "-t", "4", "-c:v", "mpeg4", "-q:v", "5", "-c:a", "aac", str(video))
    frames.unlink()
    return video


def check_window(b: Bundle) -> None:
    """The window as the launcher starts it: it speaks French with Qt's own words, plays a video, and names a voice of
    the transcription above through the core it starts, which must be the bundle's."""
    transcribed = b.work / "vidéo & 日本/two_voices.mp3"
    said = b.run(b.python, "-I", "-B", "-c", WINDOW, str(a_video(b)), str(transcribed) if LOADER else "", PERSON,
                 env=window_env(b, "window's data", b.on_screen))
    mine = [line[5:] for line in said.splitlines() if line.startswith("SEEN ")]  # Qt and FFmpeg write lines too
    check(len(mine) == 1, "the window says what it saw", said[-3000:])
    seen = json.loads(mine[0])
    check(seen["core"] == [str(b.python), "-I", "-B", "-m", "local_transcribe"],
          "the window starts the core with the bundle's Python, apart from the user's own", str(seen["core"]))
    check((seen["language"], seen["cancel"]) == ("fr", "Annuler"), "in French, Qt's own words are French too", said)
    if not PLAYER:
        print("NOT TRIED: playing a video, which needs Windows' Media Foundation", flush=True)
    else:
        check(seen["duration"] > 3000 and seen["position"] >= 1000 and seen["picture"] == [320, 240],
              f"it plays a video: {seen['position']} ms of {seen['duration']}, pictures of "
              f"{seen['picture'] and 'x'.join(map(str, seen['picture']))}", said)
    if not LOADER:
        print("NOT TRIED: naming a voice in the window, without speakers", flush=True)
        return
    subtitles = (transcribed.parent / "two_voices.mp3.transcript/two_voices.srt").read_text(encoding="utf-8")
    check(seen.get("voices") == 2 and seen.get("started") and seen.get("ended") and seen.get("named") == PERSON
          and PERSON in subtitles, f"a name typed in the window's table is in the subtitles: {PERSON}", said)


def bundles_files_in(process: subprocess.Popen, root: Path) -> set[str]:
    """The names of the bundle's files that a process, or on Windows the programs it started, has loaded."""
    if WINDOWS:
        return {dll.name.lower() for program, dll in loaded(root) if dll.is_relative_to(root)}
    try:
        lines = Path(f"/proc/{process.pid}/maps").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return set()
    return {line.rsplit("/", 1)[-1] for line in lines if str(root) in line}


def check_window_starts(b: Bundle) -> None:
    """What the user starts: the window's launcher. It is still there after a while, with Qt's plugin for the screen, or
    for none, loaded from the bundle; then it is ended."""
    platforms = {"qoffscreen.dll"} if WINDOWS else {"libqoffscreen.so"}
    if b.on_screen:
        platforms = {"qwindows.dll"} if WINDOWS else {"libqxcb.so", "libqwayland.so"}
    process = subprocess.Popen([str(b.window)], env=window_env(b, "window's data", b.on_screen), cwd=b.work,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        limit = time.monotonic() + 120
        while time.monotonic() < limit and process.poll() is None and not platforms & bundles_files_in(process, b.root):
            time.sleep(0.5)
        time.sleep(5)  # what fails once Qt is loaded has failed by now
        found = platforms & bundles_files_in(process, b.root)
        check(process.poll() is None and found,
              f"{b.window.name} starts the window, which stays, with the bundle's Qt: {', '.join(sorted(found))}",
              f"exit code {process.poll()}; of the bundle, loaded: {sorted(bundles_files_in(process, b.root))}")
    finally:
        if WINDOWS:  # the launcher, and the pythonw.exe it waits for
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
        else:
            process.terminate()
        said = process.communicate(timeout=60)[0].decode("utf-8", "replace")
    if said.strip():
        print(said.rstrip(), flush=True)


@contextlib.contextmanager
def without_runtime(b: Bundle):
    """Microsoft's runtime out of System32, as on a computer where nobody installed it."""
    b.env["PATH"] = os.pathsep.join([str(SYSTEM32), str(SYSTEM32.parent)])  # other programs' folders may hold the DLLs
    away = []
    try:
        for name in RUNTIME:
            if (SYSTEM32 / name).is_file():
                (SYSTEM32 / name).rename(SYSTEM32 / f"{name}.away")
                away.append(name)
        print(f"renamed in {SYSTEM32}: {', '.join(away) or 'nothing, none was there'}", flush=True)
        yield
    finally:
        for name in away:
            (SYSTEM32 / f"{name}.away").rename(SYSTEM32 / name)


def loaded(root: Path) -> set[tuple[Path, Path]]:
    """(program, DLL) for each DLL that a program of the bundle has loaded at this moment."""
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.OpenProcess.restype = ctypes.c_void_p
    ids, size = (ctypes.c_uint32 * 8192)(), ctypes.c_uint32()
    modules, name = (ctypes.c_void_p * 1024)(), ctypes.create_unicode_buffer(32768)

    def path(process, module) -> Path:
        length = kernel32.K32GetModuleFileNameExW(process, ctypes.c_void_p(module), name, len(name))
        return Path(name.value if length else "")

    kernel32.K32EnumProcesses(ids, ctypes.sizeof(ids), ctypes.byref(size))
    found = set()
    for i in ids[:size.value // ctypes.sizeof(ctypes.c_uint32)]:
        process = ctypes.c_void_p(kernel32.OpenProcess(0x0410, False, i))  # to query it and to read its memory
        if not process:
            continue
        # It fails for a process that is starting or ending: another look finds what this one misses
        if kernel32.K32EnumProcessModules(process, modules, ctypes.sizeof(modules), ctypes.byref(size)):
            count = min(size.value, ctypes.sizeof(modules)) // ctypes.sizeof(ctypes.c_void_p)
            program = path(process, modules[0])
            if program.is_relative_to(root):
                found |= {(program, path(process, m)) for m in modules[1:count]}
        kernel32.CloseHandle(process)
    return found


def loaded_runtimes(root: Path) -> set[tuple[Path, Path]]:
    """(program, DLL) for each copy of Microsoft's runtime that a program of the bundle has loaded at this moment."""
    return {(program, dll) for program, dll in loaded(root) if RUNTIME_NAME.match(dll.name)}


@contextlib.contextmanager
def watched_runtimes(b: Bundle):
    """Looks, all along, at which copies of Microsoft's runtime the bundle's programs load, and says it at the end: each
    must be the bundle's where the bundle has that DLL beside the program. A program that ends between two looks is not
    seen, hence the check of those that last."""
    seen, done = set(), threading.Event()

    def look():
        while not done.wait(0.2):
            seen.update(loaded_runtimes(b.root))

    watcher = threading.Thread(target=look)
    watcher.start()
    try:
        yield
    finally:
        done.set()
        watcher.join()
    for program, dll in sorted(seen):
        print(f"{program.relative_to(b.root)} loaded {dll}", flush=True)
    wrong = [f"{program.name}: {dll}" for program, dll in sorted(seen)
             if not dll.is_relative_to(b.root) and (program.parent / dll.name).is_file()]
    check(not wrong, "every copy of Microsoft's runtime that the bundle also has was loaded from the bundle",
          "\n".join(wrong))
    # pythonw.exe is the window that the launcher starts: only Qt's Gui library asks for msvcp140_2.dll
    expected = {"python.exe": "msvcp140_1.dll", "whisper-server.exe": "vcomp140.dll", "pythonw.exe": "msvcp140_2.dll"}
    if LOADER:
        expected["nemo-speech.exe"] = "vcomp140.dll"
    names = {(program.name.lower(), dll.name.lower()) for program, dll in seen}
    check(expected.items() <= names, f"{', '.join(expected)} were seen with theirs", str(sorted(names)))


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    p = argparse.ArgumentParser(description="Tries a bundle on this machine, from its archive.")
    p.add_argument("archive", type=Path)
    p.add_argument("--models", type=Path, required=True, help="the models folder; those missing are downloaded (1 GB)")
    p.add_argument("--work", type=Path, required=True, help="a new folder for the test, which is left there")
    p.add_argument("--pytest", type=Path, help="a folder that holds pytest, instead of downloading it")
    p.add_argument("--on-screen", action="store_true", help="show the window on the screen that is there, one that "
                                                            "nobody looks at, instead of on none")
    p.add_argument("--without-vc-runtime", action="store_true", help="take Microsoft's Visual C++ runtime out of "
                                                                     "System32 meanwhile (Windows, administrator, on "
                                                                     "a machine to be thrown away)")
    args = p.parse_args()
    if args.without_vc_runtime and not (WINDOWS and os.environ.get("CI")):
        p.error("--without-vc-runtime takes DLLs out of System32: only for a Windows made to be thrown away, with the "
                "variable CI set")
    start = time.monotonic()
    try:
        top, description = read_archive(args.archive)
        here = "windows-x64" if WINDOWS else "linux-x64"
        check(description["target"] == here, f"it is for this system, {here}", f"it is for {description['target']}")
        check(shutil.which("git"), "git is here, to read which commit the tests are of")
        head = subprocess.run(["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], capture_output=True, text=True)
        check(head.stdout.strip() == description["commit"], "the tests here are of the bundle's commit",
              f"it is of {description['commit']}, the repository is at {head.stdout.strip()}")
        args.work.mkdir(parents=True, exist_ok=True)
        check(not any(args.work.iterdir()), "the work folder is empty", str(args.work))
        args.models.mkdir(parents=True, exist_ok=True)
        b = Bundle(args.archive, top, description, args.work.resolve(), args.models.resolve(), args.on_screen)
        nothing = contextlib.nullcontext()
        with without_runtime(b) if args.without_vc_runtime else nothing, watched_runtimes(b) if WINDOWS else nothing:
            pytest = args.pytest.resolve() if args.pytest else downloaded_pytest(b)
            check_engines(b)
            check_commands(b)
            check_unit_tests(b, pytest)
            check_transcription(b)
            check_voiceprint(b)
            check_window_tests(b, pytest)
            check_window(b)
            check_window_starts(b)
        b.check_unchanged()
    except Failed as e:
        print(f"FAILED: {e}", flush=True)
        return 1
    print(f"all checks passed in {time.monotonic() - start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
