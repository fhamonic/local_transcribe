"""Builds the bundles: one archive for Linux and one for Windows, each with its own Python, the core, the window and
the engines.

    python3 packaging/build_bundle.py --downloads DIR --out DIR

It builds both on x86-64 Linux, with Python 3.11 or newer, git, cabextract and Ubuntu 22.04's mingw-w64 (README.md).
The core and the window are those of the commit checked out; everything else is named in bundle.lock.toml and the two
requirements files, with its sha256. Two builds of a commit give the same bytes: what follows the downloads runs in the lock file's
own Python, and no date, folder or name of this machine enters an archive."""
import argparse
import fnmatch
import gzip
import hashlib
import http.client
import io
import json
import os
import posixpath
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from email.parser import HeaderParser
from pathlib import Path

if sys.version_info < (3, 11):
    sys.exit("error: build_bundle.py needs Python 3.11 or newer")
import tomllib

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parent
NAME = "local-transcribe"
LINUX, WINDOWS = "linux-x64", "windows-x64"
REQUIREMENTS = {LINUX: "requirements-linux.lock", WINDOWS: "requirements-win.lock"}
LIB = {LINUX: "runtime/python/lib/python3.12", WINDOWS: "runtime/python/Lib"}
OWN_TESTS = "FOR THE AUTHOR'S OWN TESTS ONLY: do not pass this bundle on."
# This repository's own parts in a bundle: its folder, then its package and the name of its wheel
OWN = {"core": ("local_transcribe", "local_transcribe_core"), "gui": ("local_transcribe_gui", "local_transcribe_gui")}
# What the user starts, the command and the window, each with the key of its .exe's sha256 under [launcher]
PROGRAMS = {NAME: "sha256", f"{NAME}-gui": "window_sha256"}
ENGLISH = "en"  # the language that Qt speaks without a file of words
RECIPE = ("Dockerfile", "build.sh", "sources.sha256")  # in ffmpeg/: part of the source of the Windows bundle's ffmpeg


class Problem(Exception):
    """What stops the build, in words for the person who runs it."""


def title(i: dict) -> str:
    return f"{i['name']} {i['version']}"


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# --- The lock files, and the downloads -------------------------------------------------------------------------------

def read_lock() -> dict:
    """bundle.lock.toml, with the wheels of the requirements files under "packages", as inputs without an address."""
    lock = tomllib.loads((HERE / "bundle.lock.toml").read_text(encoding="utf-8"))
    lock["packages"] = []
    for target, name in REQUIREMENTS.items():
        text = (HERE / name).read_text(encoding="utf-8")
        found = re.findall(r"^([\w.-]+)==(\S+) \\\n +--hash=sha256:([0-9a-f]{64})$", text, re.M)
        if not found or len(found) != text.count("=="):
            raise Problem(f"{name}: each package must be NAME==VERSION with one --hash=sha256")
        lock["packages"] += [{"name": n, "version": v, "target": target, "sha256": h} for n, v, h in found]
    return lock


def inputs(lock: dict, *targets: str) -> list[dict]:
    """The inputs of `targets`, the wheels included."""
    return [i for i in lock["input"] + lock["packages"] if i["target"] in (*targets, "any")]


def the_input(lock: dict, name: str, target: str) -> dict:
    found = [i for i in inputs(lock, target) if i["name"] == name]
    if len(found) != 1:
        raise Problem(f"bundle.lock.toml: {len(found)} inputs named {name} for {target}, not 1")
    return found[0]


def sources(lock: dict, *targets: str) -> list[dict]:
    """The inputs of `targets` that are handed out beside the bundles, as the source of something in them."""
    return [i for i in inputs(lock, *targets) if "attach" in i]


def check_sources(lock: dict, targets: list[str]) -> None:
    """The licences of ffmpeg and of Qt ask for their very source: the text of each in the bundle names every archive
    that the lock file attaches for it, with its size and its sha256. And the lock file attaches each archive that
    ffmpeg's recipe compiles."""
    attached = sources(lock, *targets)
    for folder in sorted({i["source_of"] for i in attached}):
        text = (HERE / "licences" / folder / "SOURCES.txt").read_text(encoding="utf-8")
        missing = [n for i in attached if i["source_of"] == folder
                   for n in (i["attach"], i["sha256"], f"{i['bytes']} bytes") if n not in text]
        if missing:
            raise Problem(f"licences/{folder}/SOURCES.txt does not name {', '.join(missing)}, of bundle.lock.toml")
    if WINDOWS not in targets:
        return
    compiled = {f"{i['sha256']}  {i['attach']}" for i in attached if i["source_of"] == "ffmpeg"}
    version = the_input(lock, "ffmpeg", WINDOWS)["version"]
    lacking = set((HERE / "ffmpeg/sources.sha256").read_text(encoding="utf-8").splitlines()) - compiled
    if lacking:
        raise Problem(f"ffmpeg/sources.sha256 names what the lock file does not attach: {', '.join(sorted(lacking))}")
    for file in ("ffmpeg/build.sh", "licences/ffmpeg/SOURCES.txt"):
        if version not in (HERE / file).read_text(encoding="utf-8"):
            raise Problem(f"{file} does not name {version}, of bundle.lock.toml")


def opened(i: dict, url: str):
    try:
        return urllib.request.urlopen(url)
    except OSError as e:
        raise Problem(f"{title(i)}: {url}: {e}") from e


def address(i: dict) -> str:
    """Where to download an input: its url, an asset of this repository's releases, or the file of PyPI that has the
    wheel's sha256."""
    if "url" in i:
        return i["url"]
    if "asset" in i:
        repository = os.environ.get("GITHUB_REPOSITORY")
        if not repository:
            raise Problem(f"{title(i)} is the asset {i['asset']} of this repository's releases: put that file in the "
                          "--downloads folder, or set GITHUB_REPOSITORY to the repository's OWNER/NAME")
        return f"https://github.com/{repository}/releases/download/{i['asset']}"
    with opened(i, f"https://pypi.org/pypi/{i['name']}/{i['version']}/json") as r:
        for file in json.load(r)["urls"]:
            if file["digests"]["sha256"] == i["sha256"]:
                return file["url"]
    raise Problem(f"PyPI has no file of {title(i)} with the sha256 of {REQUIREMENTS[i['target']]}, {i['sha256']}")


class Downloads:
    """The folder that keeps the inputs. A file there is an input when it has its sha256, whatever its name."""

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.files = {sha256(p): p for p in sorted(folder.rglob("*")) if p.is_file()}

    def path(self, i: dict) -> Path:
        if i["sha256"] not in self.files:
            raise Problem(f"{title(i)} is not in {self.folder}")
        path = self.files[i["sha256"]]
        if path.stat().st_size != i.get("bytes", path.stat().st_size):
            raise Problem(f"{title(i)} has {path.stat().st_size} bytes, the lock file says {i['bytes']}")
        return path

    def check_name(self, i: dict, name: str) -> None:
        """Stops when a file of the input's name is there with another content: damaged, or of another version."""
        found = next((p for p in sorted(self.files.values()) if p.name == name), None)
        if found:
            raise Problem(f"{title(i)}: {found} has the sha256 {sha256(found)}, the lock file says {i['sha256']}")

    def fetch(self, i: dict) -> None:
        """Downloads an input that is not there yet. One with another sha256 or size than the lock's stops the build."""
        if i["sha256"] in self.files:
            self.path(i)
            return
        if "made_by" in i:
            self.check_name(i, i["file"])
            raise Problem(f"{title(i)} for {i['target']} is built here, not downloaded. Build it with:\n"
                          f"  python3 {i['made_by']} --downloads {self.folder}")
        if "file" in i:
            self.check_name(i, i["file"])
            raise Problem(f"{title(i)} for {i['target']} is published nowhere: put {i['file']}, with the sha256 "
                          f"{i['sha256']}, in {self.folder} (README.md)")
        url = address(i)
        path = self.folder / urllib.parse.unquote(url.rsplit("/", 1)[-1])
        self.check_name(i, path.name)
        print(f"downloading {title(i)}: {url}", flush=True)
        partial = path.with_name(path.name + ".part")
        with opened(i, url) as r, open(partial, "wb") as f:
            shutil.copyfileobj(r, f)
        size, digest = partial.stat().st_size, sha256(partial)
        if digest != i["sha256"] or size != i.get("bytes", size):
            partial.unlink()
            raise Problem(f"{title(i)}: {url} gave {size} bytes with the sha256 {digest}, the lock file says "
                          f"{i.get('bytes', 'any number of')} bytes and {i['sha256']}")
        partial.rename(path)
        self.files[digest] = path


# --- Archives, and the folder a bundle is put together in -------------------------------------------------------------

@dataclass
class Entry:
    """A file of an archive, or a symbolic link, which has no content."""
    path: str
    content: bytes
    link: str | None
    executable: bool


def entries(archive: Path, strip: int = 0, wanted=lambda path: True):
    """The entries of a .zip, .whl or .tar.gz whose path, without its `strip` first folders, is `wanted`."""
    def inner(name: str) -> str:
        parts = name.rstrip("/").split("/")
        if name.startswith("/") or "\\" in name or ".." in parts:
            raise Problem(f"{archive.name} holds an unsafe path: {name}")
        return "/".join(parts[strip:])

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for m in z.infolist():
                path = inner(m.filename)
                if path and not m.is_dir() and wanted(path):
                    yield Entry(path, z.read(m), None, bool(m.external_attr >> 16 & 0o100))
        return
    with tarfile.open(archive) as t:
        for m in t:
            path = inner(m.name)
            if not path or m.isdir() or not wanted(path):
                continue
            if not m.issym() and not m.isreg():
                raise Problem(f"{archive.name}: {m.name} is neither a file, a folder nor a symbolic link")
            yield Entry(path, b"" if m.issym() else t.extractfile(m).read(), m.linkname if m.issym() else None,
                        bool(m.mode & 0o100))


MINGW = "x86_64-w64-mingw32-gcc"


def tool(name: str) -> str:
    found = shutil.which(name)
    if not found:
        package = {MINGW: "gcc-mingw-w64-x86-64", "docker": "docker.io"}.get(name, name)
        raise Problem(f"{name} is not installed, and the build needs it. On Ubuntu and Debian: sudo apt install "
                      f"{package}")
    return found


def put(root: Path, e: Entry) -> None:
    """Writes `e` in the bundle's folder. Twice the same path is an error: one of the two would be lost."""
    path = root / e.path
    if path.exists() or path.is_symlink():
        raise Problem(f"two files for {e.path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Resolved, not read: a link can leave the bundle through another link
    if not path.parent.resolve().is_relative_to(root.resolve()):
        raise Problem(f"{e.path} would be written outside the bundle")
    if e.link is not None:
        if not (path.parent / e.link).resolve().is_relative_to(root.resolve()):
            raise Problem(f"{e.path} is a link that leaves the bundle: {e.link}")
        path.symlink_to(e.link)
        return
    path.write_bytes(e.content)
    path.chmod(0o755 if e.executable else 0o644)


def matching(path: str, patterns: list[str]) -> list[str]:
    """The patterns that match `path` or a folder above it, each read against as many of its first parts as it has."""
    parts = path.split("/")
    return [p for p in patterns if fnmatch.fnmatchcase("/".join(parts[:p.count("/") + 1]), p)]


def unpack(root: Path, i: dict, archive: Path) -> None:
    """Puts an input in its folder of the bundle, less what the lock file leaves out."""
    patterns, unused = i.get("keep", i.get("drop", [])), set(i.get("keep", i.get("drop", [])))

    def wanted(path: str) -> bool:
        found = matching(path, patterns)
        unused.difference_update(found)
        return bool(found) == ("keep" in i) and "__pycache__" not in path.split("/")  # compile_all() makes its own

    for e in entries(archive, i["strip"], wanted):
        put(root, Entry(f"{i['to']}/{e.path}", e.content, e.link, e.executable))
    if unused:
        raise Problem(f"bundle.lock.toml: {title(i)} for {i['target']} has nothing that matches "
                      f"{', '.join(sorted(unused))}")
    for c in i.get("copy", []):
        source = root / i["to"] / c["from"]
        put(root, Entry(c["to"], source.read_bytes(), None, os.access(source, os.X_OK)))


def extract_cabinets(file: Path, folder: Path) -> None:
    done = subprocess.run([tool("cabextract"), "-q", "-d", str(folder), str(file)], capture_output=True, text=True,
                          errors="replace")
    if done.returncode != 0:
        raise Problem(f"cabextract cannot unpack {file.name}: {(done.stderr or done.stdout).strip()}")


def unpack_installer(root: Path, i: dict, installer: Path, work: Path) -> None:
    """Puts an input's cabinet_files in the bundle: those files out of the cabinets that an installer of Microsoft's
    holds. The installer is not run, and they are looked for in all of its cabinets: which one holds a file changes from
    one version to the next."""
    folder = work / "cabinets"
    extract_cabinets(installer, folder / "all")
    for n, path in enumerate(sorted((folder / "all").iterdir())):
        with open(path, "rb") as f:
            cabinet = f.read(4) == b"MSCF"  # the installer holds .msi files too, which cabextract refuses
        if cabinet:
            extract_cabinets(path, folder / str(n))
    found = {}
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        found.setdefault(path.name, {})[sha256(path)] = path
    for file in i["cabinet_files"]:
        copies = found.get(file["name"], {})
        if file["sha256"] not in copies:
            raise Problem(f"{title(i)}: the lock file gives {file['name']} the sha256 {file['sha256']}, and its "
                          f"cabinets hold {', '.join(copies) or 'no file of that name'}")
        for to in file["to"]:
            put(root, Entry(to, copies[file["sha256"]].read_bytes(), None, False))


# --- What goes in ----------------------------------------------------------------------------------------------------

def git(*arguments: str) -> bytes:
    done = subprocess.run([tool("git"), "-C", str(REPOSITORY), *arguments], capture_output=True)
    if done.returncode != 0:
        raise Problem(f"git {arguments[0]}: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout


@dataclass
class Source:
    """The repository's files that are built: those of the commit checked out, or with --uncommitted those of the
    working tree."""
    commit: str
    tree: str
    changed: bool
    date: int  # the commit's, in seconds: the date of every file in the archives

    @classmethod
    def checked_out(cls, uncommitted: bool) -> "Source":
        commit, date = git("log", "-1", "--format=%H %ct").decode().split()
        changes = git("status", "--porcelain").decode().rstrip()
        if changes and not uncommitted:
            raise Problem(f"the working tree has uncommitted changes:\n{changes}\nCommit them, or build for your own "
                          "tests with --for-own-tests --uncommitted")
        # `stash create` names the tracked files as they are now, without touching the branch, the index or the stash;
        # it prints nothing when only untracked files are new
        now = git("stash", "create").decode().strip() if changes else ""
        return cls(commit, git("rev-parse", f"{now or commit}^{{tree}}").decode().strip(), bool(changes), int(date))

    def read(self, path: str) -> str:
        return git("show", f"{self.tree}:{path}").decode("utf-8")

    def version(self, part: str = "core") -> str:
        """The bundle's version, which is the core's; or that of another of the repository's own parts."""
        file = f"{part}/src/{OWN[part][0]}/__init__.py"
        found = re.search(r'^__version__ = "([^"]+)"$', self.read(file), re.M)
        if not found:
            raise Problem(f"{file} has no __version__")
        return found[1]

    def licence(self) -> str | None:
        """The text of the repository's licence; None while it has none."""
        there = git("ls-tree", "--name-only", self.tree).decode().split("\n")
        return next((self.read(name) for name in ("LICENSE", "LICENSE.txt", "LICENSE.md") if name in there), None)


def install_wheels(root: Path, target: str, lock: dict, downloads: Downloads) -> list[dict]:
    """Unpacks the wheels in site-packages, which is all that installing them would do. Returns them as bundle.json's
    components, each with the licence its wheel declares."""
    drop, named, components = lock["wheels"]["drop"], lock["wheels"]["drop_named"], []
    only = lock["wheels"]["keep_only"][target]  # {a folder of site-packages: the only paths packed of it}
    unused = set(drop) | {f"{top}/{p}" for top, patterns in only.items() for p in patterns}
    for i in inputs(lock, target):
        if i not in lock["packages"]:
            continue
        licence = None
        for e in entries(downloads.path(i)):
            top, *below = e.path.split("/")
            if top.endswith(".data"):
                raise Problem(f"{title(i)}: its wheel has files for other folders than site-packages: {e.path}")
            if e.path.endswith(".dist-info/METADATA"):
                metadata = HeaderParser().parsestr(e.content.decode("utf-8"))
                licence = metadata["License-Expression"] or metadata["License"]
            found = matching(e.path, drop)
            unused.difference_update(found)
            if found or any(fnmatch.fnmatchcase(part, p) for part in below for p in named.get(top, [])):
                continue
            if top in only:
                kept = matching("/".join(below), only[top])
                unused.difference_update(f"{top}/{p}" for p in kept)
                if not kept:
                    continue
            path = f"{LIB[target]}/site-packages/{e.path}"
            # Qt for Python's two wheels each hold their package's first files: the same bytes twice are one file
            if (root / path).is_file() and (root / path).read_bytes() == e.content:
                continue
            put(root, Entry(path, e.content, e.link, e.executable))
        if not licence:
            raise Problem(f"{title(i)}: its wheel declares no licence")
        components.append(component(i, licence))
    if unused:
        raise Problem(f"bundle.lock.toml: no wheel for {target} has anything that matches {', '.join(sorted(unused))}")
    return components


def component(i: dict, licence: str) -> dict:
    return {"name": i["name"], "version": i["version"], "sha256": i["sha256"], "licence": licence}


def run_python(wrong: str, *arguments: str, **options) -> str:
    """What this interpreter prints, run on `arguments`; when it fails, the build stops with `wrong` and that."""
    done = subprocess.run([sys.executable, "-I", "-B", *arguments], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, **options)
    if done.returncode != 0:
        raise Problem(f"{wrong}:\n{done.stdout}")
    return done.stdout


BUILD_WHEEL = """import sys
sys.path.insert(0, sys.argv[1])
from setuptools import build_meta
build_meta.build_wheel(sys.argv[2])"""


def checkout(source: Source, work: Path) -> Path:
    """git's copy of core/, gui/ and packaging/, for whatever is taken by the folder: the files lying about in the
    working tree, which git ignores without a word, cannot enter a bundle."""
    files = git("-c", "core.autocrlf=false", "archive", "--format=tar", source.tree, *OWN, "packaging")
    with tarfile.open(fileobj=io.BytesIO(files)) as t:
        t.extractall(work / "source", filter="data")
    return work / "source"


def own_wheel(part: str, source: Source, files: Path, setuptools: Path, work: Path) -> Path:
    """The wheel of the core or of the window, built by the lock file's setuptools, unpacked in `setuptools`, from
    `files`, git's copy."""
    package, name = OWN[part]
    (work / f"wheel-{part}").mkdir()
    run_python(f"setuptools cannot build the wheel of {part}/", "-c", BUILD_WHEEL, str(setuptools),
               str(work / f"wheel-{part}"), cwd=files / part,
               env={**os.environ, "SOURCE_DATE_EPOCH": str(source.date)})
    wheel = next((work / f"wheel-{part}").glob("*.whl"))
    folder = f"{part}/src/"
    tracked = {p.removeprefix(folder) for p in
               git("ls-tree", "-r", "--name-only", source.tree, f"{folder}{package}").decode().splitlines()}
    info = f"{name}-{source.version(part)}.dist-info/"
    packed = {e.path for e in entries(wheel) if not e.path.startswith(info)}
    if packed != tracked:
        raise Problem(f"the wheel of {part}/ does not hold exactly the package's tracked files and a "
                      f"{info} folder; they differ by: {', '.join(sorted(packed ^ tracked))}")
    return wheel


def own_wheels(source: Source, files: Path, setuptools: Path, work: Path) -> list[Path]:
    """The core's wheel and the window's. A bundle has one version, the core's: the window's must be the same."""
    if source.version("gui") != source.version():
        raise Problem(f"the window's version is {source.version('gui')} and the core's is {source.version()}: write "
                      f"the same in gui/src/{OWN['gui'][0]}/__init__.py")
    with zipfile.ZipFile(setuptools) as z:
        z.extractall(work / "setuptools")
    return [own_wheel(part, source, files, work / "setuptools", work) for part in OWN]


def check_languages(root: Path, target: str) -> None:
    """Qt's own words, such as Cancel and those of a file dialog, are in the bundle for each language of the window."""
    site = root / LIB[target] / "site-packages"
    words = site / ("PySide6/translations" if target == WINDOWS else "PySide6/Qt/translations")
    languages = sorted(p.stem for p in (site / OWN["gui"][0] / "languages").glob("*.toml"))
    missing = [f"qtbase_{code}.qm" for code in languages
               if code != ENGLISH and not (words / f"qtbase_{code}.qm").is_file()]
    if missing:
        raise Problem(f"the window speaks {', '.join(languages)}, and the bundle for {target} lacks Qt's words for "
                      f"some: add {', '.join(missing)} to [wheels.keep_only.{target}] of bundle.lock.toml")


def compile_all(root: Path, target: str) -> None:
    """Compiles every Python file once and for all: the bundle may be read-only, and its Python writes nothing in it.
    In a process of its own, one file after the other: the bytes depend on what the interpreter has seen before. Linux's
    Python compiles for both systems: their bytecode is the same."""
    run_python("files that do not compile", "-m", "compileall", "-q", "-j", "1", "--invalidation-mode", "unchecked-hash",
               "-s", str(root), str(root / LIB[target]))


def launchers(target: str, version: str, lock: dict, work: Path) -> list[Entry]:
    """What the user starts: the command and the window. On Windows, two programs built here, whose bytes must be
    those the lock file knows."""
    if target == LINUX:
        return [Entry(name, (HERE / f"launcher/{name}.sh").read_bytes(), None, True) for name in PROGRAMS]
    tool(MINGW)
    made, differ = [], []
    for name, key in PROGRAMS.items():
        program = work / f"{name}.exe"
        if subprocess.run(["bash", str(HERE / "launcher/build.sh"), version, name, str(program)]).returncode != 0:
            raise Problem(f"launcher/build.sh failed for {name}")
        known = lock["launcher"]
        if (version, sha256(program)) != (known["version"], known[key]):
            differ.append(f"{name}.exe of version {version} has the sha256 {sha256(program)}; bundle.lock.toml gives "
                          f"{key} = {known[key]} for version {known['version']}")
        made.append(Entry(f"{name}.exe", program.read_bytes(), None, True))
    if differ:
        raise Problem("\n".join(differ) + "\nAfter a new version or a change in launcher/, write the new ones under "
                      "[launcher]; otherwise this compiler is not the usual one")
    return made


# --- The texts -------------------------------------------------------------------------------------------------------

def models_licences(site: Path) -> dict[str, str]:
    """What licences/models/README.txt gives: the licence and the attribution of each model of the core's list."""
    lines = []
    for model in json.loads((site / "local_transcribe/models.json").read_text(encoding="utf-8")).values():
        lines += [model["file"], f"  from {model['url']}", f"  {model['licence']}"]
        lines += [f"  {model[key]}" for key in ("attribution", "licence_url") if key in model] + [""]
    return {"models": "\n".join(lines)}


def taken(text: str, root: Path, site: Path, packaging: Path, target: str) -> dict[str, bytes]:
    """The files that `text`, an entry of a texts list, names: {path in its licence folder: content}."""
    origin, _, pattern = text.rpartition(":")
    folders = {"": root, "wheels": site, "packaging": packaging / "licences", "ffmpeg-recipe": packaging / "ffmpeg"}
    found = sorted(folders[origin].glob(pattern)) if origin in folders else []
    if len(found) == 1 and found[0].is_dir():
        return {p.relative_to(found[0]).as_posix(): p.read_bytes() for p in found[0].rglob("*") if p.is_file()}
    if len(found) == 1:
        return {found[0].name: found[0].read_bytes()}
    raise Problem(f"licence text {text}: {len(found)} files match it for {target}, not 1")


def fill_licences(root: Path, target: str, lock: dict, components: list[dict], own: str | None,
                  packaging: Path) -> None:
    """licences/ of the bundle, from [[licences]] of the lock file, git's copy of packaging/ and `own`, the
    repository's licence."""
    site = root / LIB[target] / "site-packages"
    of = set()
    for folder in lock["licences"]:
        if folder["target"] not in (target, "any"):
            continue
        named = folder.get("of", folder["folder"])
        of.update([named] if isinstance(named, str) else named)
        for text in folder["texts"]:
            for name, content in taken(text, root, site, packaging, target).items():
                if text == "packaging:models/README.txt":
                    content = content.decode("utf-8").format(**models_licences(site)).encode("utf-8")
                put(root, Entry(f"licences/{folder['folder']}/{name}", content, None, False))
    without = [c["name"] for c in components if c["name"] not in of]
    if without:
        raise Problem(f"bundle.lock.toml lists no licence text for {', '.join(without)}")
    name = "LICENSE" if own else "NO_LICENCE.txt"
    content = own.encode("utf-8") if own else (packaging / "licences/local-transcribe/NO_LICENCE.txt").read_bytes()
    put(root, Entry(f"licences/{NAME}/{name}", content, None, False))


def filled(name: str, version: str, own_tests: bool) -> str:
    text = (HERE / "texts" / name).read_text(encoding="utf-8").replace("{version}", version)
    return f"{OWN_TESTS}\n\n{text}" if own_tests else text


# --- What a Windows bundle is held to ---------------------------------------------------------------------------------

def number(program: bytes, at: int, form: str = "<I") -> int:
    return struct.unpack_from(form, program, at)[0]


def imported(program: bytes) -> list[str]:
    """The DLLs that a Windows program or library asks for when it is loaded or, delay-loaded, at their first use: the
    names in its PE import tables."""
    header = number(program, 0x3C)
    sections, optional = number(program, header + 6, "<H"), header + 24
    table = optional + number(program, header + 20, "<H")
    directories = optional + (112 if number(program, optional, "<H") == 0x20B else 96)  # PE32+, else PE32

    def offset(address: int) -> int:
        for at in range(table, table + 40 * sections, 40):
            start, size, position = (number(program, at + n) for n in (12, 16, 20))
            if start <= address < start + size:
                return address - start + position
        raise Problem("a PE file with an address outside its sections")

    names = []
    for directory, length, name_at in ((1, 20, 12), (13, 32, 4)):
        if number(program, directories + 8 * directory) == 0:
            continue
        at = offset(number(program, directories + 8 * directory))
        while number(program, at + name_at):
            start = offset(number(program, at + name_at))
            names.append(program[start:program.index(b"\0", start)].decode("ascii").lower())
            at += length
    return names


def toolset(program: bytes) -> tuple[int, int]:
    """The version of the linker that made a Windows program or library. For Microsoft's, it is the toolset's: 14.52."""
    linker = number(program, 0x3C) + 26
    return program[linker], program[linker + 1]


def file_version(program: bytes) -> tuple[int, int]:
    """The first two numbers of the version in a file's version resource."""
    at = program.find(struct.pack("<II", 0xFEEF04BD, 0x10000))  # how VS_FIXEDFILEINFO begins
    if at < 0:
        raise Problem("a DLL of Microsoft's runtime without a version")
    version = number(program, at + 8)
    return version >> 16, version & 0xFFFF


# The company name in a file's version resource
MICROSOFT = re.compile(re.escape("CompanyName\0".encode("utf-16-le")) + b"(?:\0\0)*"
                       + re.escape("Microsoft".encode("utf-16-le")))
# The DLLs of Microsoft's Visual C++ runtime, under their names or, as numpy does, with something added to them
RUNTIME = re.compile(r"(msvcp|vcruntime|vcomp|concrt|vccorlib)\d")


def check_windows(root: Path, top: str, allowed: dict) -> None:
    """Every DLL that a file of the bundle asks for is where that file finds it, or in Windows, or comes with the
    graphics driver; a copy of Microsoft's runtime is as new as the toolset of what loads it, which Microsoft asks for;
    Microsoft's own files are those the lock file lists; no path is too long for Extract All."""
    problems, microsoft = [], set()
    paths = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
    for path in (p for p in paths if p.lower().endswith((".exe", ".dll", ".pyd"))):
        content = (root / path).read_bytes()
        if MICROSOFT.search(content):
            microsoft.add(path)
        # In the order Windows looks: beside the file; for what Python loads, beside python.exe, and in the folder that
        # numpy adds
        folders = [posixpath.dirname(path)]
        if path.startswith("runtime/python/"):
            folders.append("runtime/python")
        if "/site-packages/numpy/" in path:
            folders.append(f"{LIB[WINDOWS]}/site-packages/numpy.libs")
        # Qt for Python makes shiboken6's folder one where Windows looks, and puts its own on PATH for Qt's plugins
        if "/site-packages/PySide6/" in path:
            folders += [f"{LIB[WINDOWS]}/site-packages/shiboken6", f"{LIB[WINDOWS]}/site-packages/PySide6"]
        carried = {}
        for p in (p for folder in folders for p in (root / folder).iterdir()):
            carried.setdefault(p.name.lower(), p)
        for dll in imported(content):
            copy = carried.get(dll)
            if copy is None:
                if not (dll in allowed["system"] or dll in allowed["from_the_user"] or dll.startswith("api-ms-win-")):
                    problems.append(f"{path} needs {dll}, which is neither in the bundle nor in Windows nor the graphics "
                                    "driver's")
                continue
            name = copy.relative_to(root).as_posix()
            if RUNTIME.match(dll) and name not in allowed["older_runtime"]:
                made, has = toolset(content), file_version(copy.read_bytes())
                if made > has:
                    problems.append(f"{path} was linked by toolset {made[0]}.{made[1]}, and the {dll} it loads is "
                                    f"older: {name}, {has[0]}.{has[1]}")
    listed = set(allowed["microsoft"])
    problems += [f"{p} is Microsoft's, and not in the lock file's list" for p in sorted(microsoft - listed)]
    problems += [f"{p}, a file of Microsoft's in the lock file's list, is missing" for p in sorted(listed - microsoft)]
    longest = max((f"{top}/{p}" for p in paths), key=len)
    if len(longest) > allowed["longest_path"]:
        problems.append(f"{longest} is {len(longest)} characters long, the lock file allows {allowed['longest_path']}")
    if problems:
        raise Problem("\n".join(["the Windows bundle:", *problems]))


# --- The whole bundle ------------------------------------------------------------------------------------------------

SAY_VERSION = """import pathlib, sys
sys.path.insert(0, sys.argv[1])
from local_transcribe import cli, paths
paths._PREFIX = pathlib.Path(sys.argv[2], "runtime/python")
cli.main(["--version"])"""


def check_core(root: Path, target: str, source: Source) -> None:
    """The bundle's core knows which bundle it runs from: without that, it looks for its engines in the user's data
    folder, and the bundle cannot transcribe. Asked through this Python, for Windows' too, which is told that it is the
    bundle's."""
    wrong = ("the core of this commit does not know that it runs from a bundle, so it would not find the bundle's "
             "engines. Build from a commit whose core has paths.app_dir() and --version")
    said = run_python(wrong, "-c", SAY_VERSION, str(root / LIB[target] / "site-packages"), str(root))
    if source.commit not in said:
        raise Problem(f"{wrong}:\n{said}")


# --- The archives ----------------------------------------------------------------------------------------------------

def bundle_json(root: Path, target: str, source: Source, components: list[dict], own_tests: bool) -> str:
    everything = {p.relative_to(root).as_posix(): p for p in root.rglob("*")}
    data = {"format": 1, "name": NAME, "version": source.version(), "target": target, "commit": source.commit}
    if source.changed:
        data["uncommitted_tree"] = source.tree
    if own_tests:
        data["own_tests_only"] = True
    data["components"] = components
    data["files"] = {name: sha256(p) for name, p in sorted(everything.items()) if p.is_file() and not p.is_symlink()}
    data["links"] = {name: os.readlink(p) for name, p in sorted(everything.items()) if p.is_symlink()}
    return json.dumps(data, ensure_ascii=False, indent=1) + "\n"


def pack_tar_gz(root: Path, top: str, date: int, archive: Path) -> None:
    paths = sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix())
    with (open(archive, "wb") as f, gzip.GzipFile("", "wb", 9, f, mtime=0) as g,
          tarfile.open(fileobj=g, mode="w", format=tarfile.PAX_FORMAT) as t):
        for p in [root, *paths]:
            i = tarfile.TarInfo(posixpath.normpath(f"{top}/{p.relative_to(root).as_posix()}"))
            i.mtime, i.mode = date, 0o755 if p.is_symlink() or p.is_dir() or os.access(p, os.X_OK) else 0o644
            if p.is_symlink():
                i.type, i.linkname = tarfile.SYMTYPE, os.readlink(p)
                t.addfile(i)
            elif p.is_dir():
                i.type = tarfile.DIRTYPE
                t.addfile(i)
            else:
                i.size = p.stat().st_size
                with open(p, "rb") as content:
                    t.addfile(i, content)


def pack_zip(root: Path, top: str, date: int, archive: Path) -> None:
    paths = sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).as_posix())
    with zipfile.ZipFile(archive, "w") as z:
        for p in paths:
            i = zipfile.ZipInfo(f"{top}/{p.relative_to(root).as_posix()}", time.gmtime(date)[:6])
            # DOS, and a plain file: the attributes a zip made on Windows has
            i.create_system, i.external_attr, i.compress_type = 0, 0x20, zipfile.ZIP_DEFLATED
            z.writestr(i, p.read_bytes(), compresslevel=9)


def build(target: str, lock: dict, downloads: Downloads, source: Source, files: Path, wheels: list[Path],
          own_tests: bool, work: Path, out: Path) -> Path:
    """Puts together the bundle of `target` in a folder of `work`, and packs it in `out`. `files` is git's copy of the
    repository, `wheels` the core's and the window's."""
    version = source.version()
    top = f"{NAME}-{version}-{target}"
    print(f"building {top}", flush=True)
    root = work / top
    root.mkdir()
    components = []
    for i in lock["input"]:
        if i["target"] != target or not ("to" in i or "cabinet_files" in i):
            continue
        if "to" in i:
            unpack(root, i, downloads.path(i))
        else:
            unpack_installer(root, i, downloads.path(i), work)
        components.append(component(i, i["licence"]))
    components += install_wheels(root, target, lock, downloads)
    for wheel in wheels:
        for e in entries(wheel):
            put(root, Entry(f"{LIB[target]}/site-packages/{e.path}", e.content, e.link, e.executable))
    check_languages(root, target)
    compile_all(root, target)
    for program in launchers(target, version, lock, work):
        put(root, program)
    readme = filled(f"README-{target}.txt", version, own_tests)
    if target == WINDOWS:
        readme = readme.replace("\n", "\r\n")
    put(root, Entry("README.txt", readme.encode("utf-8"), None, False))
    fill_licences(root, target, lock, components, source.licence(), files / "packaging")
    if target == WINDOWS:
        check_windows(root, top, lock["windows"])
    description = bundle_json(root, target, source, components, own_tests)
    put(root, Entry("bundle.json", description.encode("utf-8"), None, False))
    check_core(root, target, source)
    archive = out / (top + (".zip" if target == WINDOWS else ".tar.gz"))
    (pack_zip if target == WINDOWS else pack_tar_gz)(root, top, source.date, archive)
    unpacked = sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink())
    print(f"{archive.name}: {archive.stat().st_size / 1e6:.1f} MB, {unpacked / 1e6:.1f} MB unpacked", flush=True)
    return archive


def build_all(args, lock: dict, source: Source, targets: list[str], work: Path) -> None:
    """The bundles, the sources that go beside them, their SHA256SUMS and the release's text, in --out."""
    downloads = Downloads(args.downloads)
    setuptools = downloads.path(the_input(lock, "setuptools", LINUX))
    files = checkout(source, work)
    wheels = own_wheels(source, files, setuptools, work)
    args.out.mkdir(parents=True, exist_ok=True)
    # Moved to --out once all are whole: a build that stops leaves no archive there that only looks like one
    with tempfile.TemporaryDirectory(prefix="unfinished-", dir=args.out) as folder:
        made = Path(folder)
        given = [build(target, lock, downloads, source, files, wheels, args.for_own_tests, work, made)
                 for target in targets]
        beside = {i["attach"]: downloads.path(i) for i in sources(lock, *targets)}
        if WINDOWS in targets:
            beside |= {name: HERE / "ffmpeg" / name for name in RECIPE}
        for name, path in beside.items():
            given.append(made / name)
            shutil.copyfile(path, given[-1])
        sums = "".join(f"{sha256(p)}  {p.name}\n" for p in sorted(given))
        (made / "SHA256SUMS").write_text(sums, encoding="utf-8")
        (made / "RELEASE_NOTES.md").write_text(filled("RELEASE_NOTES.md", source.version(), args.for_own_tests),
                                               encoding="utf-8")
        for p in sorted(made.iterdir()):
            p.rename(args.out / p.name)
    print(sums, end="")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Builds the bundles for Linux and Windows.")
    p.add_argument("--downloads", type=Path, help="the folder that keeps the inputs: those it holds, under any name, "
                                                  "are not downloaded again")
    p.add_argument("--out", type=Path, help="where the archives go: a folder that is new or empty")
    p.add_argument("--target", choices=(LINUX, WINDOWS), help="build this one only")
    p.add_argument("--for-own-tests", action="store_true", help="build even if the repository has no licence file, and "
                                                                "mark the bundles as not to be passed on")
    p.add_argument("--uncommitted", action="store_true", help="with --for-own-tests: build the tracked files as they "
                                                              "are in the working tree, not as committed")
    p.add_argument("--print-version", action="store_true", help="print the core's version and build nothing")
    p.add_argument("--inside", type=Path, help=argparse.SUPPRESS)  # the second start, in the lock file's Python
    return p


def main() -> int:
    p = parser()
    args = p.parse_args()
    if not args.print_version and not (args.out and args.downloads):
        p.error("give --downloads and --out")
    if args.uncommitted and not args.for_own_tests:
        p.error("--uncommitted goes with --for-own-tests")
    try:
        source = Source.checked_out(args.uncommitted or args.print_version)
        if args.print_version:
            print(source.version())
            return 0
        if source.licence() is None and not args.for_own_tests:
            raise Problem("the repository has no LICENSE file, so nobody else may use a bundle of it. Add one, or add "
                          "--for-own-tests for a bundle that says it is not to be passed on")
        if args.out.exists() and any(args.out.iterdir()):
            raise Problem(f"{args.out} is not empty")
        lock = read_lock()
        targets = [args.target] if args.target else [LINUX, WINDOWS]
        check_sources(lock, targets)  # before the downloads
        if WINDOWS in targets:
            tool("cabextract")
            tool(MINGW)
        if args.inside:
            build_all(args, lock, source, targets, args.inside)
            return 0
        downloads = Downloads(args.downloads)
        python = the_input(lock, "python", LINUX)
        # First those that no address gives: without them, the rest would be downloaded for nothing
        for i in sorted([python, *inputs(lock, *targets)], key=lambda i: "file" not in i):
            downloads.fetch(i)
        with tempfile.TemporaryDirectory(prefix="bundle-") as work:
            for e in entries(downloads.path(python), python["strip"]):
                put(Path(work) / "python", e)
            return subprocess.run([f"{work}/python/bin/python3.12", "-I", "-B", str(HERE / "build_bundle.py"),
                                   *sys.argv[1:], "--inside", work]).returncode
    except (Problem, OSError, http.client.HTTPException) as e:  # a full disk, a connection that breaks
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
