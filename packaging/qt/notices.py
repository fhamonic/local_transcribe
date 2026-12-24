"""Writes licences/qt/<target>/NOTICES.txt: the notices of the code of others inside the files of Qt and of Qt for
Python that a bundle holds, as Qt's sources give them in their qt_attribution.json files.

    python packaging/qt/notices.py SOURCES

SOURCES is a folder that holds, unpacked, the archives of Qt's modules and of Qt for Python that bundle.lock.toml
attaches as the source of Qt.

Which entries a bundle needs is decided here by hand, entry by entry, from what [wheels.keep_only] of the lock file
keeps: an entry of the sources that this file does not name stops it. packaging/README.md says how.
"""
import hashlib
import json
import re
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
LICENCES = HERE.parent / "licences/qt"
LINUX, WINDOWS = "linux-x64", "windows-x64"
BOTH = (LINUX, WINDOWS)
WIDTH = 120

# The archives that are read, by the start of their folder's name, and the title of their entries
MODULES = {
    "qtbase-": "In Qt's base libraries and plugins (qtbase)",
    "qtdeclarative-": "In Qt QML and Qt Quick (qtdeclarative)",
    "qtmultimedia-": "In Qt Multimedia (qtmultimedia)",
    "qtsvg-": "In Qt SVG (qtsvg)",
    "qtwayland-": "In Qt Wayland (qtwayland)",
    "pyside-setup-": "In Qt for Python (pyside-setup)",
}

# Entries of Qt's examples and tests are in no library
NOT_IN_A_LIBRARY = ("examples/", "tests/")

# Id of an entry: the bundles whose files hold it. Beside each group, what it was read from.
INSIDE = {
    # Qt Core
    "blake2": BOTH, "easing": BOTH, "md4": BOTH, "md5": BOTH, "rfc6234": BOTH, "sha1": BOTH, "sha3_endian": BOTH,
    "sha3_keccak": BOTH, "siphash": BOTH, "tinycbor": BOTH, "tlexpected": BOTH, "tika-mimetypes": BOTH,
    "unicode-character-database": BOTH, "unicode-cldr": BOTH,
    "forkfd": (LINUX,),  # Qt: "on most Unix platforms"
    # Qt's packages for Linux are configured with -qt-pcre, -qt-doubleconversion, -qt-harfbuzz and -qt-libpng (qt5's
    # coin/platform_configs/cmake_platforms.yaml, rhel-9.6), and no file kept for Windows imports a DLL of these
    "pcre2": BOTH, "pcre2-sljit": BOTH, "doubleconversion": BOTH, "harfbuzz-ng": BOTH, "libpng": BOTH,
    # On Linux, libQt6Core.so.6 and libQt6Gui.so.6 ask for the system's libz.so.1 and libfreetype.so.6. On Windows,
    # Qt6Core.dll gives zlib's functions (z_inflate) and Qt6Gui.dll holds Qt's FreeType font engine.
    "zlib": (WINDOWS,), "freetype": (WINDOWS,), "freetype-zlib": (WINDOWS,), "freetype-bdf": (WINDOWS,),
    "freetype-pcf": (WINDOWS,),
    # Qt Gui
    "emoji-segmenter": BOTH, "icc-srgb-color-profile": BOTH, "md4c": BOTH, "opengl-headers": BOTH,
    "opengl-es2-headers": BOTH, "grayraster": BOTH, "smooth-scaling-algorithm": BOTH, "xserverhelper": BOTH,
    "aglfn": BOTH, "xsvg": BOTH, "webgradients": BOTH,
    # Both Qt6Gui files name vkCreateInstance: Qt's Vulkan is compiled in
    "vulkanmemoryallocator": BOTH, "vulkan-xml-spec": BOTH,
    # Direct3D 12 and the tablets of Windows
    "d3d12memoryallocator": (WINDOWS,), "rhi-miniengine-d3d12-mipmap": (WINDOWS,), "wintab": (WINDOWS,),
    # Qt Network
    "psl-data": BOTH, "libpsl": BOTH,
    # Qt D-Bus, which is kept on Linux only
    "libdbus-1-headers": (LINUX,),
    # The X11 plugin; Qt's packages are configured with -bundled-xcb-xinput
    "xcb-xinput": (LINUX,),
    # The Wayland protocols that a build file of what is kept names: the plugin itself (libQt6WaylandClient), the
    # xdg-shell plugin, the wayland-egl plugin and the two decorations
    "appmenu": (LINUX,), "wayland-color-management-protocol": (LINUX,), "fractional-scale-v1": (LINUX,),
    "wayland-pointer-gestures-protocol": (LINUX,), "wayland-pointer-warp-protocol": (LINUX,),
    "wayland-session-management-protocol": (LINUX,), "wayland-tablet-protocol": (LINUX,),
    "wayland-text-input-unstable-v1": (LINUX,), "wayland-text-input-unstable-v2": (LINUX,),
    "wayland-text-input-unstable-v3": (LINUX,), "wayland-viewporter-protocol": (LINUX,),
    "wayland-protocol": (LINUX,), "wlr-data-control-unstable-v1-protocol": (LINUX,),
    "wayland-primary-selection-protocol": (LINUX,), "wayland-xdg-activation": (LINUX,),
    "wayland-xdg-decoration-protocol": (LINUX,), "xdg-dialog-v1": (LINUX,), "xdg-foreign-unstable-v2": (LINUX,),
    "wayland-xdg-output-protocol": (LINUX,), "wayland-xdg-shell-protocol": (LINUX,),
    "wayland-xdg-system-bell-protocol": (LINUX,), "wayland-xdg-toplevel-icon-protocol": (LINUX,),
    # Qt Test: libQt6Test.so.6 names callgrind and perf_event, Qt6Test.dll neither
    "cycle": BOTH, "linuxperf": (LINUX,), "valgrind": (LINUX,),
    # Qt QML, which is kept on Linux only
    "masm": (LINUX,),
    # Qt Multimedia and its FFmpeg plugin
    "dr_libs": BOTH, "signalsmith-stretch": BOTH, "tlsf": BOTH, "ffmpeg": BOTH, "ffmpeg-libjpeg": BOTH,
    "ffmpeg-zlib": BOTH, "ffmpeg-boost": BOTH,
    # Qt for Python: libshiboken6 and the Shiboken module
    "python": BOTH,
}

# Id of an entry: why no file of a bundle holds it
LEFT_OUT = {
    "extra-cmake-modules": "builds Qt", "kwin": "builds Qt", "android-gradle-wrapper": "builds Android packages",
    "cmake-runcmake-test-modules": "builds Qt's tests",
    "android-native-style": "Android", "dejayvu": "WebAssembly", "qeventdispatcher_cf": "macOS",
    "cocoa-platform-plugin": "macOS", "pixman": "ARM",
    "libjpeg": "in the plugin qjpeg, which is not kept", "sqlite": "in a plugin of Qt SQL, which is not kept",
    "catch2": "a header for Qt's own tests: neither Qt Test library names it",
    "wayland-fullscreen-protocol": "in the plugin fullscreen-shell-v1, which is not kept",
    "wayland-linux-dmabuf-v1": "no build file of the Wayland plugin names it",
    "wayland-linux-dmabuf-unstable-v1": "no build file of the Wayland plugin names it",
    "presentation-time.xml": "no build file of the Wayland plugin names it",
    "wayland-scaler-protocol": "no build file of the Wayland plugin names it",
    "wayland-eglstream-controller": "no build file of the Wayland plugin names it",
    "wayland-ivi-extension-protocol": "in the plugin ivi-shell, which is not kept",
    "yoga": "in Qt Quick Layouts, which is not kept",
    "shadow_angular_material": "in Qt Quick Controls, which is not kept",
    "eigen": "in Qt Spatial Audio, which is not kept", "pffft": "in Qt Spatial Audio, which is not kept",
    "resonance-audio": "in Qt Spatial Audio, which is not kept",
}

# What Qt's lists do not name: {target: [(title, text)]}
BESIDES = {
    LINUX: [(
        "ICU, version 73.2",
        "The three files libicudata.so.73, libicui18n.so.73 and libicuuc.so.73, which Qt Core is linked with, are "
        "International Components for Unicode, as the Qt Company built them. Copyright (c) 2016 and later Unicode, "
        "Inc. and others. Their licence, with the notices of what ICU itself holds, is the file LICENSE.icu.txt, "
        "beside this file: it is the file LICENSE of ICU 73.2.",
    )],
    WINDOWS: [(
        "zlib, version 1.3.1, inside FFmpeg",
        "On Windows the Qt Company links its FFmpeg with zlib 1.3.1, which is then inside avcodec-63.dll and "
        "avformat-63.dll: (C) 1995-2024 Jean-loup Gailly and Mark Adler. Its licence is the zlib licence, whose text "
        "is above, under zlib in Qt Multimedia.",
    )],
}

# Licences whose text is a file beside NOTICES.txt in a bundle, which bundle.lock.toml puts there: such a text is named,
# not copied again. They are Qt's own copies, in licences/qt/.
BESIDE = {"LGPL-2.1-or-later": "LGPL-2.1.txt", "LGPL-3.0-only": "LGPL-3.0.txt"}

HEAD = """Notices that go with Qt
=======================

The files of Qt and of Qt for Python in this bundle hold code of others. Each such part has a notice, which has to go
with the files. They are below, as Qt's own sources give them: the files qt_attribution.json of Qt {qt} and of Qt for
Python {pyside}. SOURCES.txt, beside this file, says which files these are, under which licence, and where their source
is.

This list is for the bundle for {system}. It leaves out the parts that Qt lists and that no file of this bundle holds:
those of other systems, those of the libraries and plugins of Qt that are not here, and those that Qt takes from the
system instead.

Where a licence is given as a choice, with OR, the choice is yours. A licence that an entry only names is at the end of
this file, once, under that name.
"""


class Problem(Exception):
    pass


def paragraph(text: str, indent: str = "") -> str:
    return textwrap.fill(" ".join(text.split()), WIDTH, initial_indent=indent, subsequent_indent=indent,
                         break_long_words=False, break_on_hyphens=False)


def plain(text: str) -> str:
    """Qt's documentation marks, taken out of a sentence."""
    text = re.sub(r"\\l\s*\{([^}]*)\}\s*\{([^}]*)\}", r"\2 (\1)", text)
    text = re.sub(r"\\[a-z]+\s*\{([^}]*)\}", r"\1", text)
    if "\\" in text:
        raise Problem(f"a mark of Qt's documentation is left in: {text}")
    return text


def entries(sources: Path) -> list[dict]:
    """Every entry of the sources' libraries, with its module, the folder of its file, and the folder of the licences
    that its module names by their short names."""
    found = []
    for start in MODULES:
        folders = [p for p in sources.iterdir() if p.is_dir() and p.name.startswith(start)]
        if len(folders) != 1:
            raise Problem(f"{sources}: {len(folders)} folders start with {start}, not 1")
        for file in sorted(folders[0].rglob("qt_attribution.json")):
            where = file.parent.relative_to(folders[0]).as_posix() + "/"
            if where.startswith(NOT_IN_A_LIBRARY):
                continue
            listed = json.loads(file.read_text(encoding="utf-8"), strict=False)
            for entry in listed if isinstance(listed, list) else [listed]:
                found.append(entry | {"module": start, "folder": file.parent, "licences": folders[0] / "LICENSES",
                                      "version of module": folders[0].name.rsplit("-", 1)[-1]})
    return found


def sorted_out(found: list[dict]) -> None:
    ids = {e["Id"] for e in found}
    unknown, gone = ids - INSIDE.keys() - LEFT_OUT.keys(), (INSIDE.keys() | LEFT_OUT.keys()) - ids
    twice = INSIDE.keys() & LEFT_OUT.keys()
    if unknown or gone or twice:
        raise Problem(f"decide in notices.py whether a bundle holds: {sorted(unknown)}; no longer in Qt's sources: "
                      f"{sorted(gone)}; both inside and left out: {sorted(twice)}")


def names(expression: str) -> list[str]:
    """The short names of the licences in an SPDX expression."""
    return [n for n in re.split(r"\s+(?:AND|OR|WITH)\s+|[()\s]+", expression) if n]


def written(entry: dict, seen: dict, named: dict) -> str:
    """One entry. `seen` keeps the texts already written, {sha256: title}; `named` those to write at the end,
    {short name: file}."""
    title = entry["Name"] + (f", version {entry['Version']}" if entry.get("Version") else "")
    lines = [title, "-" * len(title), "", paragraph(plain(entry["QtUsage"]))]
    copyright_ = entry.get("Copyright", "")
    if entry.get("CopyrightFile"):
        copyright_ = (entry["folder"] / entry["CopyrightFile"]).read_text(encoding="utf-8").strip().splitlines()
    for line in [copyright_] if isinstance(copyright_, str) else copyright_:
        if line.strip():
            lines.append(paragraph(line, "  "))
    licence = " ".join(filter(None, [entry.get("License"), entry.get("LicenseId") and f"({entry['LicenseId']})"]))
    files = entry.get("LicenseFiles") or ([entry["LicenseFile"]] if entry.get("LicenseFile") else [])
    beside = [entry["folder"] / f"LICENSE.{n}.txt" for n in names(entry.get("LicenseId", ""))]
    texts = [entry["folder"] / f for f in files] or [p for p in beside if p.is_file()]
    at_the_end = [] if files else [n for n in names(entry.get("LicenseId", ""))
                                   if not (entry["folder"] / f"LICENSE.{n}.txt").is_file()]
    lines += ["", paragraph(f"Licence: {licence}")]
    for name in at_the_end:
        file = entry["licences"] / f"{name}.txt"
        if name in BESIDE:
            lines.append(f"  {name}: the file {BESIDE[name]}, beside this one")
            continue
        if not file.is_file():
            raise Problem(f"{entry['Id']}: no text for the licence {name}")
        if named.setdefault(name, file).read_bytes() != file.read_bytes():
            raise Problem(f"{name}: two modules of Qt give two texts")
        lines.append(f"  {name}: at the end of this file")
    for file in texts:
        content = file.read_bytes()
        same = [name for name in BESIDE.values() if (LICENCES / name).read_bytes() == content]
        digest = hashlib.sha256(content).hexdigest()
        label = f"  {file.name}: " if len(texts) > 1 else "  Its text is "
        if same:
            lines.append(f"{label}the file {same[0]}, beside this one")
        elif digest in seen:
            lines.append(f"{label}the text above, under {seen[digest]}")
        elif file.suffix == ".h":  # Qt for Python names a source file, whose first comment is the licence
            comment = re.search(r"/\*\n(.*?)\*/", content.decode("utf-8"), re.S)
            if not comment:
                raise Problem(f"{file}: no comment that holds a licence")
            lines += ["", textwrap.indent(comment.group(1).rstrip(), "    ")]
        else:
            seen[digest] = title
            lines += ([f"{label.rstrip()}"] if len(texts) > 1 else []) + [
                "", textwrap.indent(content.decode("utf-8").strip("\n"), "    ", lambda line: line.strip()), ""]
    return "\n".join(line.rstrip() for line in "\n".join(lines).rstrip().splitlines())


def notices(found: list[dict], target: str) -> str:
    system = {LINUX: "Linux", WINDOWS: "Windows"}[target]
    versions = {e["module"]: e["version of module"] for e in found}
    parts, seen, named = [HEAD.format(qt=versions["qtbase-"], pyside=versions["pyside-setup-"], system=system)], {}, {}
    for start, heading in MODULES.items():
        mine = [e for e in found if e["module"] == start and target in INSIDE.get(e["Id"], ())]
        if mine:
            parts.append(f"\n{heading}\n{'=' * len(heading)}\n")
        for entry in sorted(mine, key=lambda e: (e["Name"].lower(), e["Id"], str(e["folder"]))):
            parts.append(written(entry, seen, named) + "\n")
    heading = "Beside what Qt lists"
    parts.append(f"\n{heading}\n{'=' * len(heading)}\n")
    for title, text in BESIDES[target]:
        parts.append(f"{title}\n{'-' * len(title)}\n\n{paragraph(text)}\n")
    heading = "The licences that the entries name"
    parts.append(f"\n{heading}\n{'=' * len(heading)}\n")
    for name in sorted(named):
        text = named[name].read_text(encoding="utf-8").strip("\n")
        parts.append(f"{name}\n{'-' * len(name)}\n\n{textwrap.indent(text, '    ', lambda line: line.strip())}\n")
    return "\n".join(parts).rstrip("\n") + "\n"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        found = entries(Path(sys.argv[1]))
        sorted_out(found)
        for target in BOTH:
            out = LICENCES / target / "NOTICES.txt"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(notices(found, target), encoding="utf-8", newline="\n")
            count = sum(target in INSIDE.get(e["Id"], ()) for e in found)
            print(f"{out.relative_to(HERE.parent)}: {count} entries of Qt's, {out.stat().st_size} bytes")
    except Problem as e:
        print(f"notices.py: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
