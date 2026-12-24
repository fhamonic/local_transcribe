# The bundles

One archive for Linux and one for Windows, each holding its own Python, the core, the window with the part of Qt that it
loads, whisper-server and nemo-speech (and ffmpeg and Microsoft's Visual C++ runtime on Windows), so that a person has
nothing to install but a graphics driver. On Linux the README of the bundle also names a few libraries of the system.

| File | What it is |
|---|---|
| [bundle.lock.toml](bundle.lock.toml) | every input with its address and its sha256, what is left out of each, the licence texts, and the DLLs a Windows bundle may hold or need |
| [requirements-linux.lock](requirements-linux.lock), [requirements-win.lock](requirements-win.lock) | the wheels |
| [requirements-tests.lock](requirements-tests.lock) | pytest, for smoke_test.py |
| [build_bundle.py](build_bundle.py) | builds both bundles, on Linux |
| [smoke_test.py](smoke_test.py) | tries a bundle, on its own system |
| [ffmpeg/](ffmpeg/) | builds the ffmpeg of the Windows bundle, in Docker |
| [qt/](qt/) | two tools for another version of Qt: what to keep of it, and the notices of what is kept |
| [launcher/](launcher/) | what the user starts, for the command and for the window: two shell scripts, and two small C programs for Windows |
| [texts/](texts/) | each bundle's README.txt, and the release's text |
| [licences/](licences/) | the licence texts and notices that no input holds |

## Building

On x86-64 Linux, with Python 3.11 or newer, git, and for the Windows bundle cabextract, which unpacks Microsoft's
package without running it, and the mingw-w64 of Ubuntu 22.04 for the launcher (another version gives a program with
another sha256, which the build refuses):

```sh
sudo apt install git cabextract gcc-mingw-w64-x86-64
python3 packaging/ffmpeg/make_zip.py --downloads ../bundle-downloads    # once, for the Windows bundle; needs Docker
python3 packaging/build_bundle.py --downloads ../bundle-downloads --out dist
```

- `--downloads` is the folder that keeps the inputs, about 690 MB: 285 MB of them are Qt for Python's wheels, and 145 MB
  the source of Qt, which goes beside the bundles. A file already there is used when it has an input's
  sha256, whatever its name. Linux's whisper-server is an asset of this repository's release `engines-140136e`: set
  `GITHUB_REPOSITORY` to `OWNER/NAME` to download it, or put it in the folder. Windows' is published nowhere: put it in
  the folder (see [below](#whisper-servers-builds)). `--target linux-x64` builds Linux's bundle alone, which needs
  neither that file nor ffmpeg nor the two packages.
- **To hand out a Windows bundle that you build, you need a Visual Studio licence of your own** (see
  [below](#microsofts-files-in-the-windows-bundle)).
- It builds the commit checked out, and refuses uncommitted changes. Two builds of a commit give the same `SHA256SUMS`.
- It stops when the core of that commit does not know that it runs from a bundle: the bundle would not find its engines.
- Without a LICENSE file in the repository, nobody else may use a bundle, so it refuses to build one.
  `--for-own-tests` builds it all the same, and says in its `README.txt` and `bundle.json` that it is not to be passed
  on. With it, `--uncommitted` builds the tracked files as they are in the working tree (`git add` a new one first).

## Trying one

```sh
python3 packaging/smoke_test.py dist/local-transcribe-*-linux-x64.tar.gz --models ../models --work ../smoke
```

It takes the archive, unpacks it in a folder with a difficult name, and runs the commands, the unit tests and a
transcription on the CPU with what is in the bundle. Then the window: its tests with the bundle's Qt, a video played, a
voice named through the core that the window starts, and the window's launcher. The system must have what the bundle's
`README.txt` asks for. The first run downloads 1 GB of models into `--models`. On Windows it also looks at which copies
of Microsoft's runtime the bundle's programs load.

The window is tried without a screen, with Qt's `offscreen` plugin, so that none opens on yours. That does not load
Qt's plugin for X11 or Wayland, nor the system's libraries that this plugin asks for. `--on-screen` shows the window
on the screen that is there: use it under `xvfb-run -a`, as package-cli.yml does, or on a machine that nobody looks at.

## Handing them out

GitHub cannot build the Windows bundle: that takes a whisper-server which is published nowhere, and a licence of Visual
Studio. So the bundles built on your computer go into a draft release, which only people who can write to the repository
see; GitHub's machines try those very files; and you publish them. For version 0.3.0:

1. Try a Windows bundle on a Windows 11, and on a 10 if you can: GitHub's machines are Windows Server, without a
   graphics card. [WINDOWS_TEST.md](../tests/windows/WINDOWS_TEST.md), sections 8.11 to 8.13, says how; the last one is
   the window's. Try the window on a Linux desktop too: GitHub's machines show it on no real screen. Then write in
   [README-windows-x64.txt](texts/README-windows-x64.txt), [README-linux-x64.txt](texts/README-linux-x64.txt) and
   [RELEASE_NOTES.md](texts/RELEASE_NOTES.md) which version was tried, and on what: now they say it of 0.2.0, and of the
   window, that it was tried on one Windows 11 computer. The first two are in the bundles, so build again, and compare
   the two `bundle.json`: where more than the commit and the sha256 of `README.txt` differs, try the new bundle too.
2. Build both, without `--for-own-tests`, from a commit that is on GitHub. Then, from the repository's folder:

   ```sh
   cd dist
   gh release create v0.3.0 SHA256SUMS $(cut -c67- SHA256SUMS) --repo OWNER/NAME --target "$(git rev-parse HEAD)" \
     --draft --prerelease --title "local-transcribe 0.3.0" --notes-file RELEASE_NOTES.md
   ```

3. On GitHub: Actions, [package-cli](../.github/workflows/package-cli.yml), Run workflow, with the tag `v0.3.0`. It
   checks the draft's files against `SHA256SUMS`, runs smoke_test.py on several versions of Linux and Windows, on
   Linux with the window on an X11 screen that nobody sees, on Windows first with Microsoft's runtime taken out of
   System32, where most computers have it, and builds Linux's bundle again from public inputs, which must give the same
   sha256. It publishes nothing, and needs the release `engines-140136e` (see [below](#whisper-servers-builds)).
4. Once it has passed, publish the draft on its page. The files that are not bundles are the source of the Windows
   bundle's ffmpeg, and that of Qt and of the FFmpeg inside it, for both bundles: their licences ask that they stay
   there for as long as the bundles do.

Do not hand out the core's wheel alone. It names the Apache License 2.0 but does not hold its text, which that licence
asks to pass on with every copy. The bundles hold it, in `licences/local-transcribe/`.

## A new version

The version is the core's `__version__`, and the window's must be the same: the build stops when they differ. The two
Windows launchers have it written in, so their sha256 change: build, and write the two that the build prints, with the
version, under `[launcher]` of the lock file. A version is given out once: a bundle that changes has a new one.

## Changing an input

1. Change its version, address, sha256 and size in the lock file, or its line in the two requirements files.
2. Build. It stops when a path to leave out is gone, when a licence text is missing, or when the Windows bundle needs a
   DLL, or holds a file of Microsoft's, that the lock file does not list, or when a file in it was linked by a newer
   toolset than the copy of Microsoft's runtime it loads. Read what changed before you change a list.
3. Look at what the build cannot see: libraries newly linked into an input, whose licences must come along; the version
   named in [licences/](licences/) for whisper.cpp, nemo-speech, the GCC runtime and kaldi-native-fbank. NVIDIA's
   package for Windows may lack a notice that the one for Linux has. Python's archive leaves out the licences of the
   libraries linked into it: take `python/licenses/` of the same release's `pgo+lto-full` archive again, for
   [licences/python/](licences/python/), and the chapter of `Doc/license.rst` that
   [INCORPORATED-SOFTWARE.txt](licences/python/INCORPORATED-SOFTWARE.txt) copies, from Python's source.

Some inputs decide whether a user's earlier results are reused. A new whisper-server or nemo-speech, or one library more
or less beside it, makes every project transcribed or diarized again (beside whisper-server, only the files named
`whisper*` and `ggml*` count, so Microsoft's DLLs do not); a new ffmpeg makes the audio extracted again, and the rest
too where its samples differ.

### whisper-server's builds

[whisper-vulkan.yml](../.github/workflows/whisper-vulkan.yml) makes them, but a run's artifacts expire after 90 days,
and a new run is no replacement on Windows: the .exe and .dll files hold the time they were linked, so every project
made there would be transcribed again.

Anybody signed in to GitHub can download the artifacts of a public repository. So here the workflow builds and checks
Windows' zip without keeping it. To get one, put the code in a new private repository of yours, and run the workflow
there: GitHub makes no private fork of a public one. The workflow has not been run since this was changed.

**Linux's** comes from a release of this repository. Every copy of whisper-server needs the notices of the code it
holds, so they go with it. From a folder that holds the archive, checked against the lock file, and the two texts of
[licences/whisper.cpp/](licences/whisper.cpp/):

```sh
gh release create engines-140136e whisper-vulkan-linux-x64-140136e.tar.gz THIRD_PARTY_NOTICES.txt Apache-2.0.txt \
  --repo OWNER/NAME --target main --prerelease --title "whisper-server 140136e with Vulkan, for Linux" --notes "Built \
from whisper.cpp 140136e by run 48129257156 of whisper-vulkan.yml. THIRD_PARTY_NOTICES.txt and Apache-2.0.txt belong \
to the archive."
```

Published, not a draft: build_bundle.py downloads without signing in.

**Windows'** is published nowhere on its own: what goes out for Windows is the whole bundle, with Microsoft's DLLs. The
lock file takes the zip of run 48129257156 less `msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`,
`vcomp140.dll` and `VC_RUNTIME.txt`, taken out afterwards; its 17 other files kept their bytes. Keep a copy of it. The
bundle has the four DLLs again, the same bytes, from Microsoft's package.

### Qt

The window needs Qt for Python: three wheels, 400 MB unpacked, with every module of Qt. A bundle holds only what the
window loads, about 135 MB on Linux and 70 MB on Windows. `[wheels.keep_only]` of the lock file lists what is kept, for
each system, and the build takes nothing else from these wheels.

**What is kept** is the modules that the window imports, the plugins that Qt loads by itself, and whatever these ask
for. [qt/needed.py](qt/needed.py) finds the last part, from the first two, in the unpacked wheels. The plugins are what
no program can list. They were found by running the window, from a folder that held only the kept files, on X11, on
Wayland and without a screen, with `QT_DEBUG_PLUGINS=1`: Qt then says in which folders of plugins it looks, and what it
loads. A plugin that the window can do without is left out on purpose: the lock file says which, and why.

On Windows the wheels hold copies of Microsoft's runtime, older than those of `visual-cpp-runtime`. They are left out:
Qt's files load the ones beside python.exe, among them `msvcp140_2.dll`, which only Qt asks for. `system` of the lock
file lists the DLLs of Windows that Qt needs: `icuuc.dll` is in Windows since version 1703 of Windows 10, and
`mf.dll`, `mfplat.dll` and `mfreadwrite.dll` are Media Foundation, which the N editions of Windows lack until the Media
Feature Pack is installed. Qt's own words, such as those of a file dialog, are in one `qtbase_<language>.qm` for each
language of the window but English: the build stops when the window has a language whose file is not kept.

**Its licence.** The wheels are offered under `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` (the `License-Expression`
of their `METADATA`). The bundles pass them on under the LGPL, version 3. Three things keep that true:

- Every library and plugin that is kept is one that Qt offers under the LGPL. Some modules of Qt are under the GPL
  only, and the wheels hold them too. So before a module or a plugin joins the lists, read the `SPDX-License-Identifier`
  of the source files of its folder, in Qt's archives: for all that is kept now, each says
  `LicenseRef-Qt-Commercial OR LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only`, some with `OR BSD-3-Clause`.
- The code of others inside Qt keeps its notices. Qt's sources list it in files named `qt_attribution.json`.
  [qt/notices.py](qt/notices.py) makes `licences/qt/<system>/NOTICES.txt` from them, and holds the decision, for each
  entry, of whether a bundle's files hold it, with what that was read from. It stops on an entry that it does not
  know. ICU, in the wheel for Linux, is in none of Qt's lists: its licence is
  [LICENSE.icu.txt](licences/qt/linux-x64/LICENSE.icu.txt), the file `LICENSE` of ICU's own release.
- Whoever gets a bundle gets the source at the same place: the archives of the modules of Qt that the kept files come
  from, of Qt for Python, of the FFmpeg in Qt's wheel, of the zlib inside that FFmpeg on Windows, and of Qt's build
  scripts. The lock file attaches them, build_bundle.py puts them beside the bundles, and it stops when
  [SOURCES.txt](licences/qt/SOURCES.txt) does not name each with its size and its sha256.

The FFmpeg in Qt's wheel is the Qt Company's build, not this project's. Its libraries tell their licence and how they
were configured: `strings` on libavutil shows both. Qt writes its version when the window first plays a video, which
smoke_test.py prints: `Using Qt multimedia with FFmpeg version 9.0.2 LGPL version 2.1 or later`. The scripts in the
archive of Qt's build scripts name the source archive by its checksum, and SOURCES.txt says which scripts. Nothing here
builds Qt or this FFmpeg from these sources: SOURCES.txt says so.

**For another version of Qt,** change the three lines of the two requirements files, and the archives of the lock file.
Then, with the wheels of each system unpacked in a folder, and Qt's archives in another:

```sh
python3 packaging/qt/needed.py WHEELS 'PySide6/Qt*.abi3.so' 'PySide6/Qt/plugins/platforms/libqxcb.so'   # and so on
python3 packaging/qt/notices.py SOURCES
```

The first takes as its roots the modules and the plugins of the lock file's lists, and prints what they ask for: change
the lists by it, and read the licence of what is new. The second stops on each entry that is new in Qt's lists, or gone:
decide in it whether the bundles hold that code. Then read SOURCES.txt again, line by line, against the wheels: the
version of FFmpeg and of ICU, the options, the scripts. Run the window's tests and smoke_test.py, with `--on-screen`
too.

### ffmpeg

The Windows bundle's ffmpeg is built here, from the sources of FFmpeg, soxr and zlib, and no other library but the
compiler's own runtime. Ready-made builds hold some ninety more, most of whose licences ask for a notice beside the
program, and the core needs none of them. [ffmpeg/make_zip.py](ffmpeg/make_zip.py) runs the recipe,
[build.sh](ffmpeg/build.sh) in the image of the [Dockerfile](ffmpeg/Dockerfile), for a few minutes, and puts the zip in
the inputs' folder. Run again, it gives the same sha256.

**Its licence** is the LGPL, version 2.1 or later. local-transcribe starts it as a separate program, and stays under the
Apache License 2.0. Two things keep it so:

- No part of it is under the GPL. FFmpeg compiles two filters, perlin and codecview, whose files are under the GPL,
  without being asked to and without saying so: build.sh leaves them out, and stops if any other file of FFmpeg that is
  compiled is under the GPL. It does not look in soxr and zlib, which hold none.
- Whoever gets the bundle gets its source at the same place: that of the three libraries, and that of mingw-w64, the
  compiler's runtime, parts of which are in every file. build_bundle.py puts these archives and the recipe beside the
  bundles, and stops when one that the recipe compiles is not there, or when
  [SOURCES.txt](licences/ffmpeg/SOURCES.txt) does not name them all. The few functions that come from GCC need no
  source, by GCC's own exception: SOURCES.txt only says where it is.

**For another version,** or other options, change the lock file, [sources.sha256](ffmpeg/sources.sha256), the name in
build.sh, and SOURCES.txt. A newer image has another mingw-w64, whose source then takes the place of this one: build.sh
stops until its versions, the lock file's and those of SOURCES.txt are changed. Then do what no program here does:

- Read the notices again. [NOTICES.txt](licences/ffmpeg/NOTICES.txt) copies those of the code that FFmpeg, soxr and the
  compiler's runtime took from others, as far as it is compiled; the zip's `objects.txt` lists what is.
- Compare the old and the new one on files of many formats: where the samples differ, users' projects are transcribed
  again.

FFmpeg lists its security fixes at <https://ffmpeg.org/security.html>: look there before each release.

## Microsoft's files in the Windows bundle

The bundle holds the DLLs of Microsoft's Visual C++ runtime that its programs load, so that nobody has to install
them:

- beside whisper-server and beside Python, those of the lock file's `visual-cpp-runtime`, from Microsoft's public
  package. Python's own two are older than what some wheels were built for, so these take their place. Qt's files load
  them too, and one more of the same package, `msvcp140_2.dll`;
- NVIDIA's nine, beside nemo-speech, as NVIDIA ships them: one more or less there, and every project is diarized again;
- numpy's one, renamed, in its wheel.

**Who may hand them out.** Microsoft lets licensed users of Visual Studio hand out these DLLs as part of a program of
theirs. So whoever builds a Windows bundle and hands it out needs a Visual Studio licence of their own (Community is
free for an individual), its terms accepted, the indemnity to Microsoft among them. Having this repository gives no
such right, nor does downloading Microsoft's package. Somebody who passes on, whole, a bundle that was handed out to
them needs none.

**What users accept.** Microsoft's terms ask that users accept terms for these files:
[licences/microsoft/TERMS.txt](licences/microsoft/TERMS.txt). Its first paragraph is also in the bundle's `README.txt`
and in the release's text: keep the three in step, and the list of files in TERMS.txt with `microsoft` in the lock file.

**Keeping them current.** Windows Update does not touch these copies. Before each release, see whether Microsoft has a
newer package: winget's public manifests of `Microsoft.VCRedist.2015+.x64` give its address and its sha256.
